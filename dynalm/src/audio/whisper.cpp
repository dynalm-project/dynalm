#include "audio/whisper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>

#include "audio/f32_gemm.h"
#include "audio/mel.h"
#include "audio/wav.h"
#include "dynacore/attention/paged_kv.h"
#include "dynacore/device/device_registry.h"
#include "dynacore/hardware/cpu_info.h"
#include "dynacore/memory/mapped_file.h"
#include "dynacore/memory/storage.h"
#include "dynacore/tensor/tensor.h"
#include "logging/log.h"

namespace dynalm::audio {
namespace {

constexpr uint32_t kGgmlMagic = 0x67676d6c;  // "ggml", little endian
constexpr int32_t kQntVersionFactor = 1000;   // ftype = version * 1000 + type
constexpr float kNormEps = 1e-5f;
constexpr std::string_view kLanguages[] = {
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id",
    "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg",
    "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br",
    "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so",
    "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt",
    "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue"};

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ggml type ids in whisper.cpp model files.
Result<DType> dtype_of(int32_t ggml_type) {
  switch (ggml_type) {
    case 0: return DType::kF32;
    case 1: return DType::kF16;
    case 2: return DType::kQ4_0;
    case 3: return DType::kQ4_1;
    case 6: return DType::kQ5_0;
    case 7: return DType::kQ5_1;
    case 8: return DType::kQ8_0;
    default: return Unsupported("whisper: tensor type " + std::to_string(ggml_type) + " is not supported");
  }
}

TensorView f32_view(float* p, int64_t rows, int64_t cols) {
  return TensorView(p, TensorLayout::contiguous(DType::kF32, {rows, cols}).value());
}

// A contiguous single-block KV pool: [heads][ctx][head_dim] for K and V (fp32).
struct KvBuffer {
  KvGeometry geom;
  std::vector<float> k, v;
  int32_t table = 0;
  void init(int32_t heads, int32_t head_dim, int32_t ctx) {
    geom.num_layers = 1;
    geom.num_kv_heads = heads;
    geom.head_dim = geom.head_dim_v = head_dim;
    geom.block_size = ctx;
    geom.num_blocks = 1;
    geom.dtype = DType::kF32;
    geom.layout = KvLayout::kHeadMajor;
    k.assign(static_cast<size_t>(heads) * ctx * head_dim, 0.0f);
    v.assign(k.size(), 0.0f);
  }
  KvLayerView view() const {
    KvLayerView lv;
    lv.k = const_cast<float*>(k.data());
    lv.v = const_cast<float*>(v.data());
    lv.geom = &geom;
    lv.block_table = {&table, 1};
    return lv;
  }
};

}  // namespace

std::span<const std::string_view> whisper_languages() { return kLanguages; }


bool is_whisper_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  uint32_t magic = 0;
  return f.read(reinterpret_cast<char*>(&magic), 4) && magic == kGgmlMagic;
}

struct WhisperModel::Impl {
  struct Layer {
    // Self-attention (encoder and decoder); `c_` = decoder cross-attention.
    Tensor attn_ln_w, attn_ln_b, q_w, q_b, k_w, v_w, v_b, o_w, o_b;
    Tensor c_ln_w, c_ln_b, c_q_w, c_q_b, c_k_w, c_v_w, c_v_b, c_o_w, c_o_b;
    Tensor mlp_ln_w, mlp_ln_b, fc1_w, fc1_b, fc2_w, fc2_b;
  };

  WhisperHparams hp;
  std::string wtype_name;
  int64_t weight_bytes = 0;
  std::vector<float> filters;  // [n_mel][n_fft]
  int32_t filters_n_fft = 0;
  std::vector<std::string> vocab;

  // Special tokens (whisper.cpp's whisper_vocab, shifted for multilingual models).
  int32_t tok_eot = 50256, tok_sot = 50257, tok_translate = 50357, tok_transcribe = 50358, tok_solm = 50359,
          tok_prev = 50360, tok_nosp = 50361, tok_not = 50362, tok_beg = 50363, tok_space = -1;
  int32_t n_languages = 0;

  Tensor e_pe, conv1_w, conv1_b, conv2_w, conv2_b, e_ln_w, e_ln_b;
  Tensor d_pe, d_te, d_ln_w, d_ln_b;
  std::vector<Layer> enc, dec;
  std::map<std::string, Tensor> tensors;

  std::unique_ptr<ThreadPool> pool;
  std::unique_ptr<Device> dev;

  // Working state.
  std::vector<KvBuffer> cross_kv, self_kv;  // decoder, per layer
  std::vector<int32_t> enc_pos, zeros;

  bool multilingual() const { return hp.n_vocab >= 51865; }

  // y = x W^T (+ b)
  void matmul(const TensorView& x, const Tensor& w, const Tensor* b, const TensorView& y) {
    if (b != nullptr && b->defined()) {
      const TensorView bv = b->view();
      dev->matmul(x, w.view(), &bv, y);
    } else {
      dev->matmul(x, w.view(), nullptr, y);
    }
  }
  void layer_norm(const TensorView& x, const Tensor& w, const Tensor& b, const TensorView& y) {
    const TensorView bv = b.view();
    dev->layer_norm(x, w.view(), &bv, kNormEps, y);
  }

  // Bidirectional attention of n rows over themselves, [n, heads * hd] fp32:
  // per head, S = Q K^T and O = softmax(S) V as matmuls (the device's GEMM
  // path; its attention kernel serves decode-shaped batches).
  void full_attention(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                      std::vector<float>& out, int64_t n, int32_t heads);
  Status load(const std::string& path, int threads);
  Status encode_window(std::span<const float> mel, int n_len, int offset, std::vector<float>& out);
  void cross_kv_from(std::vector<float>& enc_out);
  // Decoder over `tokens` at positions [n_past, n_past + n): logits of the last row.
  void decode(std::span<const int32_t> tokens, int32_t n_past, std::vector<float>& logits);
  Result<Transcript> transcribe(std::span<const float> pcm, const TranscribeOptions& opts);
};

Status WhisperModel::Impl::load(const std::string& path, int threads) {
  ENGINE_ASSIGN_OR_RETURN(std::shared_ptr<MappedFile> file, MappedFile::open(path));
  const std::byte* base = file->data();
  const size_t size = file->size();
  size_t off = 0;
  auto read = [&](void* dst, size_t n) -> Status {
    if (off + n > size) return Corrupt("whisper: " + path + " is truncated");
    std::memcpy(dst, base + off, n);
    off += n;
    return Status::Ok();
  };
  auto read_i32 = [&](int32_t& v) { return read(&v, 4); };

  uint32_t magic = 0;
  ENGINE_RETURN_IF_ERROR(read(&magic, 4));
  if (magic != kGgmlMagic) return InvalidArgument(path + " is not a whisper.cpp ggml model (bad magic)");
  for (int32_t* f : {&hp.n_vocab, &hp.n_audio_ctx, &hp.n_audio_state, &hp.n_audio_head, &hp.n_audio_layer,
                     &hp.n_text_ctx, &hp.n_text_state, &hp.n_text_head, &hp.n_text_layer, &hp.n_mels, &hp.ftype}) {
    ENGINE_RETURN_IF_ERROR(read_i32(*f));
  }
  hp.ftype %= kQntVersionFactor;
  if (hp.n_audio_state != hp.n_text_state || hp.n_audio_head <= 0 || hp.n_text_head <= 0 ||
      hp.n_audio_state % hp.n_audio_head != 0 || hp.n_audio_ctx <= 0 || hp.n_text_ctx <= 0 || hp.n_mels <= 0) {
    return Corrupt("whisper: inconsistent hyperparameters in " + path);
  }

  int32_t n_mel = 0;
  ENGINE_RETURN_IF_ERROR(read_i32(n_mel));
  ENGINE_RETURN_IF_ERROR(read_i32(filters_n_fft));
  if (n_mel != hp.n_mels || filters_n_fft != 1 + kWhisperNfft / 2) return Corrupt("whisper: unexpected mel filter shape");
  filters.resize(static_cast<size_t>(n_mel) * filters_n_fft);
  ENGINE_RETURN_IF_ERROR(read(filters.data(), filters.size() * sizeof(float)));

  int32_t n_vocab_file = 0;
  ENGINE_RETURN_IF_ERROR(read_i32(n_vocab_file));
  if (n_vocab_file < 0 || n_vocab_file > hp.n_vocab) return Corrupt("whisper: bad vocabulary size");
  vocab.resize(static_cast<size_t>(hp.n_vocab));
  for (int32_t i = 0; i < n_vocab_file; ++i) {
    uint32_t len = 0;
    ENGINE_RETURN_IF_ERROR(read(&len, 4));
    if (off + len > size) return Corrupt("whisper: truncated vocabulary");
    vocab[static_cast<size_t>(i)].assign(reinterpret_cast<const char*>(base + off), len);
    off += len;
    if (tok_space < 0 && vocab[static_cast<size_t>(i)] == " ") tok_space = i;
  }
  n_languages = hp.n_vocab - 51765 - (multilingual() ? 1 : 0);
  if (multilingual()) {
    ++tok_eot;
    ++tok_sot;
    const int32_t dt = n_languages - 98;
    for (int32_t* t : {&tok_translate, &tok_transcribe, &tok_solm, &tok_prev, &tok_nosp, &tok_not, &tok_beg}) *t += dt;
  }
  if (hp.n_vocab <= tok_beg || n_languages <= 0 || n_languages > static_cast<int32_t>(std::size(kLanguages))) {
    return Corrupt("whisper: unexpected vocabulary layout");
  }
  // Tokens past the file's vocabulary are special: they never print.
  for (int32_t i = n_vocab_file; i < hp.n_vocab; ++i) vocab[static_cast<size_t>(i)].clear();

  // Tensors: n_dims, name length, type, dims (innermost first), name, data.
  while (off < size) {
    int32_t n_dims = 0, name_len = 0, ttype = 0;
    ENGINE_RETURN_IF_ERROR(read_i32(n_dims));
    ENGINE_RETURN_IF_ERROR(read_i32(name_len));
    ENGINE_RETURN_IF_ERROR(read_i32(ttype));
    if (n_dims < 1 || n_dims > 3 || name_len <= 0 || name_len > 256) return Corrupt("whisper: bad tensor header");
    int32_t ne[3] = {1, 1, 1};
    for (int i = 0; i < n_dims; ++i) ENGINE_RETURN_IF_ERROR(read_i32(ne[i]));
    std::string name(static_cast<size_t>(name_len), '\0');
    ENGINE_RETURN_IF_ERROR(read(name.data(), name.size()));
    ENGINE_ASSIGN_OR_RETURN(DType dt, dtype_of(ttype));
    std::vector<int64_t> dims;  // outermost first
    for (int i = n_dims - 1; i >= 0; --i) dims.push_back(ne[i]);
    // 1-row tensors (the conv biases are [n_state, 1]) are plain vectors.
    while (dims.size() > 1 && dims.back() == 1) dims.pop_back();
    ENGINE_ASSIGN_OR_RETURN(TensorShape shape, TensorShape::from(dims));
    ENGINE_ASSIGN_OR_RETURN(TensorLayout layout, TensorLayout::contiguous(dt, shape));
    const auto bytes = static_cast<size_t>(layout.span_bytes());
    if (off + bytes > size) return Corrupt("whisper: tensor " + name + " is truncated");
    // Copied to aligned memory: records in the file are packed back to back.
    ENGINE_ASSIGN_OR_RETURN(std::shared_ptr<Storage> st, Storage::allocate_host(bytes));
    std::memcpy(st->data(), base + off, bytes);
    off += bytes;
    weight_bytes += static_cast<int64_t>(bytes);
    ENGINE_ASSIGN_OR_RETURN(Tensor t, Tensor::from_storage(st, TensorView(st->data(), layout)));
    tensors[name] = std::move(t);
  }

  auto get = [&](const std::string& name, Tensor& out) -> Status {
    auto it = tensors.find(name);
    if (it == tensors.end()) return NotFound("whisper: missing tensor " + name);
    out = it->second;
    return Status::Ok();
  };
  const int64_t d = hp.n_audio_state;
  auto check = [&](const Tensor& t, std::initializer_list<int64_t> want, const char* what) -> Status {
    if (!(t.shape() == TensorShape(want))) {
      return Corrupt(std::string("whisper: ") + what + " has shape " + t.shape().to_string() + ", expected " +
                     TensorShape(want).to_string());
    }
    return Status::Ok();
  };
  ENGINE_RETURN_IF_ERROR(get("encoder.positional_embedding", e_pe));
  ENGINE_RETURN_IF_ERROR(get("encoder.conv1.weight", conv1_w));
  ENGINE_RETURN_IF_ERROR(get("encoder.conv1.bias", conv1_b));
  ENGINE_RETURN_IF_ERROR(get("encoder.conv2.weight", conv2_w));
  ENGINE_RETURN_IF_ERROR(get("encoder.conv2.bias", conv2_b));
  ENGINE_RETURN_IF_ERROR(get("encoder.ln_post.weight", e_ln_w));
  ENGINE_RETURN_IF_ERROR(get("encoder.ln_post.bias", e_ln_b));
  ENGINE_RETURN_IF_ERROR(get("decoder.positional_embedding", d_pe));
  ENGINE_RETURN_IF_ERROR(get("decoder.token_embedding.weight", d_te));
  ENGINE_RETURN_IF_ERROR(get("decoder.ln.weight", d_ln_w));
  ENGINE_RETURN_IF_ERROR(get("decoder.ln.bias", d_ln_b));
  ENGINE_RETURN_IF_ERROR(check(e_pe, {hp.n_audio_ctx, d}, "encoder.positional_embedding"));
  ENGINE_RETURN_IF_ERROR(check(conv1_w, {d, hp.n_mels, 3}, "encoder.conv1.weight"));
  ENGINE_RETURN_IF_ERROR(check(conv2_w, {d, d, 3}, "encoder.conv2.weight"));
  ENGINE_RETURN_IF_ERROR(check(d_pe, {hp.n_text_ctx, d}, "decoder.positional_embedding"));
  ENGINE_RETURN_IF_ERROR(check(d_te, {hp.n_vocab, d}, "decoder.token_embedding.weight"));
  if (e_pe.dtype() != DType::kF32 || d_pe.dtype() != DType::kF32) return Corrupt("whisper: positional embeddings must be f32");

  auto load_layer = [&](const std::string& p, bool cross, Layer& L) -> Status {
    ENGINE_RETURN_IF_ERROR(get(p + "attn_ln.weight", L.attn_ln_w));
    ENGINE_RETURN_IF_ERROR(get(p + "attn_ln.bias", L.attn_ln_b));
    ENGINE_RETURN_IF_ERROR(get(p + "attn.query.weight", L.q_w));
    ENGINE_RETURN_IF_ERROR(get(p + "attn.query.bias", L.q_b));
    ENGINE_RETURN_IF_ERROR(get(p + "attn.key.weight", L.k_w));
    ENGINE_RETURN_IF_ERROR(get(p + "attn.value.weight", L.v_w));
    ENGINE_RETURN_IF_ERROR(get(p + "attn.value.bias", L.v_b));
    ENGINE_RETURN_IF_ERROR(get(p + "attn.out.weight", L.o_w));
    ENGINE_RETURN_IF_ERROR(get(p + "attn.out.bias", L.o_b));
    if (cross) {
      ENGINE_RETURN_IF_ERROR(get(p + "cross_attn_ln.weight", L.c_ln_w));
      ENGINE_RETURN_IF_ERROR(get(p + "cross_attn_ln.bias", L.c_ln_b));
      ENGINE_RETURN_IF_ERROR(get(p + "cross_attn.query.weight", L.c_q_w));
      ENGINE_RETURN_IF_ERROR(get(p + "cross_attn.query.bias", L.c_q_b));
      ENGINE_RETURN_IF_ERROR(get(p + "cross_attn.key.weight", L.c_k_w));
      ENGINE_RETURN_IF_ERROR(get(p + "cross_attn.value.weight", L.c_v_w));
      ENGINE_RETURN_IF_ERROR(get(p + "cross_attn.value.bias", L.c_v_b));
      ENGINE_RETURN_IF_ERROR(get(p + "cross_attn.out.weight", L.c_o_w));
      ENGINE_RETURN_IF_ERROR(get(p + "cross_attn.out.bias", L.c_o_b));
    }
    ENGINE_RETURN_IF_ERROR(get(p + "mlp_ln.weight", L.mlp_ln_w));
    ENGINE_RETURN_IF_ERROR(get(p + "mlp_ln.bias", L.mlp_ln_b));
    ENGINE_RETURN_IF_ERROR(get(p + "mlp.0.weight", L.fc1_w));
    ENGINE_RETURN_IF_ERROR(get(p + "mlp.0.bias", L.fc1_b));
    ENGINE_RETURN_IF_ERROR(get(p + "mlp.2.weight", L.fc2_w));
    ENGINE_RETURN_IF_ERROR(get(p + "mlp.2.bias", L.fc2_b));
    return check(L.fc1_w, {4 * d, d}, (p + "mlp.0.weight").c_str());
  };
  enc.resize(static_cast<size_t>(hp.n_audio_layer));
  dec.resize(static_cast<size_t>(hp.n_text_layer));
  for (int i = 0; i < hp.n_audio_layer; ++i) {
    ENGINE_RETURN_IF_ERROR(load_layer("encoder.blocks." + std::to_string(i) + ".", false, enc[static_cast<size_t>(i)]));
  }
  for (int i = 0; i < hp.n_text_layer; ++i) {
    ENGINE_RETURN_IF_ERROR(load_layer("decoder.blocks." + std::to_string(i) + ".", true, dec[static_cast<size_t>(i)]));
  }
  wtype_name = std::string(dtype_name(enc.empty() ? d_te.dtype() : enc[0].q_w.dtype()));

  if (threads <= 0) threads = default_speech_threads();
  pool = std::make_unique<ThreadPool>(std::max(threads, 1));
  ENGINE_ASSIGN_OR_RETURN(dev, create_device(DeviceKind::kCpu, *pool));
  for (const auto& [name, t] : tensors) {
    if (t.shape().rank() >= 2 && !dev->supports_weight_type(t.dtype())) {
      return Unsupported("whisper: the CPU device cannot run " + std::string(dtype_name(t.dtype())) + " weights (" +
                         name + ")");
    }
  }
  // The conv weights are used as [out, in * 3] matmul weights (im2col).
  auto flatten = [&](Tensor& t) -> Status {
    ENGINE_ASSIGN_OR_RETURN(Tensor flat, t.reshape({t.shape()[0], t.shape()[1] * 3}));
    t = std::move(flat);
    return Status::Ok();
  };
  ENGINE_RETURN_IF_ERROR(flatten(conv1_w));
  ENGINE_RETURN_IF_ERROR(flatten(conv2_w));
  auto prepack = [&](const Tensor& t) { dev->prepack_weight(t.view()); };
  for (auto* layers : {&enc, &dec}) {
    for (Layer& L : *layers) {
      for (const Tensor* t : {&L.q_w, &L.k_w, &L.v_w, &L.o_w, &L.c_q_w, &L.c_k_w, &L.c_v_w, &L.c_o_w, &L.fc1_w, &L.fc2_w}) {
        if (t->defined()) prepack(*t);
      }
    }
  }
  prepack(d_te);

  const int32_t hd = hp.n_audio_state / hp.n_audio_head;
  cross_kv.resize(dec.size());
  self_kv.resize(dec.size());
  for (size_t l = 0; l < dec.size(); ++l) {
    cross_kv[l].init(hp.n_text_head, hd, hp.n_audio_ctx);
    self_kv[l].init(hp.n_text_head, hd, hp.n_text_ctx);
  }
  enc_pos.resize(static_cast<size_t>(hp.n_audio_ctx));
  for (int32_t i = 0; i < hp.n_audio_ctx; ++i) enc_pos[static_cast<size_t>(i)] = i;
  zeros.assign(static_cast<size_t>(std::max(hp.n_audio_ctx, hp.n_text_ctx)), 0);
  LOG_INFO("Whisper: {} encoder + {} decoder layers, width {}, {} mels, vocab {}, {} weights ({} MiB), {} threads",
           hp.n_audio_layer, hp.n_text_layer, hp.n_audio_state, hp.n_mels, hp.n_vocab, wtype_name, weight_bytes >> 20,
           threads);
  return Status::Ok();
}


void WhisperModel::Impl::full_attention(const std::vector<float>& q, const std::vector<float>& k,
                                        const std::vector<float>& v, std::vector<float>& out, int64_t n,
                                        int32_t heads) {
  const int64_t d = static_cast<int64_t>(q.size()) / n, hd = d / heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  std::vector<float> qh(static_cast<size_t>(n * hd)), kh(qh.size()), vt(qh.size()), oh(qh.size());
  std::vector<float> s(static_cast<size_t>(n * n));
  for (int32_t h = 0; h < heads; ++h) {
    pool->parallel_for(static_cast<size_t>(n), 64, [&](size_t r0, size_t r1) {
      for (auto r = static_cast<int64_t>(r0); r < static_cast<int64_t>(r1); ++r) {
        for (int64_t c = 0; c < hd; ++c) {
          const size_t src = static_cast<size_t>(r * d + h * hd + c);
          qh[static_cast<size_t>(r * hd + c)] = q[src] * scale;
          kh[static_cast<size_t>(r * hd + c)] = k[src];
          vt[static_cast<size_t>(c * n + r)] = v[src];
        }
      }
    });
    gemm_f32(qh.data(), kh.data(), s.data(), n, n, hd, *dev, *pool);
    pool->parallel_for(static_cast<size_t>(n), 16, [&](size_t r0, size_t r1) {
      for (auto r = static_cast<int64_t>(r0); r < static_cast<int64_t>(r1); ++r) {
        float* row = s.data() + r * n;
        float mx = row[0];
        for (int64_t j = 1; j < n; ++j) mx = std::max(mx, row[j]);
        float sum = 0;
        for (int64_t j = 0; j < n; ++j) sum += (row[j] = std::exp(row[j] - mx));
        const float inv = 1.0f / sum;
        for (int64_t j = 0; j < n; ++j) row[j] *= inv;
      }
    });
    gemm_f32(s.data(), vt.data(), oh.data(), n, hd, n, *dev, *pool);
    pool->parallel_for(static_cast<size_t>(n), 64, [&](size_t r0, size_t r1) {
      for (auto r = static_cast<int64_t>(r0); r < static_cast<int64_t>(r1); ++r) {
        std::memcpy(out.data() + r * d + h * hd, oh.data() + r * hd, static_cast<size_t>(hd) * sizeof(float));
      }
    });
  }
}

Status WhisperModel::Impl::encode_window(std::span<const float> mel, int n_len, int offset, std::vector<float>& out) {
  const int64_t n_ctx = hp.n_audio_ctx, n_frames = 2 * n_ctx, d = hp.n_audio_state, n_mels = hp.n_mels;
  // The window [offset, offset + 2 n_ctx) of the spectrogram, zero past its end (as whisper.cpp).
  std::vector<float> win(static_cast<size_t>(n_mels * n_frames), 0.0f);
  const int i0 = std::min(offset, n_len), i1 = std::min<int>(offset + static_cast<int>(n_frames), n_len);
  for (int64_t j = 0; j < n_mels; ++j) {
    for (int i = i0; i < i1; ++i) win[static_cast<size_t>(j * n_frames + (i - i0))] = mel[static_cast<size_t>(j * n_len + i)];
  }
  // conv1 (kernel 3, padding 1, stride 1) as im2col [frames, mels * 3] x [d, mels * 3]^T.
  std::vector<float> cols(static_cast<size_t>(n_frames * n_mels * 3));
  pool->parallel_for(static_cast<size_t>(n_frames), 16, [&](size_t t0, size_t t1) {
    for (auto t = static_cast<int64_t>(t0); t < static_cast<int64_t>(t1); ++t) {
      float* row = cols.data() + t * n_mels * 3;
      for (int64_t c = 0; c < n_mels; ++c) {
        for (int64_t k = 0; k < 3; ++k) {
          const int64_t s = t + k - 1;
          row[c * 3 + k] = (s >= 0 && s < n_frames) ? win[static_cast<size_t>(c * n_frames + s)] : 0.0f;
        }
      }
    }
  });
  std::vector<float> h1(static_cast<size_t>(n_frames * d));
  matmul(f32_view(cols.data(), n_frames, n_mels * 3), conv1_w, &conv1_b, f32_view(h1.data(), n_frames, d));
  dev->activation(Activation::kGeluTanh, f32_view(h1.data(), n_frames, d), f32_view(h1.data(), n_frames, d));
  // conv2 (kernel 3, padding 1, stride 2): [n_ctx, d * 3].
  cols.assign(static_cast<size_t>(n_ctx * d * 3), 0.0f);
  pool->parallel_for(static_cast<size_t>(n_ctx), 8, [&](size_t t0, size_t t1) {
    for (auto t = static_cast<int64_t>(t0); t < static_cast<int64_t>(t1); ++t) {
      float* row = cols.data() + t * d * 3;
      for (int64_t k = 0; k < 3; ++k) {
        const int64_t s = 2 * t + k - 1;
        if (s < 0 || s >= n_frames) continue;
        const float* src = h1.data() + s * d;
        for (int64_t c = 0; c < d; ++c) row[c * 3 + k] = src[c];
      }
    }
  });
  std::vector<float> x(static_cast<size_t>(n_ctx * d));
  const TensorView xv = f32_view(x.data(), n_ctx, d);
  matmul(f32_view(cols.data(), n_ctx, d * 3), conv2_w, &conv2_b, xv);
  dev->activation(Activation::kGeluTanh, xv, xv);
  dev->add(xv, e_pe.view(), xv);

  std::vector<float> h(x.size()), q(x.size()), k(x.size()), v(x.size()), a(x.size()), ff(static_cast<size_t>(n_ctx * 4 * d));
  const TensorView hv = f32_view(h.data(), n_ctx, d), qv = f32_view(q.data(), n_ctx, d), kv = f32_view(k.data(), n_ctx, d),
                   vv = f32_view(v.data(), n_ctx, d), av = f32_view(a.data(), n_ctx, d),
                   ffv = f32_view(ff.data(), n_ctx, 4 * d);
  for (Layer& L : enc) {
    layer_norm(xv, L.attn_ln_w, L.attn_ln_b, hv);
    matmul(hv, L.q_w, &L.q_b, qv);
    matmul(hv, L.k_w, nullptr, kv);
    matmul(hv, L.v_w, &L.v_b, vv);
    full_attention(q, k, v, a, n_ctx, hp.n_audio_head);
    matmul(av, L.o_w, &L.o_b, hv);
    dev->add(xv, hv, xv);
    layer_norm(xv, L.mlp_ln_w, L.mlp_ln_b, hv);
    matmul(hv, L.fc1_w, &L.fc1_b, ffv);
    dev->activation(Activation::kGeluTanh, ffv, ffv);
    matmul(ffv, L.fc2_w, &L.fc2_b, hv);
    dev->add(xv, hv, xv);
  }
  out.resize(x.size());
  layer_norm(xv, e_ln_w, e_ln_b, f32_view(out.data(), n_ctx, d));
  dev->synchronize();
  return dev->take_error();
}

void WhisperModel::Impl::cross_kv_from(std::vector<float>& enc_out) {
  const int64_t n_ctx = hp.n_audio_ctx, d = hp.n_text_state;
  std::vector<float> k(static_cast<size_t>(n_ctx * d)), v(k.size());
  const TensorView ev = f32_view(enc_out.data(), n_ctx, d), kv = f32_view(k.data(), n_ctx, d),
                   vv = f32_view(v.data(), n_ctx, d);
  for (size_t l = 0; l < dec.size(); ++l) {
    matmul(ev, dec[l].c_k_w, nullptr, kv);
    matmul(ev, dec[l].c_v_w, &dec[l].c_v_b, vv);
    const KvLayerView lv = cross_kv[l].view();
    dev->kv_store(kv, vv, {enc_pos.data(), static_cast<size_t>(n_ctx)}, {zeros.data(), static_cast<size_t>(n_ctx)},
                  {&lv, 1});
  }
}

void WhisperModel::Impl::decode(std::span<const int32_t> tokens, int32_t n_past, std::vector<float>& logits) {
  const auto n = static_cast<int64_t>(tokens.size());
  const int64_t d = hp.n_text_state;
  std::vector<float> x(static_cast<size_t>(n * d)), h(x.size()), q(x.size()), k(x.size()), v(x.size()), a(x.size()),
      ff(static_cast<size_t>(n * 4 * d));
  const TensorView xv = f32_view(x.data(), n, d), hv = f32_view(h.data(), n, d), qv = f32_view(q.data(), n, d),
                   kv = f32_view(k.data(), n, d), vv = f32_view(v.data(), n, d), av = f32_view(a.data(), n, d),
                   ffv = f32_view(ff.data(), n, 4 * d);
  dev->embedding(d_te.view(), tokens, xv);
  const auto* pe = static_cast<const float*>(d_pe.view().data());
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t c = 0; c < d; ++c) x[static_cast<size_t>(i * d + c)] += pe[(n_past + i) * d + c];
  }
  std::vector<int32_t> pos(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) pos[static_cast<size_t>(i)] = n_past + static_cast<int32_t>(i);
  const std::span<const int32_t> seq0(zeros.data(), static_cast<size_t>(n));
  const float scale = 1.0f / std::sqrt(static_cast<float>(d / hp.n_text_head));
  const int32_t cross_len = hp.n_audio_ctx;
  for (size_t l = 0; l < dec.size(); ++l) {
    Layer& L = dec[l];
    layer_norm(xv, L.attn_ln_w, L.attn_ln_b, hv);
    matmul(hv, L.q_w, &L.q_b, qv);
    matmul(hv, L.k_w, nullptr, kv);
    matmul(hv, L.v_w, &L.v_b, vv);
    const KvLayerView skv = self_kv[l].view();
    dev->kv_store(kv, vv, pos, seq0, {&skv, 1});
    AttentionParams p;
    p.q = qv;
    p.out = av;
    p.positions = pos;
    p.row_seq = seq0;
    p.kv = {&skv, 1};
    p.num_heads = hp.n_text_head;
    p.scale = scale;
    dev->attention(p);
    matmul(av, L.o_w, &L.o_b, hv);
    dev->add(xv, hv, xv);

    layer_norm(xv, L.c_ln_w, L.c_ln_b, hv);
    matmul(hv, L.c_q_w, &L.c_q_b, qv);
    const KvLayerView ckv = cross_kv[l].view();
    AttentionParams c;
    c.q = qv;
    c.out = av;
    c.positions = pos;
    c.row_seq = seq0;
    c.kv = {&ckv, 1};
    c.num_heads = hp.n_text_head;
    c.scale = scale;
    c.causal = false;
    c.seq_len = {&cross_len, 1};
    dev->attention(c);
    matmul(av, L.c_o_w, &L.c_o_b, hv);
    dev->add(xv, hv, xv);

    layer_norm(xv, L.mlp_ln_w, L.mlp_ln_b, hv);
    matmul(hv, L.fc1_w, &L.fc1_b, ffv);
    dev->activation(Activation::kGeluTanh, ffv, ffv);
    matmul(ffv, L.fc2_w, &L.fc2_b, hv);
    dev->add(xv, hv, xv);
  }
  // The last row only: norm, then the tied output projection.
  float* last = x.data() + (n - 1) * d;
  const TensorView lv = f32_view(last, 1, d);
  layer_norm(lv, d_ln_w, d_ln_b, f32_view(h.data(), 1, d));
  logits.resize(static_cast<size_t>(hp.n_vocab));
  dev->matmul(f32_view(h.data(), 1, d), d_te.view(), nullptr, f32_view(logits.data(), 1, hp.n_vocab));
  dev->synchronize();
}

namespace {

void log_softmax(const std::vector<float>& logits, std::vector<float>& out) {
  float mx = -std::numeric_limits<float>::infinity();
  for (float v : logits) mx = std::max(mx, v);
  double sum = 0;
  for (float v : logits) {
    if (v != -std::numeric_limits<float>::infinity()) sum += std::exp(v - mx);
  }
  const auto lse = static_cast<float>(std::log(sum));
  out.resize(logits.size());
  for (size_t i = 0; i < logits.size(); ++i) out[i] = logits[i] - mx - lse;
}

}  // namespace

Result<Transcript> WhisperModel::Impl::transcribe(std::span<const float> pcm, const TranscribeOptions& opts) {
  Transcript tr;
  tr.audio_seconds = static_cast<double>(pcm.size()) / kSampleRate;
  auto t0 = std::chrono::steady_clock::now();
  const MelSpectrogram mel = whisper_log_mel(pcm, filters, hp.n_mels, [&](size_t n, std::function<void(size_t, size_t)> fn) {
    pool->parallel_for(n, 32, [&](size_t a, size_t b) { fn(a, b); });
  });
  tr.mel_ms = ms_since(t0);
  const int seek_end = mel.n_len_org;
  constexpr int kDeltaMin = 10;  // 100 ms
  if (seek_end < kDeltaMin) return InvalidArgument("audio is too short (under 100 ms)");
  const int32_t n_max = hp.n_text_ctx / 2 - 4;
  const int32_t max_prompt = hp.n_text_ctx / 2;
  constexpr float kInf = std::numeric_limits<float>::infinity();

  int32_t lang_id = -1;
  if (multilingual()) {
    if (opts.language != "auto" && !opts.language.empty()) {
      for (int32_t i = 0; i < n_languages; ++i) {
        if (kLanguages[i] == opts.language) lang_id = i;
      }
      if (lang_id < 0) return InvalidArgument("unknown language '" + opts.language + "' (ISO 639-1 code such as en, or auto)");
    }
  } else if (opts.language != "auto" && opts.language != "en" && !opts.language.empty()) {
    return InvalidArgument("this Whisper model is English-only");
  }

  // Timestamp tokens (whisper-cli without -nt), except on the first distilled
  // models, which whisper.cpp always decodes without them.
  const bool ts = opts.timestamps && !(hp.n_text_layer == 2 && hp.n_vocab != 51866);
  constexpr int kWindow = 100 * kWhisperChunkSeconds;  // mel frames (10 ms) per window
  const auto audio_len = static_cast<int>(100LL * static_cast<int64_t>(pcm.size()) / kSampleRate);
  // The first timestamp is at most 1 s (whisper.cpp's max_initial_ts): 30 s / n_audio_ctx per step.
  const auto max_initial_tid = static_cast<int32_t>(std::lround(1.0 / (static_cast<double>(kWhisperChunkSeconds) / hp.n_audio_ctx)));

  std::vector<float> enc_out, logits, logprobs;
  std::vector<int32_t> prompt_past;
  std::mt19937 rng(0);  // sampling at t > 0, seeded as whisper.cpp
  for (int seek = 0, seek_next = 0; seek + kDeltaMin < seek_end; seek = seek_next) {
    if (seek > 0 && seek + 500 >= seek_end) prompt_past.clear();
    t0 = std::chrono::steady_clock::now();
    ENGINE_RETURN_IF_ERROR(encode_window(mel.data, mel.n_len, seek, enc_out));
    cross_kv_from(enc_out);
    tr.encode_ms += ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    if (multilingual() && lang_id < 0) {
      // Detect from the first window: the most likely language token after <|startoftranscript|>.
      const int32_t sot = tok_sot;
      decode({&sot, 1}, 0, logits);
      float best = -kInf;
      for (int32_t i = 0; i < n_languages; ++i) {
        if (logits[static_cast<size_t>(tok_sot + 1 + i)] > best) {
          best = logits[static_cast<size_t>(tok_sot + 1 + i)];
          lang_id = i;
        }
      }
    }
    std::vector<int32_t> prompt;
    if (!prompt_past.empty()) {
      prompt.push_back(tok_prev);
      const auto take = std::min<size_t>(static_cast<size_t>(max_prompt - 1), prompt_past.size());
      prompt.insert(prompt.end(), prompt_past.end() - static_cast<std::ptrdiff_t>(take), prompt_past.end());
    }
    const size_t n_ctx_prompt = prompt.size();
    prompt.push_back(tok_sot);
    if (multilingual()) {
      prompt.push_back(tok_sot + 1 + lang_id);
      prompt.push_back(opts.translate ? tok_translate : tok_transcribe);
    }
    if (!ts) prompt.push_back(tok_not);
    const size_t n_init = prompt.size() - n_ctx_prompt;

    decode(prompt, 0, logits);
    const std::vector<float> first_logits = logits;
    log_softmax(logits, logprobs);
    const float no_speech = std::exp(logprobs[static_cast<size_t>(tok_nosp)]);
    const auto n_prompt = static_cast<int32_t>(prompt.size());

    // One decode from the prompt at temperature `temp` (0 = greedy). The
    // prompt's KV stays in place, so attempts restart from its logits.
    struct Attempt {
      std::vector<int32_t> out;
      std::vector<int32_t> tid;  // per token: itself if a timestamp, else the most likely timestamp
      double sum_logprob = 0;
      int seek_delta = kWindow;  // the window advance found from timestamp tokens
      bool failed = false;
      double score() const { return out.empty() ? -kInf : sum_logprob / static_cast<double>(out.size()); }
    };
    auto attempt = [&](float temp) {
      Attempt a;
      std::vector<float> lps;
      logits = first_logits;
      int32_t n_past = n_prompt;
      bool ended = false, has_ts = false;
      int32_t result_len = 0;
      for (int32_t i = 0; i < n_max; ++i) {
        if (temp > 0.0f) {
          for (float& l : logits) l /= temp;
        }
        // whisper.cpp's logit filters (whisper_process_logits).
        if (a.out.empty()) {
          logits[static_cast<size_t>(tok_eot)] = -kInf;
          if (tok_space >= 0) logits[static_cast<size_t>(tok_space)] = -kInf;
        }
        if (!ts) {
          for (int32_t t = tok_beg; t < hp.n_vocab; ++t) logits[static_cast<size_t>(t)] = -kInf;
        }
        for (int32_t t : {tok_not, tok_sot, tok_nosp, tok_solm, tok_translate, tok_transcribe, tok_prev}) {
          logits[static_cast<size_t>(t)] = -kInf;
        }
        for (int32_t l = 0; l < n_languages; ++l) logits[static_cast<size_t>(tok_sot + 1 + l)] = -kInf;
        if (ts) {
          // Timestamps come in pairs, except directly before the end of text.
          const size_t n = a.out.size();
          const bool last_ts = n > 0 && a.out[n - 1] >= tok_beg;
          const bool penult_ts = n < 2 || a.out[n - 2] >= tok_beg;
          if (last_ts) {
            const int32_t lo = penult_ts ? tok_beg : 0, hi = penult_ts ? hp.n_vocab : tok_eot;
            for (int32_t t = lo; t < hi; ++t) logits[static_cast<size_t>(t)] = -kInf;
          }
          if (n == 0) {
            for (int32_t t = tok_beg + max_initial_tid + 1; t < hp.n_vocab; ++t) logits[static_cast<size_t>(t)] = -kInf;
          }
          // Timestamps only move forward.
          if (has_ts) {
            for (int32_t t = tok_beg; t < std::min(tok_beg + a.seek_delta / 2, hp.n_vocab); ++t) logits[static_cast<size_t>(t)] = -kInf;
          }
        }
        log_softmax(logits, logprobs);
        int32_t tid = tok_beg;
        if (ts) {
          // When all timestamps together are likelier than any text token, emit a timestamp.
          float ts_max = -kInf, text_max = -kInf;
          for (int32_t t = tok_beg; t < hp.n_vocab; ++t) {
            if (logprobs[static_cast<size_t>(t)] > ts_max) {
              ts_max = logprobs[static_cast<size_t>(t)];
              tid = t;
            }
          }
          for (int32_t t = 0; t < tok_beg; ++t) text_max = std::max(text_max, logprobs[static_cast<size_t>(t)]);
          float ts_logprob = -kInf;
          if (ts_max > -kInf) {
            double sum = 0;
            for (int32_t t = tok_beg; t < hp.n_vocab; ++t) {
              if (logprobs[static_cast<size_t>(t)] > -kInf) sum += std::exp(logprobs[static_cast<size_t>(t)] - ts_max);
            }
            ts_logprob = static_cast<float>(std::log(sum)) + ts_max;
          }
          if (ts_logprob > text_max) {
            for (int32_t t = 0; t < tok_beg; ++t) logprobs[static_cast<size_t>(t)] = -kInf;
          }
        }
        int32_t tok = 0;
        if (temp > 0.0f) {
          std::vector<double> probs(logprobs.size());
          for (size_t j = 0; j < probs.size(); ++j) probs[j] = std::exp(static_cast<double>(logprobs[j]));
          std::discrete_distribution<int32_t> dist(probs.begin(), probs.end());
          tok = dist(rng);
        } else {
          tok = static_cast<int32_t>(std::max_element(logprobs.begin(), logprobs.end()) - logprobs.begin());
        }
        lps.push_back(logprobs[static_cast<size_t>(tok)]);
        a.out.push_back(tok);
        a.tid.push_back(tok >= tok_beg ? tok : tid);
        if (ts) {
          // whisper.cpp's window update from timestamp tokens.
          if (tok > tok_beg) {
            const int delta = 2 * (tok - tok_beg);
            if (has_ts && a.seek_delta > delta && result_len < i) {
              a.failed = true;  // went back in time
              break;
            }
            a.seek_delta = delta;
            result_len = i + 1;
            has_ts = true;
          }
          if (tok == tok_eot || (has_ts && seek + a.seek_delta + kDeltaMin >= seek_end)) {
            if (result_len == 0) {
              if (seek + a.seek_delta + kDeltaMin >= seek_end) {
                result_len = i + 1;
              } else {
                a.failed = true;
                break;
              }
            }
            ended = true;
            break;
          }
          if (i == n_max - 1 && (result_len == 0 || a.seek_delta < kWindow / 2)) {
            a.failed = true;  // stuck in a repetition loop
            break;
          }
        } else if (tok == tok_eot) {
          ended = true;
          break;
        }
        if (n_past + 1 >= hp.n_text_ctx) break;
        decode({&tok, 1}, n_past, logits);
        ++n_past;
      }
      if (ts) {
        // The tokens up to the last timestamp count (all of them when the decode failed).
        if (!a.failed) {
          a.out.resize(static_cast<size_t>(result_len));
          a.tid.resize(static_cast<size_t>(result_len));
          lps.resize(static_cast<size_t>(result_len));
        }
      } else {
        // whisper.cpp's failure test without timestamps: no end of text within n_max tokens.
        a.failed = !ended;
      }
      for (float lp : lps) a.sum_logprob += lp;
      // Also failed: the last 32 tokens repeat (entropy < 2.4).
      if (!a.failed && a.out.size() > 32) {
        std::map<int32_t, int> counts;
        for (size_t j = a.out.size() - 32; j < a.out.size(); ++j) ++counts[a.out[j]];
        double entropy = 0;
        for (const auto& [tok, c] : counts) entropy -= c / 32.0 * std::log(c / 32.0);
        a.failed = entropy < 2.4;
      }
      return a;
    };
    // Temperature fallback (whisper-cli's default; --no-fallback turns it off): a
    // failed or unlikely window (mean log-probability < -1 on speech) is decoded
    // again at 0.2, 0.4, ... 1.0, best of 5 samples each.
    Attempt best = attempt(0.0f);
    for (float temp = 0.2f; opts.temperature_fallback && temp < 1.0f + 1e-6f; temp += 0.2f) {
      const bool unlikely = best.score() < -1.0 && no_speech < 0.6f;
      if (!best.failed && !unlikely) break;
      // The best-scoring sample that did not fail; if all failed, the best-scoring one.
      Attempt round;
      bool have = false;
      for (int s = 0; s < 5; ++s) {
        Attempt a = attempt(temp);
        const bool better = !have || (round.failed && !a.failed) || (round.failed == a.failed && a.score() > round.score());
        if (better) {
          round = std::move(a);
          have = true;
        }
      }
      best = std::move(round);
      ++tr.fallbacks;
    }
    const std::vector<int32_t>& out = best.out;
    tr.decode_ms += ms_since(t0);
    // whisper.cpp drops a window it judges silent (no-speech > 0.6 and mean log-probability < -1).
    const bool silent = no_speech > 0.6f && best.score() < -1.0;
    std::vector<int32_t> past(prompt.begin() + (n_ctx_prompt > 0 ? 1 : 0), prompt.end() - static_cast<std::ptrdiff_t>(n_init));
    prompt_past = std::move(past);
    seek_next = seek + kWindow;
    if (!silent) {
      prompt_past.insert(prompt_past.end(), out.begin(), out.end());
      for (int32_t t : out) {
        if (t < tok_eot) ++tr.tokens;
      }
    }
    if (!ts) {
      if (!silent) {
        TranscriptSegment seg;
        seg.start = seek / 100.0;
        seg.end = std::min(seek + kWindow, seek_end) / 100.0;
        for (int32_t t : out) {
          if (t < tok_eot) seg.text += vocab[static_cast<size_t>(t)];
        }
        if (!seg.text.empty()) tr.segments.push_back(std::move(seg));
      }
      continue;
    }
    // Segments between timestamp tokens (whisper_full_with_state), in 10 ms units.
    if (!silent && !out.empty()) {
      auto ts_at = [&](size_t i) { return seek + 2 * (best.tid[i] - tok_beg); };
      int seg_t0 = ts_at(0);
      std::string text;
      for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] < tok_eot) text += vocab[static_cast<size_t>(out[i])];
        if (out[i] > tok_beg) {
          const int t1 = std::min(ts_at(i), audio_len);
          if (!text.empty()) tr.segments.push_back({std::min(seg_t0, t1) / 100.0, t1 / 100.0, text});
          text.clear();
          seg_t0 = t1;
          while (i + 1 < out.size() && out[i + 1] > tok_beg) seg_t0 = ts_at(++i);
        }
      }
      const int t1 = std::min(seek + best.seek_delta, audio_len);
      if (!text.empty()) tr.segments.push_back({std::min(seg_t0, t1) / 100.0, t1 / 100.0, text});
    }
    // A window ending in a single timestamp is done as a whole; otherwise the
    // next one starts at the last timestamp.
    const size_t n = out.size();
    const bool single_ts_ending = n > 1 && out[n - 2] < tok_beg && out[n - 1] > tok_beg;
    seek_next = seek + (single_ts_ending ? std::min(seek_end - seek, kWindow) : best.seek_delta);
  }
  tr.language = lang_id >= 0 ? std::string(kLanguages[lang_id]) : "en";
  for (const TranscriptSegment& s : tr.segments) tr.text += s.text;
  const size_t first = tr.text.find_first_not_of(' ');
  tr.text = first == std::string::npos ? "" : tr.text.substr(first);
  while (!tr.text.empty() && tr.text.back() == ' ') tr.text.pop_back();
  return tr;
}

WhisperModel::WhisperModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
WhisperModel::~WhisperModel() = default;

Result<std::unique_ptr<WhisperModel>> WhisperModel::load(const std::string& path, int threads) {
  auto impl = std::make_unique<Impl>();
  ENGINE_RETURN_IF_ERROR(impl->load(path, threads));
  return std::unique_ptr<WhisperModel>(new WhisperModel(std::move(impl)));
}

Result<Transcript> WhisperModel::transcribe(std::span<const float> pcm16k, const TranscribeOptions& opts) {
  std::lock_guard<std::mutex> lock(mu_);
  return impl_->transcribe(pcm16k, opts);
}

const WhisperHparams& WhisperModel::hparams() const { return impl_->hp; }
std::string_view WhisperModel::weight_type() const { return impl_->wtype_name; }
int64_t WhisperModel::weight_bytes() const { return impl_->weight_bytes; }
bool WhisperModel::multilingual() const { return impl_->multilingual(); }

std::vector<float> WhisperModel::log_mel(std::span<const float> pcm16k, int* n_len, int* n_len_org) {
  std::lock_guard<std::mutex> lock(mu_);
  MelSpectrogram m = whisper_log_mel(pcm16k, impl_->filters, impl_->hp.n_mels, nullptr);
  if (n_len != nullptr) *n_len = m.n_len;
  if (n_len_org != nullptr) *n_len_org = m.n_len_org;
  return std::move(m.data);
}

Result<std::vector<float>> WhisperModel::encode(std::span<const float> mel, int n_len, int offset) {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<float> out;
  ENGINE_RETURN_IF_ERROR(impl_->encode_window(mel, n_len, offset, out));
  return out;
}

Result<std::vector<float>> WhisperModel::decode_logits(std::span<const float> mel, int n_len, int offset,
                                                       std::span<const int32_t> tokens) {
  std::lock_guard<std::mutex> lock(mu_);
  if (tokens.empty() || static_cast<int32_t>(tokens.size()) > impl_->hp.n_text_ctx) {
    return InvalidArgument("decode_logits: 1 to n_text_ctx tokens");
  }
  for (int32_t t : tokens) {
    if (t < 0 || t >= impl_->hp.n_vocab) return InvalidArgument("decode_logits: token out of range");
  }
  std::vector<float> enc, logits;
  ENGINE_RETURN_IF_ERROR(impl_->encode_window(mel, n_len, offset, enc));
  impl_->cross_kv_from(enc);
  impl_->decode(tokens, 0, logits);
  return logits;
}

}  // namespace dynalm::audio
