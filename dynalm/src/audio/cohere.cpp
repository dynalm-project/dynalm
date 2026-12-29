#include "audio/cohere.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>

#include "api/json.h"
#include "audio/f32_gemm.h"
#include "audio/nemo_features.h"
#include "audio/wav.h"
#include "dynacore/device/device_registry.h"
#include "dynacore/tensor/fp16.h"
#include "loader/safetensors/safetensors.h"
#include "logging/log.h"

namespace dynalm::audio {
namespace {

namespace fs = std::filesystem;

constexpr float kBnEps = 1e-5f;
constexpr const char* kLanguages[] = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"};

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

fs::path folder_of(const std::string& path) {
  const fs::path p(path);
  return fs::is_directory(p) ? p : p.parent_path();
}

Result<std::string> read_text(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return NotFound("cannot open " + p.string());
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Chinese and Japanese characters (transformers' _is_chinese_or_japanese_char).
bool cjk(uint32_t c) {
  return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2CEAF) ||
         (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F) || (c >= 0x3040 && c <= 0x30FF) ||
         (c >= 0x31F0 && c <= 0x31FF) || (c >= 0xFF66 && c <= 0xFF9F);
}

// More than half of the letters are Chinese or Japanese. Letters are
// approximated as non-ASCII code points plus ASCII letters (Unicode categories
// are not available here); digits, spaces and punctuation do not count.
bool mostly_cjk(const std::string& s) {
  int letters = 0, hits = 0;
  for (size_t i = 0; i < s.size();) {
    const auto b = static_cast<unsigned char>(s[i]);
    uint32_t c = b;
    int len = 1;
    if (b >= 0xF0) { c = b & 0x07; len = 4; }
    else if (b >= 0xE0) { c = b & 0x0F; len = 3; }
    else if (b >= 0xC0) { c = b & 0x1F; len = 2; }
    for (int k = 1; k < len && i + static_cast<size_t>(k) < s.size(); ++k) c = (c << 6) | (static_cast<unsigned char>(s[i + static_cast<size_t>(k)]) & 0x3F);
    i += static_cast<size_t>(len);
    const bool ascii_letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    const bool other = c >= 0x80 && !(c >= 0x2000 && c <= 0x206F) && !(c >= 0x3000 && c <= 0x303F) && !(c >= 0xFF00 && c <= 0xFF65);
    if (ascii_letter || other) {
      ++letters;
      hits += cjk(c) ? 1 : 0;
    }
  }
  return 2 * hits > letters;
}

struct RmsWeight {
  std::vector<float> w;
  float eps = 0;
  void apply(const float* x, int64_t rows, int64_t n, float* y) const {
    for (int64_t r = 0; r < rows; ++r) {
      const float* xr = x + r * n;
      double ss = 0;
      for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(xr[i]) * xr[i];
      const auto inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + eps));
      float* yr = y + r * n;
      for (int64_t i = 0; i < n; ++i) yr[i] = w[static_cast<size_t>(i)] * (xr[i] * inv);
    }
  }
};

// Half-split rotary embedding of `heads` x `hd` rows at positions p0 + r.
void rope(float* x, int64_t rows, int heads, int hd, int64_t p0, const std::vector<float>& inv_freq) {
  const int half = hd / 2;
  for (int64_t r = 0; r < rows; ++r) {
    for (int i = 0; i < half; ++i) {
      const float f = static_cast<float>(p0 + r) * inv_freq[static_cast<size_t>(i)];
      const float c = std::cos(f), s = std::sin(f);
      for (int h = 0; h < heads; ++h) {
        float* v = x + (r * heads + h) * hd;
        const float a = v[i], b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = b * c + a * s;
      }
    }
  }
}

}  // namespace

bool is_cohere_transcribe_path(const std::string& path) {
  std::error_code ec;
  const fs::path dir = folder_of(path);
  if (!fs::exists(dir / "config.json", ec)) return false;
  auto text = read_text(dir / "config.json");
  if (!text.ok()) return false;
  auto cfg = json::parse(*text);
  if (!cfg.ok() || !cfg->is_object()) return false;
  const json::Value* mt = cfg->find("model_type");
  return mt != nullptr && mt->is_string() && mt->as_string() == "cohere_asr_v2";
}

struct CohereTranscribeModel::Impl {
  // Encoder.
  int d = 0, layers = 0, heads = 0, ff = 0, kernel = 0, sub_ch = 0, n_mels = 0, sub_layers = 3;
  // Decoder.
  int dd = 0, dlayers = 0, dheads = 0, dkv = 0, dhd = 0, dff = 0, vocab = 0;
  int eos = 3, max_length = 512;
  float dither = 0, chunk_s = 35, overlap_s = 5;
  int64_t weight_bytes = 0;

  struct EncBlock {
    RmsWeight n_ff1, n_att, n_conv, n_ff2, q_norm, k_norm;
    F32Weight ff1_gate, ff1_up, ff1_down, ff2_gate, ff2_up, ff2_down, q, k, v, o, pw1, pw2;
    std::vector<float> dw, dw_b, bn_scale, bn_shift;
  };
  struct DecBlock {
    RmsWeight n_self, n_cross, n_ffn, sq_norm, sk_norm, cq_norm, ck_norm;
    F32Weight sq, sk, sv, so, cq, ck, cv, co, gate, up, down;
  };
  std::vector<EncBlock> enc;
  std::vector<DecBlock> dec;
  std::vector<float> conv0_w, conv0_b;
  std::vector<std::vector<float>> dw_w, dw_b;
  std::vector<F32Weight> pw;
  F32Weight sub_linear, bridge, lm_head;
  RmsWeight enc_out_norm, dec_norm;
  std::vector<uint16_t> embed;  // [vocab][dd] bf16 (tied with lm_head)
  std::vector<float> enc_inv_freq, dec_inv_freq;
  std::vector<std::string> pieces;  // id -> piece ("" for special tokens)
  std::map<std::string, int32_t> special_ids;
  NemoFeatures mel;

  std::unique_ptr<ThreadPool> pool;
  std::unique_ptr<Device> dev;

  Status load(const std::string& path, int threads);
  void encode(std::vector<float> feat, int frames, std::vector<float>& out, int& t_out);
  std::vector<float> subsample(std::vector<float> feat, int frames, int64_t& T_out);
  void encode_rows(std::vector<float>& x, const std::vector<int64_t>& seg);
  std::vector<std::string> transcribe_chunks(std::span<const float> pcm, const std::vector<std::pair<int64_t, int64_t>>& parts,
                                             const std::string& lang, Transcript& tr);
  std::string decode_chunk(const std::vector<std::vector<float>>& ck, const std::vector<std::vector<float>>& cvv, int64_t off,
                           int64_t T, const std::string& lang, Transcript& tr);
  std::vector<std::pair<int64_t, int64_t>> split(std::span<const float> pcm) const;
  std::string detokenize(const std::vector<int32_t>& ids) const;
  void attention(const float* q, const float* k, const float* v, int64_t nq, int64_t nk, int heads, int kv_heads, int hd,
                 bool causal, int64_t q_pos0, float* out);
};

Status CohereTranscribeModel::Impl::load(const std::string& path, int threads) {
  const fs::path dir = folder_of(path);
  ENGINE_ASSIGN_OR_RETURN(std::string cfg_text, read_text(dir / "config.json"));
  ENGINE_ASSIGN_OR_RETURN(json::Value cfg, json::parse(cfg_text));
  auto num = [](const json::Value& o, std::string_view key, double def) {
    const json::Value* v = o.find(key);
    return v != nullptr && v->is_number() ? v->as_number() : def;
  };
  const json::Value* ec = cfg.find("encoder_config");
  const json::Value* dc = cfg.find("decoder_config");
  if (ec == nullptr || dc == nullptr) return Corrupt("cohere-transcribe: config.json needs encoder_config and decoder_config");
  d = static_cast<int>(num(*ec, "hidden_size", 0));
  layers = static_cast<int>(num(*ec, "num_hidden_layers", 0));
  heads = static_cast<int>(num(*ec, "num_attention_heads", 0));
  ff = static_cast<int>(num(*ec, "intermediate_size", 0));
  kernel = static_cast<int>(num(*ec, "conv_kernel_size", 0));
  sub_ch = static_cast<int>(num(*ec, "subsampling_conv_channels", 0));
  n_mels = static_cast<int>(num(*ec, "num_mel_bins", 0));
  const auto enc_eps = static_cast<float>(num(*ec, "rms_norm_eps", 1e-6));
  if (num(*ec, "subsampling_factor", 8) != 8 || num(*ec, "subsampling_conv_kernel_size", 3) != 3 ||
      num(*ec, "subsampling_conv_stride", 2) != 2) {
    return Unsupported("cohere-transcribe: only 3x3 stride-2 subsampling by 8 is supported");
  }
  if (num(*ec, "num_key_value_heads", heads) != heads) return Unsupported("cohere-transcribe: encoder grouped-query attention");
  dd = static_cast<int>(num(*dc, "hidden_size", 0));
  dlayers = static_cast<int>(num(*dc, "num_hidden_layers", 0));
  dheads = static_cast<int>(num(*dc, "num_attention_heads", 0));
  dkv = static_cast<int>(num(*dc, "num_key_value_heads", dheads));
  dhd = static_cast<int>(num(*dc, "head_dim", dheads > 0 ? dd / dheads : 0));
  dff = static_cast<int>(num(*dc, "intermediate_size", 0));
  vocab = static_cast<int>(num(*dc, "vocab_size", 0));
  const auto dec_eps = static_cast<float>(num(*dc, "rms_norm_eps", 1e-6));
  if (d <= 0 || layers <= 0 || heads <= 0 || d % heads != 0 || ff <= 0 || kernel <= 0 || sub_ch <= 0 || n_mels % 8 != 0 ||
      dd <= 0 || dlayers <= 0 || dheads <= 0 || dkv <= 0 || dheads % dkv != 0 || dhd <= 0 || dff <= 0 || vocab <= 0) {
    return Corrupt("cohere-transcribe: incomplete config.json");
  }
  auto theta = [&](const json::Value& c) {
    const json::Value* rp = c.find("rope_parameters");
    return rp != nullptr && rp->is_object() ? num(*rp, "rope_theta", 10000.0) : 10000.0;
  };
  auto inv_freq = [](double base, int dim) {
    std::vector<float> f(static_cast<size_t>(dim / 2));
    for (int i = 0; i < dim / 2; ++i) {
      f[static_cast<size_t>(i)] = 1.0f / std::pow(static_cast<float>(base), static_cast<float>(2 * i) / static_cast<float>(dim));
    }
    return f;
  };
  enc_inv_freq = inv_freq(theta(*ec), d / heads);
  dec_inv_freq = inv_freq(theta(*dc), dhd);
  if (auto gt = read_text(dir / "generation_config.json"); gt.ok()) {
    if (auto gc = json::parse(*gt); gc.ok()) {
      eos = static_cast<int>(num(*gc, "eos_token_id", eos));
      max_length = static_cast<int>(num(*gc, "max_length", max_length));
    }
  }
  if (auto pt = read_text(dir / "processor_config.json"); pt.ok()) {
    if (auto pc = json::parse(*pt); pc.ok()) {
      if (const json::Value* fe = pc->find("feature_extractor"); fe != nullptr && fe->is_object()) {
        dither = static_cast<float>(num(*fe, "dither", 0.0));
        chunk_s = static_cast<float>(num(*fe, "max_audio_clip_s", chunk_s));
        overlap_s = static_cast<float>(num(*fe, "overlap_chunk_second", overlap_s));
        if (num(*fe, "n_fft", 512) != 512 || num(*fe, "hop_length", 160) != 160 || num(*fe, "win_length", 400) != 400) {
          return Unsupported("cohere-transcribe: only the 512 / 400 / 160 STFT is supported");
        }
      }
    }
  }

  if (threads <= 0) threads = default_speech_threads();
  pool = std::make_unique<ThreadPool>(std::max(threads, 1));
  ENGINE_ASSIGN_OR_RETURN(dev, create_device(DeviceKind::kCpu, *pool));

  const fs::path st_path = fs::is_regular_file(path) ? fs::path(path) : dir / "model.safetensors";
  ENGINE_ASSIGN_OR_RETURN(std::unique_ptr<safetensors::SafeTensorsFile> st, safetensors::SafeTensorsFile::open(st_path.string()));
  // Raw bf16 (or fp32 / fp16 widened to bf16 is not exact: only bf16 and fp32 are taken).
  auto find = [&](const std::string& name, std::initializer_list<int64_t> shape) -> Result<const safetensors::TensorInfo*> {
    const safetensors::TensorInfo* ti = st->find(name);
    if (ti == nullptr) return NotFound("cohere-transcribe: missing tensor " + name);
    int64_t n = 1;
    for (int64_t x : shape) n *= x;
    if (ti->shape.numel() != n) {
      return Corrupt("cohere-transcribe: tensor " + name + " has shape " + ti->shape.to_string() + ", expected " +
                     TensorShape(shape).to_string());
    }
    if (ti->dtype_name != "BF16" && ti->dtype_name != "F32") return Unsupported("cohere-transcribe: tensor " + name + " is " + ti->dtype_name);
    return ti;
  };
  auto floats = [&](const std::string& name, std::initializer_list<int64_t> shape, std::vector<float>& out) -> Status {
    ENGINE_ASSIGN_OR_RETURN(const safetensors::TensorInfo* ti, find(name, shape));
    ENGINE_ASSIGN_OR_RETURN(Tensor t, st->load_tensor(*ti));
    const auto n = static_cast<size_t>(ti->shape.numel());
    out.resize(n);
    const auto* src = static_cast<const uint8_t*>(t.data());
    for (size_t i = 0; i < n; ++i) {
      if (ti->dtype_name == "F32") {
        std::memcpy(&out[i], src + i * 4, 4);
      } else {
        uint16_t h;
        std::memcpy(&h, src + i * 2, 2);
        out[i] = bf16_to_fp32(h);
      }
    }
    weight_bytes += static_cast<int64_t>(ti->nbytes);
    return Status::Ok();
  };
  auto bf16 = [&](const std::string& name, std::initializer_list<int64_t> shape, std::vector<uint16_t>& out) -> Status {
    ENGINE_ASSIGN_OR_RETURN(const safetensors::TensorInfo* ti, find(name, shape));
    if (ti->dtype_name != "BF16") return Unsupported("cohere-transcribe: expected bf16 for " + name);
    ENGINE_ASSIGN_OR_RETURN(Tensor t, st->load_tensor(*ti));
    out.resize(static_cast<size_t>(ti->shape.numel()));
    std::memcpy(out.data(), t.data(), out.size() * 2);
    weight_bytes += static_cast<int64_t>(ti->nbytes);
    return Status::Ok();
  };
  std::vector<float> bias;
  std::vector<uint16_t> raw;
  auto linear = [&](const std::string& name, int64_t n, int64_t k, F32Weight& out, bool with_bias,
                    std::initializer_list<int64_t> shape = {}) -> Status {
    ENGINE_RETURN_IF_ERROR(bf16(name + ".weight", shape.size() != 0 ? shape : std::initializer_list<int64_t>{n, k}, raw));
    bias.clear();
    if (with_bias) ENGINE_RETURN_IF_ERROR(floats(name + ".bias", {n}, bias));
    out = F32Weight(std::move(raw), n, k, bias);
    raw = {};
    return Status::Ok();
  };
  auto rms = [&](const std::string& name, int64_t n, float eps, RmsWeight& out) -> Status {
    out.eps = eps;
    return floats(name + ".weight", {n}, out.w);
  };

  // Subsampling ("pre_encode"): conv 0, then (depthwise 2 / 5, pointwise 3 / 6).
  ENGINE_RETURN_IF_ERROR(floats("encoder.pre_encode.conv.0.weight", {sub_ch, 1, 3, 3}, conv0_w));
  ENGINE_RETURN_IF_ERROR(floats("encoder.pre_encode.conv.0.bias", {sub_ch}, conv0_b));
  dw_w.resize(2);
  dw_b.resize(2);
  pw.resize(2);
  for (int i = 0; i < 2; ++i) {
    const std::string li = std::to_string(2 + 3 * i), lp = std::to_string(3 + 3 * i);
    ENGINE_RETURN_IF_ERROR(floats("encoder.pre_encode.conv." + li + ".weight", {sub_ch, 1, 3, 3}, dw_w[static_cast<size_t>(i)]));
    ENGINE_RETURN_IF_ERROR(floats("encoder.pre_encode.conv." + li + ".bias", {sub_ch}, dw_b[static_cast<size_t>(i)]));
    ENGINE_RETURN_IF_ERROR(linear("encoder.pre_encode.conv." + lp, sub_ch, sub_ch, pw[static_cast<size_t>(i)], true, {sub_ch, sub_ch, 1, 1}));
  }
  ENGINE_RETURN_IF_ERROR(linear("encoder.pre_encode.out", d, static_cast<int64_t>(sub_ch) * (n_mels / 8), sub_linear, true));

  const int ehd = d / heads;
  enc.resize(static_cast<size_t>(layers));
  for (int l = 0; l < layers; ++l) {
    EncBlock& B = enc[static_cast<size_t>(l)];
    const std::string p = "encoder.layers." + std::to_string(l) + ".";
    ENGINE_RETURN_IF_ERROR(rms(p + "norm_feed_forward1", d, enc_eps, B.n_ff1));
    ENGINE_RETURN_IF_ERROR(rms(p + "norm_self_att", d, enc_eps, B.n_att));
    ENGINE_RETURN_IF_ERROR(rms(p + "norm_conv", d, enc_eps, B.n_conv));
    ENGINE_RETURN_IF_ERROR(rms(p + "norm_feed_forward2", d, enc_eps, B.n_ff2));
    ENGINE_RETURN_IF_ERROR(rms(p + "self_attn.q_norm", ehd, enc_eps, B.q_norm));
    ENGINE_RETURN_IF_ERROR(rms(p + "self_attn.k_norm", ehd, enc_eps, B.k_norm));
    ENGINE_RETURN_IF_ERROR(linear(p + "feed_forward1.gate_proj", ff, d, B.ff1_gate, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "feed_forward1.up_proj", ff, d, B.ff1_up, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "feed_forward1.down_proj", d, ff, B.ff1_down, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "feed_forward2.gate_proj", ff, d, B.ff2_gate, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "feed_forward2.up_proj", ff, d, B.ff2_up, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "feed_forward2.down_proj", d, ff, B.ff2_down, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attn.linear_q", d, d, B.q, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attn.linear_k", d, d, B.k, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attn.linear_v", d, d, B.v, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attn.linear_out", d, d, B.o, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "conv.pointwise_conv1", 2 * d, d, B.pw1, true, {2 * d, d, 1}));
    ENGINE_RETURN_IF_ERROR(linear(p + "conv.pointwise_conv2", d, d, B.pw2, true, {d, d, 1}));
    ENGINE_RETURN_IF_ERROR(floats(p + "conv.depthwise_conv.weight", {d, 1, kernel}, B.dw));
    ENGINE_RETURN_IF_ERROR(floats(p + "conv.depthwise_conv.bias", {d}, B.dw_b));
    std::vector<float> mean, var, gamma, beta;
    ENGINE_RETURN_IF_ERROR(floats(p + "conv.batch_norm.running_mean", {d}, mean));
    ENGINE_RETURN_IF_ERROR(floats(p + "conv.batch_norm.running_var", {d}, var));
    ENGINE_RETURN_IF_ERROR(floats(p + "conv.batch_norm.weight", {d}, gamma));
    ENGINE_RETURN_IF_ERROR(floats(p + "conv.batch_norm.bias", {d}, beta));
    B.bn_scale.resize(static_cast<size_t>(d));
    B.bn_shift.resize(static_cast<size_t>(d));
    for (int c = 0; c < d; ++c) {
      const auto i = static_cast<size_t>(c);
      B.bn_scale[i] = gamma[i] / std::sqrt(var[i] + kBnEps);
      B.bn_shift[i] = beta[i] - mean[i] * B.bn_scale[i];
    }
  }
  ENGINE_RETURN_IF_ERROR(rms("encoder.final_norm", d, enc_eps, enc_out_norm));

  const std::string dp = "transf_decoder._decoder.";
  ENGINE_RETURN_IF_ERROR(bf16(dp + "embedding.token_embedding.weight", {vocab, dd}, embed));
  lm_head = F32Weight(embed, vocab, dd, {});
  ENGINE_RETURN_IF_ERROR(linear(dp + "encoder_bridge", dd, d, bridge, false));
  ENGINE_RETURN_IF_ERROR(rms(dp + "final_norm", dd, dec_eps, dec_norm));
  dec.resize(static_cast<size_t>(dlayers));
  for (int l = 0; l < dlayers; ++l) {
    DecBlock& B = dec[static_cast<size_t>(l)];
    const std::string p = dp + "layers." + std::to_string(l) + ".";
    ENGINE_RETURN_IF_ERROR(rms(p + "self_norm", dd, dec_eps, B.n_self));
    ENGINE_RETURN_IF_ERROR(rms(p + "cross_norm", dd, dec_eps, B.n_cross));
    ENGINE_RETURN_IF_ERROR(rms(p + "ffn_norm", dd, dec_eps, B.n_ffn));
    ENGINE_RETURN_IF_ERROR(rms(p + "self_attention.q_norm", dhd, dec_eps, B.sq_norm));
    ENGINE_RETURN_IF_ERROR(rms(p + "self_attention.k_norm", dhd, dec_eps, B.sk_norm));
    ENGINE_RETURN_IF_ERROR(rms(p + "cross_attention.q_norm", dhd, dec_eps, B.cq_norm));
    ENGINE_RETURN_IF_ERROR(rms(p + "cross_attention.k_norm", dhd, dec_eps, B.ck_norm));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attention.q_proj", static_cast<int64_t>(dheads) * dhd, dd, B.sq, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attention.k_proj", static_cast<int64_t>(dkv) * dhd, dd, B.sk, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attention.v_proj", static_cast<int64_t>(dkv) * dhd, dd, B.sv, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attention.o_proj", dd, static_cast<int64_t>(dheads) * dhd, B.so, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "cross_attention.q_proj", static_cast<int64_t>(dheads) * dhd, dd, B.cq, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "cross_attention.k_proj", static_cast<int64_t>(dheads) * dhd, dd, B.ck, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "cross_attention.v_proj", static_cast<int64_t>(dheads) * dhd, dd, B.cv, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "cross_attention.o_proj", dd, static_cast<int64_t>(dheads) * dhd, B.co, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "ffn.gate_proj", dff, dd, B.gate, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "ffn.up_proj", dff, dd, B.up, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "ffn.down_proj", dd, dff, B.down, false));
  }

  // Tokenizer (BPE with byte fallback); special tokens print nothing.
  ENGINE_ASSIGN_OR_RETURN(std::string tok_text, read_text(dir / "tokenizer.json"));
  ENGINE_ASSIGN_OR_RETURN(json::Value tok, json::parse(tok_text, json::ParseLimits{64 << 20, 64}));
  pieces.assign(static_cast<size_t>(vocab), "");
  const json::Value* model = tok.find("model");
  const json::Value* vmap = model != nullptr ? model->find("vocab") : nullptr;
  if (vmap == nullptr || !vmap->is_object()) return Corrupt("cohere-transcribe: tokenizer.json has no model.vocab");
  for (const auto& [piece, id] : vmap->as_object()) {
    const auto i = static_cast<int64_t>(id.as_number());
    if (i >= 0 && i < vocab) pieces[static_cast<size_t>(i)] = piece;
  }
  if (const json::Value* added = tok.find("added_tokens"); added != nullptr && added->is_array()) {
    for (const json::Value& a : added->as_array()) {
      const auto i = static_cast<int32_t>(a.find("id")->as_number());
      const std::string& content = a.find("content")->as_string();
      special_ids[content] = i;
      const json::Value* sp = a.find("special");
      if (i >= 0 && i < vocab) pieces[static_cast<size_t>(i)] = sp != nullptr && sp->is_bool() && sp->as_bool() ? "" : content;
    }
  }
  for (const char* t : {"<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<|unklang|>"}) {
    if (special_ids.count(t) == 0) return Corrupt(std::string("cohere-transcribe: tokenizer has no ") + t);
  }
  if (vmap->find("\xE2\x96\x81") == nullptr) return Corrupt("cohere-transcribe: tokenizer has no \xE2\x96\x81 token");
  special_ids["\xE2\x96\x81"] = static_cast<int32_t>(vmap->find("\xE2\x96\x81")->as_number());

  mel = NemoFeatures(n_mels);
  LOG_INFO("Cohere Transcribe: encoder {} x {} ({} heads), decoder {} x {} ({}/{} heads); vocab {}; bf16 weights ({} MiB), "
           "{} threads",
           layers, d, heads, dlayers, dd, dheads, dkv, vocab, weight_bytes >> 20, threads);
  return Status::Ok();
}

// Scaled dot-product attention, fp32: q [nq][heads][hd], k / v [nk][kv_heads][hd].
void CohereTranscribeModel::Impl::attention(const float* q, const float* k, const float* v, int64_t nq, int64_t nk, int nh,
                                            int kv_heads, int hd, bool causal, int64_t q_pos0, float* out) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int group = nh / kv_heads;
  pool->parallel_for(static_cast<size_t>(nq * nh), 1, [&](size_t b, size_t e) {
    std::vector<float> s(static_cast<size_t>(nk));
    for (size_t it = b; it < e; ++it) {
      const int64_t i = static_cast<int64_t>(it) / nh;
      const int h = static_cast<int>(static_cast<int64_t>(it) % nh), kh = h / group;
      const float* qi = q + (i * nh + h) * hd;
      const int64_t lim = causal ? std::min<int64_t>(nk, q_pos0 + i + 1) : nk;
      float mx = -INFINITY;
      for (int64_t j = 0; j < lim; ++j) {
        const float* kj = k + (j * kv_heads + kh) * hd;
        float acc = 0;
        for (int c = 0; c < hd; ++c) acc += qi[c] * kj[c];
        s[static_cast<size_t>(j)] = acc * scale;
        mx = std::max(mx, s[static_cast<size_t>(j)]);
      }
      float sum = 0;
      for (int64_t j = 0; j < lim; ++j) sum += (s[static_cast<size_t>(j)] = std::exp(s[static_cast<size_t>(j)] - mx));
      float* o = out + (i * nh + h) * hd;
      std::fill(o, o + hd, 0.0f);
      for (int64_t j = 0; j < lim; ++j) {
        const float p = s[static_cast<size_t>(j)] / sum;
        const float* vj = v + (j * kv_heads + kh) * hd;
        for (int c = 0; c < hd; ++c) o[c] += p * vj[c];
      }
    }
  });
}

std::vector<float> CohereTranscribeModel::Impl::subsample(std::vector<float> feat, int frames, int64_t& T_out) {
  // Subsampling, channels last: [time][freq][channel], SiLU activations.
  int H = frames, W = n_mels;
  auto down = [](int n) { return (n - 1) / 2 + 1; };  // 3x3, stride 2, padding 1
  int H1 = down(H), W1 = down(W);
  std::vector<float> a(static_cast<size_t>(H1) * W1 * sub_ch);
  pool->parallel_for(static_cast<size_t>(H1), 4, [&](size_t h0, size_t h1) {
    for (auto h = static_cast<int>(h0); h < static_cast<int>(h1); ++h) {
      for (int w = 0; w < W1; ++w) {
        float* dst = a.data() + (static_cast<size_t>(h) * W1 + w) * sub_ch;
        for (int c = 0; c < sub_ch; ++c) {
          float acc = conv0_b[static_cast<size_t>(c)];
          for (int kh = 0; kh < 3; ++kh) {
            const int ih = 2 * h + kh - 1;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < 3; ++kw) {
              const int iw = 2 * w + kw - 1;
              if (iw < 0 || iw >= W) continue;
              acc += conv0_w[static_cast<size_t>(c * 9 + kh * 3 + kw)] * feat[static_cast<size_t>(ih) * W + iw];
            }
          }
          dst[c] = silu(acc);
        }
      }
    }
  });
  H = H1;
  W = W1;
  for (size_t s = 0; s < dw_w.size(); ++s) {
    const int H2 = down(H), W2 = down(W);
    std::vector<float> dwo(static_cast<size_t>(H2) * W2 * sub_ch);
    const std::vector<float>& kw_ = dw_w[s];
    const std::vector<float>& kb = dw_b[s];
    pool->parallel_for(static_cast<size_t>(H2), 4, [&](size_t h0, size_t h1) {
      for (auto h = static_cast<int>(h0); h < static_cast<int>(h1); ++h) {
        for (int w = 0; w < W2; ++w) {
          float* dst = dwo.data() + (static_cast<size_t>(h) * W2 + w) * sub_ch;
          for (int c = 0; c < sub_ch; ++c) dst[c] = kb[static_cast<size_t>(c)];
          for (int kh = 0; kh < 3; ++kh) {
            const int ih = 2 * h + kh - 1;
            if (ih < 0 || ih >= H) continue;
            for (int kx = 0; kx < 3; ++kx) {
              const int iw = 2 * w + kx - 1;
              if (iw < 0 || iw >= W) continue;
              const float* src = a.data() + (static_cast<size_t>(ih) * W + iw) * sub_ch;
              for (int c = 0; c < sub_ch; ++c) dst[c] += kw_[static_cast<size_t>(c * 9 + kh * 3 + kx)] * src[c];
            }
          }
        }
      }
    });
    a.assign(dwo.size(), 0.0f);
    pw[s].apply(dwo.data(), static_cast<int64_t>(H2) * W2, a.data(), *dev, *pool);
    for (float& v : a) v = silu(v);
    H = H2;
    W = W2;
  }
  const int64_t T = H, flat = static_cast<int64_t>(sub_ch) * W;
  std::vector<float> fl(static_cast<size_t>(T * flat));
  for (int64_t t = 0; t < T; ++t) {
    for (int w = 0; w < W; ++w) {
      for (int c = 0; c < sub_ch; ++c) fl[static_cast<size_t>(t * flat + c * W + w)] = a[(static_cast<size_t>(t) * W + w) * sub_ch + c];
    }
  }
  std::vector<float> x(static_cast<size_t>(T * d));
  sub_linear.apply(fl.data(), T, x.data(), *dev, *pool);
  T_out = T;
  return x;
}

void CohereTranscribeModel::Impl::encode_rows(std::vector<float>& x, const std::vector<int64_t>& seg) {
  // Rows of several chunks back to back (chunk c: rows [seg[c], seg[c + 1])):
  // the linears run on all of them at once, attention and the depthwise
  // convolution within each chunk. Each row's result does not depend on the
  // others in the batch.
  const int64_t T = seg.back();
  const size_t chunks = seg.size() - 1;
  const int hd = d / heads;
  std::vector<float> h(x.size()), y(x.size()), g1(static_cast<size_t>(T * std::max(ff, 2 * d))), g2(static_cast<size_t>(T * ff)),
      q(x.size()), k(x.size()), v(x.size()), o(x.size()), cv(x.size());
  auto ffn = [&](const RmsWeight& n, const F32Weight& gate, const F32Weight& up, const F32Weight& dn) {
    n.apply(x.data(), T, d, h.data());
    gate.apply(h.data(), T, g1.data(), *dev, *pool);
    up.apply(h.data(), T, g2.data(), *dev, *pool);
    for (int64_t i = 0; i < T * ff; ++i) g1[static_cast<size_t>(i)] = silu(g1[static_cast<size_t>(i)]) * g2[static_cast<size_t>(i)];
    dn.apply(g1.data(), T, y.data(), *dev, *pool);
    for (size_t i = 0; i < x.size(); ++i) x[i] += 0.5f * y[i];
  };
  const int pad = (kernel - 1) / 2;
  for (const EncBlock& B : enc) {
    ffn(B.n_ff1, B.ff1_gate, B.ff1_up, B.ff1_down);
    // Rotary self-attention with q / k RMSNorm per head.
    B.n_att.apply(x.data(), T, d, h.data());
    B.q.apply(h.data(), T, q.data(), *dev, *pool);
    B.k.apply(h.data(), T, k.data(), *dev, *pool);
    B.v.apply(h.data(), T, v.data(), *dev, *pool);
    B.q_norm.apply(q.data(), T * heads, hd, q.data());
    B.k_norm.apply(k.data(), T * heads, hd, k.data());
    for (size_t ci = 0; ci < chunks; ++ci) {
      const int64_t r0 = seg[ci], n = seg[ci + 1] - seg[ci];
      rope(q.data() + r0 * d, n, heads, hd, 0, enc_inv_freq);
      rope(k.data() + r0 * d, n, heads, hd, 0, enc_inv_freq);
      // Per head as GEMMs: S = Q K^T, softmax, O = S V.
      std::vector<float> qh(static_cast<size_t>(n * hd)), kh(qh.size()), vt(qh.size()), oh(qh.size()), s(static_cast<size_t>(n * n));
      const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
      for (int hh = 0; hh < heads; ++hh) {
        for (int64_t r = 0; r < n; ++r) {
          for (int c = 0; c < hd; ++c) {
            const size_t src = static_cast<size_t>(((r0 + r) * heads + hh) * hd + c);
            qh[static_cast<size_t>(r * hd + c)] = q[src] * scale;
            kh[static_cast<size_t>(r * hd + c)] = k[src];
            vt[static_cast<size_t>(c * n + r)] = v[src];
          }
        }
        gemm_f32(qh.data(), kh.data(), s.data(), n, n, hd, *dev, *pool);
        pool->parallel_for(static_cast<size_t>(n), 8, [&](size_t a0, size_t a1) {
          for (auto r = static_cast<int64_t>(a0); r < static_cast<int64_t>(a1); ++r) {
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
        for (int64_t r = 0; r < n; ++r) std::memcpy(o.data() + (r0 + r) * d + hh * hd, oh.data() + r * hd, static_cast<size_t>(hd) * 4);
      }
    }
    B.o.apply(o.data(), T, y.data(), *dev, *pool);
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    // Convolution module.
    B.n_conv.apply(x.data(), T, d, h.data());
    B.pw1.apply(h.data(), T, g1.data(), *dev, *pool);
    for (int64_t t = 0; t < T; ++t) {
      const float* r = g1.data() + t * 2 * d;
      for (int c = 0; c < d; ++c) cv[static_cast<size_t>(t * d + c)] = r[c] * sigmoid(r[d + c]);
    }
    pool->parallel_for(static_cast<size_t>(T), 16, [&](size_t t0, size_t t1) {
      size_t ci = 0;
      for (auto t = static_cast<int64_t>(t0); t < static_cast<int64_t>(t1); ++t) {
        while (t >= seg[ci + 1]) ++ci;
        float* dst = h.data() + t * d;
        for (int c = 0; c < d; ++c) dst[c] = B.dw_b[static_cast<size_t>(c)];
        for (int kk = 0; kk < kernel; ++kk) {
          const int64_t s = t + kk - pad;
          if (s < seg[ci] || s >= seg[ci + 1]) continue;
          const float* src = cv.data() + s * d;
          for (int c = 0; c < d; ++c) dst[c] += B.dw[static_cast<size_t>(c * kernel + kk)] * src[c];
        }
        for (int c = 0; c < d; ++c) dst[c] = silu(dst[c] * B.bn_scale[static_cast<size_t>(c)] + B.bn_shift[static_cast<size_t>(c)]);
      }
    });
    B.pw2.apply(h.data(), T, y.data(), *dev, *pool);
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    ffn(B.n_ff2, B.ff2_gate, B.ff2_up, B.ff2_down);
  }
  enc_out_norm.apply(x.data(), T, d, x.data());
}

void CohereTranscribeModel::Impl::encode(std::vector<float> feat, int frames, std::vector<float>& out, int& t_out) {
  int64_t T = 0;
  out = subsample(std::move(feat), frames, T);
  encode_rows(out, {0, T});
  t_out = static_cast<int>(T);
}

std::vector<std::pair<int64_t, int64_t>> CohereTranscribeModel::Impl::split(std::span<const float> pcm) const {
  // CohereAsrFeatureExtractor: audio up to (max_audio_clip_s - overlap) is one
  // piece; longer audio is cut into pieces of at most max_audio_clip_s, each at
  // the quietest 1600-sample window of its last overlap_chunk_second.
  const auto total = static_cast<int64_t>(pcm.size());
  if (static_cast<double>(total) / kSampleRate <= std::max(0.0f, chunk_s - overlap_s)) return {{0, total}};
  const auto chunk = std::max<int64_t>(1, std::llround(chunk_s * kSampleRate));
  const auto context = std::max<int64_t>(1, std::llround(overlap_s * kSampleRate));
  constexpr int64_t kWin = 1600;
  if (total <= chunk) return {{0, total}};
  std::vector<std::pair<int64_t, int64_t>> out;
  int64_t idx = 0;
  while (idx < total) {
    if (idx + chunk >= total) {
      out.emplace_back(idx, total);
      break;
    }
    const int64_t s0 = std::max(idx, idx + chunk - context), s1 = std::min(idx + chunk, total);
    int64_t split = idx + chunk;
    if (s1 > s0) {
      if (s1 - s0 <= kWin) {
        split = (s0 + s1) / 2;
      } else {
        double best = INFINITY;
        split = s0;
        for (int64_t i = 0; i < s1 - s0 - kWin; i += kWin) {
          double e = 0;
          for (int64_t j = 0; j < kWin; ++j) e += static_cast<double>(pcm[static_cast<size_t>(s0 + i + j)]) * pcm[static_cast<size_t>(s0 + i + j)];
          e = std::sqrt(e / kWin);
          if (e < best) {
            best = e;
            split = s0 + i;
          }
        }
      }
    }
    split = std::max(idx + 1, std::min(split, total));
    out.emplace_back(idx, split);
    idx = split;
  }
  return out;
}

std::string CohereTranscribeModel::Impl::detokenize(const std::vector<int32_t>& ids) const {
  // tokenizer.json's decoder: "▁" -> " ", byte fallback (<0xNN>), then strip one leading space.
  std::string s;
  for (int32_t id : ids) {
    const std::string& p = pieces[static_cast<size_t>(id)];
    if (p.size() == 6 && p.compare(0, 3, "<0x") == 0 && p[5] == '>') {
      s += static_cast<char>(std::stoi(p.substr(3, 2), nullptr, 16));
      continue;
    }
    for (size_t i = 0; i < p.size(); ++i) {
      if (p.compare(i, 3, "\xE2\x96\x81") == 0) {
        s += ' ';
        i += 2;
      } else {
        s += p[i];
      }
    }
  }
  const size_t a = s.find_first_not_of(' ');
  if (a == std::string::npos) return "";
  const size_t b = s.find_last_not_of(' ');
  return s.substr(a, b - a + 1);
}

std::vector<std::string> CohereTranscribeModel::Impl::transcribe_chunks(std::span<const float> pcm,
                                                                        const std::vector<std::pair<int64_t, int64_t>>& parts,
                                                                        const std::string& lang, Transcript& tr) {
  // Features and subsampling per chunk, then the encoder blocks, the bridge
  // and the cross-attention keys / values for all chunks at once.
  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::vector<float>> feats;
  std::vector<int> frames;
  for (const auto& [a, b] : parts) {
    int f = 0;
    feats.push_back(mel.compute(pcm.subspan(static_cast<size_t>(a), static_cast<size_t>(b - a)), dither, *pool, f));
    frames.push_back(f);
  }
  tr.mel_ms += ms_since(t0);
  t0 = std::chrono::steady_clock::now();
  std::vector<int64_t> seg = {0};
  std::vector<float> x;
  for (size_t c = 0; c < parts.size(); ++c) {
    int64_t T = 0;
    if (frames[c] >= 2) {
      const std::vector<float> xs = subsample(std::move(feats[c]), frames[c], T);
      x.insert(x.end(), xs.begin(), xs.end());
    }
    seg.push_back(seg.back() + T);
  }
  std::vector<std::string> texts(parts.size());
  const int64_t rows = seg.back();
  if (rows == 0) return texts;
  encode_rows(x, seg);
  std::vector<float> mem(static_cast<size_t>(rows) * dd);
  bridge.apply(x.data(), rows, mem.data(), *dev, *pool);
  const int64_t cross_dim = static_cast<int64_t>(dheads) * dhd;
  std::vector<std::vector<float>> ck(dec.size()), cvv(dec.size());
  for (size_t l = 0; l < dec.size(); ++l) {
    ck[l].resize(static_cast<size_t>(rows * cross_dim));
    cvv[l].resize(ck[l].size());
    dec[l].ck.apply(mem.data(), rows, ck[l].data(), *dev, *pool);
    dec[l].cv.apply(mem.data(), rows, cvv[l].data(), *dev, *pool);
    dec[l].ck_norm.apply(ck[l].data(), rows * dheads, dhd, ck[l].data());
  }
  tr.encode_ms += ms_since(t0);
  for (size_t c = 0; c < parts.size(); ++c) {
    const int64_t T = seg[c + 1] - seg[c];
    if (T == 0) continue;
    texts[c] = decode_chunk(ck, cvv, seg[c] * cross_dim, T, lang, tr);
  }
  return texts;
}

std::string CohereTranscribeModel::Impl::decode_chunk(const std::vector<std::vector<float>>& ck,
                                                      const std::vector<std::vector<float>>& cvv, int64_t off, int64_t T,
                                                      const std::string& lang, Transcript& tr) {
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<int32_t> seq = {special_ids.at("\xE2\x96\x81"), special_ids.at("<|startofcontext|>"),
                              special_ids.at("<|startoftranscript|>"), special_ids.at("<|pnc|>"),
                              special_ids.at("<|verbatim|>"), special_ids.at(lang == "auto" ? "<|unklang|>" : "<|" + lang + "|>")};
  const int64_t kv_dim = static_cast<int64_t>(dkv) * dhd, q_dim = static_cast<int64_t>(dheads) * dhd;
  std::vector<std::vector<float>> sk(dec.size()), sv(dec.size());  // self-attention cache [pos][kv_heads][hd]
  std::vector<float> logits(static_cast<size_t>(vocab));
  std::vector<int32_t> out;
  // Forward the new tokens seq[n0, end) and return the logits of the last one.
  auto step = [&](size_t n0) {
    const auto n = static_cast<int64_t>(seq.size() - n0);
    std::vector<float> x(static_cast<size_t>(n * dd)), hb(x.size()), qb(static_cast<size_t>(n * q_dim)), kb(static_cast<size_t>(n * kv_dim)),
        vb(kb.size()), ob(qb.size()), yb(x.size()), g1(static_cast<size_t>(n * dff)), g2(g1.size());
    for (int64_t r = 0; r < n; ++r) {
      const uint16_t* e = embed.data() + static_cast<size_t>(seq[n0 + static_cast<size_t>(r)]) * dd;
      for (int i = 0; i < dd; ++i) x[static_cast<size_t>(r * dd + i)] = bf16_to_fp32(e[i]);
    }
    for (size_t l = 0; l < dec.size(); ++l) {
      const DecBlock& B = dec[l];
      B.n_self.apply(x.data(), n, dd, hb.data());
      B.sq.apply(hb.data(), n, qb.data(), *dev, *pool);
      B.sk.apply(hb.data(), n, kb.data(), *dev, *pool);
      B.sv.apply(hb.data(), n, vb.data(), *dev, *pool);
      B.sq_norm.apply(qb.data(), n * dheads, dhd, qb.data());
      B.sk_norm.apply(kb.data(), n * dkv, dhd, kb.data());
      rope(qb.data(), n, dheads, dhd, static_cast<int64_t>(n0), dec_inv_freq);
      rope(kb.data(), n, dkv, dhd, static_cast<int64_t>(n0), dec_inv_freq);
      sk[l].insert(sk[l].end(), kb.begin(), kb.end());
      sv[l].insert(sv[l].end(), vb.begin(), vb.end());
      attention(qb.data(), sk[l].data(), sv[l].data(), n, static_cast<int64_t>(seq.size()), dheads, dkv, dhd, true,
                static_cast<int64_t>(n0), ob.data());
      B.so.apply(ob.data(), n, yb.data(), *dev, *pool);
      for (size_t i = 0; i < x.size(); ++i) x[i] += yb[i];
      B.n_cross.apply(x.data(), n, dd, hb.data());
      B.cq.apply(hb.data(), n, qb.data(), *dev, *pool);
      B.cq_norm.apply(qb.data(), n * dheads, dhd, qb.data());
      attention(qb.data(), ck[l].data() + off, cvv[l].data() + off, n, T, dheads, dheads, dhd, false, 0, ob.data());
      B.co.apply(ob.data(), n, yb.data(), *dev, *pool);
      for (size_t i = 0; i < x.size(); ++i) x[i] += yb[i];
      B.n_ffn.apply(x.data(), n, dd, hb.data());
      B.gate.apply(hb.data(), n, g1.data(), *dev, *pool);
      B.up.apply(hb.data(), n, g2.data(), *dev, *pool);
      for (size_t i = 0; i < g1.size(); ++i) g1[i] = silu(g1[i]) * g2[i];
      B.down.apply(g1.data(), n, yb.data(), *dev, *pool);
      for (size_t i = 0; i < x.size(); ++i) x[i] += yb[i];
    }
    dec_norm.apply(x.data() + (n - 1) * dd, 1, dd, hb.data());
    lm_head.apply(hb.data(), 1, logits.data(), *dev, *pool);
  };
  size_t n0 = 0;
  while (static_cast<int64_t>(seq.size()) < max_length) {
    step(n0);
    n0 = seq.size();
    const auto tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    seq.push_back(tok);
    if (tok == eos) break;
    out.push_back(tok);
  }
  tr.decode_ms += ms_since(t0);
  tr.tokens += static_cast<int32_t>(out.size());
  return detokenize(out);
}

CohereTranscribeModel::CohereTranscribeModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
CohereTranscribeModel::~CohereTranscribeModel() = default;

Result<std::unique_ptr<CohereTranscribeModel>> CohereTranscribeModel::load(const std::string& path, int threads) {
  auto impl = std::make_unique<Impl>();
  ENGINE_RETURN_IF_ERROR(impl->load(path, threads));
  return std::unique_ptr<CohereTranscribeModel>(new CohereTranscribeModel(std::move(impl)));
}

Result<Transcript> CohereTranscribeModel::transcribe(std::span<const float> pcm16k, const TranscribeOptions& opts) {
  if (opts.translate) return InvalidArgument("Cohere Transcribe transcribes only (no translation)");
  std::string lang = opts.language.empty() ? "auto" : opts.language;
  if (lang != "auto" && std::find_if(std::begin(kLanguages), std::end(kLanguages), [&](const char* l) { return lang == l; }) ==
                            std::end(kLanguages)) {
    return InvalidArgument("Cohere Transcribe supports ar de el en es fr it ja ko nl pl pt vi zh (or auto), not '" + lang + "'");
  }
  if (pcm16k.size() < 320) return InvalidArgument("audio is too short (under 20 ms)");
  std::lock_guard<std::mutex> lock(mu_);
  Transcript tr;
  tr.audio_seconds = static_cast<double>(pcm16k.size()) / kSampleRate;
  tr.language = lang;
  const std::vector<std::pair<int64_t, int64_t>> parts = impl_->split(pcm16k);
  std::vector<std::string> texts = impl_->transcribe_chunks(pcm16k, parts, lang, tr);
  for (size_t c = 0; c < parts.size(); ++c) {
    if (!texts[c].empty()) {
      tr.segments.push_back({static_cast<double>(parts[c].first) / kSampleRate, static_cast<double>(parts[c].second) / kSampleRate, texts[c]});
    }
  }
  // CohereAsrV2Processor.decode: chunk texts joined with " " ("" for Chinese and
  // Japanese, or when the language was detected and the text is mostly CJK).
  std::string spaced, joined;
  for (const std::string& t : texts) {
    if (t.empty()) continue;
    spaced += (spaced.empty() ? "" : " ") + t;
    joined += t;
  }
  const bool no_space = lang == "ja" || lang == "zh" || (lang == "auto" && mostly_cjk(joined));
  tr.text = texts.size() <= 1 ? (texts.empty() ? "" : texts[0]) : (no_space ? joined : spaced);
  return tr;
}

int64_t CohereTranscribeModel::weight_bytes() const { return impl_->weight_bytes; }

std::vector<float> CohereTranscribeModel::features(std::span<const float> pcm16k, int* frames) {
  std::lock_guard<std::mutex> lock(mu_);
  int f = 0;
  std::vector<float> out = impl_->mel.compute(pcm16k, impl_->dither, *impl_->pool, f);
  if (frames != nullptr) *frames = f;
  return out;
}

Result<std::vector<float>> CohereTranscribeModel::encode(std::span<const float> features, int frames) {
  std::lock_guard<std::mutex> lock(mu_);
  if (frames < 2 || features.size() != static_cast<size_t>(frames) * impl_->n_mels) {
    return InvalidArgument("encode: features must be [frames][mels]");
  }
  std::vector<float> out;
  int T = 0;
  impl_->encode({features.begin(), features.end()}, frames, out, T);
  return out;
}

}  // namespace dynalm::audio
