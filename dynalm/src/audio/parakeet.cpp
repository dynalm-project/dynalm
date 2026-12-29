#include "audio/parakeet.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>

#include "api/json.h"
#include "audio/f32_gemm.h"
#include "audio/wav.h"
#include "dynacore/device/device_registry.h"
#include "dynacore/tensor/fp16.h"
#include "loader/safetensors/safetensors.h"
#include "logging/log.h"

namespace dynalm::audio {
namespace {

namespace fs = std::filesystem;

constexpr int kNfft = 512, kWin = 400, kHop = 160;
constexpr float kLogGuard = 5.9604644775390625e-08f;  // 2^-24
constexpr float kNormEps = 1e-5f;
constexpr float kLnEps = 1e-5f;
constexpr float kBnEps = 1e-5f;
constexpr double kPi = 3.14159265358979323846;
constexpr double kMaxSeconds = 24 * 60;  // full attention over the whole recording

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

// transformers' mel_filter_bank(norm="slaney", mel_scale="slaney"), in double: [n_mel][n_freq].
std::vector<float> slaney_mel_filters(int n_mel, int n_freq, double sample_rate) {
  auto hz_to_mel = [](double f) {
    constexpr double kMinLogHz = 1000.0, kMinLogMel = 15.0, kLogStep = 27.0 / 1.8562979903656263;  // log(6.4)
    return f >= kMinLogHz ? kMinLogMel + std::log(f / kMinLogHz) * kLogStep : 3.0 * f / 200.0;
  };
  auto mel_to_hz = [](double m) {
    constexpr double kMinLogHz = 1000.0, kMinLogMel = 15.0, kLogStep = 1.8562979903656263 / 27.0;
    return m >= kMinLogMel ? kMinLogHz * std::exp(kLogStep * (m - kMinLogMel)) : 200.0 * m / 3.0;
  };
  const double mel_lo = hz_to_mel(0.0), mel_hi = hz_to_mel(sample_rate / 2);
  std::vector<double> f_pts(static_cast<size_t>(n_mel + 2));
  for (int i = 0; i < n_mel + 2; ++i) f_pts[static_cast<size_t>(i)] = mel_to_hz(mel_lo + (mel_hi - mel_lo) * i / (n_mel + 1));
  std::vector<float> out(static_cast<size_t>(n_mel) * n_freq);
  for (int k = 0; k < n_freq; ++k) {
    const double f = sample_rate / 2 * k / (n_freq - 1);
    for (int m = 0; m < n_mel; ++m) {
      const double down = -(f_pts[static_cast<size_t>(m)] - f) / (f_pts[static_cast<size_t>(m + 1)] - f_pts[static_cast<size_t>(m)]);
      const double up = (f_pts[static_cast<size_t>(m + 2)] - f) / (f_pts[static_cast<size_t>(m + 2)] - f_pts[static_cast<size_t>(m + 1)]);
      const double enorm = 2.0 / (f_pts[static_cast<size_t>(m + 2)] - f_pts[static_cast<size_t>(m)]);
      out[static_cast<size_t>(m) * n_freq + k] = static_cast<float>(std::max(0.0, std::min(down, up)) * enorm);
    }
  }
  return out;
}

// In-place radix-2 FFT of 512 complex values.
void fft512(std::complex<double>* a) {
  for (int i = 1, j = 0; i < kNfft; ++i) {
    int bit = kNfft >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (int len = 2; len <= kNfft; len <<= 1) {
    const double ang = -2 * kPi / len;
    const std::complex<double> wl(std::cos(ang), std::sin(ang));
    for (int i = 0; i < kNfft; i += len) {
      std::complex<double> w(1);
      for (int j = 0; j < len / 2; ++j) {
        const std::complex<double> u = a[i + j], v = a[i + j + len / 2] * w;
        a[i + j] = u + v;
        a[i + j + len / 2] = u - v;
        w *= wl;
      }
    }
  }
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace

bool is_parakeet_path(const std::string& path) {
  std::error_code ec;
  const fs::path dir = folder_of(path);
  if (!fs::exists(dir / "config.json", ec)) return false;
  auto text = read_text(dir / "config.json");
  if (!text.ok()) return false;
  auto cfg = json::parse(*text);
  if (!cfg.ok() || !cfg->is_object()) return false;
  const json::Value* mt = cfg->find("model_type");
  return mt != nullptr && mt->is_string() && mt->as_string() == "parakeet_tdt";
}

struct ParakeetModel::Impl {
  // Encoder sizes.
  int d = 0, layers = 0, heads = 0, ff = 0, kernel = 0, sub_ch = 0, sub_layers = 0, n_mels = 0;
  // Decoder sizes.
  int dh = 0, dec_layers = 0, vocab = 0, blank = 0, eos = -1;
  std::vector<int> durations;
  int64_t weight_bytes = 0;

  struct Block {
    std::vector<float> ln_ff1_w, ln_ff1_b, ln_att_w, ln_att_b, ln_conv_w, ln_conv_b, ln_ff2_w, ln_ff2_b, ln_out_w, ln_out_b;
    F32Weight ff1_1, ff1_2, ff2_1, ff2_2, q, k, v, o, relk, pw1, pw2;
    std::vector<float> bias_u, bias_v, dw, dw_b, bn_scale, bn_shift;  // bn folded: y = x * scale + shift
  };
  std::vector<Block> blocks;
  // Subsampling: conv0 [ch][1][3][3] + bias, then (depthwise [ch][1][3][3] + bias, pointwise) pairs.
  std::vector<float> conv0_w, conv0_b;
  std::vector<std::vector<float>> dw_w, dw_b;
  std::vector<F32Weight> pw;
  F32Weight sub_linear, enc_proj;
  // Decoder.
  std::vector<float> embed;  // [vocab + 1][dh] (the blank row last)
  std::vector<F32Weight> lstm_ih, lstm_hh;  // per layer, gates [4 dh] (i, f, g, o) with the biases
  F32Weight dec_proj, head;
  std::vector<std::string> pieces;  // id -> text ("" for skipped tokens)
  std::vector<float> mel_filters;   // [n_mels][257]
  std::vector<float> window;        // [512]: the 400-point symmetric Hann, centred

  std::unique_ptr<ThreadPool> pool;
  std::unique_ptr<Device> dev;

  Status load(const std::string& path, int threads);
  std::vector<float> features(std::span<const float> pcm, int& frames);
  void encode(std::vector<float> feat, int frames, std::vector<float>& out, int& t_out);
  Result<Transcript> transcribe(std::span<const float> pcm);

  void layer_norm(const float* x, int64_t rows, const std::vector<float>& w, const std::vector<float>& b, float* y) {
    const int64_t n = d;
    pool->parallel_for(static_cast<size_t>(rows), 8, [&](size_t r0, size_t r1) {
      for (auto r = static_cast<int64_t>(r0); r < static_cast<int64_t>(r1); ++r) {
        const float* xr = x + r * n;
        double mean = 0, var = 0;
        for (int64_t i = 0; i < n; ++i) mean += xr[i];
        mean /= static_cast<double>(n);
        for (int64_t i = 0; i < n; ++i) var += (xr[i] - mean) * (xr[i] - mean);
        const auto inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(n) + kLnEps));
        const auto m = static_cast<float>(mean);
        float* yr = y + r * n;
        for (int64_t i = 0; i < n; ++i) yr[i] = (xr[i] - m) * inv * w[static_cast<size_t>(i)] + b[static_cast<size_t>(i)];
      }
    });
  }
  void attention(const Block& B, const float* x, int64_t T, const std::vector<float>& pos_emb, float* out);
};

Status ParakeetModel::Impl::load(const std::string& path, int threads) {
  const fs::path dir = folder_of(path);
  ENGINE_ASSIGN_OR_RETURN(std::string cfg_text, read_text(dir / "config.json"));
  ENGINE_ASSIGN_OR_RETURN(json::Value cfg, json::parse(cfg_text));
  auto num = [](const json::Value& o, std::string_view key, int def) {
    const json::Value* v = o.find(key);
    return v != nullptr && v->is_number() ? static_cast<int>(v->as_number()) : def;
  };
  auto flag = [](const json::Value& o, std::string_view key, bool def) {
    const json::Value* v = o.find(key);
    return v != nullptr && v->is_bool() ? v->as_bool() : def;
  };
  const json::Value* enc = cfg.find("encoder_config");
  if (enc == nullptr || !enc->is_object()) return Corrupt("parakeet: config.json has no encoder_config");
  d = num(*enc, "hidden_size", 0);
  layers = num(*enc, "num_hidden_layers", 0);
  heads = num(*enc, "num_attention_heads", 0);
  ff = num(*enc, "intermediate_size", 0);
  kernel = num(*enc, "conv_kernel_size", 0);
  sub_ch = num(*enc, "subsampling_conv_channels", 0);
  n_mels = num(*enc, "num_mel_bins", 0);
  const int factor = num(*enc, "subsampling_factor", 8);
  sub_layers = factor == 8 ? 3 : factor == 4 ? 2 : 0;
  if (num(*enc, "subsampling_conv_kernel_size", 3) != 3 || num(*enc, "subsampling_conv_stride", 2) != 2 || sub_layers == 0) {
    return Unsupported("parakeet: only 3x3 stride-2 subsampling by 4 or 8 is supported");
  }
  if (flag(*enc, "scale_input", true)) return Unsupported("parakeet: scale_input is not supported");
  if (num(*enc, "num_key_value_heads", heads) != heads) return Unsupported("parakeet: grouped-query attention");
  for (const char* key : {"hidden_act", "subsampler_hidden_act"}) {
    const json::Value* v = enc->find(key);
    const std::string want = std::string(key) == "hidden_act" ? "silu" : "relu";
    if (v != nullptr && v->is_string() && v->as_string() != want) {
      return Unsupported(std::string("parakeet: ") + key + " " + v->as_string());
    }
  }
  if (const json::Value* a = cfg.find("hidden_act"); a != nullptr && a->is_string() && a->as_string() != "relu") {
    return Unsupported("parakeet: joint activation " + a->as_string());
  }
  dh = num(cfg, "decoder_hidden_size", 0);
  dec_layers = num(cfg, "num_decoder_layers", 1);
  vocab = num(cfg, "vocab_size", 0);
  blank = num(cfg, "blank_token_id", vocab - 1);
  // Generation stops at the end-of-text token (generation_config.json), as in transformers.
  if (auto gt = read_text(dir / "generation_config.json"); gt.ok()) {
    if (auto gc = json::parse(*gt); gc.ok()) eos = num(*gc, "eos_token_id", -1);
  }
  if (const json::Value* du = cfg.find("durations"); du != nullptr && du->is_array()) {
    for (const json::Value& v : du->as_array()) durations.push_back(static_cast<int>(v.as_number()));
  }
  if (d <= 0 || layers <= 0 || heads <= 0 || d % heads != 0 || ff <= 0 || kernel <= 0 || sub_ch <= 0 || n_mels <= 0 ||
      dh <= 0 || vocab <= 0 || durations.empty() || n_mels % (1 << sub_layers) != 0) {
    return Corrupt("parakeet: incomplete config.json");
  }

  if (threads <= 0) threads = default_speech_threads();
  pool = std::make_unique<ThreadPool>(std::max(threads, 1));
  ENGINE_ASSIGN_OR_RETURN(dev, create_device(DeviceKind::kCpu, *pool));

  const fs::path st_path = fs::is_regular_file(path) ? fs::path(path) : dir / "model.safetensors";
  ENGINE_ASSIGN_OR_RETURN(std::unique_ptr<safetensors::SafeTensorsFile> st, safetensors::SafeTensorsFile::open(st_path.string()));
  auto get = [&](const std::string& name, std::vector<float>& out, std::initializer_list<int64_t> shape,
                 bool required = true) -> Status {
    const safetensors::TensorInfo* ti = st->find(name);
    if (ti == nullptr) {
      out.clear();
      return required ? NotFound("parakeet: missing tensor " + name) : Status::Ok();
    }
    if (ti->dtype_name != "F32" && ti->dtype_name != "F16" && ti->dtype_name != "BF16") {
      return Unsupported("parakeet: tensor " + name + " is " + ti->dtype_name);
    }
    int64_t n = 1;
    for (int64_t x : shape) n *= x;
    if (ti->shape.numel() != n) {
      return Corrupt("parakeet: tensor " + name + " has shape " + ti->shape.to_string() + ", expected " +
                     TensorShape(shape).to_string());
    }
    ENGINE_ASSIGN_OR_RETURN(Tensor t, st->load_tensor(*ti));
    out.resize(static_cast<size_t>(n));
    const auto* src = static_cast<const uint8_t*>(t.data());
    for (int64_t i = 0; i < n; ++i) {
      if (ti->dtype_name == "F32") {
        std::memcpy(&out[static_cast<size_t>(i)], src + i * 4, 4);
      } else {
        uint16_t h;
        std::memcpy(&h, src + i * 2, 2);
        out[static_cast<size_t>(i)] = ti->dtype_name == "F16" ? fp16_to_fp32(h) : bf16_to_fp32(h);
      }
    }
    weight_bytes += n * 4;
    return Status::Ok();
  };
  std::vector<float> w, b;
  auto linear = [&](const std::string& name, int64_t n, int64_t k, F32Weight& out, bool bias_may_exist) -> Status {
    ENGINE_RETURN_IF_ERROR(get(name + ".weight", w, {n, k}));
    if (bias_may_exist) {
      ENGINE_RETURN_IF_ERROR(get(name + ".bias", b, {n}, false));
    } else {
      b.clear();
    }
    out = F32Weight(w, n, k, b, *pool);
    return Status::Ok();
  };

  // Subsampling.
  const std::string sp = "encoder.subsampling.";
  ENGINE_RETURN_IF_ERROR(get(sp + "layers.0.weight", conv0_w, {sub_ch, 1, 3, 3}));
  ENGINE_RETURN_IF_ERROR(get(sp + "layers.0.bias", conv0_b, {sub_ch}));
  dw_w.resize(static_cast<size_t>(sub_layers - 1));
  dw_b.resize(dw_w.size());
  pw.resize(dw_w.size());
  for (int i = 0; i < sub_layers - 1; ++i) {
    const int li = 2 + 3 * i;  // ModuleList: conv, act, (dw, pw, act)...
    ENGINE_RETURN_IF_ERROR(get(sp + "layers." + std::to_string(li) + ".weight", dw_w[static_cast<size_t>(i)], {sub_ch, 1, 3, 3}));
    ENGINE_RETURN_IF_ERROR(get(sp + "layers." + std::to_string(li) + ".bias", dw_b[static_cast<size_t>(i)], {sub_ch}));
    ENGINE_RETURN_IF_ERROR(linear(sp + "layers." + std::to_string(li + 1), sub_ch, sub_ch, pw[static_cast<size_t>(i)], true));
  }
  ENGINE_RETURN_IF_ERROR(linear(sp + "linear", d, static_cast<int64_t>(sub_ch) * (n_mels >> sub_layers), sub_linear, true));

  blocks.resize(static_cast<size_t>(layers));
  const int hd = d / heads;
  for (int l = 0; l < layers; ++l) {
    Block& B = blocks[static_cast<size_t>(l)];
    const std::string p = "encoder.layers." + std::to_string(l) + ".";
    const std::pair<const char*, std::vector<float>*> norms[] = {
        {"norm_feed_forward1", &B.ln_ff1_w}, {"norm_self_att", &B.ln_att_w}, {"norm_conv", &B.ln_conv_w},
        {"norm_feed_forward2", &B.ln_ff2_w}, {"norm_out", &B.ln_out_w}};
    std::vector<float>* biases[] = {&B.ln_ff1_b, &B.ln_att_b, &B.ln_conv_b, &B.ln_ff2_b, &B.ln_out_b};
    for (size_t i = 0; i < std::size(norms); ++i) {
      ENGINE_RETURN_IF_ERROR(get(p + norms[i].first + ".weight", *norms[i].second, {d}));
      ENGINE_RETURN_IF_ERROR(get(p + norms[i].first + ".bias", *biases[i], {d}));
    }
    ENGINE_RETURN_IF_ERROR(linear(p + "feed_forward1.linear1", ff, d, B.ff1_1, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "feed_forward1.linear2", d, ff, B.ff1_2, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "feed_forward2.linear1", ff, d, B.ff2_1, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "feed_forward2.linear2", d, ff, B.ff2_2, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attn.q_proj", d, d, B.q, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attn.k_proj", d, d, B.k, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attn.v_proj", d, d, B.v, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attn.o_proj", d, d, B.o, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "self_attn.relative_k_proj", d, d, B.relk, false));
    ENGINE_RETURN_IF_ERROR(get(p + "self_attn.bias_u", B.bias_u, {heads, hd}));
    ENGINE_RETURN_IF_ERROR(get(p + "self_attn.bias_v", B.bias_v, {heads, hd}));
    // Pointwise convolutions are linears over channels ([out, in, 1]).
    ENGINE_RETURN_IF_ERROR(get(p + "conv.pointwise_conv1.weight", w, {2 * d, d, 1}));
    ENGINE_RETURN_IF_ERROR(get(p + "conv.pointwise_conv1.bias", b, {2 * d}, false));
    B.pw1 = F32Weight(w, 2 * d, d, b, *pool);
    ENGINE_RETURN_IF_ERROR(get(p + "conv.pointwise_conv2.weight", w, {d, d, 1}));
    ENGINE_RETURN_IF_ERROR(get(p + "conv.pointwise_conv2.bias", b, {d}, false));
    B.pw2 = F32Weight(w, d, d, b, *pool);
    ENGINE_RETURN_IF_ERROR(get(p + "conv.depthwise_conv.weight", B.dw, {d, 1, kernel}));
    ENGINE_RETURN_IF_ERROR(get(p + "conv.depthwise_conv.bias", B.dw_b, {d}, false));
    std::vector<float> mean, var, gamma, beta;
    ENGINE_RETURN_IF_ERROR(get(p + "conv.norm.running_mean", mean, {d}));
    ENGINE_RETURN_IF_ERROR(get(p + "conv.norm.running_var", var, {d}));
    ENGINE_RETURN_IF_ERROR(get(p + "conv.norm.weight", gamma, {d}));
    ENGINE_RETURN_IF_ERROR(get(p + "conv.norm.bias", beta, {d}));
    B.bn_scale.resize(static_cast<size_t>(d));
    B.bn_shift.resize(static_cast<size_t>(d));
    for (int c = 0; c < d; ++c) {
      const auto i = static_cast<size_t>(c);
      B.bn_scale[i] = gamma[i] / std::sqrt(var[i] + kBnEps);
      B.bn_shift[i] = beta[i] - mean[i] * B.bn_scale[i];
    }
  }
  ENGINE_RETURN_IF_ERROR(linear("encoder_projector", dh, d, enc_proj, true));

  // Decoder: embedding, LSTM (PyTorch gate order i, f, g, o), projector; joint head.
  ENGINE_RETURN_IF_ERROR(get("decoder.embedding.weight", embed, {vocab, dh}));
  lstm_ih.resize(static_cast<size_t>(dec_layers));
  lstm_hh.resize(static_cast<size_t>(dec_layers));
  for (int l = 0; l < dec_layers; ++l) {
    const std::string s = std::to_string(l);
    ENGINE_RETURN_IF_ERROR(get("decoder.lstm.weight_ih_l" + s, w, {4 * dh, dh}));
    std::vector<float> bi, bh;
    ENGINE_RETURN_IF_ERROR(get("decoder.lstm.bias_ih_l" + s, bi, {4 * dh}));
    ENGINE_RETURN_IF_ERROR(get("decoder.lstm.bias_hh_l" + s, bh, {4 * dh}));
    lstm_ih[static_cast<size_t>(l)] = F32Weight(w, 4 * dh, dh, bi, *pool);
    ENGINE_RETURN_IF_ERROR(get("decoder.lstm.weight_hh_l" + s, w, {4 * dh, dh}));
    lstm_hh[static_cast<size_t>(l)] = F32Weight(w, 4 * dh, dh, bh, *pool);
  }
  ENGINE_RETURN_IF_ERROR(linear("decoder.decoder_projector", dh, dh, dec_proj, true));
  ENGINE_RETURN_IF_ERROR(linear("joint.head", vocab + static_cast<int64_t>(durations.size()), dh, head, true));

  // Tokenizer: the pieces of tokenizer.json (BPE, Metaspace "▁"); special tokens print nothing.
  ENGINE_ASSIGN_OR_RETURN(std::string tok_text, read_text(dir / "tokenizer.json"));
  ENGINE_ASSIGN_OR_RETURN(json::Value tok, json::parse(tok_text, json::ParseLimits{64 << 20, 64}));
  pieces.assign(static_cast<size_t>(vocab), "");
  const json::Value* model = tok.find("model");
  const json::Value* vmap = model != nullptr ? model->find("vocab") : nullptr;
  if (vmap == nullptr || !vmap->is_object()) return Corrupt("parakeet: tokenizer.json has no model.vocab");
  for (const auto& [piece, id] : vmap->as_object()) {
    const auto i = static_cast<int64_t>(id.as_number());
    if (i >= 0 && i < vocab) pieces[static_cast<size_t>(i)] = piece;
  }
  if (const json::Value* added = tok.find("added_tokens"); added != nullptr && added->is_array()) {
    for (const json::Value& a : added->as_array()) {
      const auto i = static_cast<int64_t>(a.find("id")->as_number());
      if (i < 0 || i >= vocab) continue;
      const json::Value* sp = a.find("special");
      pieces[static_cast<size_t>(i)] = sp != nullptr && sp->is_bool() && sp->as_bool() ? "" : a.find("content")->as_string();
    }
  }
  // transformers also skips the tokenizer's eos / pad / unk tokens when decoding.
  if (const auto cfg_text2 = read_text(dir / "tokenizer_config.json"); cfg_text2.ok()) {
    if (auto tc = json::parse(*cfg_text2); tc.ok()) {
      for (const char* key : {"eos_token", "pad_token", "unk_token", "bos_token"}) {
        const json::Value* v = tc->find(key);
        if (v == nullptr || !v->is_string()) continue;
        for (std::string& pc : pieces) {
          if (pc == v->as_string()) pc.clear();
        }
      }
    }
  }
  if (blank >= 0 && blank < vocab) pieces[static_cast<size_t>(blank)].clear();

  mel_filters = slaney_mel_filters(n_mels, kNfft / 2 + 1, kSampleRate);
  window.assign(kNfft, 0.0f);
  const int left = (kNfft - kWin) / 2;
  for (int i = 0; i < kWin; ++i) {
    window[static_cast<size_t>(left + i)] = static_cast<float>(0.5 - 0.5 * std::cos(2 * kPi * i / (kWin - 1)));
  }
  LOG_INFO("Parakeet TDT: {} Conformer layers, width {}, {} heads; decoder {} x LSTM {}; vocab {}, durations {}; "
           "f32 weights ({} MiB), {} threads",
           layers, d, heads, dec_layers, dh, vocab, durations.size(), weight_bytes >> 20, threads);
  return Status::Ok();
}

std::vector<float> ParakeetModel::Impl::features(std::span<const float> pcm, int& frames) {
  const auto n = static_cast<int64_t>(pcm.size());
  // Pre-emphasis, then the STFT of the zero-padded signal (center = True).
  std::vector<float> x(static_cast<size_t>(n + kNfft), 0.0f);
  for (int64_t i = 0; i < n; ++i) x[static_cast<size_t>(i + kNfft / 2)] = i == 0 ? pcm[0] : pcm[static_cast<size_t>(i)] - 0.97f * pcm[static_cast<size_t>(i - 1)];
  frames = static_cast<int>(n / kHop);  // the frames transformers keeps (its last frame is masked)
  const int n_freq = kNfft / 2 + 1;
  std::vector<float> feat(static_cast<size_t>(frames) * n_mels);
  pool->parallel_for(static_cast<size_t>(frames), 16, [&](size_t f0, size_t f1) {
    std::vector<std::complex<double>> buf(kNfft);
    std::vector<float> power(static_cast<size_t>(n_freq));
    for (size_t f = f0; f < f1; ++f) {
      const float* s = x.data() + f * kHop;
      for (int i = 0; i < kNfft; ++i) buf[static_cast<size_t>(i)] = static_cast<double>(s[i] * window[static_cast<size_t>(i)]);
      fft512(buf.data());
      for (int k = 0; k < n_freq; ++k) power[static_cast<size_t>(k)] = static_cast<float>(std::norm(buf[static_cast<size_t>(k)]));
      for (int m = 0; m < n_mels; ++m) {
        const float* fl = mel_filters.data() + static_cast<size_t>(m) * n_freq;
        float acc = 0;
        for (int k = 0; k < n_freq; ++k) acc += fl[k] * power[static_cast<size_t>(k)];
        feat[f * static_cast<size_t>(n_mels) + static_cast<size_t>(m)] = std::log(acc + kLogGuard);
      }
    }
  });
  // Per-bin normalization over the frames (unbiased variance).
  for (int m = 0; m < n_mels; ++m) {
    double mean = 0, var = 0;
    for (int f = 0; f < frames; ++f) mean += feat[static_cast<size_t>(f) * n_mels + m];
    mean /= frames;
    for (int f = 0; f < frames; ++f) var += std::pow(feat[static_cast<size_t>(f) * n_mels + m] - mean, 2);
    const double sd = std::sqrt(var / std::max(frames - 1, 1));
    for (int f = 0; f < frames; ++f) {
      float& v = feat[static_cast<size_t>(f) * n_mels + m];
      v = static_cast<float>((v - mean) / (sd + kNormEps));
    }
  }
  return feat;
}

void ParakeetModel::Impl::attention(const Block& B, const float* x, int64_t T, const std::vector<float>& pos_emb, float* out) {
  const int64_t hd = d / heads, P = 2 * T - 1;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  std::vector<float> q(static_cast<size_t>(T * d)), k(q.size()), v(q.size()), rk(static_cast<size_t>(P * d)), o(q.size());
  B.q.apply(x, T, q.data(), *dev, *pool);
  B.k.apply(x, T, k.data(), *dev, *pool);
  B.v.apply(x, T, v.data(), *dev, *pool);
  B.relk.apply(pos_emb.data(), P, rk.data(), *dev, *pool);
  std::vector<float> qu(static_cast<size_t>(T * hd)), qv(qu.size()), kh(qu.size()), vt(qu.size()), rh(static_cast<size_t>(P * hd)),
      oh(qu.size());
  std::vector<float> ac(static_cast<size_t>(T * T)), bd(static_cast<size_t>(T * P));
  for (int h = 0; h < heads; ++h) {
    pool->parallel_for(static_cast<size_t>(std::max(T, P)), 64, [&](size_t r0, size_t r1) {
      for (auto r = static_cast<int64_t>(r0); r < static_cast<int64_t>(r1); ++r) {
        for (int64_t c = 0; c < hd; ++c) {
          if (r < T) {
            const size_t src = static_cast<size_t>(r * d + h * hd + c);
            qu[static_cast<size_t>(r * hd + c)] = q[src] + B.bias_u[static_cast<size_t>(h * hd + c)];
            qv[static_cast<size_t>(r * hd + c)] = q[src] + B.bias_v[static_cast<size_t>(h * hd + c)];
            kh[static_cast<size_t>(r * hd + c)] = k[src];
            vt[static_cast<size_t>(c * T + r)] = v[src];
          }
          rh[static_cast<size_t>(r * hd + c)] = rk[static_cast<size_t>(r * d + h * hd + c)];
        }
      }
    });
    gemm_f32(qu.data(), kh.data(), ac.data(), T, T, hd, *dev, *pool);
    gemm_f32(qv.data(), rh.data(), bd.data(), T, P, hd, *dev, *pool);
    // Query i, key j: relative position i - j sits at row T - 1 - (i - j) of the position table.
    pool->parallel_for(static_cast<size_t>(T), 8, [&](size_t r0, size_t r1) {
      for (auto i = static_cast<int64_t>(r0); i < static_cast<int64_t>(r1); ++i) {
        float* row = ac.data() + i * T;
        const float* brow = bd.data() + i * P + (T - 1 - i);
        float mx = -INFINITY;
        for (int64_t j = 0; j < T; ++j) {
          row[j] = (row[j] + brow[j]) * scale;
          mx = std::max(mx, row[j]);
        }
        float sum = 0;
        for (int64_t j = 0; j < T; ++j) sum += (row[j] = std::exp(row[j] - mx));
        const float inv = 1.0f / sum;
        for (int64_t j = 0; j < T; ++j) row[j] *= inv;
      }
    });
    gemm_f32(ac.data(), vt.data(), oh.data(), T, hd, T, *dev, *pool);
    pool->parallel_for(static_cast<size_t>(T), 64, [&](size_t r0, size_t r1) {
      for (auto r = static_cast<int64_t>(r0); r < static_cast<int64_t>(r1); ++r) {
        std::memcpy(o.data() + r * d + h * hd, oh.data() + r * hd, static_cast<size_t>(hd) * sizeof(float));
      }
    });
  }
  B.o.apply(o.data(), T, out, *dev, *pool);
}

void ParakeetModel::Impl::encode(std::vector<float> feat, int frames, std::vector<float>& out, int& t_out) {
  // Subsampling, channels last: [time][freq][channel].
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
          dst[c] = std::max(acc, 0.0f);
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
    for (float& v : a) v = std::max(v, 0.0f);
    H = H2;
    W = W2;
  }
  // [time][channel * freq] (PyTorch's transpose(1, 2) of [ch][time][freq]), then the linear.
  const int64_t T = H, flat = static_cast<int64_t>(sub_ch) * W;
  std::vector<float> fl(static_cast<size_t>(T * flat));
  for (int64_t t = 0; t < T; ++t) {
    for (int w = 0; w < W; ++w) {
      for (int c = 0; c < sub_ch; ++c) fl[static_cast<size_t>(t * flat + c * W + w)] = a[(static_cast<size_t>(t) * W + w) * sub_ch + c];
    }
  }
  std::vector<float> x(static_cast<size_t>(T * d));
  sub_linear.apply(fl.data(), T, x.data(), *dev, *pool);

  // Relative positions T - 1 ... -(T - 1): [sin, cos] interleaved per frequency (float, as transformers).
  const int64_t P = 2 * T - 1;
  std::vector<float> pos(static_cast<size_t>(P * d));
  for (int64_t p = 0; p < P; ++p) {
    const auto val = static_cast<float>(T - 1 - p);
    for (int i = 0; i < d / 2; ++i) {
      const float inv_freq = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(d));
      const float f = val * inv_freq;
      pos[static_cast<size_t>(p * d + 2 * i)] = std::sin(f);
      pos[static_cast<size_t>(p * d + 2 * i + 1)] = std::cos(f);
    }
  }

  std::vector<float> h(x.size()), y(x.size()), big(static_cast<size_t>(T * std::max(ff, 2 * d))), g(x.size());
  const int pad = (kernel - 1) / 2;
  for (const Block& B : blocks) {
    // Half-step feed-forward.
    layer_norm(x.data(), T, B.ln_ff1_w, B.ln_ff1_b, h.data());
    B.ff1_1.apply(h.data(), T, big.data(), *dev, *pool);
    for (int64_t i = 0; i < T * ff; ++i) big[static_cast<size_t>(i)] = silu(big[static_cast<size_t>(i)]);
    B.ff1_2.apply(big.data(), T, y.data(), *dev, *pool);
    for (size_t i = 0; i < x.size(); ++i) x[i] += 0.5f * y[i];
    // Relative-position self-attention.
    layer_norm(x.data(), T, B.ln_att_w, B.ln_att_b, h.data());
    attention(B, h.data(), T, pos, y.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    // Convolution module: pointwise, GLU, depthwise, batch norm, SiLU, pointwise.
    layer_norm(x.data(), T, B.ln_conv_w, B.ln_conv_b, h.data());
    B.pw1.apply(h.data(), T, big.data(), *dev, *pool);
    for (int64_t t = 0; t < T; ++t) {
      const float* r = big.data() + t * 2 * d;
      for (int c = 0; c < d; ++c) g[static_cast<size_t>(t * d + c)] = r[c] * sigmoid(r[d + c]);
    }
    pool->parallel_for(static_cast<size_t>(T), 16, [&](size_t t0, size_t t1) {
      for (auto t = static_cast<int64_t>(t0); t < static_cast<int64_t>(t1); ++t) {
        float* dst = h.data() + t * d;
        for (int c = 0; c < d; ++c) dst[c] = B.dw_b.empty() ? 0.0f : B.dw_b[static_cast<size_t>(c)];
        for (int kk = 0; kk < kernel; ++kk) {
          const int64_t s = t + kk - pad;
          if (s < 0 || s >= T) continue;
          const float* src = g.data() + s * d;
          for (int c = 0; c < d; ++c) dst[c] += B.dw[static_cast<size_t>(c * kernel + kk)] * src[c];
        }
        for (int c = 0; c < d; ++c) dst[c] = silu(dst[c] * B.bn_scale[static_cast<size_t>(c)] + B.bn_shift[static_cast<size_t>(c)]);
      }
    });
    B.pw2.apply(h.data(), T, y.data(), *dev, *pool);
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    // Half-step feed-forward, then the block's norm.
    layer_norm(x.data(), T, B.ln_ff2_w, B.ln_ff2_b, h.data());
    B.ff2_1.apply(h.data(), T, big.data(), *dev, *pool);
    for (int64_t i = 0; i < T * ff; ++i) big[static_cast<size_t>(i)] = silu(big[static_cast<size_t>(i)]);
    B.ff2_2.apply(big.data(), T, y.data(), *dev, *pool);
    for (size_t i = 0; i < x.size(); ++i) x[i] += 0.5f * y[i];
    layer_norm(x.data(), T, B.ln_out_w, B.ln_out_b, h.data());
    x.swap(h);
  }
  out = std::move(x);
  t_out = static_cast<int>(T);
}

Result<Transcript> ParakeetModel::Impl::transcribe(std::span<const float> pcm) {
  Transcript tr;
  tr.audio_seconds = static_cast<double>(pcm.size()) / kSampleRate;
  if (tr.audio_seconds > kMaxSeconds) {
    return InvalidArgument("Parakeet encodes a recording at once; split audio longer than 24 minutes");
  }
  auto t0 = std::chrono::steady_clock::now();
  int frames = 0;
  std::vector<float> feat = features(pcm, frames);
  tr.mel_ms = ms_since(t0);
  if (frames < 2) return InvalidArgument("audio is too short (under 20 ms)");
  t0 = std::chrono::steady_clock::now();
  std::vector<float> enc;
  int T = 0;
  encode(std::move(feat), frames, enc, T);
  std::vector<float> encp(static_cast<size_t>(T) * dh);
  enc_proj.apply(enc.data(), T, encp.data(), *dev, *pool);
  tr.encode_ms = ms_since(t0);

  // Greedy TDT (transformers' ParakeetTDTGenerationMixin): per step the best
  // token and the best duration; the prediction network advances on tokens.
  t0 = std::chrono::steady_clock::now();
  std::vector<float> hs(static_cast<size_t>(dec_layers) * dh, 0.0f), cs(hs.size(), 0.0f);
  std::vector<float> gates(static_cast<size_t>(4 * dh)), gates2(gates.size()), dec_out(static_cast<size_t>(dh)),
      joint(static_cast<size_t>(dh)), logits(static_cast<size_t>(head.n())), xin(static_cast<size_t>(dh));
  auto predict = [&](int32_t tok) {
    std::memcpy(xin.data(), embed.data() + static_cast<size_t>(tok) * dh, static_cast<size_t>(dh) * sizeof(float));
    for (int l = 0; l < dec_layers; ++l) {
      float* hl = hs.data() + static_cast<size_t>(l) * dh;
      float* cl = cs.data() + static_cast<size_t>(l) * dh;
      lstm_ih[static_cast<size_t>(l)].apply(xin.data(), 1, gates.data(), *dev, *pool);
      lstm_hh[static_cast<size_t>(l)].apply(hl, 1, gates2.data(), *dev, *pool);
      for (int i = 0; i < dh; ++i) {
        const float ig = sigmoid(gates[static_cast<size_t>(i)] + gates2[static_cast<size_t>(i)]);
        const float fg = sigmoid(gates[static_cast<size_t>(dh + i)] + gates2[static_cast<size_t>(dh + i)]);
        const float gg = std::tanh(gates[static_cast<size_t>(2 * dh + i)] + gates2[static_cast<size_t>(2 * dh + i)]);
        const float og = sigmoid(gates[static_cast<size_t>(3 * dh + i)] + gates2[static_cast<size_t>(3 * dh + i)]);
        cl[i] = fg * cl[i] + ig * gg;
        hl[i] = og * std::tanh(cl[i]);
      }
      std::memcpy(xin.data(), hl, static_cast<size_t>(dh) * sizeof(float));
    }
    dec_proj.apply(xin.data(), 1, dec_out.data(), *dev, *pool);
  };
  predict(blank);
  std::vector<int32_t> out;
  // transformers' max_length: max_symbols_per_step x the subsampled length of
  // all feature frames (its padded last frame included), less the start token.
  int64_t sub_len = frames + 1;
  for (int i = 0; i < 1 + static_cast<int>(dw_w.size()); ++i) sub_len = (sub_len - 1) / 2 + 1;
  const int64_t max_steps = 10 * sub_len - 1;
  int64_t frame = 0;
  for (int64_t step = 0; step < max_steps && frame < T; ++step) {
    const float* e = encp.data() + frame * dh;
    for (int i = 0; i < dh; ++i) joint[static_cast<size_t>(i)] = std::max(e[i] + dec_out[static_cast<size_t>(i)], 0.0f);
    head.apply(joint.data(), 1, logits.data(), *dev, *pool);
    const auto tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.begin() + vocab) - logits.begin());
    const auto di = std::max_element(logits.begin() + vocab, logits.end()) - (logits.begin() + vocab);
    int dur = durations[static_cast<size_t>(di)];
    if (tok == blank && dur == 0) dur = 1;
    if (tok == eos) break;
    if (tok != blank) {
      out.push_back(tok);
      predict(tok);
    }
    frame += dur;
  }
  tr.decode_ms = ms_since(t0);
  for (int32_t t : out) tr.text += pieces[static_cast<size_t>(t)];
  std::string text;
  for (size_t i = 0; i < tr.text.size(); ++i) {
    if (tr.text.compare(i, 3, "\xE2\x96\x81") == 0) {  // ▁
      text += ' ';
      i += 2;
    } else {
      text += tr.text[i];
    }
  }
  const size_t first = text.find_first_not_of(' ');
  tr.text = first == std::string::npos ? "" : text.substr(first);
  while (!tr.text.empty() && tr.text.back() == ' ') tr.text.pop_back();
  tr.tokens = static_cast<int32_t>(out.size());
  tr.language = "auto";
  if (!tr.text.empty()) tr.segments.push_back({0.0, tr.audio_seconds, tr.text});
  return tr;
}

ParakeetModel::ParakeetModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ParakeetModel::~ParakeetModel() = default;

Result<std::unique_ptr<ParakeetModel>> ParakeetModel::load(const std::string& path, int threads) {
  auto impl = std::make_unique<Impl>();
  ENGINE_RETURN_IF_ERROR(impl->load(path, threads));
  return std::unique_ptr<ParakeetModel>(new ParakeetModel(std::move(impl)));
}

Result<Transcript> ParakeetModel::transcribe(std::span<const float> pcm16k, const TranscribeOptions& opts) {
  if (opts.translate) return InvalidArgument("Parakeet transcribes only (no translation)");
  std::lock_guard<std::mutex> lock(mu_);
  return impl_->transcribe(pcm16k);
}

int64_t ParakeetModel::weight_bytes() const { return impl_->weight_bytes; }

std::vector<float> ParakeetModel::features(std::span<const float> pcm16k, int* frames) {
  std::lock_guard<std::mutex> lock(mu_);
  int f = 0;
  std::vector<float> out = impl_->features(pcm16k, f);
  if (frames != nullptr) *frames = f;
  return out;
}

Result<std::vector<float>> ParakeetModel::encode(std::span<const float> features, int frames) {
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
