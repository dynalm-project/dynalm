#include "audio/kokoro.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <random>

#include "api/json.h"
#include "audio/f32_gemm.h"
#include "audio/g2p_en.h"
#include "audio/qwen3_tts.h"
#include "audio/speech_model.h"
#include "dynacore/device/device_registry.h"
#include "loader/torch/torch_file.h"
#include "logging/log.h"

namespace dynalm::audio {
namespace {

namespace fs = std::filesystem;

constexpr int kKokoroRate = 24000;
constexpr double kPi = 3.14159265358979323846;
constexpr int kHarmonics = 9;          // the fundamental and 8 overtones
constexpr float kSineAmp = 0.1f, kNoiseStd = 0.003f, kVoicedThreshold = 10.0f;
constexpr int64_t kTile = 2048;        // im2col rows per GEMM call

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

float leaky(float x, float slope) { return x >= 0 ? x : x * slope; }

// sin(x) for |x| < 125: reduction by pi in three parts and Sleef's xsinf_u35
// polynomial (3.5 ulp), written so the compiler vectorizes the Snake loop.
inline float sin_small(float d) {
  const float q = std::nearbyint(d * 0.318309886183790671537767526745f);
  d = q * -3.1414794921875f + d;
  d = q * -0.00011315941810607910156f + d;
  d = q * -1.9841872589410058936e-09f + d;
  const float s = d * d;
  float u = 2.6083159809786593541503e-06f;
  u = u * s - 0.0001981069071916863322258f;
  u = u * s + 0.00833307858556509017944336f;
  u = u * s - 0.166666597127914428710938f;
  const float r = s * (u * d) + d;
  return (static_cast<int>(q) & 1) ? -r : r;
}
float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Decodes one UTF-8 code point at s[i], advancing i. Invalid bytes become U+FFFD.
char32_t next_cp(std::string_view s, size_t& i) {
  const auto c = static_cast<unsigned char>(s[i]);
  int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
  if (len == 0 || i + static_cast<size_t>(len) > s.size()) {
    ++i;
    return 0xFFFD;
  }
  char32_t cp = len == 1 ? c : c & (0x7F >> len);
  for (int k = 1; k < len; ++k) cp = cp << 6 | (static_cast<unsigned char>(s[i + static_cast<size_t>(k)]) & 0x3F);
  i += static_cast<size_t>(len);
  return cp;
}

}  // namespace

bool is_kokoro_path(const std::string& path) {
  std::error_code ec;
  const fs::path dir = folder_of(path);
  if (!fs::exists(dir / "config.json", ec)) return false;
  auto text = read_text(dir / "config.json");
  if (!text.ok()) return false;
  auto cfg = json::parse(*text);
  return cfg.ok() && cfg->is_object() && cfg->find("istftnet") != nullptr && cfg->find("plbert") != nullptr;
}

struct KokoroModel::Impl {
  // ---- building blocks (activations are time-major: [T][C]) --------------

  struct Conv {  // Conv1d, groups 1
    int cin = 0, cout = 0, k = 1, stride = 1, pad = 0, dil = 1;
    F32Weight w;  // [cout][k * cin], columns k-major
    int64_t out_len(int64_t t) const { return (t + 2 * pad - dil * (k - 1) - 1) / stride + 1; }
  };
  struct ConvT {  // ConvTranspose1d, groups 1
    int cin = 0, cout = 0, k = 1, stride = 1, pad = 0;
    F32Weight w;  // [k * cout][cin], rows k-major
  };
  struct DepthConvT {  // ConvTranspose1d(c, c, 3, stride 2, groups c, padding 1, output_padding 1)
    int c = 0;
    std::vector<float> w, b;  // [c][3], [c]
  };
  struct Linear {
    F32Weight w;
  };
  struct AdaIN {  // InstanceNorm1d (affine) then (1 + gamma) x + beta from the style
    int c = 0;
    std::vector<float> norm_w, norm_b;
    std::vector<float> fc_w, fc_b;  // [2c][style], [2c]
  };
  struct AdainResBlk {  // StyleTTS 2 AdainResBlk1d
    int din = 0, dout = 0;
    bool upsample = false, learned_sc = false;
    AdaIN norm1, norm2;
    Conv conv1, conv2, conv1x1;
    DepthConvT pool;
  };
  struct AdaINRes1 {  // iSTFTNet AdaINResBlock1: three dilated pairs with Snake
    int c = 0;
    Conv convs1[3], convs2[3];
    AdaIN adain1[3], adain2[3];
    std::vector<float> alpha1[3], alpha2[3];
  };
  struct Lstm {  // bidirectional, one layer
    int in = 0, h = 0;
    F32Weight ih;                       // [8h][in]: forward gates then backward gates, with b_ih + b_hh
    std::vector<float> hh_f, hh_b;      // [4h][h]
  };
  struct AdaLN {  // AdaLayerNorm over channels
    int c = 0;
    std::vector<float> fc_w, fc_b;
  };

  // ---- sizes -------------------------------------------------------------
  int n_token = 0, hidden = 512, style_dim = 128, n_layer = 3, max_dur = 50;
  int bert_hidden = 768, bert_heads = 12, bert_ff = 2048, bert_layers = 12, bert_emb = 128, bert_pos = 512;
  int ups_init = 512, n_fft = 20, hop = 5;
  std::vector<int> ups_rates, ups_kernels, rb_kernels;
  std::vector<std::vector<int>> rb_dil;
  std::map<char32_t, int32_t> vocab;

  // ---- weights -----------------------------------------------------------
  // ALBERT.
  std::vector<float> word_emb, pos_emb, type_emb, emb_ln_w, emb_ln_b;
  Linear emb_map, q, k, v, dense, ffn, ffn_out, bert_encoder;
  std::vector<float> att_ln_w, att_ln_b, full_ln_w, full_ln_b;
  // Prosody predictor.
  std::vector<Lstm> dur_lstms;
  std::vector<AdaLN> dur_norms;
  Lstm pred_lstm, shared_lstm;
  Linear dur_proj;
  AdainResBlk f0_blocks[3], n_blocks[3];
  Conv f0_proj, n_proj;
  // Text encoder.
  std::vector<float> te_emb;
  Conv te_cnn[3];
  std::vector<float> te_ln_w[3], te_ln_b[3];
  Lstm te_lstm;
  // Decoder.
  AdainResBlk dec_encode, dec_decode[4];
  Conv f0_conv, n_conv, asr_res;
  // Generator.
  std::vector<float> src_w, src_b;  // l_linear [1][9], [1]
  std::vector<ConvT> ups;
  std::vector<AdaINRes1> resblocks, noise_res;
  std::vector<Conv> noise_convs;
  Conv conv_post;
  std::vector<float> window;  // periodic Hann, n_fft

  std::map<std::string, fs::path> voice_files;
  std::map<std::string, std::vector<float>> voice_cache;  // [rows][256]
  std::unique_ptr<G2pEn> g2p;
  int64_t weight_bytes = 0;

  std::unique_ptr<ThreadPool> pool;
  std::unique_ptr<Device> dev;
  TorchFile ckpt;

  Status load(const std::string& path, int threads);

  // ---- weight access ------------------------------------------------------
  Result<const TorchTensor*> tensor(const std::string& name, std::vector<int64_t> shape) {
    auto it = ckpt.tensors.find(name);
    if (it == ckpt.tensors.end()) return Corrupt("kokoro: missing tensor " + name);
    if (it->second.shape != shape) {
      std::string want, got;
      for (int64_t d : shape) want += std::to_string(d) + ",";
      for (int64_t d : it->second.shape) got += std::to_string(d) + ",";
      return Corrupt("kokoro: " + name + " has shape [" + got + "], expected [" + want + "]");
    }
    weight_bytes += it->second.numel() * 4;
    return &it->second;
  }
  Status vec(const std::string& name, std::vector<int64_t> shape, std::vector<float>& out) {
    ENGINE_ASSIGN_OR_RETURN(const TorchTensor* t, tensor(name, std::move(shape)));
    out.assign(t->data, t->data + t->numel());
    return Status::Ok();
  }
  bool has(const std::string& name) const { return ckpt.tensors.count(name) != 0; }
  // A weight, or its weight_norm form (weight_g, weight_v: w = g v / |v| over all dims but 0).
  Status weight(const std::string& name, std::vector<int64_t> shape, std::vector<float>& out) {
    if (has(name + ".weight")) return vec(name + ".weight", shape, out);
    std::vector<int64_t> gshape(shape.size(), 1);
    gshape[0] = shape[0];
    std::vector<float> g;
    ENGINE_RETURN_IF_ERROR(vec(name + ".weight_g", gshape, g));
    ENGINE_RETURN_IF_ERROR(vec(name + ".weight_v", shape, out));
    const size_t per = out.size() / static_cast<size_t>(shape[0]);
    for (int64_t o = 0; o < shape[0]; ++o) {
      float* r = out.data() + static_cast<size_t>(o) * per;
      double ss = 0;
      for (size_t i = 0; i < per; ++i) ss += static_cast<double>(r[i]) * r[i];
      const float scale = g[static_cast<size_t>(o)] / static_cast<float>(std::sqrt(ss));
      for (size_t i = 0; i < per; ++i) r[i] *= scale;
    }
    return Status::Ok();
  }
  Status linear(const std::string& name, int64_t n, int64_t kk, Linear& out, bool bias = true) {
    std::vector<float> w, b;
    ENGINE_RETURN_IF_ERROR(weight(name, {n, kk}, w));
    if (bias) ENGINE_RETURN_IF_ERROR(vec(name + ".bias", {n}, b));
    out.w = F32Weight(w, n, kk, b, *pool);
    return Status::Ok();
  }
  Status conv(const std::string& name, int cin, int cout, int kk, int stride, int pad, int dil, Conv& out,
              bool bias = true) {
    out.cin = cin, out.cout = cout, out.k = kk, out.stride = stride, out.pad = pad, out.dil = dil;
    std::vector<float> w, b, wk(static_cast<size_t>(cout) * kk * cin);
    ENGINE_RETURN_IF_ERROR(weight(name, {cout, cin, kk}, w));
    if (bias) ENGINE_RETURN_IF_ERROR(vec(name + ".bias", {cout}, b));
    for (int o = 0; o < cout; ++o) {
      for (int c = 0; c < cin; ++c) {
        for (int j = 0; j < kk; ++j) {
          wk[(static_cast<size_t>(o) * kk + j) * cin + c] = w[(static_cast<size_t>(o) * cin + c) * kk + j];
        }
      }
    }
    out.w = F32Weight(wk, cout, static_cast<int64_t>(kk) * cin, b, *pool);
    return Status::Ok();
  }
  Status convt(const std::string& name, int cin, int cout, int kk, int stride, int pad, ConvT& out) {
    out.cin = cin, out.cout = cout, out.k = kk, out.stride = stride, out.pad = pad;
    std::vector<float> w, b, wt(static_cast<size_t>(kk) * cout * cin);
    ENGINE_RETURN_IF_ERROR(weight(name, {cin, cout, kk}, w));
    ENGINE_RETURN_IF_ERROR(vec(name + ".bias", {cout}, b));
    for (int c = 0; c < cin; ++c) {
      for (int o = 0; o < cout; ++o) {
        for (int j = 0; j < kk; ++j) {
          wt[(static_cast<size_t>(j) * cout + o) * cin + c] = w[(static_cast<size_t>(c) * cout + o) * kk + j];
        }
      }
    }
    out.w = F32Weight(wt, static_cast<int64_t>(kk) * cout, cin, {}, *pool);
    convt_bias[&out] = std::move(b);
    return Status::Ok();
  }
  std::map<const ConvT*, std::vector<float>> convt_bias;
  Status adain(const std::string& name, int c, AdaIN& out) {
    out.c = c;
    if (has(name + ".norm.weight")) {
      ENGINE_RETURN_IF_ERROR(vec(name + ".norm.weight", {c}, out.norm_w));
      ENGINE_RETURN_IF_ERROR(vec(name + ".norm.bias", {c}, out.norm_b));
    } else {
      out.norm_w.assign(static_cast<size_t>(c), 1.0f);
      out.norm_b.assign(static_cast<size_t>(c), 0.0f);
    }
    ENGINE_RETURN_IF_ERROR(vec(name + ".fc.weight", {2 * c, style_dim}, out.fc_w));
    return vec(name + ".fc.bias", {2 * c}, out.fc_b);
  }
  Status adain_resblk(const std::string& name, int din, int dout, bool upsample, AdainResBlk& out) {
    out.din = din, out.dout = dout, out.upsample = upsample, out.learned_sc = din != dout;
    ENGINE_RETURN_IF_ERROR(conv(name + ".conv1", din, dout, 3, 1, 1, 1, out.conv1));
    ENGINE_RETURN_IF_ERROR(conv(name + ".conv2", dout, dout, 3, 1, 1, 1, out.conv2));
    ENGINE_RETURN_IF_ERROR(adain(name + ".norm1", din, out.norm1));
    ENGINE_RETURN_IF_ERROR(adain(name + ".norm2", dout, out.norm2));
    if (out.learned_sc) ENGINE_RETURN_IF_ERROR(conv(name + ".conv1x1", din, dout, 1, 1, 0, 1, out.conv1x1, false));
    if (upsample) {
      out.pool.c = din;
      ENGINE_RETURN_IF_ERROR(weight(name + ".pool", {din, 1, 3}, out.pool.w));
      ENGINE_RETURN_IF_ERROR(vec(name + ".pool.bias", {din}, out.pool.b));
    }
    return Status::Ok();
  }
  Status adain_res1(const std::string& name, int c, int kk, const std::vector<int>& dil, AdaINRes1& out) {
    out.c = c;
    for (int i = 0; i < 3; ++i) {
      const std::string s = std::to_string(i);
      ENGINE_RETURN_IF_ERROR(conv(name + ".convs1." + s, c, c, kk, 1, dil[static_cast<size_t>(i)] * (kk - 1) / 2,
                                  dil[static_cast<size_t>(i)], out.convs1[i]));
      ENGINE_RETURN_IF_ERROR(conv(name + ".convs2." + s, c, c, kk, 1, (kk - 1) / 2, 1, out.convs2[i]));
      ENGINE_RETURN_IF_ERROR(adain(name + ".adain1." + s, c, out.adain1[i]));
      ENGINE_RETURN_IF_ERROR(adain(name + ".adain2." + s, c, out.adain2[i]));
      ENGINE_RETURN_IF_ERROR(vec(name + ".alpha1." + s, {1, c, 1}, out.alpha1[i]));
      ENGINE_RETURN_IF_ERROR(vec(name + ".alpha2." + s, {1, c, 1}, out.alpha2[i]));
    }
    return Status::Ok();
  }
  Status lstm(const std::string& name, int in, int h, Lstm& out) {
    out.in = in, out.h = h;
    std::vector<float> wf, wb, bf1, bf2, bb1, bb2;
    ENGINE_RETURN_IF_ERROR(vec(name + ".weight_ih_l0", {4 * h, in}, wf));
    ENGINE_RETURN_IF_ERROR(vec(name + ".weight_ih_l0_reverse", {4 * h, in}, wb));
    ENGINE_RETURN_IF_ERROR(vec(name + ".weight_hh_l0", {4 * h, h}, out.hh_f));
    ENGINE_RETURN_IF_ERROR(vec(name + ".weight_hh_l0_reverse", {4 * h, h}, out.hh_b));
    ENGINE_RETURN_IF_ERROR(vec(name + ".bias_ih_l0", {4 * h}, bf1));
    ENGINE_RETURN_IF_ERROR(vec(name + ".bias_hh_l0", {4 * h}, bf2));
    ENGINE_RETURN_IF_ERROR(vec(name + ".bias_ih_l0_reverse", {4 * h}, bb1));
    ENGINE_RETURN_IF_ERROR(vec(name + ".bias_hh_l0_reverse", {4 * h}, bb2));
    std::vector<float> w(wf), b(static_cast<size_t>(8 * h));
    w.insert(w.end(), wb.begin(), wb.end());
    for (int i = 0; i < 4 * h; ++i) {
      b[static_cast<size_t>(i)] = bf1[static_cast<size_t>(i)] + bf2[static_cast<size_t>(i)];
      b[static_cast<size_t>(4 * h + i)] = bb1[static_cast<size_t>(i)] + bb2[static_cast<size_t>(i)];
    }
    out.ih = F32Weight(w, 8 * h, in, b, *pool);
    return Status::Ok();
  }

  // ---- ops ----------------------------------------------------------------
  void apply(const F32Weight& w, const float* x, int64_t m, float* y) { w.apply(x, m, y, *dev, *pool); }

  std::vector<float> run_conv(const Conv& c, const std::vector<float>& x, int64_t t, int64_t& t_out) {
    t_out = c.out_len(t);
    std::vector<float> y(static_cast<size_t>(t_out) * c.cout);
    if (c.k == 1 && c.stride == 1 && c.pad == 0) {
      apply(c.w, x.data(), t, y.data());
      return y;
    }
    const int64_t kc = static_cast<int64_t>(c.k) * c.cin;
    if (c.w.sme_panels()) {
      // im2col straight into k-major SME panels: panel[(j * cin + ch) * 32 + i].
      constexpr int64_t P = 32;
      auto fill = [&](int64_t pi, float* panel) {
        const int64_t rows = std::min(P, t_out - pi * P);
        for (int j = 0; j < c.k; ++j) {
          float* pj = panel + static_cast<int64_t>(j) * c.cin * P;
          // Channel blocks of 8, so the 8 panel lines being written stay in cache.
          for (int cb = 0; cb < c.cin; cb += 8) {
            const int nq = std::min(8, c.cin - cb);
            for (int64_t i = 0; i < P; ++i) {
              const int64_t src = (pi * P + i) * c.stride - c.pad + static_cast<int64_t>(j) * c.dil;
              float* p = pj + static_cast<int64_t>(cb) * P + i;
              if (i >= rows || src < 0 || src >= t) {
                for (int q = 0; q < nq; ++q) p[q * P] = 0.0f;
                continue;
              }
              const float* xr = x.data() + src * c.cin + cb;
              for (int q = 0; q < nq; ++q) p[q * P] = xr[q];
            }
          }
        }
      };
      c.w.apply_panels(t_out, fill, y.data(), *pool);
      return y;
    }
    std::vector<float> cols;
    for (int64_t t0 = 0; t0 < t_out; t0 += kTile) {
      const int64_t rows = std::min(kTile, t_out - t0);
      cols.assign(static_cast<size_t>(rows * kc), 0.0f);
      pool->parallel_for(static_cast<size_t>(rows), 16, [&](size_t r0, size_t r1) {
        for (auto r = static_cast<int64_t>(r0); r < static_cast<int64_t>(r1); ++r) {
          const int64_t base = (t0 + r) * c.stride - c.pad;
          float* dst = cols.data() + r * kc;
          for (int j = 0; j < c.k; ++j) {
            const int64_t src = base + static_cast<int64_t>(j) * c.dil;
            if (src >= 0 && src < t) std::memcpy(dst + j * c.cin, x.data() + src * c.cin, sizeof(float) * c.cin);
          }
        }
      });
      apply(c.w, cols.data(), rows, y.data() + t0 * c.cout);
    }
    return y;
  }

  std::vector<float> run_convt(const ConvT& c, const std::vector<float>& x, int64_t t, int64_t& t_out) {
    t_out = (t - 1) * c.stride - 2 * c.pad + c.k;
    const std::vector<float>& bias = convt_bias.at(&c);
    std::vector<float> y(static_cast<size_t>(t_out) * c.cout);
    for (int64_t i = 0; i < t_out; ++i) std::memcpy(y.data() + i * c.cout, bias.data(), sizeof(float) * c.cout);
    const int64_t kn = static_cast<int64_t>(c.k) * c.cout;
    std::vector<float> z;
    for (int64_t t0 = 0; t0 < t; t0 += kTile) {
      const int64_t rows = std::min(kTile, t - t0);
      z.resize(static_cast<size_t>(rows * kn));
      apply(c.w, x.data() + t0 * c.cin, rows, z.data());
      // Scatter: input step i, tap j lands at output i*stride - pad + j. Parallel
      // over output channels so no two threads write the same value.
      pool->parallel_for(static_cast<size_t>(c.cout), 16, [&](size_t o0, size_t o1) {
        for (int64_t r = 0; r < rows; ++r) {
          const int64_t base = (t0 + r) * c.stride - c.pad;
          for (int j = 0; j < c.k; ++j) {
            const int64_t dst = base + j;
            if (dst < 0 || dst >= t_out) continue;
            const float* zr = z.data() + r * kn + static_cast<int64_t>(j) * c.cout;
            float* yr = y.data() + dst * c.cout;
            for (size_t o = o0; o < o1; ++o) yr[o] += zr[o];
          }
        }
      });
    }
    return y;
  }

  // InstanceNorm over time per channel, then (1 + gamma) x + beta.
  void run_adain(const AdaIN& n, std::vector<float>& x, int64_t t, std::span<const float> s) {
    const int c = n.c;
    std::vector<float> h(static_cast<size_t>(2 * c));
    for (int i = 0; i < 2 * c; ++i) {
      double acc = n.fc_b[static_cast<size_t>(i)];
      const float* w = n.fc_w.data() + static_cast<size_t>(i) * style_dim;
      for (int j = 0; j < style_dim; ++j) acc += static_cast<double>(w[j]) * s[static_cast<size_t>(j)];
      h[static_cast<size_t>(i)] = static_cast<float>(acc);
    }
    // Blocks of channels, walked row by row (the rows are contiguous in memory).
    constexpr int kBlock = 16;
    const int blocks = (c + kBlock - 1) / kBlock;
    pool->parallel_for(static_cast<size_t>(blocks), 1, [&](size_t b0, size_t b1) {
      for (size_t blk = b0; blk < b1; ++blk) {
        const int c0 = static_cast<int>(blk) * kBlock, nc = std::min(kBlock, c - c0);
        double sum[kBlock] = {}, sq[kBlock] = {};
        for (int64_t i = 0; i < t; ++i) {
          const float* xr = x.data() + static_cast<size_t>(i) * c + c0;
          for (int j = 0; j < nc; ++j) sum[j] += xr[j];
        }
        float mean[kBlock], scale[kBlock], shift[kBlock];
        for (int j = 0; j < nc; ++j) mean[j] = static_cast<float>(sum[j] / static_cast<double>(t));
        for (int64_t i = 0; i < t; ++i) {
          const float* xr = x.data() + static_cast<size_t>(i) * c + c0;
          for (int j = 0; j < nc; ++j) {
            const double d = static_cast<double>(xr[j]) - mean[j];
            sq[j] += d * d;
          }
        }
        for (int j = 0; j < nc; ++j) {
          const size_t ch = static_cast<size_t>(c0 + j);
          const auto inv = static_cast<float>(1.0 / std::sqrt(sq[j] / static_cast<double>(t) + 1e-5));
          // g * ((v - m) * inv * nw + nb) + b  ==  v * scale + shift
          const float g = 1.0f + h[ch], b = h[static_cast<size_t>(c) + ch];
          scale[j] = g * inv * n.norm_w[ch];
          shift[j] = g * (n.norm_b[ch] - mean[j] * inv * n.norm_w[ch]) + b;
        }
        for (int64_t i = 0; i < t; ++i) {
          float* xr = x.data() + static_cast<size_t>(i) * c + c0;
          for (int j = 0; j < nc; ++j) xr[j] = xr[j] * scale[j] + shift[j];
        }
      }
    });
  }

  // LayerNorm over channels per step; with `style`, AdaLayerNorm (no affine, then (1 + gamma) x + beta).
  void layer_norm(std::vector<float>& x, int64_t t, int c, const float* w, const float* b, float eps) {
    pool->parallel_for(static_cast<size_t>(t), 16, [&](size_t r0, size_t r1) {
      for (size_t r = r0; r < r1; ++r) {
        float* xr = x.data() + r * static_cast<size_t>(c);
        double mean = 0, var = 0;
        for (int i = 0; i < c; ++i) mean += xr[i];
        mean /= c;
        for (int i = 0; i < c; ++i) var += (xr[i] - mean) * (xr[i] - mean);
        const auto inv = static_cast<float>(1.0 / std::sqrt(var / c + eps));
        const auto m = static_cast<float>(mean);
        for (int i = 0; i < c; ++i) xr[i] = (xr[i] - m) * inv * w[i] + b[i];
      }
    });
  }
  void run_adaln(const AdaLN& n, std::vector<float>& x, int64_t t, std::span<const float> s) {
    const int c = n.c;
    std::vector<float> h(static_cast<size_t>(2 * c));
    for (int i = 0; i < 2 * c; ++i) {
      double acc = n.fc_b[static_cast<size_t>(i)];
      const float* w = n.fc_w.data() + static_cast<size_t>(i) * style_dim;
      for (int j = 0; j < style_dim; ++j) acc += static_cast<double>(w[j]) * s[static_cast<size_t>(j)];
      h[static_cast<size_t>(i)] = static_cast<float>(acc);
    }
    std::vector<float> g(static_cast<size_t>(c)), b(static_cast<size_t>(c));
    for (int i = 0; i < c; ++i) g[static_cast<size_t>(i)] = 1.0f + h[static_cast<size_t>(i)], b[static_cast<size_t>(i)] = h[static_cast<size_t>(c + i)];
    layer_norm(x, t, c, g.data(), b.data(), 1e-5f);
  }

  // Bidirectional LSTM: [t][in] -> [t][2h] (forward then backward halves).
  std::vector<float> run_lstm(const Lstm& l, const std::vector<float>& x, int64_t t) {
    const int h = l.h;
    std::vector<float> pre(static_cast<size_t>(t) * 8 * h);
    apply(l.ih, x.data(), t, pre.data());
    std::vector<float> out(static_cast<size_t>(t) * 2 * h);
    pool->parallel_for(2, 1, [&](size_t d0, size_t d1) {
      for (size_t dir = d0; dir < d1; ++dir) {
        const std::vector<float>& hh = dir == 0 ? l.hh_f : l.hh_b;
        std::vector<float> hs(static_cast<size_t>(h), 0.0f), cs(static_cast<size_t>(h), 0.0f), g(static_cast<size_t>(4 * h));
        for (int64_t step = 0; step < t; ++step) {
          const int64_t i = dir == 0 ? step : t - 1 - step;
          const float* p = pre.data() + static_cast<size_t>(i) * 8 * h + dir * 4 * h;
          for (int r = 0; r < 4 * h; ++r) {
            const float* w = hh.data() + static_cast<size_t>(r) * h;
            float acc = 0;
            for (int j = 0; j < h; ++j) acc += w[j] * hs[static_cast<size_t>(j)];
            g[static_cast<size_t>(r)] = p[r] + acc;
          }
          for (int j = 0; j < h; ++j) {
            const float ig = sigmoidf(g[static_cast<size_t>(j)]), fg = sigmoidf(g[static_cast<size_t>(h + j)]);
            const float gg = std::tanh(g[static_cast<size_t>(2 * h + j)]), og = sigmoidf(g[static_cast<size_t>(3 * h + j)]);
            cs[static_cast<size_t>(j)] = fg * cs[static_cast<size_t>(j)] + ig * gg;
            hs[static_cast<size_t>(j)] = og * std::tanh(cs[static_cast<size_t>(j)]);
          }
          std::memcpy(out.data() + static_cast<size_t>(i) * 2 * h + dir * h, hs.data(), sizeof(float) * h);
        }
      }
    });
    return out;
  }

  std::vector<float> run_adain_resblk(const AdainResBlk& b, const std::vector<float>& x, int64_t t,
                                      std::span<const float> s, int64_t& t_out) {
    // Residual branch.
    std::vector<float> r = x;
    run_adain(b.norm1, r, t, s);
    for (float& z : r) z = leaky(z, 0.2f);
    int64_t tr = t;
    if (b.upsample) {  // depthwise transposed conv, stride 2, output 2t
      const int c = b.din;
      std::vector<float> u(static_cast<size_t>(2 * t) * c);
      for (int64_t i = 0; i < 2 * t; ++i) std::memcpy(u.data() + i * c, b.pool.b.data(), sizeof(float) * c);
      for (int64_t i = 0; i < t; ++i) {
        for (int j = 0; j < 3; ++j) {
          const int64_t o = i * 2 - 1 + j;
          if (o < 0 || o >= 2 * t) continue;
          float* ur = u.data() + o * c;
          const float* xr = r.data() + i * c;
          for (int ch = 0; ch < c; ++ch) ur[ch] += xr[ch] * b.pool.w[static_cast<size_t>(ch) * 3 + j];
        }
      }
      r = std::move(u);
      tr = 2 * t;
    }
    int64_t t1 = 0, t2 = 0;
    r = run_conv(b.conv1, r, tr, t1);
    run_adain(b.norm2, r, t1, s);
    for (float& z : r) z = leaky(z, 0.2f);
    r = run_conv(b.conv2, r, t1, t2);
    // Shortcut.
    std::vector<float> sc;
    if (b.upsample) {
      sc.resize(static_cast<size_t>(2 * t) * b.din);
      for (int64_t i = 0; i < 2 * t; ++i) std::memcpy(sc.data() + i * b.din, x.data() + (i / 2) * b.din, sizeof(float) * b.din);
    } else {
      sc = x;
    }
    if (b.learned_sc) {
      int64_t ts = 0;
      sc = run_conv(b.conv1x1, sc, b.upsample ? 2 * t : t, ts);
    }
    const float rs2 = 1.0f / std::sqrt(2.0f);
    for (size_t i = 0; i < r.size(); ++i) r[i] = (r[i] + sc[i]) * rs2;
    t_out = t2;
    return r;
  }

  std::vector<float> run_adain_res1(const AdaINRes1& b, std::vector<float> x, int64_t t, std::span<const float> s) {
    const int c = b.c;
    for (int i = 0; i < 3; ++i) {
      std::vector<float> xt = x;
      run_adain(b.adain1[i], xt, t, s);
      snake(xt, t, c, b.alpha1[i]);
      int64_t t1 = 0;
      xt = run_conv(b.convs1[i], xt, t, t1);
      run_adain(b.adain2[i], xt, t, s);
      snake(xt, t, c, b.alpha2[i]);
      xt = run_conv(b.convs2[i], xt, t, t1);
      for (size_t j = 0; j < x.size(); ++j) x[j] += xt[j];
    }
    return x;
  }
  void snake(std::vector<float>& x, int64_t t, int c, const std::vector<float>& a) {
    pool->parallel_for(static_cast<size_t>(t), 64, [&](size_t r0, size_t r1) {
      for (size_t r = r0; r < r1; ++r) {
        float* xr = x.data() + r * static_cast<size_t>(c);
        for (int ch = 0; ch < c; ++ch) {
          const float al = a[static_cast<size_t>(ch)];
          const float arg = al * xr[ch];
          const float sn = std::fabs(arg) < 125.0f ? sin_small(arg) : std::sin(arg);
          xr[ch] = xr[ch] + (1.0f / al) * (sn * sn);
        }
      }
    });
  }

  std::vector<float> albert(std::span<const int32_t> ids);
  Result<std::vector<float>> generate(std::span<const int32_t> ids, std::span<const float> style, float speed,
                                      bool noise, uint64_t seed, std::vector<int32_t>* durations);
  std::vector<float> generator(std::vector<float> x, int64_t t, std::span<const float> s, const std::vector<float>& f0,
                               bool noise, uint64_t seed);
  Result<std::vector<float>> voice_style(const std::string& voice, int64_t n);
};

Status KokoroModel::Impl::load(const std::string& path, int threads) {
  const fs::path dir = folder_of(path);
  ENGINE_ASSIGN_OR_RETURN(std::string cfg_text, read_text(dir / "config.json"));
  ENGINE_ASSIGN_OR_RETURN(json::Value cfg, json::parse(cfg_text));
  auto num = [](const json::Value* o, std::string_view key, int def) {
    const json::Value* v = o == nullptr ? nullptr : o->find(key);
    return v != nullptr && v->is_number() ? static_cast<int>(v->as_number()) : def;
  };
  auto ints = [](const json::Value* o, std::string_view key) {
    std::vector<int> out;
    const json::Value* v = o == nullptr ? nullptr : o->find(key);
    if (v != nullptr && v->is_array()) {
      for (const json::Value& e : v->as_array()) out.push_back(e.is_number() ? static_cast<int>(e.as_number()) : 0);
    }
    return out;
  };
  n_token = num(&cfg, "n_token", 0);
  hidden = num(&cfg, "hidden_dim", 0);
  style_dim = num(&cfg, "style_dim", 0);
  n_layer = num(&cfg, "n_layer", 0);
  max_dur = num(&cfg, "max_dur", 0);
  const int n_mels = num(&cfg, "n_mels", 80), te_kernel = num(&cfg, "text_encoder_kernel_size", 5);
  const json::Value* pb = cfg.find("plbert");
  bert_hidden = num(pb, "hidden_size", 0);
  bert_heads = num(pb, "num_attention_heads", 0);
  bert_ff = num(pb, "intermediate_size", 0);
  bert_layers = num(pb, "num_hidden_layers", 0);
  bert_pos = num(pb, "max_position_embeddings", 512);
  const json::Value* is = cfg.find("istftnet");
  ups_init = num(is, "upsample_initial_channel", 0);
  n_fft = num(is, "gen_istft_n_fft", 0);
  hop = num(is, "gen_istft_hop_size", 0);
  ups_rates = ints(is, "upsample_rates");
  ups_kernels = ints(is, "upsample_kernel_sizes");
  rb_kernels = ints(is, "resblock_kernel_sizes");
  if (const json::Value* d = is == nullptr ? nullptr : is->find("resblock_dilation_sizes"); d != nullptr && d->is_array()) {
    for (const json::Value& e : d->as_array()) {
      std::vector<int> row;
      if (e.is_array()) {
        for (const json::Value& x : e.as_array()) row.push_back(x.is_number() ? static_cast<int>(x.as_number()) : 0);
      }
      rb_dil.push_back(row);
    }
  }
  if (n_token <= 0 || hidden <= 0 || style_dim <= 0 || n_layer != 3 || max_dur <= 0 || bert_hidden <= 0 ||
      bert_heads <= 0 || bert_hidden % bert_heads != 0 || ups_init <= 0 || n_fft <= 0 || hop <= 0 ||
      ups_rates.size() != 2 || ups_kernels.size() != 2 || rb_kernels.size() != 3 || rb_dil.size() != 3 ||
      n_mels != 80 || te_kernel % 2 != 1) {
    return Unsupported("kokoro: config.json does not describe the Kokoro-82M layout");
  }
  for (const auto& d : rb_dil) {
    if (d.size() != 3) return Unsupported("kokoro: resblock dilations must have 3 entries");
  }
  if (const json::Value* voc = cfg.find("vocab"); voc != nullptr && voc->is_object()) {
    for (const auto& [key, val] : voc->as_object()) {
      size_t i = 0;
      const char32_t cp = key.empty() ? 0 : next_cp(key, i);
      if (i != key.size() || !val.is_number()) return Corrupt("kokoro: vocab keys must be single characters");
      vocab[cp] = static_cast<int32_t>(val.as_number());
    }
  }
  if (vocab.empty()) return Corrupt("kokoro: config.json has no vocab");

  fs::path ckpt_path;
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(dir, ec)) {
    if (e.path().extension() == ".pth") {
      if (!ckpt_path.empty()) return InvalidArgument("kokoro: more than one .pth checkpoint in " + dir.string());
      ckpt_path = e.path();
    }
  }
  if (ckpt_path.empty()) return NotFound("kokoro: no .pth checkpoint in " + dir.string());
  for (const auto& e : fs::directory_iterator(dir / "voices", ec)) {
    if (e.path().extension() == ".pt") voice_files[e.path().stem().string()] = e.path();
  }
  if (voice_files.empty()) return NotFound("kokoro: no voices/*.pt in " + dir.string());

  if (threads <= 0) threads = default_speech_threads();
  pool = std::make_unique<ThreadPool>(std::max(threads, 1));
  ENGINE_ASSIGN_OR_RETURN(dev, create_device(DeviceKind::kCpu, *pool));
  ENGINE_ASSIGN_OR_RETURN(ckpt, read_torch_file(ckpt_path.string()));

  // ALBERT ("bert.module.").
  const std::string bp = "bert.module.";
  ENGINE_RETURN_IF_ERROR(vec(bp + "embeddings.word_embeddings.weight", {n_token, bert_emb}, word_emb));
  ENGINE_RETURN_IF_ERROR(vec(bp + "embeddings.position_embeddings.weight", {bert_pos, bert_emb}, pos_emb));
  ENGINE_RETURN_IF_ERROR(vec(bp + "embeddings.token_type_embeddings.weight", {2, bert_emb}, type_emb));
  ENGINE_RETURN_IF_ERROR(vec(bp + "embeddings.LayerNorm.weight", {bert_emb}, emb_ln_w));
  ENGINE_RETURN_IF_ERROR(vec(bp + "embeddings.LayerNorm.bias", {bert_emb}, emb_ln_b));
  ENGINE_RETURN_IF_ERROR(linear(bp + "encoder.embedding_hidden_mapping_in", bert_hidden, bert_emb, emb_map));
  const std::string lp = bp + "encoder.albert_layer_groups.0.albert_layers.0.";
  ENGINE_RETURN_IF_ERROR(linear(lp + "attention.query", bert_hidden, bert_hidden, q));
  ENGINE_RETURN_IF_ERROR(linear(lp + "attention.key", bert_hidden, bert_hidden, k));
  ENGINE_RETURN_IF_ERROR(linear(lp + "attention.value", bert_hidden, bert_hidden, v));
  ENGINE_RETURN_IF_ERROR(linear(lp + "attention.dense", bert_hidden, bert_hidden, dense));
  ENGINE_RETURN_IF_ERROR(vec(lp + "attention.LayerNorm.weight", {bert_hidden}, att_ln_w));
  ENGINE_RETURN_IF_ERROR(vec(lp + "attention.LayerNorm.bias", {bert_hidden}, att_ln_b));
  ENGINE_RETURN_IF_ERROR(linear(lp + "ffn", bert_ff, bert_hidden, ffn));
  ENGINE_RETURN_IF_ERROR(linear(lp + "ffn_output", bert_hidden, bert_ff, ffn_out));
  ENGINE_RETURN_IF_ERROR(vec(lp + "full_layer_layer_norm.weight", {bert_hidden}, full_ln_w));
  ENGINE_RETURN_IF_ERROR(vec(lp + "full_layer_layer_norm.bias", {bert_hidden}, full_ln_b));
  ENGINE_RETURN_IF_ERROR(linear("bert_encoder.module", hidden, bert_hidden, bert_encoder));

  // Prosody predictor ("predictor.module.").
  const std::string pp = "predictor.module.";
  dur_lstms.resize(static_cast<size_t>(n_layer));
  dur_norms.resize(static_cast<size_t>(n_layer));
  for (int i = 0; i < n_layer; ++i) {
    ENGINE_RETURN_IF_ERROR(lstm(pp + "text_encoder.lstms." + std::to_string(2 * i), hidden + style_dim, hidden / 2,
                                dur_lstms[static_cast<size_t>(i)]));
    AdaLN& n = dur_norms[static_cast<size_t>(i)];
    n.c = hidden;
    const std::string np = pp + "text_encoder.lstms." + std::to_string(2 * i + 1) + ".fc";
    ENGINE_RETURN_IF_ERROR(vec(np + ".weight", {2 * hidden, style_dim}, n.fc_w));
    ENGINE_RETURN_IF_ERROR(vec(np + ".bias", {2 * hidden}, n.fc_b));
  }
  ENGINE_RETURN_IF_ERROR(lstm(pp + "lstm", hidden + style_dim, hidden / 2, pred_lstm));
  ENGINE_RETURN_IF_ERROR(linear(pp + "duration_proj.linear_layer", max_dur, hidden, dur_proj));
  ENGINE_RETURN_IF_ERROR(lstm(pp + "shared", hidden + style_dim, hidden / 2, shared_lstm));
  const int dims[3][2] = {{hidden, hidden}, {hidden, hidden / 2}, {hidden / 2, hidden / 2}};
  for (int i = 0; i < 3; ++i) {
    ENGINE_RETURN_IF_ERROR(adain_resblk(pp + "F0." + std::to_string(i), dims[i][0], dims[i][1], i == 1, f0_blocks[i]));
    ENGINE_RETURN_IF_ERROR(adain_resblk(pp + "N." + std::to_string(i), dims[i][0], dims[i][1], i == 1, n_blocks[i]));
  }
  ENGINE_RETURN_IF_ERROR(conv(pp + "F0_proj", hidden / 2, 1, 1, 1, 0, 1, f0_proj));
  ENGINE_RETURN_IF_ERROR(conv(pp + "N_proj", hidden / 2, 1, 1, 1, 0, 1, n_proj));

  // Text encoder ("text_encoder.module.").
  const std::string tp = "text_encoder.module.";
  ENGINE_RETURN_IF_ERROR(vec(tp + "embedding.weight", {n_token, hidden}, te_emb));
  for (int i = 0; i < 3; ++i) {
    const std::string cp = tp + "cnn." + std::to_string(i);
    ENGINE_RETURN_IF_ERROR(conv(cp + ".0", hidden, hidden, te_kernel, 1, (te_kernel - 1) / 2, 1, te_cnn[i]));
    ENGINE_RETURN_IF_ERROR(vec(cp + ".1.gamma", {hidden}, te_ln_w[i]));
    ENGINE_RETURN_IF_ERROR(vec(cp + ".1.beta", {hidden}, te_ln_b[i]));
  }
  ENGINE_RETURN_IF_ERROR(lstm(tp + "lstm", hidden, hidden / 2, te_lstm));

  // Decoder ("decoder.module.").
  const std::string dp = "decoder.module.";
  ENGINE_RETURN_IF_ERROR(adain_resblk(dp + "encode", hidden + 2, 1024, false, dec_encode));
  for (int i = 0; i < 4; ++i) {
    ENGINE_RETURN_IF_ERROR(adain_resblk(dp + "decode." + std::to_string(i), 1024 + 2 + 64, i == 3 ? ups_init : 1024,
                                        i == 3, dec_decode[i]));
  }
  ENGINE_RETURN_IF_ERROR(conv(dp + "F0_conv", 1, 1, 3, 2, 1, 1, f0_conv));
  ENGINE_RETURN_IF_ERROR(conv(dp + "N_conv", 1, 1, 3, 2, 1, 1, n_conv));
  ENGINE_RETURN_IF_ERROR(conv(dp + "asr_res.0", hidden, 64, 1, 1, 0, 1, asr_res));
  const std::string gp = dp + "generator.";
  ENGINE_RETURN_IF_ERROR(vec(gp + "m_source.l_linear.weight", {1, kHarmonics}, src_w));
  ENGINE_RETURN_IF_ERROR(vec(gp + "m_source.l_linear.bias", {1}, src_b));
  ups.resize(2);
  noise_convs.resize(2);
  noise_res.resize(2);
  resblocks.resize(6);
  for (int i = 0; i < 2; ++i) {
    const int cin = ups_init >> i, cout = ups_init >> (i + 1);
    const int u = ups_rates[static_cast<size_t>(i)], kk = ups_kernels[static_cast<size_t>(i)];
    ENGINE_RETURN_IF_ERROR(convt(gp + "ups." + std::to_string(i), cin, cout, kk, u, (kk - u) / 2, ups[static_cast<size_t>(i)]));
    for (int j = 0; j < 3; ++j) {
      ENGINE_RETURN_IF_ERROR(adain_res1(gp + "resblocks." + std::to_string(i * 3 + j), cout, rb_kernels[static_cast<size_t>(j)],
                                        rb_dil[static_cast<size_t>(j)], resblocks[static_cast<size_t>(i * 3 + j)]));
    }
    if (i == 0) {
      const int sf = ups_rates[1];
      ENGINE_RETURN_IF_ERROR(conv(gp + "noise_convs.0", n_fft + 2, cout, sf * 2, sf, (sf + 1) / 2, 1, noise_convs[0]));
      ENGINE_RETURN_IF_ERROR(adain_res1(gp + "noise_res.0", cout, 7, {1, 3, 5}, noise_res[0]));
    } else {
      ENGINE_RETURN_IF_ERROR(conv(gp + "noise_convs.1", n_fft + 2, cout, 1, 1, 0, 1, noise_convs[1]));
      ENGINE_RETURN_IF_ERROR(adain_res1(gp + "noise_res.1", cout, 11, {1, 3, 5}, noise_res[1]));
    }
  }
  ENGINE_RETURN_IF_ERROR(conv(gp + "conv_post", ups_init >> 2, n_fft + 2, 7, 1, 3, 1, conv_post));
  window.resize(static_cast<size_t>(n_fft));
  for (int i = 0; i < n_fft; ++i) window[static_cast<size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(2 * kPi * i / n_fft));

  // The weights are all copied into the prepared forms; the mapped checkpoint can go.
  ckpt = TorchFile{};

  auto g = G2pEn::load(dir.string());
  if (g.ok()) {
    g2p = std::make_unique<G2pEn>(std::move(*g));
  } else {
    LOG_INFO("Kokoro: no English lexicon ({}); text input needs phonemes", g.status().message());
  }
  LOG_INFO("Kokoro: {} voices, {:.0f} MB of fp32 weights, {} threads", voice_files.size(), weight_bytes / 1e6, threads);
  return Status::Ok();
}

std::vector<float> KokoroModel::Impl::albert(std::span<const int32_t> ids) {
  const auto t = static_cast<int64_t>(ids.size());
  const int e = bert_emb, hdim = bert_hidden, heads = bert_heads, hd = bert_hidden / bert_heads;
  std::vector<float> x(static_cast<size_t>(t) * e);
  for (int64_t i = 0; i < t; ++i) {
    for (int j = 0; j < e; ++j) {
      x[static_cast<size_t>(i * e + j)] = word_emb[static_cast<size_t>(ids[static_cast<size_t>(i)]) * e + j] +
                                          type_emb[static_cast<size_t>(j)] + pos_emb[static_cast<size_t>(i * e + j)];
    }
  }
  layer_norm(x, t, e, emb_ln_w.data(), emb_ln_b.data(), 1e-12f);
  std::vector<float> h(static_cast<size_t>(t) * hdim), qq(h.size()), kk(h.size()), vv(h.size()), ctx(h.size()),
      a(h.size()), f(static_cast<size_t>(t) * bert_ff);
  apply(emb_map.w, x.data(), t, h.data());
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  for (int layer = 0; layer < bert_layers; ++layer) {
    apply(q.w, h.data(), t, qq.data());
    apply(k.w, h.data(), t, kk.data());
    apply(v.w, h.data(), t, vv.data());
    pool->parallel_for(static_cast<size_t>(heads * t), 4, [&](size_t b0, size_t b1) {
      std::vector<float> sc(static_cast<size_t>(t));
      for (size_t it = b0; it < b1; ++it) {
        const int64_t hh = static_cast<int64_t>(it) / t, i = static_cast<int64_t>(it) % t;
        const float* qi = qq.data() + i * hdim + hh * hd;
        float mx = -INFINITY;
        for (int64_t j = 0; j < t; ++j) {
          const float* kj = kk.data() + j * hdim + hh * hd;
          float s = 0;
          for (int d = 0; d < hd; ++d) s += qi[d] * kj[d];
          sc[static_cast<size_t>(j)] = s * scale;
          mx = std::max(mx, sc[static_cast<size_t>(j)]);
        }
        double sum = 0;
        for (int64_t j = 0; j < t; ++j) sum += sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - mx);
        const auto inv = static_cast<float>(1.0 / sum);
        float* out = ctx.data() + i * hdim + hh * hd;
        std::fill(out, out + hd, 0.0f);
        for (int64_t j = 0; j < t; ++j) {
          const float p = sc[static_cast<size_t>(j)] * inv;
          const float* vj = vv.data() + j * hdim + hh * hd;
          for (int d = 0; d < hd; ++d) out[d] += p * vj[d];
        }
      }
    });
    apply(dense.w, ctx.data(), t, a.data());
    for (size_t i = 0; i < a.size(); ++i) a[i] += h[i];
    layer_norm(a, t, hdim, att_ln_w.data(), att_ln_b.data(), 1e-12f);
    apply(ffn.w, a.data(), t, f.data());
    for (float& z : f) {  // gelu_new (tanh approximation)
      z = 0.5f * z * (1.0f + std::tanh(0.7978845608028654f * (z + 0.044715f * z * z * z)));
    }
    apply(ffn_out.w, f.data(), t, h.data());
    for (size_t i = 0; i < h.size(); ++i) h[i] += a[i];
    layer_norm(h, t, hdim, full_ln_w.data(), full_ln_b.data(), 1e-12f);
  }
  return h;
}

Result<std::vector<float>> KokoroModel::Impl::generate(std::span<const int32_t> ids, std::span<const float> style,
                                                       float speed, bool noise, uint64_t seed,
                                                       std::vector<int32_t>* durations) {
  const auto t = static_cast<int64_t>(ids.size());
  if (t < 3) return InvalidArgument("kokoro: nothing to say");
  if (t > bert_pos) return InvalidArgument("kokoro: more than " + std::to_string(bert_pos - 2) + " phonemes in one piece");
  if (style.size() != static_cast<size_t>(2 * style_dim)) return InvalidArgument("kokoro: the style vector must have 256 values");
  for (int32_t id : ids) {
    if (id < 0 || id >= n_token) return InvalidArgument("kokoro: phoneme id out of range");
  }
  const std::span<const float> s_dec = style.subspan(0, static_cast<size_t>(style_dim));
  const std::span<const float> s_pred = style.subspan(static_cast<size_t>(style_dim));
  const int hdim = hidden, cat = hidden + style_dim;

  // Durations.
  std::vector<float> bert = albert(ids);
  std::vector<float> d_en(static_cast<size_t>(t) * hdim);
  apply(bert_encoder.w, bert.data(), t, d_en.data());
  std::vector<float> d(static_cast<size_t>(t) * cat);
  auto with_style = [&](const std::vector<float>& x, int c) {
    for (int64_t i = 0; i < t; ++i) {
      std::memcpy(d.data() + i * cat, x.data() + i * c, sizeof(float) * c);
      std::memcpy(d.data() + i * cat + c, s_pred.data(), sizeof(float) * style_dim);
    }
  };
  with_style(d_en, hdim);
  for (int l = 0; l < n_layer; ++l) {
    std::vector<float> y = run_lstm(dur_lstms[static_cast<size_t>(l)], d, t);
    run_adaln(dur_norms[static_cast<size_t>(l)], y, t, s_pred);
    with_style(y, hdim);
  }
  std::vector<float> x = run_lstm(pred_lstm, d, t);
  std::vector<float> dur_logits(static_cast<size_t>(t) * max_dur);
  apply(dur_proj.w, x.data(), t, dur_logits.data());
  std::vector<int32_t> dur(static_cast<size_t>(t));
  int64_t frames = 0;
  for (int64_t i = 0; i < t; ++i) {
    float sum = 0;
    for (int j = 0; j < max_dur; ++j) sum += sigmoidf(dur_logits[static_cast<size_t>(i * max_dur + j)]);
    const float rd = std::nearbyint(sum / speed);  // round half to even, as torch.round
    dur[static_cast<size_t>(i)] = std::max(1, static_cast<int>(rd));
    frames += dur[static_cast<size_t>(i)];
  }
  if (durations != nullptr) *durations = dur;
  // en: each id's predictor features repeated for its frames.
  std::vector<float> en(static_cast<size_t>(frames) * cat);
  {
    int64_t f = 0;
    for (int64_t i = 0; i < t; ++i) {
      for (int32_t r = 0; r < dur[static_cast<size_t>(i)]; ++r, ++f) {
        std::memcpy(en.data() + f * cat, d.data() + i * cat, sizeof(float) * cat);
      }
    }
  }
  // F0 and energy curves at 2x the frame rate.
  std::vector<float> sh = run_lstm(shared_lstm, en, frames);
  auto curve = [&](AdainResBlk* blocks, const Conv& proj) {
    std::vector<float> y = sh;
    int64_t ty = frames;
    for (int i = 0; i < 3; ++i) {
      int64_t to = 0;
      y = run_adain_resblk(blocks[i], y, ty, s_pred, to);
      ty = to;
    }
    int64_t tp = 0;
    return run_conv(proj, y, ty, tp);
  };
  std::vector<float> f0 = curve(f0_blocks, f0_proj), nn = curve(n_blocks, n_proj);
  // Text encoder.
  std::vector<float> te(static_cast<size_t>(t) * hdim);
  for (int64_t i = 0; i < t; ++i) {
    std::memcpy(te.data() + i * hdim, te_emb.data() + static_cast<size_t>(ids[static_cast<size_t>(i)]) * hdim,
                sizeof(float) * hdim);
  }
  for (int i = 0; i < 3; ++i) {
    int64_t to = 0;
    te = run_conv(te_cnn[i], te, t, to);
    layer_norm(te, t, hdim, te_ln_w[i].data(), te_ln_b[i].data(), 1e-5f);
    for (float& z : te) z = leaky(z, 0.2f);
  }
  te = run_lstm(te_lstm, te, t);
  std::vector<float> asr(static_cast<size_t>(frames) * hdim);
  {
    int64_t f = 0;
    for (int64_t i = 0; i < t; ++i) {
      for (int32_t r = 0; r < dur[static_cast<size_t>(i)]; ++r, ++f) {
        std::memcpy(asr.data() + f * hdim, te.data() + i * hdim, sizeof(float) * hdim);
      }
    }
  }
  // Decoder.
  int64_t tf = 0;
  std::vector<float> f0d = run_conv(f0_conv, f0, 2 * frames, tf), nd = run_conv(n_conv, nn, 2 * frames, tf);
  std::vector<float> xin(static_cast<size_t>(frames) * (hdim + 2));
  for (int64_t i = 0; i < frames; ++i) {
    std::memcpy(xin.data() + i * (hdim + 2), asr.data() + i * hdim, sizeof(float) * hdim);
    xin[static_cast<size_t>(i * (hdim + 2) + hdim)] = f0d[static_cast<size_t>(i)];
    xin[static_cast<size_t>(i * (hdim + 2) + hdim + 1)] = nd[static_cast<size_t>(i)];
  }
  int64_t tx = 0;
  std::vector<float> y = run_adain_resblk(dec_encode, xin, frames, s_dec, tx);
  int64_t ta = 0;
  std::vector<float> ares = run_conv(asr_res, asr, frames, ta);
  bool res = true;
  for (int i = 0; i < 4; ++i) {
    if (res) {
      const int c = dec_decode[i].din, cy = 1024;
      std::vector<float> z(static_cast<size_t>(tx) * c);
      for (int64_t r = 0; r < tx; ++r) {
        std::memcpy(z.data() + r * c, y.data() + r * cy, sizeof(float) * cy);
        std::memcpy(z.data() + r * c + cy, ares.data() + r * 64, sizeof(float) * 64);
        z[static_cast<size_t>(r * c + cy + 64)] = f0d[static_cast<size_t>(r)];
        z[static_cast<size_t>(r * c + cy + 65)] = nd[static_cast<size_t>(r)];
      }
      y = std::move(z);
    }
    int64_t to = 0;
    y = run_adain_resblk(dec_decode[i], y, tx, s_dec, to);
    tx = to;
    if (dec_decode[i].upsample) res = false;
  }
  return generator(std::move(y), tx, s_dec, f0, noise, seed);
}

std::vector<float> KokoroModel::Impl::generator(std::vector<float> x, int64_t t, std::span<const float> s,
                                                const std::vector<float>& f0, bool noise, uint64_t seed) {
  const int64_t up = static_cast<int64_t>(ups_rates[0]) * ups_rates[1] * hop;  // samples per f0 step (300)
  const auto steps = static_cast<int64_t>(f0.size());
  const int64_t n = steps * up;
  // Harmonic source (SineGen). The per-sample increments are constant over each
  // f0 step, so the reference's linear downsample by `up` returns them exactly
  // and its random initial phases (added at sample 0 only) drop out.
  std::vector<float> har(static_cast<size_t>(n));
  {
    std::vector<float> phase(static_cast<size_t>(steps * kHarmonics));
    std::vector<double> acc(kHarmonics, 0.0);
    for (int64_t i = 0; i < steps; ++i) {
      for (int h = 0; h < kHarmonics; ++h) {
        const float fn = f0[static_cast<size_t>(i)] * static_cast<float>(h + 1);
        float rad = fn / static_cast<float>(kKokoroRate);
        rad = rad - std::floor(rad);  // Python's % 1
        acc[static_cast<size_t>(h)] += rad;
        phase[static_cast<size_t>(i * kHarmonics + h)] =
            static_cast<float>(acc[static_cast<size_t>(h)]) * 2.0f * static_cast<float>(kPi) * static_cast<float>(up);
      }
    }
    std::mt19937_64 rng(seed != 0 ? seed : std::random_device{}());
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> nz;
    if (noise) {
      nz.resize(static_cast<size_t>(n * kHarmonics));
      for (float& z : nz) z = gauss(rng);
    }
    const float inv_up = 1.0f / static_cast<float>(up);
    pool->parallel_for(static_cast<size_t>(n), 4096, [&](size_t s0, size_t s1) {
      for (size_t smp = s0; smp < s1; ++smp) {
        // Linear upsample (align_corners false) of the phase.
        float src = (static_cast<float>(smp) + 0.5f) * inv_up - 0.5f;
        if (src < 0) src = 0;
        auto i0 = static_cast<int64_t>(src);
        const int64_t i1 = std::min(i0 + 1, steps - 1);
        const float w1 = src - static_cast<float>(i0), w0 = 1.0f - w1;
        const float f = f0[static_cast<size_t>(smp / static_cast<size_t>(up))];
        const bool voiced = f > kVoicedThreshold;
        const float namp = voiced ? kNoiseStd : kSineAmp / 3.0f;
        double merged = src_b[0];
        for (int h = 0; h < kHarmonics; ++h) {
          const float ph = w0 * phase[static_cast<size_t>(i0 * kHarmonics + h)] + w1 * phase[static_cast<size_t>(i1 * kHarmonics + h)];
          float sw = std::sin(ph) * kSineAmp * (voiced ? 1.0f : 0.0f);
          if (noise) sw += namp * nz[smp * kHarmonics + static_cast<size_t>(h)];
          merged += static_cast<double>(src_w[static_cast<size_t>(h)]) * sw;
        }
        har[smp] = std::tanh(static_cast<float>(merged));
      }
    });
  }
  // STFT of the source: centred (reflect pad n_fft/2), periodic Hann, |X| and angle.
  const int nb = n_fft / 2 + 1, half = n_fft / 2;
  std::vector<double> cos_t(static_cast<size_t>(n_fft)), sin_t(static_cast<size_t>(n_fft));
  for (int i = 0; i < n_fft; ++i) {
    cos_t[static_cast<size_t>(i)] = std::cos(2 * kPi * i / n_fft);
    sin_t[static_cast<size_t>(i)] = std::sin(2 * kPi * i / n_fft);
  }
  const int64_t sframes = n / hop + 1;
  std::vector<float> spec(static_cast<size_t>(sframes) * (n_fft + 2));
  pool->parallel_for(static_cast<size_t>(sframes), 64, [&](size_t f0i, size_t f1i) {
    std::vector<double> buf(static_cast<size_t>(n_fft));
    for (size_t fr = f0i; fr < f1i; ++fr) {
      for (int i = 0; i < n_fft; ++i) {
        int64_t p = static_cast<int64_t>(fr) * hop + i - half;
        if (p < 0) p = -p;
        if (p >= n) p = 2 * (n - 1) - p;
        buf[static_cast<size_t>(i)] = static_cast<double>(har[static_cast<size_t>(p)]) * window[static_cast<size_t>(i)];
      }
      float* out = spec.data() + fr * static_cast<size_t>(n_fft + 2);
      for (int kb = 0; kb < nb; ++kb) {
        double re = 0, im = 0;
        for (int i = 0; i < n_fft; ++i) {
          const size_t ti = static_cast<size_t>(kb * i % n_fft);
          re += buf[static_cast<size_t>(i)] * cos_t[ti];
          im -= buf[static_cast<size_t>(i)] * sin_t[ti];
        }
        // A real input's DC and Nyquist bins are real: their phase is exactly 0
        // or +pi, as torch.stft's FFT returns (+0.0 imaginary parts).
        if (kb == 0 || 2 * kb == n_fft) im = 0.0;
        out[kb] = static_cast<float>(std::sqrt(re * re + im * im));
        out[nb + kb] = static_cast<float>(std::atan2(im, re));
      }
    }
  });
  // Upsampling stages.
  for (size_t i = 0; i < ups.size(); ++i) {
    for (float& z : x) z = leaky(z, 0.1f);
    int64_t ts = 0;
    std::vector<float> xs = run_conv(noise_convs[i], spec, sframes, ts);
    xs = run_adain_res1(noise_res[i], std::move(xs), ts, s);
    int64_t tu = 0;
    x = run_convt(ups[i], x, t, tu);
    const int c = ups[i].cout;
    if (i + 1 == ups.size()) {  // ReflectionPad1d((1, 0))
      std::vector<float> p(static_cast<size_t>(tu + 1) * c);
      std::memcpy(p.data(), x.data() + c, sizeof(float) * c);
      std::memcpy(p.data() + c, x.data(), sizeof(float) * x.size());
      x = std::move(p);
      ++tu;
    }
    if (tu != ts) {
      LOG_ERROR("kokoro: generator stage {} has {} steps, its source {}", i, tu, ts);
      return {};
    }
    for (size_t j = 0; j < x.size(); ++j) x[j] += xs[j];
    t = tu;
    std::vector<float> sum;
    for (size_t j = 0; j < 3; ++j) {
      std::vector<float> r = run_adain_res1(resblocks[i * 3 + j], x, t, s);
      if (sum.empty()) {
        sum = std::move(r);
      } else {
        for (size_t z = 0; z < sum.size(); ++z) sum[z] += r[z];
      }
    }
    for (float& z : sum) z /= 3.0f;
    x = std::move(sum);
  }
  for (float& z : x) z = leaky(z, 0.01f);
  int64_t tp = 0;
  std::vector<float> post = run_conv(conv_post, x, t, tp);
  // Inverse STFT: magnitude exp(.), phase sin(.); centred, Hann, overlap-add
  // divided by the summed squared window, trimmed by n_fft/2.
  const int64_t frames = tp;
  const int64_t full = (frames - 1) * hop + n_fft;
  std::vector<double> frame_out(static_cast<size_t>(frames) * n_fft);
  pool->parallel_for(static_cast<size_t>(frames), 64, [&](size_t f0i, size_t f1i) {
    std::vector<double> re(static_cast<size_t>(nb)), im(static_cast<size_t>(nb));
    for (size_t fr = f0i; fr < f1i; ++fr) {
      const float* pr = post.data() + fr * static_cast<size_t>(n_fft + 2);
      for (int kb = 0; kb < nb; ++kb) {
        const double mag = std::exp(static_cast<double>(pr[kb]));
        const double ph = std::sin(static_cast<double>(pr[nb + kb]));
        re[static_cast<size_t>(kb)] = mag * std::cos(ph);
        // irfft ignores the imaginary parts of the DC and Nyquist bins
        im[static_cast<size_t>(kb)] = (kb == 0 || 2 * kb == n_fft) ? 0.0 : mag * std::sin(ph);
      }
      double* out = frame_out.data() + fr * static_cast<size_t>(n_fft);
      for (int i = 0; i < n_fft; ++i) {
        double acc = 0;
        for (int kb = 0; kb < nb; ++kb) {
          const size_t ti = static_cast<size_t>(kb * i % n_fft);
          const double term = re[static_cast<size_t>(kb)] * cos_t[ti] - im[static_cast<size_t>(kb)] * sin_t[ti];
          acc += (kb == 0 || 2 * kb == n_fft) ? term : 2 * term;
        }
        out[i] = acc / n_fft * window[static_cast<size_t>(i)];
      }
    }
  });
  std::vector<double> ola(static_cast<size_t>(full), 0.0), env(static_cast<size_t>(full), 0.0);
  for (int64_t fr = 0; fr < frames; ++fr) {
    for (int i = 0; i < n_fft; ++i) {
      ola[static_cast<size_t>(fr * hop + i)] += frame_out[static_cast<size_t>(fr * n_fft + i)];
      env[static_cast<size_t>(fr * hop + i)] += static_cast<double>(window[static_cast<size_t>(i)]) * window[static_cast<size_t>(i)];
    }
  }
  const int64_t len = (frames - 1) * hop;
  std::vector<float> audio(static_cast<size_t>(len));
  for (int64_t i = 0; i < len; ++i) {
    const double e = env[static_cast<size_t>(i + half)];
    audio[static_cast<size_t>(i)] = static_cast<float>(e > 1e-11 ? ola[static_cast<size_t>(i + half)] / e : ola[static_cast<size_t>(i + half)]);
  }
  return audio;
}

Result<std::vector<float>> KokoroModel::Impl::voice_style(const std::string& voice, int64_t n) {
  auto it = voice_cache.find(voice);
  if (it == voice_cache.end()) {
    auto f = voice_files.find(voice);
    if (f == voice_files.end()) return NotFound("kokoro: no voice named " + voice);
    ENGINE_ASSIGN_OR_RETURN(TorchFile vf, read_torch_file(f->second.string()));
    if (vf.tensors.size() != 1) return Corrupt("kokoro: a voice file must hold one tensor");
    const TorchTensor& t = vf.tensors.begin()->second;
    if (t.shape.size() != 3 || t.shape[1] != 1 || t.shape[2] != 2 * style_dim) {
      return Corrupt("kokoro: voice " + voice + " is not [rows, 1, 256]");
    }
    it = voice_cache.emplace(voice, std::vector<float>(t.data, t.data + t.numel())).first;
  }
  const auto rows = static_cast<int64_t>(it->second.size() / static_cast<size_t>(2 * style_dim));
  const int64_t r = std::clamp<int64_t>(n - 1, 0, rows - 1);
  return std::vector<float>(it->second.begin() + r * 2 * style_dim, it->second.begin() + (r + 1) * 2 * style_dim);
}

// ---- public -----------------------------------------------------------------

KokoroModel::KokoroModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
KokoroModel::~KokoroModel() = default;

Result<std::unique_ptr<KokoroModel>> KokoroModel::load(const std::string& path, int threads) {
  auto impl = std::make_unique<Impl>();
  ENGINE_RETURN_IF_ERROR(impl->load(path, threads));
  return std::unique_ptr<KokoroModel>(new KokoroModel(std::move(impl)));
}

int64_t KokoroModel::weight_bytes() const { return impl_->weight_bytes; }

std::vector<std::string> KokoroModel::voices() const {
  std::vector<std::string> out;
  for (const auto& [name, p] : impl_->voice_files) out.push_back(name);
  return out;
}

std::vector<int32_t> KokoroModel::phoneme_ids(std::string_view phonemes) const {
  std::vector<int32_t> ids{0};
  for (size_t i = 0; i < phonemes.size();) {
    const char32_t cp = next_cp(phonemes, i);
    if (auto it = impl_->vocab.find(cp); it != impl_->vocab.end()) ids.push_back(it->second);
  }
  ids.push_back(0);
  return ids;
}

Result<std::vector<float>> KokoroModel::generate(std::span<const int32_t> ids, std::span<const float> style, float speed,
                                                 bool noise, uint64_t seed, std::vector<int32_t>* durations) {
  std::lock_guard<std::mutex> lock(mu_);
  return impl_->generate(ids, style, speed, noise, seed, durations);
}

Result<std::vector<float>> KokoroModel::voice_style(const std::string& voice, int64_t n) {
  std::lock_guard<std::mutex> lock(mu_);
  return impl_->voice_style(voice, n);
}

Result<std::string> KokoroModel::phonemize(std::string_view text) {
  if (impl_->g2p == nullptr) {
    return InvalidArgument("this Kokoro folder has no English lexicon (us_gold.json, us_silver.json): send phonemes instead");
  }
  return impl_->g2p->phonemize(text);
}

Result<SpeechAudio> KokoroModel::synthesize(std::string_view input, const SpeechOptions& opts) {
  if (!(opts.speed >= 0.25f && opts.speed <= 4.0f)) return InvalidArgument("speed must be between 0.25 and 4");
  if (!opts.instruct.empty()) return InvalidArgument("Kokoro does not take instructions");
  if (!opts.language.empty() && opts.language != "auto" && opts.language != "english" && opts.language != "en") {
    return InvalidArgument("Kokoro reads English text (other languages: send phonemes)");
  }
  const std::string voice = opts.voice.empty() ? (impl_->voice_files.count("af_heart") ? "af_heart" : impl_->voice_files.begin()->first)
                                               : opts.voice;
  if (impl_->voice_files.count(voice) == 0) {
    std::string names;
    for (const auto& [name, p] : impl_->voice_files) names += (names.empty() ? "" : ", ") + name;
    return InvalidArgument("no voice named '" + voice + "' (voices: " + names + ")");
  }
  SpeechAudio out;
  out.sample_rate = kKokoroRate;
  auto t0 = std::chrono::steady_clock::now();
  std::string ps;
  if (opts.phonemes) {
    ps = std::string(input);
  } else {
    ENGINE_ASSIGN_OR_RETURN(ps, phonemize(input));
  }
  out.g2p_ms = ms_since(t0);
  out.phonemes = ps;
  // Pieces of at most 510 symbols, split after sentence punctuation, then after
  // any punctuation, then at spaces (as KPipeline keeps each piece within the model's context).
  std::vector<std::string> pieces;
  {
    std::vector<std::pair<size_t, char32_t>> cps;  // byte offset, code point
    for (size_t i = 0; i < ps.size();) {
      const size_t at = i;
      cps.emplace_back(at, next_cp(ps, i));
    }
    const size_t limit = static_cast<size_t>(impl_->bert_pos - 2);
    size_t start = 0;
    while (start < cps.size()) {
      size_t end = cps.size();
      if (end - start > limit) {
        end = start + limit;
        auto last_of = [&](std::u32string_view set) {
          for (size_t j = end; j-- > start + 1;) {
            if (set.find(cps[j].second) != std::u32string_view::npos) return j + 1;
          }
          return size_t{0};
        };
        size_t cut = last_of(U".!?");
        if (cut == 0) cut = last_of(U",;:—…");
        if (cut == 0) cut = last_of(U" ");
        if (cut != 0) end = cut;
      }
      const size_t b0 = cps[start].first, b1 = end < cps.size() ? cps[end].first : ps.size();
      std::string piece = ps.substr(b0, b1 - b0);
      while (!piece.empty() && piece.front() == ' ') piece.erase(piece.begin());
      while (!piece.empty() && piece.back() == ' ') piece.pop_back();
      if (!piece.empty()) pieces.push_back(std::move(piece));
      start = end;
    }
  }
  if (pieces.empty()) return InvalidArgument("nothing to say");
  t0 = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(mu_);
  uint64_t seed = opts.seed;
  for (const std::string& piece : pieces) {
    int64_t symbols = 0;
    for (size_t i = 0; i < piece.size();) next_cp(piece, i), ++symbols;
    ENGINE_ASSIGN_OR_RETURN(std::vector<float> style, impl_->voice_style(voice, symbols));
    const std::vector<int32_t> ids = phoneme_ids(piece);
    ENGINE_ASSIGN_OR_RETURN(std::vector<float> audio, impl_->generate(ids, style, opts.speed, opts.noise, seed, nullptr));
    if (audio.empty()) return Internal("kokoro: generation failed");
    out.pcm.insert(out.pcm.end(), audio.begin(), audio.end());
    if (seed != 0) ++seed;
    ++out.chunks;
  }
  out.model_ms = ms_since(t0);
  return out;
}

Result<std::unique_ptr<TextToSpeech>> load_tts_model(const std::string& path, int threads) {
  if (is_kokoro_path(path)) {
    ENGINE_ASSIGN_OR_RETURN(auto m, KokoroModel::load(path, threads));
    return std::unique_ptr<TextToSpeech>(std::move(m));
  }
  if (is_qwen3_tts_path(path)) {
    ENGINE_ASSIGN_OR_RETURN(auto m, Qwen3TtsModel::load(path, threads));
    return std::unique_ptr<TextToSpeech>(std::move(m));
  }
  return Unsupported("text to speech: " + path + " is neither a Kokoro folder nor a Qwen3-TTS 12 Hz folder");
}

}  // namespace dynalm::audio
