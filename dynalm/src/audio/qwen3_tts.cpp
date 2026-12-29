#include "audio/qwen3_tts.h"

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
#include "audio/speech_model.h"
#include "dynacore/device/device_registry.h"
#include "dynacore/tensor/fp16.h"
#include "loader/safetensors/safetensors.h"
#include "logging/log.h"
#include "tokenizer/tokenizer.h"

namespace dynalm::audio {
namespace {

namespace fs = std::filesystem;

constexpr int kRate = 24000;
constexpr int kGroups = 16;          // codebooks per frame
constexpr int kChunk = 300;          // codec decoder: frames per chunk
constexpr int kLeftContext = 25;     // and frames of left context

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
float gelu_erf(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f)); }

// sin(x) for |x| < 125 (SLEEF xsinf_u35 polynomial); see kokoro.cpp.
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

}  // namespace

// Byte-level BPE from vocab.json and merges.txt (Qwen2), with the added tokens
// of tokenizer_config.json.
Result<std::unique_ptr<Tokenizer>> load_qwen3_tts_tokenizer(const std::string& folder, int text_vocab) {
  const fs::path dir(folder);
  TokenizerData td;
  td.model = TokenizerData::Model::kBpe;
  td.pre = "qwen2";
  ENGINE_ASSIGN_OR_RETURN(std::string vtext, read_text(dir / "vocab.json"));
  json::ParseLimits lim;
  lim.max_bytes = 64 << 20;
  ENGINE_ASSIGN_OR_RETURN(json::Value vj, json::parse(vtext, lim));
  if (!vj.is_object()) return Corrupt("qwen3-tts: vocab.json is not an object");
  std::vector<std::pair<int, std::string>> entries;
  for (const auto& [tok, id] : vj.as_object()) {
    if (!id.is_number()) return Corrupt("qwen3-tts: vocab.json ids must be numbers");
    entries.emplace_back(static_cast<int>(id.as_number()), tok);
  }
  if (auto tctext = read_text(dir / "tokenizer_config.json"); tctext.ok()) {
    if (auto tcj = json::parse(*tctext); tcj.ok()) {
      if (const json::Value* added = tcj->find("added_tokens_decoder"); added != nullptr && added->is_object()) {
        for (const auto& [id, info] : added->as_object()) {
          const json::Value* content = info.find("content");
          if (content != nullptr && content->is_string()) entries.emplace_back(std::atoi(id.c_str()), content->as_string());
        }
      }
    }
  }
  int max_id = 0;
  for (const auto& [id, tok] : entries) max_id = std::max(max_id, id);
  if (max_id >= text_vocab) return Corrupt("qwen3-tts: token id beyond the text vocabulary");
  td.tokens.assign(static_cast<size_t>(max_id + 1), std::string());
  td.types.assign(td.tokens.size(), TokenType::kUnused);
  const int first_added = static_cast<int>(vj.as_object().size());
  for (const auto& [id, tok] : entries) {
    if (id < 0) continue;
    td.tokens[static_cast<size_t>(id)] = tok;
    td.types[static_cast<size_t>(id)] = id >= first_added ? TokenType::kControl : TokenType::kNormal;
  }
  for (size_t i = 0; i < td.tokens.size(); ++i) {
    if (td.tokens[i].empty()) td.tokens[i] = "<unused" + std::to_string(i) + ">";
  }
  ENGINE_ASSIGN_OR_RETURN(std::string mtext, read_text(dir / "merges.txt"));
  size_t p = 0;
  while (p < mtext.size()) {
    size_t e = mtext.find('\n', p);
    if (e == std::string::npos) e = mtext.size();
    std::string line = mtext.substr(p, e - p);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (!line.empty() && line.rfind("#version", 0) != 0) td.merges.push_back(std::move(line));
    p = e + 1;
  }
  return Tokenizer::create(std::move(td));
}

bool is_qwen3_tts_path(const std::string& path) {
  std::error_code ec;
  const fs::path dir = folder_of(path);
  if (!fs::exists(dir / "config.json", ec)) return false;
  auto text = read_text(dir / "config.json");
  if (!text.ok()) return false;
  auto cfg = json::parse(*text);
  if (!cfg.ok() || !cfg->is_object()) return false;
  const json::Value* mt = cfg->find("model_type");
  return mt != nullptr && mt->is_string() && mt->as_string() == "qwen3_tts";
}

struct Qwen3TtsModel::Impl {
  std::unique_ptr<ThreadPool> pool;
  std::unique_ptr<Device> dev;
  int64_t weight_bytes = 0;

  void apply(const F32Weight& w, const float* x, int64_t m, float* y) { w.apply(x, m, y, *dev, *pool); }

  // ---- a Qwen3-style transformer stack -----------------------------------
  struct Layer {
    F32Weight q, k, v, o, gate, up, down;
    std::vector<float> in_norm, post_norm, q_norm, k_norm, ls_attn, ls_mlp;
  };
  struct Stack {
    int hidden = 0, heads = 0, kv = 0, hd = 0, ff = 0;
    float eps = 1e-6f;
    int window = 0;  // sliding window (keys within the last `window` positions); 0 = full causal
    std::vector<Layer> layers;
    std::vector<float> norm;
    std::vector<float> inv_freq;  // [hd / 2]
  };
  struct Cache {  // per layer: [positions][kv * hd]
    std::vector<std::vector<float>> k, v;
    int64_t len = 0;
    void reset(size_t layers) {
      k.assign(layers, {});
      v.assign(layers, {});
      len = 0;
    }
  };

  void rms_norm(float* x, int64_t rows, int n, const float* w, float eps) {
    pool->parallel_for(static_cast<size_t>(rows), 16, [&](size_t r0, size_t r1) {
      for (size_t r = r0; r < r1; ++r) {
        float* xr = x + r * static_cast<size_t>(n);
        double ss = 0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(xr[i]) * xr[i];
        const auto inv = static_cast<float>(1.0 / std::sqrt(ss / n + eps));
        for (int i = 0; i < n; ++i) xr[i] = w[i] * (xr[i] * inv);
      }
    });
  }

  // Runs `m` rows at positions cache.len .. cache.len + m - 1; `x` [m][hidden] in,
  // [m][hidden] out after the final norm.
  void forward(Stack& s, std::vector<float>& x, int64_t m, Cache& cache) {
    const int h = s.hidden, qd = s.heads * s.hd, kd = s.kv * s.hd, half = s.hd / 2, grp = s.heads / s.kv;
    const int64_t p0 = cache.len;
    std::vector<float> hn(x.size()), q(static_cast<size_t>(m) * qd), kk(static_cast<size_t>(m) * kd),
        vv(static_cast<size_t>(m) * kd), ctx(static_cast<size_t>(m) * qd), o(x.size()),
        g(static_cast<size_t>(m) * s.ff), u(static_cast<size_t>(m) * s.ff);
    // RoPE tables for these positions (float32, as the reference computes them).
    std::vector<float> cs(static_cast<size_t>(m) * half), sn(static_cast<size_t>(m) * half);
    for (int64_t i = 0; i < m; ++i) {
      for (int d = 0; d < half; ++d) {
        const float a = static_cast<float>(p0 + i) * s.inv_freq[static_cast<size_t>(d)];
        cs[static_cast<size_t>(i * half + d)] = std::cos(a);
        sn[static_cast<size_t>(i * half + d)] = std::sin(a);
      }
    }
    auto rope = [&](float* v, int64_t row) {
      const float* c = cs.data() + row * half;
      const float* sv = sn.data() + row * half;
      for (int d = 0; d < half; ++d) {
        const float a = v[d], b = v[d + half];
        v[d] = a * c[d] - b * sv[d];
        v[d + half] = b * c[d] + a * sv[d];
      }
    };
    const float scale = 1.0f / std::sqrt(static_cast<float>(s.hd));
    for (size_t li = 0; li < s.layers.size(); ++li) {
      Layer& L = s.layers[li];
      hn = x;
      rms_norm(hn.data(), m, h, L.in_norm.data(), s.eps);
      apply(L.q, hn.data(), m, q.data());
      apply(L.k, hn.data(), m, kk.data());
      apply(L.v, hn.data(), m, vv.data());
      for (int64_t i = 0; i < m; ++i) {
        for (int hh = 0; hh < s.heads; ++hh) {
          float* qv = q.data() + i * qd + hh * s.hd;
          if (!L.q_norm.empty()) rms_norm(qv, 1, s.hd, L.q_norm.data(), s.eps);
          rope(qv, i);
        }
        for (int hh = 0; hh < s.kv; ++hh) {
          float* kv = kk.data() + i * kd + hh * s.hd;
          if (!L.k_norm.empty()) rms_norm(kv, 1, s.hd, L.k_norm.data(), s.eps);
          rope(kv, i);
        }
      }
      std::vector<float>& ck = cache.k[li];
      std::vector<float>& cv = cache.v[li];
      ck.insert(ck.end(), kk.begin(), kk.end());
      cv.insert(cv.end(), vv.begin(), vv.end());
      const int64_t total = p0 + m;
      pool->parallel_for(static_cast<size_t>(m * s.heads), 1, [&](size_t b0, size_t b1) {
        std::vector<float> sc(static_cast<size_t>(total));
        for (size_t it = b0; it < b1; ++it) {
          const int64_t i = static_cast<int64_t>(it) / s.heads, hh = static_cast<int64_t>(it) % s.heads;
          const int64_t pos = p0 + i;
          const int64_t first = s.window > 0 ? std::max<int64_t>(0, pos - s.window + 1) : 0;
          const float* qv = q.data() + i * qd + hh * s.hd;
          const int64_t kvh = hh / grp;
          float mx = -INFINITY;
          for (int64_t j = first; j <= pos; ++j) {
            const float* kj = ck.data() + j * kd + kvh * s.hd;
            float acc = 0;
            for (int d = 0; d < s.hd; ++d) acc += qv[d] * kj[d];
            sc[static_cast<size_t>(j)] = acc * scale;
            mx = std::max(mx, sc[static_cast<size_t>(j)]);
          }
          double sum = 0;
          for (int64_t j = first; j <= pos; ++j) sum += sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - mx);
          const auto inv = static_cast<float>(1.0 / sum);
          float* out = ctx.data() + i * qd + hh * s.hd;
          std::fill(out, out + s.hd, 0.0f);
          for (int64_t j = first; j <= pos; ++j) {
            const float p = sc[static_cast<size_t>(j)] * inv;
            const float* vj = cv.data() + j * kd + kvh * s.hd;
            for (int d = 0; d < s.hd; ++d) out[d] += p * vj[d];
          }
        }
      });
      apply(L.o, ctx.data(), m, o.data());
      for (size_t i = 0; i < x.size(); ++i) x[i] += L.ls_attn.empty() ? o[i] : o[i] * L.ls_attn[i % static_cast<size_t>(h)];
      hn = x;
      rms_norm(hn.data(), m, h, L.post_norm.data(), s.eps);
      apply(L.gate, hn.data(), m, g.data());
      apply(L.up, hn.data(), m, u.data());
      for (size_t i = 0; i < g.size(); ++i) g[i] = silu(g[i]) * u[i];
      apply(L.down, g.data(), m, o.data());
      for (size_t i = 0; i < x.size(); ++i) x[i] += L.ls_mlp.empty() ? o[i] : o[i] * L.ls_mlp[i % static_cast<size_t>(h)];
    }
    cache.len += m;
    rms_norm(x.data(), m, h, s.norm.data(), s.eps);
  }

  // ---- weights --------------------------------------------------------------
  std::unique_ptr<safetensors::SafeTensorsFile> st_main, st_codec;
  safetensors::SafeTensorsFile* st = nullptr;  // the file `get` reads

  Status get(const std::string& name, std::initializer_list<int64_t> shape, std::vector<float>& out) {
    const safetensors::TensorInfo* ti = st->find(name);
    if (ti == nullptr) return NotFound("qwen3-tts: missing tensor " + name);
    int64_t n = 1;
    for (int64_t x : shape) n *= x;
    if (ti->shape.numel() != n || ti->shape.rank() != static_cast<int>(shape.size())) {
      return Corrupt("qwen3-tts: tensor " + name + " has shape " + ti->shape.to_string() + ", expected " +
                     TensorShape(shape).to_string());
    }
    ENGINE_ASSIGN_OR_RETURN(Tensor t, st->load_tensor(*ti));
    out.resize(static_cast<size_t>(n));
    const auto* src = static_cast<const uint8_t*>(t.data());
    if (ti->dtype_name == "F32") {
      std::memcpy(out.data(), src, static_cast<size_t>(n) * 4);
    } else if (ti->dtype_name == "BF16" || ti->dtype_name == "F16") {
      const bool bf = ti->dtype_name == "BF16";
      for (int64_t i = 0; i < n; ++i) {
        uint16_t v;
        std::memcpy(&v, src + i * 2, 2);
        out[static_cast<size_t>(i)] = bf ? bf16_to_fp32(v) : fp16_to_fp32(v);
      }
    } else {
      return Unsupported("qwen3-tts: tensor " + name + " is " + ti->dtype_name);
    }
    weight_bytes += n * 4;
    return Status::Ok();
  }
  Status linear(const std::string& name, int64_t n, int64_t k, F32Weight& out, bool bias) {
    std::vector<float> w, b;
    ENGINE_RETURN_IF_ERROR(get(name + ".weight", {n, k}, w));
    if (bias) ENGINE_RETURN_IF_ERROR(get(name + ".bias", {n}, b));
    out = F32Weight(w, n, k, b, *pool);
    return Status::Ok();
  }
  Status load_stack(const std::string& p, Stack& s, int layers, bool qk_norm, bool layer_scale, float theta) {
    s.layers.resize(static_cast<size_t>(layers));
    const int qd = s.heads * s.hd, kd = s.kv * s.hd;
    for (int l = 0; l < layers; ++l) {
      Layer& L = s.layers[static_cast<size_t>(l)];
      const std::string lp = p + "layers." + std::to_string(l) + ".";
      ENGINE_RETURN_IF_ERROR(linear(lp + "self_attn.q_proj", qd, s.hidden, L.q, false));
      ENGINE_RETURN_IF_ERROR(linear(lp + "self_attn.k_proj", kd, s.hidden, L.k, false));
      ENGINE_RETURN_IF_ERROR(linear(lp + "self_attn.v_proj", kd, s.hidden, L.v, false));
      ENGINE_RETURN_IF_ERROR(linear(lp + "self_attn.o_proj", s.hidden, qd, L.o, false));
      ENGINE_RETURN_IF_ERROR(linear(lp + "mlp.gate_proj", s.ff, s.hidden, L.gate, false));
      ENGINE_RETURN_IF_ERROR(linear(lp + "mlp.up_proj", s.ff, s.hidden, L.up, false));
      ENGINE_RETURN_IF_ERROR(linear(lp + "mlp.down_proj", s.hidden, s.ff, L.down, false));
      ENGINE_RETURN_IF_ERROR(get(lp + "input_layernorm.weight", {s.hidden}, L.in_norm));
      ENGINE_RETURN_IF_ERROR(get(lp + "post_attention_layernorm.weight", {s.hidden}, L.post_norm));
      if (qk_norm) {
        ENGINE_RETURN_IF_ERROR(get(lp + "self_attn.q_norm.weight", {s.hd}, L.q_norm));
        ENGINE_RETURN_IF_ERROR(get(lp + "self_attn.k_norm.weight", {s.hd}, L.k_norm));
      }
      if (layer_scale) {
        ENGINE_RETURN_IF_ERROR(get(lp + "self_attn_layer_scale.scale", {s.hidden}, L.ls_attn));
        ENGINE_RETURN_IF_ERROR(get(lp + "mlp_layer_scale.scale", {s.hidden}, L.ls_mlp));
      }
    }
    ENGINE_RETURN_IF_ERROR(get(p + "norm.weight", {s.hidden}, s.norm));
    s.inv_freq.resize(static_cast<size_t>(s.hd / 2));
    for (int d = 0; d < s.hd / 2; ++d) {
      s.inv_freq[static_cast<size_t>(d)] =
          1.0f / std::pow(theta, static_cast<float>(2 * d) / static_cast<float>(s.hd));
    }
    return Status::Ok();
  }

  // ---- talker and code predictor ---------------------------------------------
  Stack talker, predictor;
  F32Weight text_fc1, text_fc2, codec_head, mtp_proj;
  std::vector<float> codec_emb;                   // [vocab][hidden]
  std::vector<std::vector<float>> pred_emb;       // 15 x [2048][hidden]
  std::vector<F32Weight> pred_heads;              // 15 x [2048][pred hidden]
  const safetensors::TensorInfo* text_emb = nullptr;  // [151936][2048] bf16, rows read on use
  int vocab = 0, text_vocab = 0, pred_vocab = 0;
  int codec_bos = 0, codec_eos = 0, codec_pad = 0, codec_think = 0, codec_nothink = 0, codec_think_bos = 0,
      codec_think_eos = 0;
  int tts_bos = 0, tts_eos = 0, tts_pad = 0;
  std::map<std::string, int> languages, speakers;
  std::map<std::string, std::string> speaker_dialect;
  int max_frames = 8192;
  float temperature = 0.9f, rep_penalty = 1.05f, sub_temperature = 0.9f;
  int top_k = 50, sub_top_k = 50;
  std::unique_ptr<Tokenizer> tokenizer;

  // ---- codec decoder -----------------------------------------------------------
  struct Conv {  // causal Conv1d (left padding (k - 1) * dil), groups 1, stride 1
    int cin = 0, cout = 0, k = 1, dil = 1;
    F32Weight w;  // [cout][k * cin], k-major
  };
  struct ConvT {  // ConvTranspose1d, groups 1; output trimmed on the right to t * stride
    int cin = 0, cout = 0, k = 1, stride = 1;
    F32Weight w;  // [k * cout][cin]
    std::vector<float> bias;
  };
  struct Snake {  // SnakeBeta: x + 1 / (exp(beta) + 1e-9) * sin(x exp(alpha))^2
    std::vector<float> alpha, inv_beta;
  };
  struct ConvNeXt {
    std::vector<float> dw_w, dw_b, ln_w, ln_b, gamma;  // dw: [c][7]
    F32Weight pw1, pw2;
  };
  struct ResUnit {
    Snake act1, act2;
    Conv conv1, conv2;
  };
  struct DecBlock {
    Snake act;
    ConvT up;
    ResUnit res[3];
  };
  int codebook_dim = 0, latent = 0, dec_dim = 0, cb_size = 0;
  std::vector<std::vector<float>> codebooks;  // 16 x [2048][256], embedding_sum / usage
  F32Weight rvq_first_out, rvq_rest_out;      // [512][256]
  Conv pre_conv;
  Stack codec_tf;
  F32Weight tf_in, tf_out;
  ConvT ups[2];
  ConvNeXt nexts[2];
  Conv dec_in, dec_out;
  DecBlock blocks[4];
  Snake final_act;

  Status conv(const std::string& name, int cin, int cout, int k, int dil, Conv& c) {
    c.cin = cin, c.cout = cout, c.k = k, c.dil = dil;
    std::vector<float> w, b, wk(static_cast<size_t>(cout) * k * cin);
    ENGINE_RETURN_IF_ERROR(get(name + ".weight", {cout, cin, k}, w));
    ENGINE_RETURN_IF_ERROR(get(name + ".bias", {cout}, b));
    for (int o = 0; o < cout; ++o) {
      for (int ch = 0; ch < cin; ++ch) {
        for (int j = 0; j < k; ++j) {
          wk[(static_cast<size_t>(o) * k + j) * cin + ch] = w[(static_cast<size_t>(o) * cin + ch) * k + j];
        }
      }
    }
    c.w = F32Weight(wk, cout, static_cast<int64_t>(k) * cin, b, *pool);
    return Status::Ok();
  }
  Status convt(const std::string& name, int cin, int cout, int k, int stride, ConvT& c) {
    c.cin = cin, c.cout = cout, c.k = k, c.stride = stride;
    std::vector<float> w, wt(static_cast<size_t>(k) * cout * cin);
    ENGINE_RETURN_IF_ERROR(get(name + ".weight", {cin, cout, k}, w));
    ENGINE_RETURN_IF_ERROR(get(name + ".bias", {cout}, c.bias));
    for (int ch = 0; ch < cin; ++ch) {
      for (int o = 0; o < cout; ++o) {
        for (int j = 0; j < k; ++j) wt[(static_cast<size_t>(j) * cout + o) * cin + ch] = w[(static_cast<size_t>(ch) * cout + o) * k + j];
      }
    }
    c.w = F32Weight(wt, static_cast<int64_t>(k) * cout, cin, {}, *pool);
    return Status::Ok();
  }
  Status snake(const std::string& name, int c, Snake& s) {
    std::vector<float> a, b;
    ENGINE_RETURN_IF_ERROR(get(name + ".alpha", {c}, a));
    ENGINE_RETURN_IF_ERROR(get(name + ".beta", {c}, b));
    s.alpha.resize(static_cast<size_t>(c));
    s.inv_beta.resize(static_cast<size_t>(c));
    for (int i = 0; i < c; ++i) {
      s.alpha[static_cast<size_t>(i)] = std::exp(a[static_cast<size_t>(i)]);
      s.inv_beta[static_cast<size_t>(i)] = 1.0f / (std::exp(b[static_cast<size_t>(i)]) + 1e-9f);
    }
    return Status::Ok();
  }

  std::vector<float> run_conv(const Conv& c, const std::vector<float>& x, int64_t t) {
    std::vector<float> y(static_cast<size_t>(t) * c.cout);
    const int64_t pad = static_cast<int64_t>(c.k - 1) * c.dil;
    if (c.k == 1) {
      apply(c.w, x.data(), t, y.data());
      return y;
    }
    const int64_t kc = static_cast<int64_t>(c.k) * c.cin;
    if (c.w.sme_panels()) {
      constexpr int64_t P = 32;
      auto fill = [&](int64_t pi, float* panel) {
        const int64_t rows = std::min(P, t - pi * P);
        for (int j = 0; j < c.k; ++j) {
          float* pj = panel + static_cast<int64_t>(j) * c.cin * P;
          for (int cb = 0; cb < c.cin; cb += 8) {
            const int nq = std::min(8, c.cin - cb);
            for (int64_t i = 0; i < P; ++i) {
              const int64_t src = pi * P + i - pad + static_cast<int64_t>(j) * c.dil;
              float* p = pj + static_cast<int64_t>(cb) * P + i;
              if (i >= rows || src < 0 || src >= t) {
                for (int qq = 0; qq < nq; ++qq) p[qq * P] = 0.0f;
                continue;
              }
              const float* xr = x.data() + src * c.cin + cb;
              for (int qq = 0; qq < nq; ++qq) p[qq * P] = xr[qq];
            }
          }
        }
      };
      c.w.apply_panels(t, fill, y.data(), *pool);
      return y;
    }
    constexpr int64_t kTile = 1024;
    std::vector<float> cols;
    for (int64_t t0 = 0; t0 < t; t0 += kTile) {
      const int64_t rows = std::min(kTile, t - t0);
      cols.assign(static_cast<size_t>(rows * kc), 0.0f);
      for (int64_t r = 0; r < rows; ++r) {
        for (int j = 0; j < c.k; ++j) {
          const int64_t src = t0 + r - pad + static_cast<int64_t>(j) * c.dil;
          if (src >= 0 && src < t) std::memcpy(cols.data() + r * kc + j * c.cin, x.data() + src * c.cin, sizeof(float) * c.cin);
        }
      }
      apply(c.w, cols.data(), rows, y.data() + t0 * c.cout);
    }
    return y;
  }
  std::vector<float> run_convt(const ConvT& c, const std::vector<float>& x, int64_t t) {
    const int64_t full = (t - 1) * c.stride + c.k, t_out = t * c.stride;  // right trim of k - stride
    (void)full;
    std::vector<float> y(static_cast<size_t>(t_out) * c.cout);
    for (int64_t i = 0; i < t_out; ++i) std::memcpy(y.data() + i * c.cout, c.bias.data(), sizeof(float) * c.cout);
    const int64_t kn = static_cast<int64_t>(c.k) * c.cout;
    constexpr int64_t kTile = 1024;
    std::vector<float> z;
    for (int64_t t0 = 0; t0 < t; t0 += kTile) {
      const int64_t rows = std::min(kTile, t - t0);
      z.resize(static_cast<size_t>(rows * kn));
      apply(c.w, x.data() + t0 * c.cin, rows, z.data());
      pool->parallel_for(static_cast<size_t>(c.cout), 16, [&](size_t o0, size_t o1) {
        for (int64_t r = 0; r < rows; ++r) {
          for (int j = 0; j < c.k; ++j) {
            const int64_t dst = (t0 + r) * c.stride + j;
            if (dst >= t_out) continue;
            const float* zr = z.data() + r * kn + static_cast<int64_t>(j) * c.cout;
            float* yr = y.data() + dst * c.cout;
            for (size_t o = o0; o < o1; ++o) yr[o] += zr[o];
          }
        }
      });
    }
    return y;
  }
  void run_snake(const Snake& s, std::vector<float>& x, int64_t t) {
    const auto c = static_cast<int>(s.alpha.size());
    pool->parallel_for(static_cast<size_t>(t), 64, [&](size_t r0, size_t r1) {
      for (size_t r = r0; r < r1; ++r) {
        float* xr = x.data() + r * static_cast<size_t>(c);
        for (int ch = 0; ch < c; ++ch) {
          const float arg = xr[ch] * s.alpha[static_cast<size_t>(ch)];
          const float sv = std::fabs(arg) < 125.0f ? sin_small(arg) : std::sin(arg);
          xr[ch] = xr[ch] + s.inv_beta[static_cast<size_t>(ch)] * (sv * sv);
        }
      }
    });
  }
  void run_convnext(const ConvNeXt& b, std::vector<float>& x, int64_t t) {
    const int c = latent;
    std::vector<float> h(x.size());
    pool->parallel_for(static_cast<size_t>(t), 16, [&](size_t r0, size_t r1) {
      for (size_t r = r0; r < r1; ++r) {
        float* hr = h.data() + r * static_cast<size_t>(c);
        for (int ch = 0; ch < c; ++ch) {
          float acc = b.dw_b[static_cast<size_t>(ch)];
          for (int j = 0; j < 7; ++j) {
            const int64_t src = static_cast<int64_t>(r) - 6 + j;
            if (src >= 0) acc += x[static_cast<size_t>(src) * c + ch] * b.dw_w[static_cast<size_t>(ch) * 7 + j];
          }
          hr[ch] = acc;
        }
        double mean = 0, var = 0;
        for (int ch = 0; ch < c; ++ch) mean += hr[ch];
        mean /= c;
        for (int ch = 0; ch < c; ++ch) var += (hr[ch] - mean) * (hr[ch] - mean);
        const auto inv = static_cast<float>(1.0 / std::sqrt(var / c + 1e-6));
        for (int ch = 0; ch < c; ++ch) {
          hr[ch] = (hr[ch] - static_cast<float>(mean)) * inv * b.ln_w[static_cast<size_t>(ch)] + b.ln_b[static_cast<size_t>(ch)];
        }
      }
    });
    std::vector<float> f(static_cast<size_t>(t) * 4 * c);
    apply(b.pw1, h.data(), t, f.data());
    for (float& z : f) z = gelu_erf(z);
    apply(b.pw2, f.data(), t, h.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += b.gamma[i % static_cast<size_t>(c)] * h[i];
  }

  Status load(const std::string& path, int threads);
  Status load_codec(const fs::path& dir);
  Result<std::vector<float>> decode_chunk(std::span<const int32_t> codes, int64_t frames);
  Result<std::vector<float>> decode(std::span<const int32_t> codes);
  void text_embed(std::span<const TokenId> ids, std::vector<float>& out);  // text_projection(text_embedding(ids))
  struct Prompt {
    std::vector<float> embeds;  // [rows][hidden]
    int64_t rows = 0;
    std::vector<float> pad;     // tts_pad, projected: added to every generated step
  };
  Result<Prompt> build_prompt(std::string_view text, const SpeechOptions& opts);
  void predict_codes(const float* talker_hidden, int32_t c0, bool sample, std::mt19937_64& rng, int32_t* codes);
  void frame_embedding(const int32_t* codes, const std::vector<float>& pad, std::vector<float>& out);
  int32_t pick(std::vector<float>& logits, bool sample, float temp, int k, std::mt19937_64& rng);
};

// ---- loading -------------------------------------------------------------------

Status Qwen3TtsModel::Impl::load(const std::string& path, int threads) {
  const fs::path dir = folder_of(path);
  ENGINE_ASSIGN_OR_RETURN(std::string cfg_text, read_text(dir / "config.json"));
  ENGINE_ASSIGN_OR_RETURN(json::Value cfg, json::parse(cfg_text));
  auto num = [](const json::Value* o, std::string_view key, double def) {
    const json::Value* v = o == nullptr ? nullptr : o->find(key);
    return v != nullptr && v->is_number() ? v->as_number() : def;
  };
  auto str = [](const json::Value* o, std::string_view key) {
    const json::Value* v = o == nullptr ? nullptr : o->find(key);
    return v != nullptr && v->is_string() ? v->as_string() : std::string();
  };
  if (str(&cfg, "tokenizer_type") != "qwen3_tts_tokenizer_12hz") {
    return Unsupported("qwen3-tts: only the 12 Hz tokenizer models are supported (" + str(&cfg, "tokenizer_type") + ")");
  }
  const std::string kind = str(&cfg, "tts_model_type");
  if (kind != "custom_voice") {
    return Unsupported("qwen3-tts: only the CustomVoice models are supported (this one is " + kind + ")");
  }
  const json::Value* tc = cfg.find("talker_config");
  const json::Value* pc = tc == nullptr ? nullptr : tc->find("code_predictor_config");
  if (tc == nullptr || pc == nullptr) return Corrupt("qwen3-tts: config.json has no talker_config");
  if (static_cast<int>(num(tc, "num_code_groups", 0)) != kGroups) return Unsupported("qwen3-tts: expected 16 code groups");
  talker.hidden = static_cast<int>(num(tc, "hidden_size", 0));
  talker.heads = static_cast<int>(num(tc, "num_attention_heads", 0));
  talker.kv = static_cast<int>(num(tc, "num_key_value_heads", 0));
  talker.hd = static_cast<int>(num(tc, "head_dim", 0));
  talker.ff = static_cast<int>(num(tc, "intermediate_size", 0));
  talker.eps = static_cast<float>(num(tc, "rms_norm_eps", 1e-6));
  const int talker_layers = static_cast<int>(num(tc, "num_hidden_layers", 0));
  vocab = static_cast<int>(num(tc, "vocab_size", 0));
  text_vocab = static_cast<int>(num(tc, "text_vocab_size", 0));
  if (static_cast<int>(num(tc, "text_hidden_size", 0)) != talker.hidden) return Unsupported("qwen3-tts: text_hidden_size != hidden_size");
  predictor.hidden = static_cast<int>(num(pc, "hidden_size", 0));
  predictor.heads = static_cast<int>(num(pc, "num_attention_heads", 0));
  predictor.kv = static_cast<int>(num(pc, "num_key_value_heads", 0));
  predictor.hd = static_cast<int>(num(pc, "head_dim", 0));
  predictor.ff = static_cast<int>(num(pc, "intermediate_size", 0));
  predictor.eps = static_cast<float>(num(pc, "rms_norm_eps", 1e-6));
  const int pred_layers = static_cast<int>(num(pc, "num_hidden_layers", 0));
  pred_vocab = static_cast<int>(num(pc, "vocab_size", 0));
  if (talker.hidden <= 0 || talker.heads <= 0 || talker.kv <= 0 || talker.heads % talker.kv != 0 || talker.hd <= 0 ||
      predictor.hidden <= 0 || predictor.heads <= 0 || predictor.kv <= 0 || predictor.heads % predictor.kv != 0 ||
      vocab <= 0 || text_vocab <= 0 || pred_vocab <= 0 || talker_layers <= 0 || pred_layers <= 0) {
    return Corrupt("qwen3-tts: incomplete talker_config");
  }
  // The rope sections all see the same position for text and codec rows, so the
  // multimodal RoPE is plain RoPE here.
  codec_bos = static_cast<int>(num(tc, "codec_bos_id", -1));
  codec_eos = static_cast<int>(num(tc, "codec_eos_token_id", -1));
  codec_pad = static_cast<int>(num(tc, "codec_pad_id", -1));
  codec_think = static_cast<int>(num(tc, "codec_think_id", -1));
  codec_nothink = static_cast<int>(num(tc, "codec_nothink_id", -1));
  codec_think_bos = static_cast<int>(num(tc, "codec_think_bos_id", -1));
  codec_think_eos = static_cast<int>(num(tc, "codec_think_eos_id", -1));
  tts_bos = static_cast<int>(num(&cfg, "tts_bos_token_id", -1));
  tts_eos = static_cast<int>(num(&cfg, "tts_eos_token_id", -1));
  tts_pad = static_cast<int>(num(&cfg, "tts_pad_token_id", -1));
  for (int id : {codec_bos, codec_eos, codec_pad, codec_think, codec_nothink, codec_think_bos, codec_think_eos}) {
    if (id < 0 || id >= vocab) return Corrupt("qwen3-tts: codec special id out of range");
  }
  for (int id : {tts_bos, tts_eos, tts_pad}) {
    if (id < 0 || id >= text_vocab) return Corrupt("qwen3-tts: tts special id out of range");
  }
  auto read_map = [&](std::string_view key, std::map<std::string, int>& out) {
    if (const json::Value* m = tc->find(key); m != nullptr && m->is_object()) {
      for (const auto& [k, v] : m->as_object()) {
        if (v.is_number() && v.as_number() >= 0 && v.as_number() < vocab) out[k] = static_cast<int>(v.as_number());
      }
    }
  };
  read_map("codec_language_id", languages);
  read_map("spk_id", speakers);
  if (const json::Value* m = tc->find("spk_is_dialect"); m != nullptr && m->is_object()) {
    for (const auto& [k, v] : m->as_object()) {
      if (v.is_string()) speaker_dialect[k] = v.as_string();
    }
  }
  if (speakers.empty()) return Corrupt("qwen3-tts: config.json lists no speakers");
  if (auto gc = read_text(dir / "generation_config.json"); gc.ok()) {
    if (auto g = json::parse(*gc); g.ok() && g->is_object()) {
      max_frames = static_cast<int>(num(&*g, "max_new_tokens", max_frames));
      temperature = static_cast<float>(num(&*g, "temperature", temperature));
      top_k = static_cast<int>(num(&*g, "top_k", top_k));
      rep_penalty = static_cast<float>(num(&*g, "repetition_penalty", rep_penalty));
      sub_temperature = static_cast<float>(num(&*g, "subtalker_temperature", sub_temperature));
      sub_top_k = static_cast<int>(num(&*g, "subtalker_top_k", sub_top_k));
      if (num(&*g, "top_p", 1.0) != 1.0 || num(&*g, "subtalker_top_p", 1.0) != 1.0) {
        return Unsupported("qwen3-tts: top_p below 1 in generation_config.json is not supported");
      }
    }
  }

  ENGINE_ASSIGN_OR_RETURN(tokenizer, load_qwen3_tts_tokenizer(dir.string(), text_vocab));

  if (threads <= 0) threads = default_speech_threads();
  pool = std::make_unique<ThreadPool>(std::max(threads, 1));
  ENGINE_ASSIGN_OR_RETURN(dev, create_device(DeviceKind::kCpu, *pool));
  ENGINE_ASSIGN_OR_RETURN(st_main, safetensors::SafeTensorsFile::open((dir / "model.safetensors").string()));
  st = st_main.get();
  ENGINE_RETURN_IF_ERROR(load_stack("talker.model.", talker, talker_layers, true, false,
                                    static_cast<float>(num(tc, "rope_theta", 1e6))));
  ENGINE_RETURN_IF_ERROR(load_stack("talker.code_predictor.model.", predictor, pred_layers, true, false,
                                    static_cast<float>(num(pc, "rope_theta", 1e6))));
  ENGINE_RETURN_IF_ERROR(linear("talker.text_projection.linear_fc1", talker.hidden, talker.hidden, text_fc1, true));
  ENGINE_RETURN_IF_ERROR(linear("talker.text_projection.linear_fc2", talker.hidden, talker.hidden, text_fc2, true));
  ENGINE_RETURN_IF_ERROR(linear("talker.codec_head", vocab, talker.hidden, codec_head, false));
  ENGINE_RETURN_IF_ERROR(get("talker.model.codec_embedding.weight", {vocab, talker.hidden}, codec_emb));
  if (predictor.hidden != talker.hidden) {
    ENGINE_RETURN_IF_ERROR(linear("talker.code_predictor.small_to_mtp_projection", predictor.hidden, talker.hidden, mtp_proj, true));
  }
  pred_emb.resize(kGroups - 1);
  pred_heads.resize(kGroups - 1);
  for (int g = 0; g < kGroups - 1; ++g) {
    ENGINE_RETURN_IF_ERROR(get("talker.code_predictor.model.codec_embedding." + std::to_string(g) + ".weight",
                               {pred_vocab, talker.hidden}, pred_emb[static_cast<size_t>(g)]));
    ENGINE_RETURN_IF_ERROR(linear("talker.code_predictor.lm_head." + std::to_string(g), pred_vocab, predictor.hidden,
                                  pred_heads[static_cast<size_t>(g)], false));
  }
  text_emb = st_main->find("talker.model.text_embedding.weight");
  if (text_emb == nullptr || text_emb->dtype_name != "BF16" || text_emb->shape.rank() != 2 ||
      text_emb->shape[0] != text_vocab || text_emb->shape[1] != talker.hidden) {
    return Corrupt("qwen3-tts: talker.model.text_embedding.weight must be bf16 [text_vocab, hidden]");
  }
  ENGINE_RETURN_IF_ERROR(load_codec(dir / "speech_tokenizer"));
  LOG_INFO("Qwen3-TTS: talker {} layers x {}, code predictor {} layers x {}, {} speakers; {:.1f} GB fp32 weights, {} threads",
           talker_layers, talker.hidden, pred_layers, predictor.hidden, speakers.size(), weight_bytes / 1e9, threads);
  return Status::Ok();
}

Status Qwen3TtsModel::Impl::load_codec(const fs::path& dir) {
  ENGINE_ASSIGN_OR_RETURN(std::string cfg_text, read_text(dir / "config.json"));
  ENGINE_ASSIGN_OR_RETURN(json::Value cfg, json::parse(cfg_text));
  const json::Value* dc = cfg.find("decoder_config");
  auto num = [](const json::Value* o, std::string_view key, double def) {
    const json::Value* v = o == nullptr ? nullptr : o->find(key);
    return v != nullptr && v->is_number() ? v->as_number() : def;
  };
  auto ints = [](const json::Value* o, std::string_view key) {
    std::vector<int> out;
    const json::Value* v = o == nullptr ? nullptr : o->find(key);
    if (v != nullptr && v->is_array()) {
      for (const json::Value& e : v->as_array()) out.push_back(e.is_number() ? static_cast<int>(e.as_number()) : 0);
    }
    return out;
  };
  if (dc == nullptr) return Corrupt("qwen3-tts: speech_tokenizer/config.json has no decoder_config");
  codebook_dim = static_cast<int>(num(dc, "codebook_dim", 0));
  latent = static_cast<int>(num(dc, "latent_dim", 0));
  dec_dim = static_cast<int>(num(dc, "decoder_dim", 0));
  cb_size = static_cast<int>(num(dc, "codebook_size", 0));
  codec_tf.hidden = static_cast<int>(num(dc, "hidden_size", 0));
  codec_tf.heads = static_cast<int>(num(dc, "num_attention_heads", 0));
  codec_tf.kv = static_cast<int>(num(dc, "num_key_value_heads", 0));
  codec_tf.hd = static_cast<int>(num(dc, "head_dim", 0));
  codec_tf.ff = static_cast<int>(num(dc, "intermediate_size", 0));
  codec_tf.eps = static_cast<float>(num(dc, "rms_norm_eps", 1e-5));
  codec_tf.window = static_cast<int>(num(dc, "sliding_window", 0));
  const int tf_layers = static_cast<int>(num(dc, "num_hidden_layers", 0));
  const std::vector<int> rates = ints(dc, "upsample_rates"), ratios = ints(dc, "upsampling_ratios");
  if (static_cast<int>(num(dc, "num_quantizers", 0)) != kGroups || static_cast<int>(num(dc, "num_semantic_quantizers", 1)) != 1 ||
      rates != std::vector<int>{8, 5, 4, 3} || ratios != std::vector<int>{2, 2} || codebook_dim <= 0 || latent <= 0 ||
      dec_dim <= 0 || cb_size != pred_vocab || codec_tf.hidden <= 0 || codec_tf.heads <= 0 || codec_tf.kv <= 0 ||
      codec_tf.hd <= 0 || tf_layers <= 0) {
    return Unsupported("qwen3-tts: the speech tokenizer is not the 12 Hz decoder layout");
  }
  ENGINE_ASSIGN_OR_RETURN(st_codec, safetensors::SafeTensorsFile::open((dir / "model.safetensors").string()));
  st = st_codec.get();
  const int half = codebook_dim / 2;
  codebooks.resize(kGroups);
  for (int g = 0; g < kGroups; ++g) {
    const std::string p = g == 0 ? "decoder.quantizer.rvq_first.vq.layers.0._codebook."
                                 : "decoder.quantizer.rvq_rest.vq.layers." + std::to_string(g - 1) + "._codebook.";
    std::vector<float> usage;
    std::vector<float>& cb = codebooks[static_cast<size_t>(g)];
    ENGINE_RETURN_IF_ERROR(get(p + "cluster_usage", {cb_size}, usage));
    ENGINE_RETURN_IF_ERROR(get(p + "embedding_sum", {cb_size, half}, cb));
    for (int i = 0; i < cb_size; ++i) {
      const float u = std::max(usage[static_cast<size_t>(i)], 1e-5f);
      for (int d = 0; d < half; ++d) cb[static_cast<size_t>(i) * half + d] /= u;
    }
  }
  for (const char* which : {"rvq_first", "rvq_rest"}) {
    std::vector<float> w;
    ENGINE_RETURN_IF_ERROR(get(std::string("decoder.quantizer.") + which + ".output_proj.weight", {codebook_dim, half, 1}, w));
    (std::string(which) == "rvq_first" ? rvq_first_out : rvq_rest_out) = F32Weight(w, codebook_dim, half, {}, *pool);
  }
  ENGINE_RETURN_IF_ERROR(conv("decoder.pre_conv.conv", codebook_dim, latent, 3, 1, pre_conv));
  ENGINE_RETURN_IF_ERROR(linear("decoder.pre_transformer.input_proj", codec_tf.hidden, latent, tf_in, true));
  ENGINE_RETURN_IF_ERROR(linear("decoder.pre_transformer.output_proj", latent, codec_tf.hidden, tf_out, true));
  ENGINE_RETURN_IF_ERROR(load_stack("decoder.pre_transformer.", codec_tf, tf_layers, false, true,
                                    static_cast<float>(num(dc, "rope_theta", 10000))));
  for (int i = 0; i < 2; ++i) {
    const std::string p = "decoder.upsample." + std::to_string(i) + ".";
    ENGINE_RETURN_IF_ERROR(convt(p + "0.conv", latent, latent, ratios[static_cast<size_t>(i)], ratios[static_cast<size_t>(i)], ups[i]));
    ConvNeXt& n = nexts[i];
    std::vector<float> w;
    ENGINE_RETURN_IF_ERROR(get(p + "1.dwconv.conv.weight", {latent, 1, 7}, n.dw_w));
    ENGINE_RETURN_IF_ERROR(get(p + "1.dwconv.conv.bias", {latent}, n.dw_b));
    ENGINE_RETURN_IF_ERROR(get(p + "1.norm.weight", {latent}, n.ln_w));
    ENGINE_RETURN_IF_ERROR(get(p + "1.norm.bias", {latent}, n.ln_b));
    ENGINE_RETURN_IF_ERROR(get(p + "1.gamma", {latent}, n.gamma));
    ENGINE_RETURN_IF_ERROR(linear(p + "1.pwconv1", 4 * latent, latent, n.pw1, true));
    ENGINE_RETURN_IF_ERROR(linear(p + "1.pwconv2", latent, 4 * latent, n.pw2, true));
  }
  ENGINE_RETURN_IF_ERROR(conv("decoder.decoder.0.conv", latent, dec_dim, 7, 1, dec_in));
  for (int i = 0; i < 4; ++i) {
    const int in = dec_dim >> i, out = dec_dim >> (i + 1), r = rates[static_cast<size_t>(i)];
    const std::string p = "decoder.decoder." + std::to_string(i + 1) + ".block.";
    DecBlock& b = blocks[i];
    ENGINE_RETURN_IF_ERROR(snake(p + "0", in, b.act));
    ENGINE_RETURN_IF_ERROR(convt(p + "1.conv", in, out, 2 * r, r, b.up));
    const int dils[3] = {1, 3, 9};
    for (int u = 0; u < 3; ++u) {
      const std::string up = p + std::to_string(u + 2) + ".";
      ENGINE_RETURN_IF_ERROR(snake(up + "act1", out, b.res[u].act1));
      ENGINE_RETURN_IF_ERROR(snake(up + "act2", out, b.res[u].act2));
      ENGINE_RETURN_IF_ERROR(conv(up + "conv1.conv", out, out, 7, dils[u], b.res[u].conv1));
      ENGINE_RETURN_IF_ERROR(conv(up + "conv2.conv", out, out, 1, 1, b.res[u].conv2));
    }
  }
  const int out_dim = dec_dim >> 4;
  ENGINE_RETURN_IF_ERROR(snake("decoder.decoder.5", out_dim, final_act));
  ENGINE_RETURN_IF_ERROR(conv("decoder.decoder.6.conv", out_dim, 1, 7, 1, dec_out));
  return Status::Ok();
}

// ---- codec decoder ----------------------------------------------------------------

Result<std::vector<float>> Qwen3TtsModel::Impl::decode_chunk(std::span<const int32_t> codes, int64_t t) {
  const int half = codebook_dim / 2;
  // RVQ: the first (semantic) codebook and the 15 acoustic ones, each summed and projected.
  std::vector<float> first(static_cast<size_t>(t) * half, 0.0f), rest(first.size(), 0.0f);
  for (int64_t i = 0; i < t; ++i) {
    for (int g = 0; g < kGroups; ++g) {
      const int32_t c = codes[static_cast<size_t>(i * kGroups + g)];
      if (c < 0 || c >= cb_size) return InvalidArgument("qwen3-tts: codec code out of range");
      const float* e = codebooks[static_cast<size_t>(g)].data() + static_cast<size_t>(c) * half;
      float* dst = (g == 0 ? first : rest).data() + i * half;
      for (int d = 0; d < half; ++d) dst[d] += e[d];
    }
  }
  std::vector<float> q(static_cast<size_t>(t) * codebook_dim), q2(q.size());
  apply(rvq_first_out, first.data(), t, q.data());
  apply(rvq_rest_out, rest.data(), t, q2.data());
  for (size_t i = 0; i < q.size(); ++i) q[i] += q2[i];
  std::vector<float> x = run_conv(pre_conv, q, t);  // [t][latent]
  // Sliding-window transformer.
  std::vector<float> h(static_cast<size_t>(t) * codec_tf.hidden);
  apply(tf_in, x.data(), t, h.data());
  Cache cache;
  cache.reset(codec_tf.layers.size());
  forward(codec_tf, h, t, cache);
  apply(tf_out, h.data(), t, x.data());
  // Upsampling: 2 x (transposed conv, ConvNeXt), then the decoder blocks.
  int64_t tt = t;
  for (int i = 0; i < 2; ++i) {
    x = run_convt(ups[i], x, tt);
    tt *= ups[i].stride;
    run_convnext(nexts[i], x, tt);
  }
  x = run_conv(dec_in, x, tt);
  for (DecBlock& b : blocks) {
    run_snake(b.act, x, tt);
    x = run_convt(b.up, x, tt);
    tt *= b.up.stride;
    for (ResUnit& u : b.res) {
      std::vector<float> r = x;
      run_snake(u.act1, r, tt);
      r = run_conv(u.conv1, r, tt);
      run_snake(u.act2, r, tt);
      r = run_conv(u.conv2, r, tt);
      for (size_t i = 0; i < x.size(); ++i) x[i] += r[i];
    }
  }
  run_snake(final_act, x, tt);
  std::vector<float> wav = run_conv(dec_out, x, tt);
  for (float& v : wav) v = std::clamp(v, -1.0f, 1.0f);
  return wav;
}

Result<std::vector<float>> Qwen3TtsModel::Impl::decode(std::span<const int32_t> codes) {
  if (codes.size() % kGroups != 0) return InvalidArgument("qwen3-tts: codes must be [frames][16]");
  const auto frames = static_cast<int64_t>(codes.size() / kGroups);
  const int64_t up = 1920;
  std::vector<float> out;
  out.reserve(static_cast<size_t>(frames * up));
  for (int64_t start = 0; start < frames;) {  // chunked_decode: 300 frames with 25 of left context
    const int64_t end = std::min<int64_t>(start + kChunk, frames);
    const int64_t ctx = start - kLeftContext > 0 ? kLeftContext : start;
    ENGINE_ASSIGN_OR_RETURN(std::vector<float> w,
                            decode_chunk(codes.subspan(static_cast<size_t>((start - ctx) * kGroups),
                                                       static_cast<size_t>((end - start + ctx) * kGroups)),
                                         end - start + ctx));
    out.insert(out.end(), w.begin() + ctx * up, w.end());
    start = end;
  }
  return out;
}

// ---- talker -----------------------------------------------------------------------

void Qwen3TtsModel::Impl::text_embed(std::span<const TokenId> ids, std::vector<float>& out) {
  const int h = talker.hidden;
  const auto m = static_cast<int64_t>(ids.size());
  std::vector<float> e(static_cast<size_t>(m) * h), mid(e.size());
  const auto* base = st_main->file().data() + text_emb->offset;
  for (int64_t i = 0; i < m; ++i) {
    const auto* row = base + static_cast<int64_t>(ids[static_cast<size_t>(i)]) * h * 2;
    for (int d = 0; d < h; ++d) {
      uint16_t v;
      std::memcpy(&v, row + d * 2, 2);
      e[static_cast<size_t>(i * h + d)] = bf16_to_fp32(v);
    }
  }
  apply(text_fc1, e.data(), m, mid.data());
  for (float& z : mid) z = silu(z);
  out.resize(e.size());
  apply(text_fc2, mid.data(), m, out.data());
}

Result<Qwen3TtsModel::Impl::Prompt> Qwen3TtsModel::Impl::build_prompt(std::string_view text, const SpeechOptions& opts) {
  const int h = talker.hidden;
  std::string speaker = opts.voice;
  std::transform(speaker.begin(), speaker.end(), speaker.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (speaker.empty()) speaker = speakers.count("ryan") ? "ryan" : speakers.begin()->first;
  auto sp = speakers.find(speaker);
  if (sp == speakers.end()) {
    std::string names;
    for (const auto& [n, id] : speakers) names += (names.empty() ? "" : ", ") + n;
    return InvalidArgument("no speaker named '" + opts.voice + "' (speakers: " + names + ")");
  }
  std::string lang = opts.language;
  std::transform(lang.begin(), lang.end(), lang.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lang == "en") lang = "english";
  if (lang == "zh") lang = "chinese";
  int lang_id = -1;
  if (!lang.empty() && lang != "auto") {
    auto it = languages.find(lang);
    if (it == languages.end()) {
      std::string names;
      for (const auto& [n, id] : languages) names += (names.empty() ? "" : ", ") + n;
      return InvalidArgument("unsupported language '" + opts.language + "' (auto, " + names + ")");
    }
    lang_id = it->second;
  }
  if ((lang.empty() || lang == "auto" || lang == "chinese")) {
    if (auto d = speaker_dialect.find(speaker); d != speaker_dialect.end()) {
      if (auto it = languages.find(d->second); it != languages.end()) lang_id = it->second;
    }
  }
  // "<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n": the role is
  // its first 3 tokens, the text everything up to the last 5.
  std::vector<TokenId> ids;
  const std::string templ = "<|im_start|>assistant\n" + std::string(text) + "<|im_end|>\n<|im_start|>assistant\n";
  // The template is trusted, but the user's text must not inject control tokens:
  // encode its parts separately.
  {
    std::vector<TokenId> a, b, c;
    ENGINE_RETURN_IF_ERROR(tokenizer->encode("<|im_start|>assistant\n", false, true, a));
    ENGINE_RETURN_IF_ERROR(tokenizer->encode(text, false, false, b));
    ENGINE_RETURN_IF_ERROR(tokenizer->encode("<|im_end|>\n<|im_start|>assistant\n", false, true, c));
    if (a.size() != 3 || c.size() != 5) return Internal("qwen3-tts: unexpected chat template tokens");
    ids = a;
    ids.insert(ids.end(), b.begin(), b.end());
    ids.insert(ids.end(), c.begin(), c.end());
  }
  (void)templ;
  const std::span<const TokenId> role(ids.data(), 3), body(ids.data() + 3, ids.size() - 8);
  if (body.empty()) return InvalidArgument("nothing to say");
  Prompt pr;
  std::vector<float> specials;
  const TokenId sp_ids[3] = {tts_bos, tts_eos, tts_pad};
  text_embed(sp_ids, specials);
  const float* bos_e = specials.data();
  const float* eos_e = specials.data() + h;
  const float* pad_e = specials.data() + 2 * h;
  pr.pad.assign(pad_e, pad_e + h);
  auto codec_row = [&](int id) { return codec_emb.data() + static_cast<size_t>(id) * h; };
  auto push = [&](const float* a, const float* b) {
    for (int d = 0; d < h; ++d) pr.embeds.push_back(a[d] + (b != nullptr ? b[d] : 0.0f));
    ++pr.rows;
  };
  // Instruction first: "<|im_start|>user\n{instruct}<|im_end|>\n".
  if (!opts.instruct.empty()) {
    std::vector<TokenId> a, b, c;
    ENGINE_RETURN_IF_ERROR(tokenizer->encode("<|im_start|>user\n", false, true, a));
    ENGINE_RETURN_IF_ERROR(tokenizer->encode(opts.instruct, false, false, b));
    ENGINE_RETURN_IF_ERROR(tokenizer->encode("<|im_end|>\n", false, true, c));
    a.insert(a.end(), b.begin(), b.end());
    a.insert(a.end(), c.begin(), c.end());
    std::vector<float> ins;
    text_embed(a, ins);
    for (size_t r = 0; r < a.size(); ++r) push(ins.data() + r * h, nullptr);
  }
  std::vector<float> role_e;
  text_embed(role, role_e);
  for (int r = 0; r < 3; ++r) push(role_e.data() + r * h, nullptr);
  // Codec prefix: think tags (with the language), the speaker, pad and bos.
  std::vector<int> codec_ids = lang_id < 0 ? std::vector<int>{codec_nothink, codec_think_bos, codec_think_eos}
                                           : std::vector<int>{codec_think, codec_think_bos, lang_id, codec_think_eos};
  codec_ids.push_back(sp->second);
  codec_ids.push_back(codec_pad);
  codec_ids.push_back(codec_bos);
  const size_t L = codec_ids.size();
  for (size_t i = 0; i + 1 < L; ++i) push(i + 2 < L ? pad_e : bos_e, codec_row(codec_ids[i]));
  // Non-streaming text: every text token and tts_eos over codec_pad, then tts_pad over codec_bos.
  std::vector<float> body_e;
  text_embed(body, body_e);
  for (size_t r = 0; r < body.size(); ++r) push(body_e.data() + r * h, codec_row(codec_pad));
  push(eos_e, codec_row(codec_pad));
  push(pad_e, codec_row(codec_bos));
  return pr;
}

int32_t Qwen3TtsModel::Impl::pick(std::vector<float>& logits, bool sample, float temp, int k, std::mt19937_64& rng) {
  if (!sample) return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  for (float& v : logits) v /= temp;
  // top-k: keep the logits at least as large as the k-th largest.
  std::vector<float> sorted(logits);
  const int kk = std::min<int>(k, static_cast<int>(sorted.size()));
  std::nth_element(sorted.begin(), sorted.begin() + (kk - 1), sorted.end(), std::greater<float>());
  const float kth = sorted[static_cast<size_t>(kk - 1)];
  float mx = -INFINITY;
  for (float v : logits) mx = std::max(mx, v);
  std::vector<double> p(logits.size(), 0.0);
  double sum = 0;
  for (size_t i = 0; i < logits.size(); ++i) {
    if (logits[i] >= kth && std::isfinite(logits[i])) sum += p[i] = std::exp(static_cast<double>(logits[i] - mx));
  }
  std::uniform_real_distribution<double> uni(0.0, sum);
  double r = uni(rng);
  for (size_t i = 0; i < p.size(); ++i) {
    if (p[i] == 0) continue;
    if (r < p[i]) return static_cast<int32_t>(i);
    r -= p[i];
  }
  for (size_t i = p.size(); i-- > 0;) {
    if (p[i] > 0) return static_cast<int32_t>(i);
  }
  return 0;
}

// The code predictor for one frame: [talker hidden, codec_embedding(c0)] then one
// step per remaining codebook. Fills codes[1..15].
void Qwen3TtsModel::Impl::predict_codes(const float* talker_hidden, int32_t c0, bool sample, std::mt19937_64& rng,
                                        int32_t* codes) {
  const int th = talker.hidden, ph = predictor.hidden;
  Cache cache;
  cache.reset(predictor.layers.size());
  std::vector<float> in(static_cast<size_t>(2) * th), x(static_cast<size_t>(2) * ph), logits(static_cast<size_t>(pred_vocab));
  std::memcpy(in.data(), talker_hidden, sizeof(float) * th);
  std::memcpy(in.data() + th, codec_emb.data() + static_cast<size_t>(c0) * th, sizeof(float) * th);
  auto project = [&](const float* src, int64_t m) {
    x.resize(static_cast<size_t>(m) * ph);
    if (ph == th) {
      std::memcpy(x.data(), src, sizeof(float) * static_cast<size_t>(m) * th);
    } else {
      apply(mtp_proj, src, m, x.data());
    }
  };
  project(in.data(), 2);
  forward(predictor, x, 2, cache);
  for (int g = 0; g < kGroups - 1; ++g) {
    const float* last = x.data() + (x.size() / static_cast<size_t>(ph) - 1) * ph;
    apply(pred_heads[static_cast<size_t>(g)], last, 1, logits.data());
    codes[g + 1] = pick(logits, sample, sub_temperature, sub_top_k, rng);
    if (g + 1 == kGroups - 1) break;
    const float* e = pred_emb[static_cast<size_t>(g)].data() + static_cast<size_t>(codes[g + 1]) * th;
    project(e, 1);
    forward(predictor, x, 1, cache);
  }
}

// The talker's input for the next step: the sum of the frame's 16 code embeddings and tts_pad.
void Qwen3TtsModel::Impl::frame_embedding(const int32_t* codes, const std::vector<float>& pad, std::vector<float>& out) {
  const int h = talker.hidden;
  out.assign(pad.begin(), pad.end());
  // Summed in the reference's order: codec_embedding(c0), the 15 predictor embeddings, then tts_pad.
  std::vector<float> s(static_cast<size_t>(h), 0.0f);
  const float* e0 = codec_emb.data() + static_cast<size_t>(codes[0]) * h;
  for (int d = 0; d < h; ++d) s[static_cast<size_t>(d)] = e0[d];
  for (int g = 1; g < kGroups; ++g) {
    const float* e = pred_emb[static_cast<size_t>(g - 1)].data() + static_cast<size_t>(codes[g]) * h;
    for (int d = 0; d < h; ++d) s[static_cast<size_t>(d)] += e[d];
  }
  for (int d = 0; d < h; ++d) out[static_cast<size_t>(d)] = s[static_cast<size_t>(d)] + pad[static_cast<size_t>(d)];
}

// ---- public -------------------------------------------------------------------------

Qwen3TtsModel::Qwen3TtsModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Qwen3TtsModel::~Qwen3TtsModel() = default;

Result<std::unique_ptr<Qwen3TtsModel>> Qwen3TtsModel::load(const std::string& path, int threads) {
  auto impl = std::make_unique<Impl>();
  ENGINE_RETURN_IF_ERROR(impl->load(path, threads));
  return std::unique_ptr<Qwen3TtsModel>(new Qwen3TtsModel(std::move(impl)));
}

int64_t Qwen3TtsModel::weight_bytes() const { return impl_->weight_bytes; }

std::vector<std::string> Qwen3TtsModel::voices() const {
  std::vector<std::string> out;
  for (const auto& [name, id] : impl_->speakers) out.push_back(name);
  return out;
}

Result<std::vector<int32_t>> Qwen3TtsModel::generate_codes(std::string_view input, const SpeechOptions& opts) {
  std::lock_guard<std::mutex> lock(mu_);
  Impl& m = *impl_;
  ENGINE_ASSIGN_OR_RETURN(Impl::Prompt pr, m.build_prompt(input, opts));
  std::mt19937_64 rng(opts.seed != 0 ? opts.seed : std::random_device{}());
  const int h = m.talker.hidden;
  Impl::Cache cache;
  cache.reset(m.talker.layers.size());
  std::vector<float> x = pr.embeds, logits(static_cast<size_t>(m.vocab)), hidden(static_cast<size_t>(h));
  m.forward(m.talker, x, pr.rows, cache);
  std::vector<int32_t> codes, firsts;
  for (int step = 0; step < m.max_frames; ++step) {
    const float* last = x.data() + (x.size() / static_cast<size_t>(h) - 1) * h;
    std::memcpy(hidden.data(), last, sizeof(float) * h);
    m.apply(m.codec_head, last, 1, logits.data());
    // HF's processors in order: repetition penalty over the first codes so far,
    // suppressed control codes (all but EOS in the top 1024), EOS blocked for 2 steps.
    std::vector<int32_t> seen(firsts);
    std::sort(seen.begin(), seen.end());
    seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
    for (int32_t t : seen) {
      float& v = logits[static_cast<size_t>(t)];
      v = v < 0 ? v * m.rep_penalty : v / m.rep_penalty;
    }
    for (int i = std::max(0, m.vocab - 1024); i < m.vocab; ++i) {
      if (i != m.codec_eos) logits[static_cast<size_t>(i)] = -INFINITY;
    }
    if (step < 2) logits[static_cast<size_t>(m.codec_eos)] = -INFINITY;
    const int32_t c0 = m.pick(logits, opts.sample, m.temperature, m.top_k, rng);
    if (c0 == m.codec_eos) break;
    int32_t frame[kGroups];
    frame[0] = c0;
    m.predict_codes(hidden.data(), c0, opts.sample, rng, frame);
    codes.insert(codes.end(), frame, frame + kGroups);
    firsts.push_back(c0);
    std::vector<float> e;
    m.frame_embedding(frame, pr.pad, e);
    x = std::move(e);
    m.forward(m.talker, x, 1, cache);
  }
  return codes;
}

Result<std::vector<float>> Qwen3TtsModel::talker_logits(std::string_view input, const SpeechOptions& opts,
                                                        std::span<const int32_t> codes) {
  std::lock_guard<std::mutex> lock(mu_);
  Impl& m = *impl_;
  if (codes.size() % kGroups != 0) return InvalidArgument("codes must be [frames][16]");
  ENGINE_ASSIGN_OR_RETURN(Impl::Prompt pr, m.build_prompt(input, opts));
  const int h = m.talker.hidden;
  Impl::Cache cache;
  cache.reset(m.talker.layers.size());
  std::vector<float> x = pr.embeds, out, logits(static_cast<size_t>(m.vocab));
  m.forward(m.talker, x, pr.rows, cache);
  const size_t frames = codes.size() / kGroups;
  for (size_t f = 0;; ++f) {
    const float* last = x.data() + (x.size() / static_cast<size_t>(h) - 1) * h;
    m.apply(m.codec_head, last, 1, logits.data());
    out.insert(out.end(), logits.begin(), logits.end());
    if (f == frames) break;
    std::vector<float> e;
    m.frame_embedding(codes.data() + f * kGroups, pr.pad, e);
    x = std::move(e);
    m.forward(m.talker, x, 1, cache);
  }
  return out;
}

Result<std::vector<float>> Qwen3TtsModel::decode_codes(std::span<const int32_t> codes) {
  std::lock_guard<std::mutex> lock(mu_);
  return impl_->decode(codes);
}

Result<SpeechAudio> Qwen3TtsModel::synthesize(std::string_view input, const SpeechOptions& opts) {
  if (opts.phonemes) return InvalidArgument("Qwen3-TTS reads text, not phonemes");
  if (opts.speed != 1.0f) return InvalidArgument("Qwen3-TTS has no speed control (use an instruction such as \"Speak slowly\")");
  SpeechAudio out;
  out.sample_rate = kRate;
  auto t0 = std::chrono::steady_clock::now();
  ENGINE_ASSIGN_OR_RETURN(std::vector<int32_t> codes, generate_codes(input, opts));
  out.g2p_ms = 0;
  out.model_ms = ms_since(t0);
  if (codes.empty()) return InvalidArgument("the model produced no audio for this input");
  ENGINE_ASSIGN_OR_RETURN(out.pcm, decode_codes(codes));
  out.model_ms = ms_since(t0);
  out.chunks = 1;
  return out;
}

}  // namespace dynalm::audio
