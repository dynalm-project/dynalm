#include "audio/lfm3_audio.h"

#include <algorithm>
#include <cmath>
#include <thread>

#include "dynacore/device/device_registry.h"
#include "dynacore/kernel/kernel_plan.h"
#include "dynacore/quantization/dequant.h"

namespace dynalm::audio {
namespace {

constexpr int kRate = 16000, kFft = 400, kHop = 160, kBins = kFft / 2 + 1;
constexpr double kPi = 3.14159265358979323846;
constexpr float kRopeBase = 1000000.0f;  // llama.cpp: fixed for lfm3a (checked by its converter)

TensorView view2d(float* data, int64_t rows, int64_t cols) {
  return TensorView(data, TensorLayout::contiguous(DType::kF32, {rows, cols}).value());
}

void rms_rows(const float* x, int64_t rows, int64_t n, const float* w, float eps, float* y) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * n;
    double ss = 0;
    for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(xr[i]) * xr[i];
    const auto inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + eps));
    float* yr = y + r * n;
    for (int64_t i = 0; i < n; ++i) yr[i] = xr[i] * inv * w[i];
  }
}

float silu(float v) { return v / (1.0f + std::exp(-v)); }

int64_t mel_frames(int64_t samples) {
  if (samples <= 0) return 0;
  if (samples <= kFft) return 1;
  return (samples - kFft + kHop - 1) / kHop + 1;  // the last hop completed with zeros
}

int64_t half(int64_t n) { return (n + 1) / 2; }  // 3 x 3, stride 2, padding 1

}  // namespace

Result<std::unique_ptr<AudioEncoder>> load_audio_encoder(const std::string& mmproj_path, int threads) {
  ENGINE_ASSIGN_OR_RETURN(std::unique_ptr<Lfm3AudioEncoder> lfm3, Lfm3AudioEncoder::load(mmproj_path, threads));
  if (lfm3 != nullptr) return std::unique_ptr<AudioEncoder>(std::move(lfm3));
  return std::unique_ptr<AudioEncoder>();
}

Lfm3AudioEncoder::~Lfm3AudioEncoder() = default;

Result<std::unique_ptr<Lfm3AudioEncoder>> Lfm3AudioEncoder::load(const std::string& mmproj_path, int threads) {
  ENGINE_ASSIGN_OR_RETURN(std::unique_ptr<gguf::GgufFile> f, gguf::GgufFile::open(mmproj_path));
  if (auto has = f->get_bool("clip.has_audio_encoder"); !has.ok() || !*has) return std::unique_ptr<Lfm3AudioEncoder>();
  auto proj = f->get_string("clip.audio.projector_type");
  if (!proj.ok() || *proj != "lfm3a") return std::unique_ptr<Lfm3AudioEncoder>();
  std::unique_ptr<Lfm3AudioEncoder> m(new Lfm3AudioEncoder());
  Lfm3AudioConfig& c = m->cfg_;
  const auto get_int = [&](std::string_view key, int32_t& out) -> Status {
    ENGINE_ASSIGN_OR_RETURN(int64_t v, f->get_int(key));
    if (v <= 0 || v > (1 << 20)) return Corrupt(std::string(key) + " is out of range");
    out = static_cast<int32_t>(v);
    return Status::Ok();
  };
  ENGINE_RETURN_IF_ERROR(get_int("clip.audio.num_mel_bins", c.mels));
  ENGINE_RETURN_IF_ERROR(get_int("clip.audio.embedding_length", c.hidden));
  ENGINE_RETURN_IF_ERROR(get_int("clip.audio.feed_forward_length", c.ff));
  ENGINE_RETURN_IF_ERROR(get_int("clip.audio.block_count", c.layers));
  ENGINE_RETURN_IF_ERROR(get_int("clip.audio.attention.head_count", c.heads));
  ENGINE_RETURN_IF_ERROR(get_int("clip.audio.attention.head_count_kv", c.kv_heads));
  ENGINE_RETURN_IF_ERROR(get_int("clip.audio.projection_dim", c.proj_dim));
  ENGINE_RETURN_IF_ERROR(get_int("clip.audio.window_size", c.window));
  if (auto eps = f->get_float("clip.audio.attention.layer_norm_epsilon"); eps.ok()) c.eps = static_cast<float>(*eps);
  if (c.hidden % c.heads != 0 || c.heads % c.kv_heads != 0 || (c.hidden / c.heads) % 2 != 0 || c.mels % 8 != 0) {
    return Corrupt("lfm3a: invalid head or mel counts");
  }
  ENGINE_RETURN_IF_ERROR(m->bind(*f));
  m->file_ = std::move(f);
  m->info_ = {"lfm3a", c.layers, c.proj_dim, "", "", "<|audio|>"};
  const int n = threads > 0 ? threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  m->pool_ = std::make_unique<ThreadPool>(n);
  ENGINE_ASSIGN_OR_RETURN(m->cpu_, create_device(DeviceKind::kCpu, *m->pool_));
  // fp32 activations at every row count (a short clip's few rows would take
  // the int8 decode kernels).
  KernelPlan plan = KernelPlan::defaults();
  plan.int8_decode_max_rows = 0;
  m->cpu_->set_kernel_plan(plan);

  // Slaney mel filters with area normalization over 0 .. 8 kHz; periodic
  // 400-sample Hann window (as mtmd_audio_preprocessor_lfm3a).
  auto hz_to_mel = [](double f_hz) { return f_hz < 1000.0 ? f_hz * 3.0 / 200.0 : 15.0 + std::log(f_hz / 1000.0) / (std::log(6.4) / 27.0); };
  auto mel_to_hz = [](double mm) { return mm < 15.0 ? mm * 200.0 / 3.0 : 1000.0 * std::exp((mm - 15.0) * (std::log(6.4) / 27.0)); };
  std::vector<double> hz(static_cast<size_t>(c.mels + 2));
  const double lo = hz_to_mel(0.0), hi = hz_to_mel(kRate / 2.0);
  for (int i = 0; i < c.mels + 2; ++i) hz[static_cast<size_t>(i)] = mel_to_hz(lo + (hi - lo) * (static_cast<double>(i) / (c.mels + 1)));
  m->filters_.assign(static_cast<size_t>(c.mels) * kBins, 0.0f);
  for (int mm = 0; mm < c.mels; ++mm) {
    const double fl = hz[static_cast<size_t>(mm)], fc = hz[static_cast<size_t>(mm + 1)], fr = hz[static_cast<size_t>(mm + 2)];
    const double enorm = 2.0 / std::max(1e-30, fr - fl);
    for (int k = 0; k < kBins; ++k) {
      const double fk = k * (static_cast<double>(kRate) / kFft);
      double w = 0;
      if (fk >= fl && fk <= fc) {
        w = (fk - fl) / std::max(1e-30, fc - fl);
      } else if (fk > fc && fk <= fr) {
        w = (fr - fk) / std::max(1e-30, fr - fc);
      }
      m->filters_[static_cast<size_t>(mm) * kBins + static_cast<size_t>(k)] = static_cast<float>(w * enorm);
    }
  }
  m->window_.resize(kFft);
  m->cos_.resize(kFft);
  m->sin_.resize(kFft);
  for (int i = 0; i < kFft; ++i) {
    m->window_[static_cast<size_t>(i)] = static_cast<float>(0.5 * (1.0 - std::cos((2.0 * kPi * i) / kFft)));
    m->cos_[static_cast<size_t>(i)] = std::cos(2.0 * kPi * i / kFft);
    m->sin_[static_cast<size_t>(i)] = std::sin(2.0 * kPi * i / kFft);
  }
  return m;
}

Status Lfm3AudioEncoder::bind(const gguf::GgufFile& f) {
  const Lfm3AudioConfig& c = cfg_;
  const int64_t H = c.hidden, F = c.ff, P = c.proj_dim, hd = c.hidden / c.heads, kvd = hd * c.kv_heads;
  const auto info_of = [&](const std::string& name) -> Result<const gguf::TensorInfo*> {
    const gguf::TensorInfo* info = f.find_tensor(name);
    if (info == nullptr) return Corrupt("mmproj: missing tensor " + name);
    return info;
  };
  const auto matrix = [&](const std::string& name, TensorShape shape) -> Result<TensorView> {
    ENGINE_ASSIGN_OR_RETURN(const gguf::TensorInfo* info, info_of(name));
    if (!(info->shape == shape)) {
      return Corrupt("mmproj: " + name + " has shape " + info->shape.to_string() + ", expected " + shape.to_string());
    }
    ENGINE_ASSIGN_OR_RETURN(Tensor t, f.load_tensor(*info));
    owned_.push_back(t);
    return t.view();
  };
  const auto host = [&](const std::string& name, int64_t numel, std::vector<float>& out) -> Status {
    ENGINE_ASSIGN_OR_RETURN(const gguf::TensorInfo* info, info_of(name));
    if (info->shape.numel() != numel) return Corrupt("mmproj: " + name + " has shape " + info->shape.to_string());
    ENGINE_ASSIGN_OR_RETURN(Tensor t, f.load_tensor(*info));
    out.resize(static_cast<size_t>(numel));
    if (!dequantize_row(t.dtype(), t.data(), out.data(), numel)) return Unsupported("mmproj: " + name + " has an unsupported type");
    return Status::Ok();
  };
  ENGINE_ASSIGN_OR_RETURN(const gguf::TensorInfo* c0, info_of("a.conv1d.0.weight"));
  if (c0->shape.rank() != 4) return Corrupt("mmproj: bad a.conv1d.0.weight");
  cfg_.channels = static_cast<int32_t>(c0->shape[0]);
  const int64_t C = c.channels;
  ENGINE_RETURN_IF_ERROR(host("a.conv1d.0.weight", C * 9, conv_w_[0]));
  ENGINE_RETURN_IF_ERROR(host("a.conv1d.0.bias", C, conv_b_[0]));
  for (int s = 1; s <= 2; ++s) {
    const int dw = 3 * s - 1, pw = 3 * s;  // conv1d.2 / .3 and conv1d.5 / .6
    ENGINE_RETURN_IF_ERROR(host("a.conv1d." + std::to_string(dw) + ".weight", C * 9, conv_w_[s]));
    ENGINE_RETURN_IF_ERROR(host("a.conv1d." + std::to_string(dw) + ".bias", C, conv_b_[s]));
    ENGINE_RETURN_IF_ERROR(host("a.conv1d." + std::to_string(pw) + ".weight", C * C, pw_w_[s - 1]));
    ENGINE_RETURN_IF_ERROR(host("a.conv1d." + std::to_string(pw) + ".bias", C, pw_b_[s - 1]));
  }
  ENGINE_ASSIGN_OR_RETURN(pre_out_, matrix("a.pre_encode.out.weight", TensorShape{H, C * (c.mels / 8)}));
  ENGINE_RETURN_IF_ERROR(host("a.pre_encode.out.bias", H, pre_out_b_));
  layers_.resize(static_cast<size_t>(c.layers));
  for (int32_t l = 0; l < c.layers; ++l) {
    Layer& L = layers_[static_cast<size_t>(l)];
    const std::string p = "a.blk." + std::to_string(l) + ".";
    ENGINE_RETURN_IF_ERROR(host(p + "ln1.weight", H, L.ln1));
    ENGINE_RETURN_IF_ERROR(host(p + "ln2.weight", H, L.ln2));
    L.conv = f.find_tensor(p + "conv_dw.weight") != nullptr;
    if (L.conv) {
      ENGINE_ASSIGN_OR_RETURN(const gguf::TensorInfo* dw, info_of(p + "conv_dw.weight"));
      if (dw->shape.rank() != 2 || dw->shape[0] != H || dw->shape[1] < 2) return Corrupt("mmproj: bad " + p + "conv_dw.weight");
      ENGINE_RETURN_IF_ERROR(host(p + "conv_dw.weight", dw->shape.numel(), L.conv_dw));
      ENGINE_ASSIGN_OR_RETURN(L.pw1, matrix(p + "conv_pw1.weight", TensorShape{3 * H, H}));
      ENGINE_ASSIGN_OR_RETURN(L.pw2, matrix(p + "conv_pw2.weight", TensorShape{H, H}));
    } else {
      ENGINE_ASSIGN_OR_RETURN(L.q, matrix(p + "attn_q.weight", TensorShape{H, H}));
      ENGINE_ASSIGN_OR_RETURN(L.k, matrix(p + "attn_k.weight", TensorShape{kvd, H}));
      ENGINE_ASSIGN_OR_RETURN(L.v, matrix(p + "attn_v.weight", TensorShape{kvd, H}));
      ENGINE_ASSIGN_OR_RETURN(L.o, matrix(p + "attn_out.weight", TensorShape{H, H}));
      ENGINE_RETURN_IF_ERROR(host(p + "attn_q_norm.weight", hd, L.q_norm));
      ENGINE_RETURN_IF_ERROR(host(p + "attn_k_norm.weight", hd, L.k_norm));
    }
    ENGINE_ASSIGN_OR_RETURN(L.gate, matrix(p + "ffn_gate.weight", TensorShape{F, H}));
    ENGINE_ASSIGN_OR_RETURN(L.up, matrix(p + "ffn_up.weight", TensorShape{F, H}));
    ENGINE_ASSIGN_OR_RETURN(L.down, matrix(p + "ffn_down.weight", TensorShape{H, F}));
  }
  ENGINE_RETURN_IF_ERROR(host("a.post_ln.weight", H, post_ln_));
  ENGINE_RETURN_IF_ERROR(host("mm.a.mlp.0.weight", H, mm0_w_));
  ENGINE_RETURN_IF_ERROR(host("mm.a.mlp.0.bias", H, mm0_b_));
  ENGINE_ASSIGN_OR_RETURN(mm1_, matrix("mm.a.mlp.1.weight", TensorShape{P, H}));
  ENGINE_RETURN_IF_ERROR(host("mm.a.mlp.1.bias", P, mm1_b_));
  ENGINE_ASSIGN_OR_RETURN(mm3_, matrix("mm.a.mlp.3.weight", TensorShape{P, P}));
  ENGINE_RETURN_IF_ERROR(host("mm.a.mlp.3.bias", P, mm3_b_));
  return Status::Ok();
}

int32_t Lfm3AudioEncoder::rows_for(int64_t samples) const {
  return static_cast<int32_t>(half(half(half(mel_frames(samples)))));
}

std::vector<float> Lfm3AudioEncoder::log_mel(std::span<const float> pcm, int64_t& frames) const {
  const auto n = static_cast<int64_t>(pcm.size());
  frames = mel_frames(n);
  if (frames <= 0) return {};
  std::vector<float> x(static_cast<size_t>((frames - 1) * kHop + kFft), 0.0f);
  std::copy(pcm.begin(), pcm.end(), x.begin());
  const int mels = cfg_.mels;
  std::vector<float> out(static_cast<size_t>(frames * mels));
  pool_->parallel_for(static_cast<size_t>(frames), 8, [&](size_t f0, size_t f1) {
    std::vector<double> w(kFft), power(kBins);
    for (size_t fi = f0; fi < f1; ++fi) {
      const float* s = x.data() + fi * kHop;
      for (int i = 0; i < kFft; ++i) w[static_cast<size_t>(i)] = static_cast<double>(s[i]) * window_[static_cast<size_t>(i)];
      // A direct DFT (400 points), as llama.cpp's matrix form.
      for (int k = 0; k < kBins; ++k) {
        double re = 0, im = 0;
        for (int j = 0; j < kFft; ++j) {
          const auto q = static_cast<size_t>((j * k) % kFft);
          re += w[static_cast<size_t>(j)] * cos_[q];
          im += w[static_cast<size_t>(j)] * sin_[q];
        }
        power[static_cast<size_t>(k)] = re * re + im * im;
      }
      for (int mm = 0; mm < mels; ++mm) {
        const float* fl = filters_.data() + static_cast<size_t>(mm) * kBins;
        double acc = 0;
        for (int k = 0; k < kBins; ++k) acc += fl[k] * power[static_cast<size_t>(k)];
        out[fi * static_cast<size_t>(mels) + static_cast<size_t>(mm)] =
            static_cast<float>((std::log10(std::max(acc, 1e-12)) + 4.0) / 4.0);
      }
    }
  });
  return out;
}

Result<MediaSegment> Lfm3AudioEncoder::encode(std::span<const float> pcm16k) {
  std::lock_guard<std::mutex> lock(mu_);
  const Lfm3AudioConfig& c = cfg_;
  Device& d = *cpu_;
  int64_t frames = 0;
  std::vector<float> a = log_mel(pcm16k, frames);
  if (frames <= 0) return InvalidArgument("empty audio");

  // Downsampler, layout [time][freq][ch]: stride-2 3 x 3 convolutions with
  // padding 1 (llama.cpp: the left column from the zero state, the right edge
  // zero-padded). Stage 0: full (1 -> C) + SiLU; stages 1, 2: depthwise, then
  // pointwise, then SiLU.
  const int64_t C = c.channels;
  int64_t T = frames, W = c.mels, Cin = 1;
  for (int s = 0; s < 3; ++s) {
    const int64_t To = half(T), Wo = half(W);
    const float* w = conv_w_[s].data();  // [C][Cin or 1][3 (freq)][3 (time)]
    const float* b = conv_b_[s].data();
    std::vector<float> o(static_cast<size_t>(To * Wo * C));
    pool_->parallel_for(static_cast<size_t>(To), 1, [&](size_t t0, size_t t1) {
      for (auto t = static_cast<int64_t>(t0); t < static_cast<int64_t>(t1); ++t) {
        for (int64_t xo = 0; xo < Wo; ++xo) {
          float* dst = o.data() + (t * Wo + xo) * C;
          for (int64_t co = 0; co < C; ++co) dst[co] = b[co];
          for (int kh = 0; kh < 3; ++kh) {
            const int64_t ix = 2 * xo + kh - 1;
            if (ix < 0 || ix >= W) continue;
            for (int kw = 0; kw < 3; ++kw) {
              const int64_t it = 2 * t + kw - 1;
              if (it < 0 || it >= T) continue;
              const float* in = a.data() + (it * W + ix) * Cin;
              if (s == 0) {
                for (int64_t co = 0; co < C; ++co) dst[co] += w[co * 9 + kh * 3 + kw] * in[0];
              } else {
                for (int64_t co = 0; co < C; ++co) dst[co] += w[co * 9 + kh * 3 + kw] * in[co];
              }
            }
          }
          if (s == 0) {
            for (int64_t co = 0; co < C; ++co) dst[co] = silu(dst[co]);
          }
        }
      }
    });
    if (s > 0) {
      // Pointwise C -> C (+ bias), SiLU.
      const float* pw = pw_w_[s - 1].data();
      const float* pb = pw_b_[s - 1].data();
      std::vector<float> o2(o.size());
      pool_->parallel_for(static_cast<size_t>(To * Wo), 64, [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r) {
          const float* in = o.data() + r * C;
          float* dst = o2.data() + r * C;
          for (int64_t co = 0; co < C; ++co) {
            const float* wr = pw + co * C;
            float acc = 0;
            for (int64_t ci = 0; ci < C; ++ci) acc += wr[ci] * in[ci];
            dst[co] = silu(acc + pb[co]);
          }
        }
      });
      o = std::move(o2);
    }
    a = std::move(o);
    T = To;
    W = Wo;
    Cin = C;
  }
  // [time][ch * freq] (frequency fastest), then the linear layer.
  const int64_t H = c.hidden, F = c.ff, nh = c.heads, nkv = c.kv_heads, hd = H / nh, kvd = hd * nkv;
  std::vector<float> flat(static_cast<size_t>(T * C * W));
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t ch = 0; ch < C; ++ch) {
      for (int64_t fq = 0; fq < W; ++fq) flat[static_cast<size_t>((t * C + ch) * W + fq)] = a[static_cast<size_t>((t * W + fq) * C + ch)];
    }
  }
  std::vector<float> x(static_cast<size_t>(T * H));
  d.matmul(view2d(flat.data(), T, C * W), pre_out_, nullptr, view2d(x.data(), T, H));
  d.synchronize();
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t i = 0; i < H; ++i) x[static_cast<size_t>(t * H + i)] += pre_out_b_[static_cast<size_t>(i)];
  }

  // RoPE tables (NeoX halves) for positions 0 .. T-1.
  const int64_t hh = hd / 2;
  std::vector<float> rc(static_cast<size_t>(T * hh)), rs(rc.size());
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t i = 0; i < hh; ++i) {
      const double ang = static_cast<double>(t) * std::pow(static_cast<double>(kRopeBase), -2.0 * static_cast<double>(i) / static_cast<double>(hd));
      rc[static_cast<size_t>(t * hh + i)] = static_cast<float>(std::cos(ang));
      rs[static_cast<size_t>(t * hh + i)] = static_cast<float>(std::sin(ang));
    }
  }
  std::vector<float> h(x.size()), y(x.size()), big(static_cast<size_t>(T * std::max(F, 3 * H))), up(static_cast<size_t>(T * F)),
      q(x.size()), k(static_cast<size_t>(T * kvd)), v(k.size()), att(x.size());
  const TensorView hv = view2d(h.data(), T, H), yv = view2d(y.data(), T, H);
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int64_t win = c.window;
  for (const Layer& L : layers_) {
    rms_rows(x.data(), T, H, L.ln1.data(), c.eps, h.data());
    if (L.conv) {
      // in_proj -> [b | c | x]; causal depthwise convolution of b * x; times c; out_proj.
      d.matmul(hv, L.pw1, nullptr, view2d(big.data(), T, 3 * H));
      d.synchronize();
      const auto K = static_cast<int64_t>(L.conv_dw.size()) / H;
      for (int64_t t = 0; t < T; ++t) {
        float* r = big.data() + t * 3 * H;
        for (int64_t ch = 0; ch < H; ++ch) r[ch] *= r[2 * H + ch];  // b * x, in place
      }
      for (int64_t t = 0; t < T; ++t) {
        const float* r = big.data() + t * 3 * H;
        float* dst = att.data() + t * H;
        for (int64_t ch = 0; ch < H; ++ch) {
          float acc = 0;
          for (int64_t kk = 0; kk < K; ++kk) {
            const int64_t s = t - (K - 1) + kk;
            if (s >= 0) acc += big[static_cast<size_t>(s * 3 * H + ch)] * L.conv_dw[static_cast<size_t>(ch * K + kk)];
          }
          dst[ch] = r[H + ch] * acc;
        }
      }
      d.matmul(view2d(att.data(), T, H), L.pw2, nullptr, yv);
    } else {
      d.matmul(hv, L.q, nullptr, view2d(q.data(), T, H));
      d.matmul(hv, L.k, nullptr, view2d(k.data(), T, kvd));
      d.matmul(hv, L.v, nullptr, view2d(v.data(), T, kvd));
      d.synchronize();
      rms_rows(q.data(), T * nh, hd, L.q_norm.data(), c.eps, q.data());
      rms_rows(k.data(), T * nkv, hd, L.k_norm.data(), c.eps, k.data());
      auto rope = [&](float* base, int64_t heads) {
        for (int64_t t = 0; t < T; ++t) {
          for (int64_t hx = 0; hx < heads; ++hx) {
            float* e = base + (t * heads + hx) * hd;
            for (int64_t i = 0; i < hh; ++i) {
              const float cs = rc[static_cast<size_t>(t * hh + i)], sn = rs[static_cast<size_t>(t * hh + i)];
              const float a0 = e[i], a1 = e[i + hh];
              e[i] = a0 * cs - a1 * sn;
              e[i + hh] = a0 * sn + a1 * cs;
            }
          }
        }
      };
      rope(q.data(), nh);
      rope(k.data(), nkv);
      // Causal attention over the last `win` rows (the current one included).
      pool_->parallel_for(static_cast<size_t>(T * nh), 4, [&](size_t b0, size_t b1) {
        std::vector<float> sc(static_cast<size_t>(win));
        for (size_t it = b0; it < b1; ++it) {
          const int64_t t = static_cast<int64_t>(it) / nh, hx = static_cast<int64_t>(it) % nh, g = hx / (nh / nkv);
          const float* qi = q.data() + t * H + hx * hd;
          const int64_t j0 = std::max<int64_t>(0, t - (win - 1));
          float mx = -INFINITY;
          for (int64_t j = j0; j <= t; ++j) {
            const float* kj = k.data() + j * kvd + g * hd;
            float s = 0;
            for (int64_t i = 0; i < hd; ++i) s += qi[i] * kj[i];
            s *= scale;
            sc[static_cast<size_t>(j - j0)] = s;
            mx = std::max(mx, s);
          }
          float sum = 0;
          for (int64_t j = j0; j <= t; ++j) sum += (sc[static_cast<size_t>(j - j0)] = std::exp(sc[static_cast<size_t>(j - j0)] - mx));
          float* o = att.data() + t * H + hx * hd;
          std::fill(o, o + hd, 0.0f);
          for (int64_t j = j0; j <= t; ++j) {
            const float p = sc[static_cast<size_t>(j - j0)] / sum;
            const float* vj = v.data() + j * kvd + g * hd;
            for (int64_t i = 0; i < hd; ++i) o[i] += p * vj[i];
          }
        }
      });
      d.matmul(view2d(att.data(), T, H), L.o, nullptr, yv);
    }
    d.synchronize();
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    // SwiGLU feed-forward.
    rms_rows(x.data(), T, H, L.ln2.data(), c.eps, h.data());
    d.matmul(hv, L.gate, nullptr, view2d(big.data(), T, F));
    d.matmul(hv, L.up, nullptr, view2d(up.data(), T, F));
    d.synchronize();
    for (int64_t i = 0; i < T * F; ++i) big[static_cast<size_t>(i)] = silu(big[static_cast<size_t>(i)]) * up[static_cast<size_t>(i)];
    d.matmul(view2d(big.data(), T, F), L.down, nullptr, yv);
    d.synchronize();
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
  }
  // RMS norm, then the projector: LayerNorm, linear, GELU (erf), linear.
  rms_rows(x.data(), T, H, post_ln_.data(), c.eps, x.data());
  for (int64_t t = 0; t < T; ++t) {
    float* r = x.data() + t * H;
    double mean = 0, var = 0;
    for (int64_t i = 0; i < H; ++i) mean += r[i];
    mean /= static_cast<double>(H);
    for (int64_t i = 0; i < H; ++i) var += (r[i] - mean) * (r[i] - mean);
    const auto inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(H) + 1e-5));
    for (int64_t i = 0; i < H; ++i) {
      r[i] = (r[i] - static_cast<float>(mean)) * inv * mm0_w_[static_cast<size_t>(i)] + mm0_b_[static_cast<size_t>(i)];
    }
  }
  const int64_t P = c.proj_dim;
  std::vector<float> p1(static_cast<size_t>(T * P));
  MediaSegment seg;
  seg.embd.resize(static_cast<size_t>(T * P));
  d.matmul(view2d(x.data(), T, H), mm1_, nullptr, view2d(p1.data(), T, P));
  d.synchronize();
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t i = 0; i < P; ++i) {
      const float u = p1[static_cast<size_t>(t * P + i)] + mm1_b_[static_cast<size_t>(i)];
      p1[static_cast<size_t>(t * P + i)] = 0.5f * u * (1.0f + std::erf(u / std::sqrt(2.0f)));
    }
  }
  d.matmul(view2d(p1.data(), T, P), mm3_, nullptr, view2d(seg.embd.data(), T, P));
  d.synchronize();
  ENGINE_RETURN_IF_ERROR(d.take_error());
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t i = 0; i < P; ++i) seg.embd[static_cast<size_t>(t * P + i)] += mm3_b_[static_cast<size_t>(i)];
  }
  // One row of rows: positions advance one per row.
  seg.grid_w = static_cast<int32_t>(T);
  seg.grid_h = 1;
  return seg;
}

}  // namespace dynalm::audio
