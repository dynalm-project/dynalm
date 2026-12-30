#include "audio/gemma4_audio.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <thread>

#include "dynacore/device/device_registry.h"
#include "dynacore/kernel/kernel_plan.h"
#include "dynacore/quantization/dequant.h"

namespace dynalm::audio {
namespace {

constexpr int kRate = 16000, kFft = 512, kWin = 320, kHop = 160;
constexpr int64_t kSegment = 30LL * kRate;
constexpr int kChunk = 12, kPast = 12;  // attention: chunks of 12 frames, 12 frames of left context
constexpr float kEps = 1e-6f;
constexpr float kSoftcap = 50.0f;
constexpr double kPi = 3.14159265358979323846;

TensorView view2d(float* data, int64_t rows, int64_t cols) {
  return TensorView(data, TensorLayout::contiguous(DType::kF32, {rows, cols}).value());
}

void fft512(std::complex<double>* a) {
  for (int i = 1, j = 0; i < kFft; ++i) {
    int bit = kFft >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (int len = 2; len <= kFft; len <<= 1) {
    const double ang = -2 * kPi / len;
    const std::complex<double> wl(std::cos(ang), std::sin(ang));
    for (int i = 0; i < kFft; i += len) {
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

// x[r] = x[r] / sqrt(mean(x[r]^2) + eps) (* w)
void rms_rows(float* x, int64_t rows, int64_t n, const float* w, float* y) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * n;
    double ss = 0;
    for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(xr[i]) * xr[i];
    const auto inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + kEps));
    float* yr = y + r * n;
    for (int64_t i = 0; i < n; ++i) yr[i] = xr[i] * inv * (w != nullptr ? w[i] : 1.0f);
  }
}

float silu(float v) { return v / (1.0f + std::exp(-v)); }

// Frames of a segment of n samples (PyTorch's unfold of the semicausal-padded waveform).
int64_t segment_frames(int64_t n) {
  const int64_t with_left = n + kWin / 2;
  if (with_left < kWin + 1) return 0;
  return (with_left - (kWin + 1)) / kHop + 1;
}

int64_t conv_out(int64_t n) { return (n - 1) / 2 + 1; }  // 3 x 3, stride 2, padding 1

}  // namespace

Gemma4AudioEncoder::~Gemma4AudioEncoder() = default;

Result<std::unique_ptr<Gemma4AudioEncoder>> Gemma4AudioEncoder::load(const std::string& mmproj_path, int threads) {
  ENGINE_ASSIGN_OR_RETURN(std::unique_ptr<gguf::GgufFile> f, gguf::GgufFile::open(mmproj_path));
  if (auto has = f->get_bool("clip.has_audio_encoder"); !has.ok() || !*has) return std::unique_ptr<Gemma4AudioEncoder>();
  auto proj = f->get_string("clip.audio.projector_type");
  if (!proj.ok() || *proj != "gemma4a") return std::unique_ptr<Gemma4AudioEncoder>();
  std::unique_ptr<Gemma4AudioEncoder> m(new Gemma4AudioEncoder());
  Gemma4AudioConfig& c = m->cfg_;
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
  ENGINE_RETURN_IF_ERROR(get_int("clip.audio.projection_dim", c.proj_dim));
  if (c.hidden % c.heads != 0 || c.hidden % 2 != 0) return Corrupt("gemma4a: hidden size must divide by the heads and 2");
  ENGINE_RETURN_IF_ERROR(m->bind(*f));
  m->info_ = {"gemma4a", c.layers, c.proj_dim, c.audio_begin, c.audio_end, c.audio_pad};
  m->file_ = std::move(f);
  const int n = threads > 0 ? threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  m->pool_ = std::make_unique<ThreadPool>(n);
  ENGINE_ASSIGN_OR_RETURN(m->cpu_, create_device(DeviceKind::kCpu, *m->pool_));
  // fp32 activations at every row count (a short clip's few rows would take
  // the int8 decode kernels).
  KernelPlan plan = KernelPlan::defaults();
  plan.int8_decode_max_rows = 0;
  m->cpu_->set_kernel_plan(plan);

  // HTK mel filters without area normalization; periodic 320-sample Hann at
  // the start of the 512-sample frame (as mtmd_audio_preprocessor_gemma4a).
  const int bins = kFft / 2 + 1;
  auto hz_to_mel = [](double f) { return 2595.0 * std::log10(1.0 + f / 700.0); };
  auto mel_to_hz = [](double mm) { return 700.0 * (std::pow(10.0, mm / 2595.0) - 1.0); };
  std::vector<double> hz(static_cast<size_t>(c.mels + 2));
  const double lo = hz_to_mel(0.0), hi = hz_to_mel(kRate / 2.0);
  for (int i = 0; i < c.mels + 2; ++i) hz[static_cast<size_t>(i)] = mel_to_hz(lo + (hi - lo) * (static_cast<double>(i) / (c.mels + 1)));
  m->filters_.assign(static_cast<size_t>(c.mels) * bins, 0.0f);
  for (int mm = 0; mm < c.mels; ++mm) {
    const double fl = hz[static_cast<size_t>(mm)], fc = hz[static_cast<size_t>(mm + 1)], fr = hz[static_cast<size_t>(mm + 2)];
    for (int k = 0; k < bins; ++k) {
      const double fk = k * (static_cast<double>(kRate) / kFft);
      double w = 0;
      if (fk >= fl && fk <= fc) {
        w = (fk - fl) / std::max(1e-30, fc - fl);
      } else if (fk > fc && fk <= fr) {
        w = (fr - fk) / std::max(1e-30, fr - fc);
      }
      m->filters_[static_cast<size_t>(mm) * bins + static_cast<size_t>(k)] = static_cast<float>(w);
    }
  }
  m->window_.assign(kFft, 0.0f);
  for (int i = 0; i < kWin; ++i) {
    m->window_[static_cast<size_t>(i)] = 0.5f - 0.5f * std::cos((2.0f * static_cast<float>(kPi) * static_cast<float>(i)) / kWin);
  }
  // Relative position sinusoids for distances 12 ... 0 (sin half, then cos half).
  const int half = c.hidden / 2;
  const float inc = std::log(10000.0f) / static_cast<float>(std::max(half - 1, 1));
  m->rel_pos_.assign(static_cast<size_t>(kPast + 1) * c.hidden, 0.0f);
  for (int p = 0; p <= kPast; ++p) {
    const auto pos = static_cast<float>(kPast - p);
    for (int i = 0; i < half; ++i) {
      const float s = pos * std::exp(-static_cast<float>(i) * inc);
      m->rel_pos_[static_cast<size_t>(p) * c.hidden + i] = std::sin(s);
      m->rel_pos_[static_cast<size_t>(p) * c.hidden + i + half] = std::cos(s);
    }
  }
  return m;
}

Status Gemma4AudioEncoder::bind(const gguf::GgufFile& f) {
  const Gemma4AudioConfig& c = cfg_;
  const int64_t H = c.hidden, F = c.ff, P = c.proj_dim, hd = c.hidden / c.heads;
  const auto get = [&](const std::string& name, TensorShape shape, bool f32) -> Result<TensorView> {
    const gguf::TensorInfo* info = f.find_tensor(name);
    if (info == nullptr) return Corrupt("mmproj: missing tensor " + name);
    if (!(info->shape == shape)) {
      return Corrupt("mmproj: " + name + " has shape " + info->shape.to_string() + ", expected " + shape.to_string());
    }
    ENGINE_ASSIGN_OR_RETURN(Tensor t, f.load_tensor(*info));
    if (t.dtype() == DType::kF32 || !f32) {
      owned_.push_back(t);
      return t.view();
    }
    ENGINE_ASSIGN_OR_RETURN(Tensor out, Tensor::empty(DType::kF32, shape));
    if (!dequantize_row(t.dtype(), t.data(), out.data_as<float>(), shape.numel())) {
      return Unsupported("mmproj: tensor " + name + " has an unsupported type");
    }
    owned_.push_back(out);
    return out.view();
  };
  // Gemma4ClippableLinear: optional scalar clamps beside the weight.
  const auto scalar = [&](const std::string& name, float fallback) -> Result<float> {
    const gguf::TensorInfo* info = f.find_tensor(name);
    if (info == nullptr) return fallback;
    if (info->shape.numel() != 1) return Corrupt("mmproj: " + name + " is not a scalar");
    ENGINE_ASSIGN_OR_RETURN(Tensor t, f.load_tensor(*info));
    float v = 0;
    if (!dequantize_row(t.dtype(), t.data(), &v, 1)) return Corrupt("mmproj: bad " + name);
    return v;
  };
  const auto linear = [&](const std::string& base, TensorShape shape, Linear& lin) -> Status {
    ENGINE_ASSIGN_OR_RETURN(lin.w, get(base + ".weight", shape, false));
    ENGINE_ASSIGN_OR_RETURN(lin.in_min, scalar(base + ".input_min", lin.in_min));
    ENGINE_ASSIGN_OR_RETURN(lin.in_max, scalar(base + ".input_max", lin.in_max));
    ENGINE_ASSIGN_OR_RETURN(lin.out_min, scalar(base + ".output_min", lin.out_min));
    ENGINE_ASSIGN_OR_RETURN(lin.out_max, scalar(base + ".output_max", lin.out_max));
    return Status::Ok();
  };
  // Subsampling: conv 1 -> C0 channels, conv C0 -> C1, each 3 x 3 with a channel LayerNorm (weight only).
  const gguf::TensorInfo* c0 = f.find_tensor("a.conv1d.0.weight");
  const gguf::TensorInfo* c1 = f.find_tensor("a.conv1d.1.weight");
  if (c0 == nullptr || c1 == nullptr || c0->shape.rank() != 4 || c1->shape.rank() != 4) return Corrupt("mmproj: bad a.conv1d tensors");
  const int64_t ch0 = c0->shape[0], ch1 = c1->shape[0];
  if (f.find_tensor("a.conv1d.0.bias") != nullptr || f.find_tensor("a.conv1d.1.bias") != nullptr) {
    return Unsupported("gemma4a with subsampling conv biases");
  }
  ENGINE_ASSIGN_OR_RETURN(conv_w_[0], get("a.conv1d.0.weight", TensorShape{ch0, 1, 3, 3}, true));
  ENGINE_ASSIGN_OR_RETURN(conv_w_[1], get("a.conv1d.1.weight", TensorShape{ch1, ch0, 3, 3}, true));
  ENGINE_ASSIGN_OR_RETURN(conv_norm_[0], get("a.conv1d.0.norm.weight", TensorShape{ch0}, true));
  ENGINE_ASSIGN_OR_RETURN(conv_norm_[1], get("a.conv1d.1.norm.weight", TensorShape{ch1}, true));
  const int64_t flat = ch1 * conv_out(conv_out(c.mels));
  ENGINE_ASSIGN_OR_RETURN(inp_proj_, get("a.input_projection.weight", TensorShape{H, flat}, true));
  if (f.find_tensor("a.input_projection.bias") != nullptr) return Unsupported("gemma4a with an input projection bias");
  layers_.resize(static_cast<size_t>(c.layers));
  for (int32_t l = 0; l < c.layers; ++l) {
    Layer& L = layers_[static_cast<size_t>(l)];
    const std::string p = "a.blk." + std::to_string(l) + ".";
    ENGINE_ASSIGN_OR_RETURN(L.ff_norm, get(p + "ffn_norm.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.ff_post_norm, get(p + "ffn_post_norm.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.ff1_norm, get(p + "ffn_norm_1.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.ff1_post_norm, get(p + "ffn_post_norm_1.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.attn_pre_norm, get(p + "attn_pre_norm.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.attn_post_norm, get(p + "attn_post_norm.weight", TensorShape{H}, true));
    // The GGUF names of the convolution module's two norms are swapped (llama.cpp loads them crosswise):
    // "conv_norm" is the norm before pointwise_conv1, "norm_conv" the one after the depthwise convolution.
    ENGINE_ASSIGN_OR_RETURN(L.conv_pre_norm, get(p + "conv_norm.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.conv_post_norm, get(p + "norm_conv.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.out_norm, get(p + "ln2.weight", TensorShape{H}, true));
    ENGINE_ASSIGN_OR_RETURN(L.per_dim_scale, get(p + "per_dim_scale.weight", TensorShape{hd}, true));
    if (f.find_tensor(p + "per_dim_k_scale.weight") != nullptr) return Unsupported("gemma4a with per_dim_k_scale");
    const gguf::TensorInfo* dw = f.find_tensor(p + "conv_dw.weight");
    if (dw == nullptr || dw->shape.rank() != 2 || dw->shape[0] != H) return Corrupt("mmproj: bad " + p + "conv_dw.weight");
    ENGINE_ASSIGN_OR_RETURN(L.conv_dw, get(p + "conv_dw.weight", dw->shape, true));
    if (f.find_tensor(p + "conv_dw.bias") != nullptr || f.find_tensor(p + "attn_out.bias") != nullptr) {
      return Unsupported("gemma4a with convolution or attention output biases");
    }
    ENGINE_RETURN_IF_ERROR(linear(p + "ffn_up", TensorShape{F, H}, L.ff_up));
    ENGINE_RETURN_IF_ERROR(linear(p + "ffn_down", TensorShape{H, F}, L.ff_down));
    ENGINE_RETURN_IF_ERROR(linear(p + "ffn_up_1", TensorShape{F, H}, L.ff1_up));
    ENGINE_RETURN_IF_ERROR(linear(p + "ffn_down_1", TensorShape{H, F}, L.ff1_down));
    ENGINE_RETURN_IF_ERROR(linear(p + "attn_q", TensorShape{H, H}, L.q));
    ENGINE_RETURN_IF_ERROR(linear(p + "attn_k", TensorShape{H, H}, L.k));
    ENGINE_RETURN_IF_ERROR(linear(p + "attn_v", TensorShape{H, H}, L.v));
    ENGINE_RETURN_IF_ERROR(linear(p + "attn_out", TensorShape{H, H}, L.o));
    ENGINE_ASSIGN_OR_RETURN(L.k_rel.w, get(p + "attn_k_rel.weight", TensorShape{H, H}, false));
    ENGINE_RETURN_IF_ERROR(linear(p + "conv_pw1", TensorShape{2 * H, H}, L.pw1));
    ENGINE_RETURN_IF_ERROR(linear(p + "conv_pw2", TensorShape{H, H}, L.pw2));
  }
  ENGINE_RETURN_IF_ERROR(linear("a.pre_encode.out", TensorShape{P, H}, out_proj_));
  ENGINE_ASSIGN_OR_RETURN(out_proj_b_, get("a.pre_encode.out.bias", TensorShape{P}, true));
  if (f.find_tensor("mm.a.soft_emb_norm.weight") != nullptr) return Unsupported("gemma4a with mm.a.soft_emb_norm");
  ENGINE_RETURN_IF_ERROR(linear("mm.a.input_projection", TensorShape{P, P}, mm_proj_));
  return Status::Ok();
}

void Gemma4AudioEncoder::clamped(const Linear& lin, const TensorView& x, const TensorView& y) {
  Device& d = *cpu_;
  const bool clamp_in = lin.in_min > -3.4e38f || lin.in_max < 3.4e38f;
  const bool clamp_out = lin.out_min > -3.4e38f || lin.out_max < 3.4e38f;
  if (clamp_in) {
    // On a copy: the same input feeds other linears with other clamps.
    const int64_t n = x.dim(0) * x.dim(1);
    clamp_buf_.resize(static_cast<size_t>(n));
    const auto* src = static_cast<const float*>(x.data());
    for (int64_t i = 0; i < n; ++i) clamp_buf_[static_cast<size_t>(i)] = std::clamp(src[i], lin.in_min, lin.in_max);
    d.matmul(view2d(clamp_buf_.data(), x.dim(0), x.dim(1)), lin.w, nullptr, y);
  } else {
    d.matmul(x, lin.w, nullptr, y);
  }
  if (clamp_out) {
    auto* o = static_cast<float*>(y.data());
    for (int64_t i = 0; i < y.dim(0) * y.dim(1); ++i) o[i] = std::clamp(o[i], lin.out_min, lin.out_max);
  }
}

int32_t Gemma4AudioEncoder::rows_for(int64_t samples) const {
  int64_t rows = 0;
  for (int64_t off = 0; off < samples; off += kSegment) {
    const int64_t f = segment_frames(std::min(kSegment, samples - off));
    if (f > 0) rows += conv_out(conv_out(f));
  }
  return static_cast<int32_t>(rows);
}

std::vector<float> Gemma4AudioEncoder::log_mel(std::span<const float> seg, int64_t& frames) const {
  const auto n = static_cast<int64_t>(seg.size());
  frames = segment_frames(n);
  if (frames <= 0) return {};
  // 160 zeros in front; enough zeros behind for the last frame.
  const int64_t needed = (frames - 1) * kHop + kFft;
  const int64_t pad = std::max(needed - n, static_cast<int64_t>(kWin / 2));
  std::vector<float> x(static_cast<size_t>(pad + n), 0.0f);
  std::copy(seg.begin(), seg.end(), x.begin() + kWin / 2);
  const int bins = kFft / 2 + 1, mels = cfg_.mels;
  std::vector<float> out(static_cast<size_t>(frames * mels));
  pool_->parallel_for(static_cast<size_t>(frames), 16, [&](size_t f0, size_t f1) {
    std::vector<std::complex<double>> buf(kFft);
    std::vector<float> mag(static_cast<size_t>(bins));
    for (size_t fi = f0; fi < f1; ++fi) {
      const float* s = x.data() + fi * kHop;
      for (int i = 0; i < kFft; ++i) buf[static_cast<size_t>(i)] = static_cast<double>(s[i] * window_[static_cast<size_t>(i)]);
      fft512(buf.data());
      for (int k = 0; k < bins; ++k) mag[static_cast<size_t>(k)] = static_cast<float>(std::abs(buf[static_cast<size_t>(k)]));
      for (int mm = 0; mm < mels; ++mm) {
        const float* fl = filters_.data() + static_cast<size_t>(mm) * bins;
        float acc = 0;
        for (int k = 0; k < bins; ++k) acc += fl[k] * mag[static_cast<size_t>(k)];
        out[fi * static_cast<size_t>(mels) + static_cast<size_t>(mm)] = std::log(std::max(acc, 0.001f));
      }
    }
  });
  return out;
}

Result<std::vector<float>> Gemma4AudioEncoder::encode_segment(const std::vector<float>& mel, int64_t frames, int64_t& rows) {
  const Gemma4AudioConfig& c = cfg_;
  Device& d = *cpu_;
  // Two 3 x 3 stride-2 convolutions (padding 1 in time and frequency), a
  // LayerNorm over channels (weight only) and ReLU each; layout [time][freq][ch].
  std::vector<float> a = mel;
  int64_t T = frames, W = c.mels, C = 1;
  for (int s = 0; s < 2; ++s) {
    const int64_t To = conv_out(T), Wo = conv_out(W), Co = conv_w_[s].dim(0);
    const auto* w = static_cast<const float*>(conv_w_[s].data());
    const auto* g = static_cast<const float*>(conv_norm_[s].data());
    std::vector<float> o(static_cast<size_t>(To * Wo * Co));
    pool_->parallel_for(static_cast<size_t>(To), 1, [&](size_t t0, size_t t1) {
      std::vector<float> acc(static_cast<size_t>(Co));
      for (auto t = static_cast<int64_t>(t0); t < static_cast<int64_t>(t1); ++t) {
        for (int64_t x = 0; x < Wo; ++x) {
          std::fill(acc.begin(), acc.end(), 0.0f);
          for (int kh = 0; kh < 3; ++kh) {
            const int64_t it = 2 * t + kh - 1;
            if (it < 0 || it >= T) continue;
            for (int kw = 0; kw < 3; ++kw) {
              const int64_t ix = 2 * x + kw - 1;
              if (ix < 0 || ix >= W) continue;
              const float* in = a.data() + (it * W + ix) * C;
              for (int64_t co = 0; co < Co; ++co) {
                const float* wk = w + ((co * C) * 3 + kh) * 3 + kw;
                float sum = 0;
                for (int64_t ci = 0; ci < C; ++ci) sum += wk[ci * 9] * in[ci];
                acc[static_cast<size_t>(co)] += sum;
              }
            }
          }
          double mean = 0, var = 0;
          for (float v : acc) mean += v;
          mean /= static_cast<double>(Co);
          for (float v : acc) var += (v - mean) * (v - mean);
          const auto inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(Co) + kEps));
          float* dst = o.data() + (t * Wo + x) * Co;
          for (int64_t co = 0; co < Co; ++co) {
            dst[co] = std::max(0.0f, (acc[static_cast<size_t>(co)] - static_cast<float>(mean)) * inv * g[co]);
          }
        }
      }
    });
    a = std::move(o);
    T = To;
    W = Wo;
    C = Co;
  }
  rows = T;
  const int64_t H = c.hidden, F = c.ff, nh = c.heads, hd = H / nh;
  // [time][freq * ch] (channel fastest), then the input projection.
  std::vector<float> x(static_cast<size_t>(T * H));
  d.matmul(view2d(a.data(), T, W * C), inp_proj_, nullptr, view2d(x.data(), T, H));

  std::vector<float> h(x.size()), y(x.size()), big(static_cast<size_t>(T * std::max(F, 2 * H))), q(x.size()), k(x.size()),
      v(x.size()), att(x.size()), g(x.size()), rk(static_cast<size_t>((kPast + 1) * H));
  const TensorView xv = view2d(x.data(), T, H), hv = view2d(h.data(), T, H), yv = view2d(y.data(), T, H);
  const float q_scale = (1.0f / std::sqrt(static_cast<float>(hd))) / std::log(2.0f);
  const float k_scale = std::log(1.0f + std::exp(1.0f)) / std::log(2.0f);
  auto ffn = [&](const TensorView& norm, const Linear& up, const Linear& down, const TensorView& post) {
    rms_rows(x.data(), T, H, static_cast<const float*>(norm.data()), h.data());
    clamped(up, hv, view2d(big.data(), T, F));
    for (int64_t i = 0; i < T * F; ++i) big[static_cast<size_t>(i)] = silu(big[static_cast<size_t>(i)]);
    clamped(down, view2d(big.data(), T, F), yv);
    rms_rows(y.data(), T, H, static_cast<const float*>(post.data()), y.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += 0.5f * y[i];
  };
  for (const Layer& L : layers_) {
    ffn(L.ff_norm, L.ff_up, L.ff_down, L.ff_post_norm);

    // Causal attention over the last kPast frames (the current one included):
    // score = softcap(q.k + q.relk(distance)), q and k scaled as llama.cpp.
    rms_rows(x.data(), T, H, static_cast<const float*>(L.attn_pre_norm.data()), h.data());
    clamped(L.q, hv, view2d(q.data(), T, H));
    clamped(L.k, hv, view2d(k.data(), T, H));
    clamped(L.v, hv, view2d(v.data(), T, H));
    d.matmul(view2d(rel_pos_.data(), kPast + 1, H), L.k_rel.w, nullptr, view2d(rk.data(), kPast + 1, H));
    const auto* pds = static_cast<const float*>(L.per_dim_scale.data());
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t hh = 0; hh < nh; ++hh) {
        for (int64_t e = 0; e < hd; ++e) {
          q[static_cast<size_t>(t * H + hh * hd + e)] *= q_scale * pds[e];
          k[static_cast<size_t>(t * H + hh * hd + e)] *= k_scale;
        }
      }
    }
    pool_->parallel_for(static_cast<size_t>(T * nh), 4, [&](size_t b, size_t e) {
      float sc[kPast];
      for (size_t it = b; it < e; ++it) {
        const int64_t t = static_cast<int64_t>(it) / nh, hh = static_cast<int64_t>(it) % nh;
        const float* qi = q.data() + t * H + hh * hd;
        const int64_t j0 = std::max<int64_t>(0, t - (kPast - 1));
        float mx = -INFINITY;
        for (int64_t j = j0; j <= t; ++j) {
          const float* kj = k.data() + j * H + hh * hd;
          const float* rj = rk.data() + (kPast - (t - j)) * H + hh * hd;  // row r holds distance kPast - r
          float ac = 0, bd = 0;
          for (int64_t i = 0; i < hd; ++i) {
            ac += qi[i] * kj[i];
            bd += qi[i] * rj[i];
          }
          const float s = kSoftcap * std::tanh((ac + bd) / kSoftcap);
          sc[j - j0] = s;
          mx = std::max(mx, s);
        }
        float sum = 0;
        for (int64_t j = j0; j <= t; ++j) sum += (sc[j - j0] = std::exp(sc[j - j0] - mx));
        float* o = att.data() + t * H + hh * hd;
        std::fill(o, o + hd, 0.0f);
        for (int64_t j = j0; j <= t; ++j) {
          const float p = sc[j - j0] / sum;
          const float* vj = v.data() + j * H + hh * hd;
          for (int64_t i = 0; i < hd; ++i) o[i] += p * vj[i];
        }
      }
    });
    clamped(L.o, view2d(att.data(), T, H), yv);
    rms_rows(y.data(), T, H, static_cast<const float*>(L.attn_post_norm.data()), y.data());
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];

    // Convolution module: norm, pointwise to 2H, GLU, causal depthwise, norm, SiLU, pointwise.
    rms_rows(x.data(), T, H, static_cast<const float*>(L.conv_pre_norm.data()), h.data());
    clamped(L.pw1, hv, view2d(big.data(), T, 2 * H));
    for (int64_t t = 0; t < T; ++t) {
      const float* r = big.data() + t * 2 * H;
      for (int64_t ch = 0; ch < H; ++ch) g[static_cast<size_t>(t * H + ch)] = r[ch] * (1.0f / (1.0f + std::exp(-r[H + ch])));
    }
    const int64_t K = L.conv_dw.dim(1);
    const auto* dw = static_cast<const float*>(L.conv_dw.data());  // [H][K]
    for (int64_t t = 0; t < T; ++t) {
      float* dst = h.data() + t * H;
      for (int64_t ch = 0; ch < H; ++ch) {
        float acc = 0;
        for (int64_t kk = 0; kk < K; ++kk) {
          const int64_t s = t - (K - 1) + kk;
          if (s >= 0) acc += g[static_cast<size_t>(s * H + ch)] * dw[ch * K + kk];
        }
        dst[ch] = acc;
      }
    }
    rms_rows(h.data(), T, H, static_cast<const float*>(L.conv_post_norm.data()), h.data());
    for (float& vv : h) vv = silu(vv);
    clamped(L.pw2, hv, yv);
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];

    ffn(L.ff1_norm, L.ff1_up, L.ff1_down, L.ff1_post_norm);
    rms_rows(x.data(), T, H, static_cast<const float*>(L.out_norm.data()), x.data());
  }
  // Output projection (+ bias), RMS norm, projection to the text model's width.
  const int64_t P = c.proj_dim;
  std::vector<float> o1(static_cast<size_t>(T * P)), out(static_cast<size_t>(T * P));
  clamped(out_proj_, xv, view2d(o1.data(), T, P));
  const auto* ob = static_cast<const float*>(out_proj_b_.data());
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t i = 0; i < P; ++i) o1[static_cast<size_t>(t * P + i)] += ob[i];
  }
  rms_rows(o1.data(), T, P, nullptr, o1.data());
  clamped(mm_proj_, view2d(o1.data(), T, P), view2d(out.data(), T, P));
  d.synchronize();
  ENGINE_RETURN_IF_ERROR(d.take_error());
  return out;
}

Result<MediaSegment> Gemma4AudioEncoder::encode(std::span<const float> pcm16k) {
  std::lock_guard<std::mutex> lock(mu_);
  MediaSegment seg;
  const auto n = static_cast<int64_t>(pcm16k.size());
  int64_t total = 0;
  for (int64_t off = 0; off < n; off += kSegment) {
    int64_t frames = 0;
    const std::vector<float> mel = log_mel(pcm16k.subspan(static_cast<size_t>(off), static_cast<size_t>(std::min(kSegment, n - off))), frames);
    if (frames <= 0) continue;
    int64_t rows = 0;
    ENGINE_ASSIGN_OR_RETURN(std::vector<float> e, encode_segment(mel, frames, rows));
    seg.embd.insert(seg.embd.end(), e.begin(), e.end());
    total += rows;
  }
  if (total == 0) return InvalidArgument("audio is too short (under 20 ms)");
  // One row of rows: positions advance one per row (no 2-D layout).
  seg.grid_w = static_cast<int32_t>(total);
  seg.grid_h = 1;
  return seg;
}

}  // namespace dynalm::audio
