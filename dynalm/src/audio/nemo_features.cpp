#include "audio/nemo_features.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>

#include "audio/wav.h"

namespace dynalm::audio {
namespace {

constexpr int kNfft = 512, kWin = 400, kHop = 160;
constexpr float kLogGuard = 5.9604644775390625e-08f;  // 2^-24
constexpr float kNormEps = 1e-5f;
constexpr double kPi = 3.14159265358979323846;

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

}  // namespace

std::vector<float> torch_randn(uint64_t seed, size_t n) {
  // ATen's CPU normal_ for contiguous float tensors of 16 or more values
  // (normal_fill): uniforms from mt19937 (24-bit), then Box-Muller in blocks
  // of 16; a ragged tail recomputes the last 16 from fresh uniforms.
  std::mt19937 gen(static_cast<uint32_t>(seed));
  auto uniform = [&] { return static_cast<float>(static_cast<double>(gen() & ((1u << 24) - 1)) * (1.0 / (1u << 24))); };
  std::vector<float> d(n);
  auto fill16 = [](float* p) {
    for (int j = 0; j < 8; ++j) {
      const float u1 = 1 - p[j], u2 = p[j + 8];
      const float radius = std::sqrt(-2 * std::log(u1));
      const auto theta = static_cast<float>(2.0f * kPi * u2);
      p[j] = radius * std::cos(theta);
      p[j + 8] = radius * std::sin(theta);
    }
  };
  if (n < 16) {
    // normal_distribution per value (not used for audio of 16+ samples).
    for (size_t i = 0; i < n; ++i) {
      const double u1 = uniform(), u2 = uniform();
      d[i] = static_cast<float>(std::sqrt(-2 * std::log(1 - u2)) * std::cos(2 * kPi * u1));
    }
    return d;
  }
  for (float& v : d) v = uniform();
  for (size_t i = 0; i + 16 <= n; i += 16) fill16(d.data() + i);
  if (n % 16 != 0) {
    float* tail = d.data() + n - 16;
    for (int i = 0; i < 16; ++i) tail[i] = uniform();
    fill16(tail);
  }
  return d;
}

NemoFeatures::NemoFeatures(int n_mels) : n_mels_(n_mels) {
  filters_ = slaney_mel_filters(n_mels, kNfft / 2 + 1, kSampleRate);
  window_.assign(kNfft, 0.0f);
  const int left = (kNfft - kWin) / 2;
  for (int i = 0; i < kWin; ++i) window_[static_cast<size_t>(left + i)] = static_cast<float>(0.5 - 0.5 * std::cos(2 * kPi * i / (kWin - 1)));
}

std::vector<float> NemoFeatures::compute(std::span<const float> pcm, float dither, ThreadPool& pool, int& frames) const {
  const auto n = static_cast<int64_t>(pcm.size());
  std::vector<float> w(pcm.begin(), pcm.end());
  if (dither > 0.0f && n > 0) {
    const std::vector<float> noise = torch_randn(static_cast<uint64_t>(n), static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) w[static_cast<size_t>(i)] += dither * noise[static_cast<size_t>(i)];
  }
  // Pre-emphasis, then the STFT of the zero-padded signal (center = True).
  std::vector<float> x(static_cast<size_t>(n + kNfft), 0.0f);
  for (int64_t i = 0; i < n; ++i) x[static_cast<size_t>(i + kNfft / 2)] = i == 0 ? w[0] : w[static_cast<size_t>(i)] - 0.97f * w[static_cast<size_t>(i - 1)];
  frames = static_cast<int>(n / kHop);  // the frames transformers keeps (its last frame is masked)
  const int n_freq = kNfft / 2 + 1;
  std::vector<float> feat(static_cast<size_t>(std::max(frames, 0)) * n_mels_);
  if (frames <= 0) return feat;
  pool.parallel_for(static_cast<size_t>(frames), 16, [&](size_t f0, size_t f1) {
    std::vector<std::complex<double>> buf(kNfft);
    std::vector<float> power(static_cast<size_t>(n_freq));
    for (size_t f = f0; f < f1; ++f) {
      const float* s = x.data() + f * kHop;
      for (int i = 0; i < kNfft; ++i) buf[static_cast<size_t>(i)] = static_cast<double>(s[i] * window_[static_cast<size_t>(i)]);
      fft512(buf.data());
      for (int k = 0; k < n_freq; ++k) power[static_cast<size_t>(k)] = static_cast<float>(std::norm(buf[static_cast<size_t>(k)]));
      for (int m = 0; m < n_mels_; ++m) {
        const float* fl = filters_.data() + static_cast<size_t>(m) * n_freq;
        float acc = 0;
        for (int k = 0; k < n_freq; ++k) acc += fl[k] * power[static_cast<size_t>(k)];
        feat[f * static_cast<size_t>(n_mels_) + static_cast<size_t>(m)] = std::log(acc + kLogGuard);
      }
    }
  });
  // Per-bin normalization over the frames (unbiased variance).
  for (int m = 0; m < n_mels_; ++m) {
    double mean = 0, var = 0;
    for (int f = 0; f < frames; ++f) mean += feat[static_cast<size_t>(f) * n_mels_ + m];
    mean /= frames;
    for (int f = 0; f < frames; ++f) var += std::pow(feat[static_cast<size_t>(f) * n_mels_ + m] - mean, 2);
    const double sd = std::sqrt(var / std::max(frames - 1, 1));
    for (int f = 0; f < frames; ++f) {
      float& v = feat[static_cast<size_t>(f) * n_mels_ + m];
      v = static_cast<float>((v - mean) / (sd + kNormEps));
    }
  }
  return feat;
}

}  // namespace dynalm::audio
