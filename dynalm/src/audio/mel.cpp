#include "audio/mel.h"

#include <algorithm>
#include <cmath>

#include "audio/wav.h"

namespace dynalm::audio {
namespace {

struct Tables {
  float sin_vals[kWhisperNfft];
  float cos_vals[kWhisperNfft];
  float hann[kWhisperNfft];
  Tables() {
    constexpr double kPi = 3.14159265358979323846;
    for (int i = 0; i < kWhisperNfft; i++) {
      const double theta = (2 * kPi * i) / kWhisperNfft;
      sin_vals[i] = sinf(static_cast<float>(theta));
      cos_vals[i] = cosf(static_cast<float>(theta));
    }
    // Periodic Hann window, computed as whisper.cpp does (cosf of a double argument).
    for (int i = 0; i < kWhisperNfft; i++) {
      hann[i] = static_cast<float>(0.5 * (1.0 - cosf(static_cast<float>((2.0 * kPi * i) / kWhisperNfft))));
    }
  }
};

const Tables& tables() {
  static const Tables t;
  return t;
}

void dft(const float* in, int n, float* out) {
  const Tables& t = tables();
  const int step = kWhisperNfft / n;
  for (int k = 0; k < n; k++) {
    float re = 0, im = 0;
    for (int j = 0; j < n; j++) {
      const int idx = (k * j * step) % kWhisperNfft;
      re += in[j] * t.cos_vals[idx];
      im -= in[j] * t.sin_vals[idx];
    }
    out[k * 2 + 0] = re;
    out[k * 2 + 1] = im;
  }
}

// `in` needs room for 2n floats (scratch), `out` for 8n.
void fft(float* in, int n, float* out) {
  if (n == 1) {
    out[0] = in[0];
    out[1] = 0;
    return;
  }
  const int half = n / 2;
  if (n - half * 2 == 1) {
    dft(in, n, out);
    return;
  }
  float* even = in + n;
  for (int i = 0; i < half; ++i) even[i] = in[2 * i];
  float* even_fft = out + 2 * n;
  fft(even, half, even_fft);
  float* odd = even;
  for (int i = 0; i < half; ++i) odd[i] = in[2 * i + 1];
  float* odd_fft = even_fft + n;
  fft(odd, half, odd_fft);
  const Tables& t = tables();
  const int step = kWhisperNfft / n;
  for (int k = 0; k < half; k++) {
    const int idx = k * step;
    const float re = t.cos_vals[idx];
    const float im = -t.sin_vals[idx];
    const float re_odd = odd_fft[2 * k + 0];
    const float im_odd = odd_fft[2 * k + 1];
    out[2 * k + 0] = even_fft[2 * k + 0] + re * re_odd - im * im_odd;
    out[2 * k + 1] = even_fft[2 * k + 1] + re * im_odd + im * re_odd;
    out[2 * (k + half) + 0] = even_fft[2 * k + 0] - re * re_odd + im * im_odd;
    out[2 * (k + half) + 1] = even_fft[2 * k + 1] - re * im_odd - im * re_odd;
  }
}

}  // namespace

MelSpectrogram whisper_log_mel(std::span<const float> samples, std::span<const float> filters, int n_mel,
                               const std::function<void(size_t, std::function<void(size_t, size_t)>)>& parallel_for) {
  const int n_samples = static_cast<int>(samples.size());
  const int64_t pad_end = static_cast<int64_t>(kSampleRate) * kWhisperChunkSeconds;
  const int64_t pad_side = kWhisperNfft / 2;
  // 200 reflected samples in front, the audio, 30 s of zeros and 200 more at the end.
  std::vector<float> padded(static_cast<size_t>(n_samples + pad_end + pad_side * 2), 0.0f);
  std::copy(samples.begin(), samples.end(), padded.begin() + pad_side);
  const int64_t n_reflect = std::min<int64_t>(pad_side, std::max<int64_t>(0, static_cast<int64_t>(n_samples) - 1));
  std::reverse_copy(samples.begin() + 1, samples.begin() + 1 + n_reflect, padded.begin() + (pad_side - n_reflect));

  MelSpectrogram mel;
  mel.n_mel = n_mel;
  mel.n_len = static_cast<int>((padded.size() - kWhisperNfft) / kWhisperHop);
  mel.n_len_org = static_cast<int>(1 + (n_samples + pad_side - kWhisperNfft) / kWhisperHop);
  mel.data.resize(static_cast<size_t>(n_mel) * mel.n_len);
  const int n_fft = 1 + kWhisperNfft / 2;
  const int n_in = n_samples + static_cast<int>(pad_side);  // whisper.cpp's worker bound
  const int computed = std::min(n_in / kWhisperHop + 1, mel.n_len);
  const float* hann = tables().hann;

  auto frames = [&](size_t f0, size_t f1) {
    std::vector<float> fft_in(kWhisperNfft * 2, 0.0f);
    std::vector<float> fft_out(kWhisperNfft * 2 * 2 * 2);
    for (auto i = static_cast<int>(f0); i < static_cast<int>(f1); ++i) {
      if (i >= computed) {
        const auto floor = static_cast<float>(log10(1e-10));
        for (int j = 0; j < n_mel; j++) mel.data[static_cast<size_t>(j) * mel.n_len + i] = floor;
        continue;
      }
      const int offset = i * kWhisperHop;
      const int n = std::min(kWhisperNfft, n_in - offset);
      for (int j = 0; j < n; j++) fft_in[j] = hann[j] * padded[static_cast<size_t>(offset + j)];
      if (n < kWhisperNfft) std::fill(fft_in.begin() + std::max(n, 0), fft_in.end(), 0.0f);
      fft(fft_in.data(), kWhisperNfft, fft_out.data());
      for (int j = 0; j < n_fft; j++) {
        fft_out[j] = fft_out[2 * j + 0] * fft_out[2 * j + 0] + fft_out[2 * j + 1] * fft_out[2 * j + 1];
      }
      for (int j = 0; j < n_mel; j++) {
        const float* fl = filters.data() + static_cast<size_t>(j) * n_fft;
        double sum = 0.0;
        int k = 0;
        for (k = 0; k < n_fft - 3; k += 4) {
          sum += fft_out[k + 0] * fl[k + 0] + fft_out[k + 1] * fl[k + 1] + fft_out[k + 2] * fl[k + 2] +
                 fft_out[k + 3] * fl[k + 3];
        }
        for (; k < n_fft; k++) sum += fft_out[k] * fl[k];
        mel.data[static_cast<size_t>(j) * mel.n_len + i] = static_cast<float>(log10(std::max(sum, 1e-10)));
      }
    }
  };
  if (parallel_for) {
    parallel_for(static_cast<size_t>(mel.n_len), frames);
  } else {
    frames(0, static_cast<size_t>(mel.n_len));
  }

  double mmax = -1e20;
  for (float v : mel.data) mmax = std::max(mmax, static_cast<double>(v));
  mmax -= 8.0;
  for (float& v : mel.data) {
    if (v < mmax) v = static_cast<float>(mmax);
    v = static_cast<float>((v + 4.0) / 4.0);
  }
  return mel;
}

}  // namespace dynalm::audio
