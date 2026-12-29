#pragma once

// Whisper log-mel spectrogram (25 ms Hann window, 10 ms hop, 16 kHz).
//
// The same arithmetic as whisper.cpp's log_mel_spectrogram (v1.9.6): the
// same radix-2 / naive-DFT FFT with a 400-entry sin/cos table, power summed
// in double, log10 clamped to (max - 8), then (x + 4) / 4. Whisper's mel
// filters come from the model file.

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace dynalm::audio {

inline constexpr int kWhisperNfft = 400;  // window (25 ms)
inline constexpr int kWhisperHop = 160;   // 10 ms
inline constexpr int kWhisperChunkSeconds = 30;

struct MelSpectrogram {
  int n_mel = 0;
  int n_len = 0;      // frames, including the 30 s of padding
  int n_len_org = 0;  // frames that cover the audio itself
  std::vector<float> data;  // [n_mel][n_len]
};

// `filters`: [n_mel][n_fft / 2 + 1] from the model. `parallel_for(n, fn)`
// runs fn(begin, end) over [0, n) (a thread pool; nullptr = serial).
MelSpectrogram whisper_log_mel(std::span<const float> samples, std::span<const float> filters, int n_mel,
                               const std::function<void(size_t, std::function<void(size_t, size_t)>)>& parallel_for);

}  // namespace dynalm::audio
