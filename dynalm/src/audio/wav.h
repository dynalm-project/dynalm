#pragma once

// WAV decoding and resampling for speech-to-text models (16 kHz mono float).

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "dynacore/base/status.h"
#include "common/core.h"

namespace dynalm::audio {

inline constexpr int kSampleRate = 16000;  // what Whisper, Parakeet and Cohere Transcribe expect

struct Pcm {
  std::vector<float> samples;  // mono, [-1, 1]
  int sample_rate = 0;
  int channels = 0;            // in the source (mixed down to one)
};

// RIFF/WAVE (also RF64-free WAVE_FORMAT_EXTENSIBLE): 8/16/24/32-bit integer
// PCM, 32/64-bit float. Channels are averaged to mono.
Result<Pcm> decode_wav(std::span<const uint8_t> bytes);
Result<Pcm> read_wav(const std::string& path);

// Band-limited resampling (windowed sinc, Kaiser window). Returns the input
// unchanged when the rates match.
std::vector<float> resample(std::span<const float> in, int from_rate, int to_rate);

// Mono samples as 16-bit PCM WAV (clipped to [-1, 1]), or as raw 16-bit little-endian PCM.
std::string encode_wav16(std::span<const float> pcm, int sample_rate);
std::string encode_pcm16(std::span<const float> pcm);

// decode_wav + resample to kSampleRate.
Result<std::vector<float>> load_wav_16k(std::span<const uint8_t> bytes);

}  // namespace dynalm::audio
