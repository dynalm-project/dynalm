#pragma once

// Text-to-speech models behind one interface (dynalm speak, the server's
// POST /v1/audio/speech). Kokoro-82M (hexgrad, a StyleTTS 2 / iSTFTNet model)
// is the first.

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "dynacore/base/status.h"
#include "common/core.h"

namespace dynalm::audio {

struct SpeechOptions {
  std::string voice;        // a voice name ("af_heart"); empty: the model's default
  float speed = 1.0f;       // 0.25 .. 4
  bool phonemes = false;    // the input is already phonemes (the model's alphabet), not text
  bool noise = true;        // the vocoder's random excitation noise, as the reference adds it
  uint64_t seed = 0;        // noise seed; 0: random
};

struct SpeechAudio {
  std::vector<float> pcm;   // mono, [-1, 1]
  int sample_rate = 0;
  std::string phonemes;     // what was spoken, in the model's phoneme alphabet
  int32_t chunks = 0;       // pieces the input was split into
  double g2p_ms = 0, model_ms = 0;
};

class TextToSpeech {
 public:
  virtual ~TextToSpeech() = default;
  // Safe to call from several threads (serialized inside).
  virtual Result<SpeechAudio> synthesize(std::string_view input, const SpeechOptions& opts) = 0;
  virtual std::string_view family() const = 0;  // "kokoro"
  virtual std::vector<std::string> voices() const = 0;
  virtual int sample_rate() const = 0;
  virtual int64_t weight_bytes() const = 0;
};

// A Kokoro folder: config.json, kokoro-v1_0.pth (or another *.pth), voices/*.pt,
// and for English text the misaki lexicons us_gold.json and us_silver.json.
Result<std::unique_ptr<TextToSpeech>> load_tts_model(const std::string& path, int threads = 0);

}  // namespace dynalm::audio
