#pragma once

// Text-to-speech models behind one interface (dynalm speak, the server's
// POST /v1/audio/speech): Kokoro-82M (hexgrad, a StyleTTS 2 / iSTFTNet model)
// and Qwen3-TTS 12 Hz (a Qwen3 talker, a code predictor and a codec decoder).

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
  bool noise = true;        // Kokoro: the vocoder's random excitation noise, as the reference adds it
  uint64_t seed = 0;        // noise / sampling seed; 0: random
  std::string language;     // Qwen3-TTS: "auto" (empty), "english", "chinese", ...; Kokoro: English only
  std::string instruct;     // Qwen3-TTS 1.7B: a style instruction ("Speak slowly and calmly")
  bool sample = true;       // Qwen3-TTS: sample codes as the reference does (false: greedy, for checks)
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

// A Kokoro folder (config.json, kokoro-v1_0.pth, voices/*.pt, and for English
// text misaki's us_gold.json and us_silver.json), or a Qwen3-TTS 12 Hz folder
// (config.json with model_type qwen3_tts, model.safetensors, vocab.json,
// merges.txt, speech_tokenizer/).
Result<std::unique_ptr<TextToSpeech>> load_tts_model(const std::string& path, int threads = 0);

}  // namespace dynalm::audio
