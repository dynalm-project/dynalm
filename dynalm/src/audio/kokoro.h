#pragma once

// Kokoro-82M (hexgrad/Kokoro-82M) on the CPU in fp32: an ALBERT phoneme
// encoder, the StyleTTS 2 prosody predictor (durations, F0, energy), the text
// encoder and the iSTFTNet decoder with its harmonic-plus-noise source. Weights
// come from the original PyTorch checkpoint and voice files; English text goes
// through G2pEn (a port of misaki's lexicon rules) first.

#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "audio/tts_model.h"
#include "dynacore/base/status.h"
#include "common/core.h"

namespace dynalm::audio {

class KokoroModel final : public TextToSpeech {
 public:
  static Result<std::unique_ptr<KokoroModel>> load(const std::string& path, int threads = 0);
  ~KokoroModel() override;

  Result<SpeechAudio> synthesize(std::string_view input, const SpeechOptions& opts) override;
  std::string_view family() const override { return "kokoro"; }
  std::vector<std::string> voices() const override;
  int sample_rate() const override { return 24000; }
  int64_t weight_bytes() const override;

  // Checks and tools.
  // The model's input ids for a phoneme string ([0, ..., 0]; unknown symbols dropped).
  std::vector<int32_t> phoneme_ids(std::string_view phonemes) const;
  // One forward pass over `ids` with a 256-value style vector (the voice row).
  // Fills `durations` (frames per id) when given.
  Result<std::vector<float>> generate(std::span<const int32_t> ids, std::span<const float> style, float speed,
                                      bool noise, uint64_t seed, std::vector<int32_t>* durations = nullptr);
  // The voice row a phoneme string of `n` symbols uses.
  Result<std::vector<float>> voice_style(const std::string& voice, int64_t n);
  // Text to phonemes (English, misaki rules); unknown words are dropped.
  Result<std::string> phonemize(std::string_view text);

  struct Impl;

 private:
  explicit KokoroModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  std::mutex mu_;
};

// A folder (or a file in it) with a config.json that has Kokoro's istftnet and plbert sections.
bool is_kokoro_path(const std::string& path);

}  // namespace dynalm::audio
