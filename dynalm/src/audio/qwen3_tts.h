#pragma once

// Qwen3-TTS 12 Hz (Qwen/Qwen3-TTS-12Hz-*-CustomVoice) on the CPU in fp32: a
// Qwen3 "talker" that predicts the first of 16 codebooks per 80 ms frame, a
// 5-layer code predictor for the other 15, and the 12 Hz codec decoder (RVQ,
// a sliding-window transformer and a SnakeBeta convolutional upsampler) that
// turns the codes into 24 kHz audio. Weights come from the Hugging Face folder.

#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "audio/tts_model.h"
#include "dynacore/base/status.h"
#include "common/core.h"
#include "tokenizer/tokenizer.h"

namespace dynalm::audio {

class Qwen3TtsModel final : public TextToSpeech {
 public:
  static Result<std::unique_ptr<Qwen3TtsModel>> load(const std::string& path, int threads = 0);
  ~Qwen3TtsModel() override;

  Result<SpeechAudio> synthesize(std::string_view input, const SpeechOptions& opts) override;
  std::string_view family() const override { return "qwen3-tts"; }
  std::vector<std::string> voices() const override;  // the speakers in config.json
  int sample_rate() const override { return 24000; }
  int64_t weight_bytes() const override;

  // Checks and tools.
  // The codes ([frames][16]) for `input`, before the codec decoder.
  Result<std::vector<int32_t>> generate_codes(std::string_view input, const SpeechOptions& opts);
  // The codec decoder alone: codes [frames][16] -> 24 kHz samples (frames * 1920).
  Result<std::vector<float>> decode_codes(std::span<const int32_t> codes);
  // Teacher-forced talker logits ([frames][3072], before any processing) for
  // given codes: each step feeds that frame's 16 codes, as generation does.
  Result<std::vector<float>> talker_logits(std::string_view input, const SpeechOptions& opts,
                                           std::span<const int32_t> codes);

  struct Impl;

 private:
  explicit Qwen3TtsModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  std::mutex mu_;
};

// A folder (or a file in it) whose config.json has model_type qwen3_tts and a 12 Hz tokenizer.
bool is_qwen3_tts_path(const std::string& path);

// The text tokenizer of a Qwen3-TTS folder (vocab.json, merges.txt, tokenizer_config.json).
Result<std::unique_ptr<Tokenizer>> load_qwen3_tts_tokenizer(const std::string& folder, int text_vocab = 151936);

}  // namespace dynalm::audio
