#pragma once

// Cohere Transcribe 2.0 (CohereLabs/cohere-transcribe-2.0) on DynaCore's CPU:
// a 48-layer Conformer encoder (RMSNorm, gated SiLU feed-forwards, rotary
// attention with q/k norms) and an 8-layer Transformer decoder with
// cross-attention, from its Hugging Face folder (config.json,
// model.safetensors in bf16, tokenizer.json, processor_config.json).
//
// The same computation as transformers 5.x (CohereAsrFeatureExtractor,
// CohereAsrV2ForConditionalGeneration, greedy generate, CohereAsrV2Processor
// decode): seeded dither, the NeMo log-mel features, audio over 30 s split
// into chunks of up to 35 s at the quietest 0.1 s of each chunk's last 5 s,
// the decoder prompt "▁ <|startofcontext|> <|startoftranscript|> <|pnc|>
// <|verbatim|> <|lang|>", and the chunk texts joined with spaces (none for
// Chinese and Japanese). The bf16 weights stay bf16 in memory; matmuls widen
// them to fp32 exactly.

#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "audio/speech_model.h"
#include "dynacore/base/status.h"
#include "common/core.h"

namespace dynalm::audio {

class CohereTranscribeModel final : public SpeechModel {
 public:
  static Result<std::unique_ptr<CohereTranscribeModel>> load(const std::string& path, int threads = 0);
  ~CohereTranscribeModel() override;

  // opts.language: one of the model's 14 codes (ar de el en es fr it ja ko nl pl pt vi zh),
  // or "auto" (the model's <|unklang|>).
  Result<Transcript> transcribe(std::span<const float> pcm16k, const TranscribeOptions& opts) override;
  std::string_view family() const override { return "cohere-transcribe"; }
  std::string_view weight_type() const override { return "bf16"; }
  int64_t weight_bytes() const override;

  // Checks and tools, for audio of one chunk (30 s or less): the features
  // ([frames][mels]) and the encoder output ([frames][hidden], before the
  // decoder's projection).
  std::vector<float> features(std::span<const float> pcm16k, int* frames);
  Result<std::vector<float>> encode(std::span<const float> features, int frames);

  struct Impl;

 private:
  explicit CohereTranscribeModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  std::mutex mu_;
};

// A folder (or its model.safetensors) whose config.json says cohere_asr_v2.
bool is_cohere_transcribe_path(const std::string& path);

}  // namespace dynalm::audio
