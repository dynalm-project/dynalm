#pragma once

// NVIDIA Parakeet TDT (FastConformer encoder + token-and-duration transducer)
// on DynaCore's CPU, from a Hugging Face folder (transformers' ParakeetForTDT:
// config.json, model.safetensors, tokenizer.json), for example
// nvidia/parakeet-tdt-0.6b-v3.
//
// The same computation as transformers 5.x (ParakeetFeatureExtractor,
// ParakeetEncoder, greedy TDT generation): log-mel features normalized per
// bin, 8x convolutional subsampling, Conformer blocks with relative-position
// attention, and greedy decoding of a token and a frame skip per step. The
// whole recording is encoded at once (full attention), as transformers does.
//
// Timestamps: each emitted token keeps its encoder frame (10 ms feature hop x
// 8x subsampling = 80 ms) and predicted duration; words and sentence segments
// get their times from them (tdt_timestamps).

#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "audio/speech_model.h"
#include "dynacore/base/status.h"
#include "common/core.h"

namespace dynalm::audio {

class ParakeetModel final : public SpeechModel {
 public:
  static Result<std::unique_ptr<ParakeetModel>> load(const std::string& path, int threads = 0);
  ~ParakeetModel() override;

  Result<Transcript> transcribe(std::span<const float> pcm16k, const TranscribeOptions& opts) override;
  std::string_view family() const override { return "parakeet"; }
  std::string_view weight_type() const override { return "f32"; }
  int64_t weight_bytes() const override;
  bool word_timestamps() const override { return true; }

  // Checks and tools: the normalized features ([frames][mels]) and the encoder
  // output before the projection ([frames][hidden]).
  std::vector<float> features(std::span<const float> pcm16k, int* frames);
  Result<std::vector<float>> encode(std::span<const float> features, int frames);

  struct Impl;

 private:
  explicit ParakeetModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  std::mutex mu_;
};

// One emitted TDT token: its tokenizer piece ("▁" marks a word start),
// the encoder frame it was emitted at, and its predicted duration in frames.
struct TdtToken {
  std::string piece;
  int64_t frame = 0;
  int duration = 0;
};

// Word and segment times from TDT tokens, as transformers' ParakeetProcessor
// and NeMo compute them: a token spans [frame, frame + duration) x
// `frame_seconds`; punctuation takes the previous token's end as its start
// and end; a word runs from its first token's start to its last token's end
// (words split at "▁"); a segment ends after a word ending in . ? or !.
// Segment text is its words joined by spaces.
void tdt_timestamps(std::span<const TdtToken> tokens, double frame_seconds, std::vector<TranscriptWord>& words,
                    std::vector<TranscriptSegment>& segments);

// A folder (or its model.safetensors) whose config.json says parakeet_tdt.
bool is_parakeet_path(const std::string& path);

}  // namespace dynalm::audio
