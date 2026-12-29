#pragma once

// Whisper speech-to-text (encoder-decoder) on DynaCore's CPU device.
//
// Model files: whisper.cpp's ggml format (`ggml-*.bin`, magic "ggml"), as
// published in ggerganov/whisper.cpp on Hugging Face. They carry the mel
// filters and the decoded vocabulary next to the weights, so nothing else
// is needed. Decoding follows whisper.cpp's greedy path without timestamps
// (whisper-cli -nt -bs 1 -bo 1 -nf): 30 s windows, the previous windows'
// text as the prompt, the same logit filters.

#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "api/json.h"
#include "dynacore/base/status.h"
#include "common/core.h"

namespace dynalm::audio {

struct WhisperHparams {
  int32_t n_vocab = 0;
  int32_t n_audio_ctx = 0;    // encoder frames (1500 = 30 s)
  int32_t n_audio_state = 0;
  int32_t n_audio_head = 0;
  int32_t n_audio_layer = 0;
  int32_t n_text_ctx = 0;     // decoder positions (448)
  int32_t n_text_state = 0;
  int32_t n_text_head = 0;
  int32_t n_text_layer = 0;
  int32_t n_mels = 0;
  int32_t ftype = 0;
};

struct TranscribeOptions {
  std::string language = "auto";  // ISO code ("en"), or "auto" to detect from the first window
  bool translate = false;         // translate to English instead of transcribing
  bool temperature_fallback = true;  // re-decode failed windows at higher temperatures (whisper-cli's default)
};

struct TranscriptSegment {
  double start = 0, end = 0;  // seconds
  std::string text;
};

struct Transcript {
  std::string language;
  std::string text;
  std::vector<TranscriptSegment> segments;
  double audio_seconds = 0;
  int32_t tokens = 0;     // generated text tokens
  int32_t fallbacks = 0;  // temperature fallback rounds
  double mel_ms = 0, encode_ms = 0, decode_ms = 0;
};

class WhisperModel {
 public:
  // `threads` <= 0: the performance cores.
  static Result<std::unique_ptr<WhisperModel>> load(const std::string& path, int threads = 0);
  ~WhisperModel();
  WhisperModel(const WhisperModel&) = delete;
  WhisperModel& operator=(const WhisperModel&) = delete;

  // 16 kHz mono samples. One call at a time per model (serialized).
  Result<Transcript> transcribe(std::span<const float> pcm16k, const TranscribeOptions& opts);

  const WhisperHparams& hparams() const;
  std::string_view weight_type() const;  // "f16", "q8_0", ...
  int64_t weight_bytes() const;
  bool multilingual() const;

  // Checks and tools: the log-mel of `pcm16k` ([n_mel][n_len]), and the
  // encoder output ([n_audio_ctx][n_audio_state]) for the 30 s window that
  // starts at mel frame `offset`.
  std::vector<float> log_mel(std::span<const float> pcm16k, int* n_len = nullptr, int* n_len_org = nullptr);
  Result<std::vector<float>> encode(std::span<const float> mel, int n_len, int offset);
  // Decoder logits ([n_vocab]) after `tokens` (positions 0...), for the window
  // at `offset`.
  Result<std::vector<float>> decode_logits(std::span<const float> mel, int n_len, int offset,
                                           std::span<const int32_t> tokens);

  struct Impl;

 private:
  explicit WhisperModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
  std::mutex mu_;
};

// The 100 Whisper language codes in token order ("en", "zh", ...).
std::span<const std::string_view> whisper_languages();

// OpenAI transcription response: {"text"} or, `verbose`, verbose_json
// (task, language, duration, segments).
json::Value transcript_json(const Transcript& t, bool verbose);

// True when the file at `path` starts like a whisper.cpp ggml model.
bool is_whisper_file(const std::string& path);

}  // namespace dynalm::audio
