#pragma once

// Speech-to-text models behind one interface (dynalm transcribe, the server's
// /v1/audio/transcriptions): Whisper (whisper.cpp ggml files) and Parakeet TDT
// (Hugging Face folders).

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "api/json.h"
#include "dynacore/base/status.h"
#include "common/core.h"

namespace dynalm::audio {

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

class SpeechModel {
 public:
  virtual ~SpeechModel() = default;
  // 16 kHz mono samples. Safe to call from several threads (serialized inside).
  virtual Result<Transcript> transcribe(std::span<const float> pcm16k, const TranscribeOptions& opts) = 0;
  virtual std::string_view family() const = 0;       // "whisper", "parakeet", "cohere-transcribe"
  virtual std::string_view weight_type() const = 0;  // "f16", "q8_0", "f32", ...
  virtual int64_t weight_bytes() const = 0;
};

// A whisper.cpp ggml file (`ggml-*.bin`), or a Hugging Face folder (or its
// model.safetensors) of Parakeet TDT (model_type parakeet_tdt) or Cohere
// Transcribe (cohere_asr_v2). `threads` <= 0: the performance cores.
Result<std::unique_ptr<SpeechModel>> load_speech_model(const std::string& path, int threads = 0);

// OpenAI transcription response: {"text"} or, `verbose`, verbose_json
// (task, language, duration, segments).
json::Value transcript_json(const Transcript& t, bool verbose);

int default_speech_threads();

}  // namespace dynalm::audio
