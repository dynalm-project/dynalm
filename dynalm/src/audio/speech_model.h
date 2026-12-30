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
  // Whisper: decode with timestamp tokens (<|0.00|> ...), as whisper-cli does without -nt, for
  // segment start and end times. Off, Whisper decodes without them (one segment per 30 s window).
  // Parakeet times every token at no extra cost, so it ignores this.
  bool timestamps = false;
};

struct TranscriptSegment {
  double start = 0, end = 0;  // seconds
  std::string text;
};

struct TranscriptWord {
  double start = 0, end = 0;  // seconds
  std::string word;
};

struct Transcript {
  std::string language;
  std::string text;
  std::vector<TranscriptSegment> segments;
  std::vector<TranscriptWord> words;  // only from models with word times (Parakeet)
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
  // True when transcripts carry per-word times (Transcript::words).
  virtual bool word_timestamps() const { return false; }
};

// A whisper.cpp ggml file (`ggml-*.bin`), or a Hugging Face folder (or its
// model.safetensors) of Parakeet TDT (model_type parakeet_tdt) or Cohere
// Transcribe (cohere_asr_v2). `threads` <= 0: the performance cores.
Result<std::unique_ptr<SpeechModel>> load_speech_model(const std::string& path, int threads = 0);

// OpenAI transcription response: {"text"} or, `verbose`, verbose_json
// (task, language, duration, segments, and `words` when asked for).
json::Value transcript_json(const Transcript& t, bool verbose, bool words = false);

// "HH:MM:SS<sep>mmm" (sep ',' for SubRip, '.' for WebVTT).
std::string format_timestamp(double seconds, char sep);
// The segments as SubRip (srt) or WebVTT (vtt) subtitles.
std::string transcript_srt(const Transcript& t);
std::string transcript_vtt(const Transcript& t);
// One "[00:00:00.000 --> 00:00:07.600]  text" line per segment (whisper-cli's style).
std::string transcript_lines(const Transcript& t);

int default_speech_threads();

}  // namespace dynalm::audio
