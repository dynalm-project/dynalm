#include "audio/speech_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "audio/cohere.h"
#include "audio/parakeet.h"
#include "audio/whisper.h"
#include "dynacore/hardware/cpu_info.h"

namespace dynalm::audio {

int default_speech_threads() {
  const auto& c = cpu_info();
  return c.performance_cores > 0 ? c.performance_cores : c.physical_cores;
}

Result<std::unique_ptr<SpeechModel>> load_speech_model(const std::string& path, int threads) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::exists(path, ec)) return NotFound("no such file or folder: " + path);
  if (fs::is_regular_file(path, ec) && is_whisper_file(path)) {
    ENGINE_ASSIGN_OR_RETURN(std::unique_ptr<WhisperModel> m, WhisperModel::load(path, threads));
    return std::unique_ptr<SpeechModel>(std::move(m));
  }
  if (is_parakeet_path(path)) {
    ENGINE_ASSIGN_OR_RETURN(std::unique_ptr<ParakeetModel> m, ParakeetModel::load(path, threads));
    return std::unique_ptr<SpeechModel>(std::move(m));
  }
  if (is_cohere_transcribe_path(path)) {
    ENGINE_ASSIGN_OR_RETURN(std::unique_ptr<CohereTranscribeModel> m, CohereTranscribeModel::load(path, threads));
    return std::unique_ptr<SpeechModel>(std::move(m));
  }
  return InvalidArgument(path + " is not a speech-to-text model (a whisper.cpp ggml-*.bin file, or a Parakeet TDT "
                         "or Cohere Transcribe folder with config.json, model.safetensors and tokenizer.json)");
}

json::Value transcript_json(const Transcript& t, bool verbose, bool words) {
  json::Object o;
  o["text"] = t.text;
  if (verbose) {
    o["task"] = "transcribe";
    o["language"] = t.language;
    o["duration"] = t.audio_seconds;
    json::Array segs;
    int64_t id = 0;
    for (const TranscriptSegment& s : t.segments) {
      json::Object so;
      so["id"] = id++;
      so["start"] = s.start;
      so["end"] = s.end;
      so["text"] = s.text;
      segs.emplace_back(std::move(so));
    }
    o["segments"] = std::move(segs);
    if (words) {
      json::Array ws;
      for (const TranscriptWord& w : t.words) {
        json::Object wo;
        wo["word"] = w.word;
        wo["start"] = w.start;
        wo["end"] = w.end;
        ws.emplace_back(std::move(wo));
      }
      o["words"] = std::move(ws);
    }
  }
  return o;
}

namespace {

std::string trimmed(const std::string& s) {
  const size_t a = s.find_first_not_of(" \t\n");
  if (a == std::string::npos) return "";
  const size_t b = s.find_last_not_of(" \t\n");
  return s.substr(a, b - a + 1);
}

}  // namespace

std::string format_timestamp(double seconds, char sep) {
  const auto ms = static_cast<int64_t>(std::llround(std::max(seconds, 0.0) * 1000.0));
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld%c%03lld", static_cast<long long>(ms / 3600000),
                static_cast<long long>(ms / 60000 % 60), static_cast<long long>(ms / 1000 % 60), sep,
                static_cast<long long>(ms % 1000));
  return buf;
}

std::string transcript_srt(const Transcript& t) {
  std::string out;
  int n = 0;
  for (const TranscriptSegment& s : t.segments) {
    out += std::to_string(++n) + "\n" + format_timestamp(s.start, ',') + " --> " + format_timestamp(s.end, ',') + "\n" +
           trimmed(s.text) + "\n\n";
  }
  return out;
}

std::string transcript_vtt(const Transcript& t) {
  std::string out = "WEBVTT\n\n";
  for (const TranscriptSegment& s : t.segments) {
    out += format_timestamp(s.start, '.') + " --> " + format_timestamp(s.end, '.') + "\n" + trimmed(s.text) + "\n\n";
  }
  return out;
}

std::string transcript_lines(const Transcript& t) {
  std::string out;
  for (const TranscriptSegment& s : t.segments) {
    out += "[" + format_timestamp(s.start, '.') + " --> " + format_timestamp(s.end, '.') + "]  " + trimmed(s.text) + "\n";
  }
  return out;
}

}  // namespace dynalm::audio
