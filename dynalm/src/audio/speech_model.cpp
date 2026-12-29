#include "audio/speech_model.h"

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

json::Value transcript_json(const Transcript& t, bool verbose) {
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
  }
  return o;
}

}  // namespace dynalm::audio
