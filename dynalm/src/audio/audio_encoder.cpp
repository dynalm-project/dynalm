#include "audio/audio_encoder.h"

#include "audio/gemma4_audio.h"
#include "audio/lfm3_audio.h"

namespace dynalm::audio {

// clip.audio.projector_type picks the encoder: lfm3a (LFM3-Audio) or gemma4a
// (Gemma 4 E2B / E4B). Each loader gives nullptr for another projector.
Result<std::unique_ptr<AudioEncoder>> load_audio_encoder(const std::string& mmproj_path, int threads) {
  ENGINE_ASSIGN_OR_RETURN(std::unique_ptr<Lfm3AudioEncoder> lfm3, Lfm3AudioEncoder::load(mmproj_path, threads));
  if (lfm3 != nullptr) return std::unique_ptr<AudioEncoder>(std::move(lfm3));
  ENGINE_ASSIGN_OR_RETURN(std::unique_ptr<Gemma4AudioEncoder> g4, Gemma4AudioEncoder::load(mmproj_path, threads));
  if (g4 != nullptr) return std::unique_ptr<AudioEncoder>(std::move(g4));
  return std::unique_ptr<AudioEncoder>();
}

}  // namespace dynalm::audio
