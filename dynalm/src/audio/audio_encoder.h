#pragma once

// Audio input: an mmproj GGUF's audio encoder turns 16 kHz mono samples into
// rows of the text model's input width, which take the place of token
// embeddings in the prompt (as llama.cpp's mtmd lays out audio chunks).

#include <memory>
#include <span>
#include <string>

#include "model/media.h"
#include "dynacore/base/status.h"
#include "common/core.h"

namespace dynalm::audio {

struct AudioEncoderInfo {
  std::string projector;  // clip.audio.projector_type
  int32_t layers = 0;
  int64_t out_width = 0;  // values per row (the text model's input width)
  // Tokens around the rows in the prompt; empty: the rows go in bare.
  std::string begin, end;
  // The token id the rows' prompt positions carry (their embeddings are replaced).
  std::string pad;
};

class AudioEncoder {
 public:
  virtual ~AudioEncoder() = default;
  virtual const AudioEncoderInfo& info() const = 0;
  // Rows the encoder gives for this many 16 kHz samples.
  virtual int32_t rows_for(int64_t samples) const = 0;
  // 16 kHz mono samples -> one segment of rows ([rows][out_width]); `start` is left 0.
  virtual Result<MediaSegment> encode(std::span<const float> pcm16k) = 0;
};

// The audio encoder of an mmproj GGUF; nullptr (OK status) when it has none.
Result<std::unique_ptr<AudioEncoder>> load_audio_encoder(const std::string& mmproj_path, int threads = 0);

}  // namespace dynalm::audio
