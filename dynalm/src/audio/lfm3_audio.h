#pragma once

// LFM3-Audio input: the audio encoder of the mmproj GGUF
// (clip.audio.projector_type lfm3a), written from llama.cpp's mtmd
// (models/lfm3a.cpp and mtmd_audio_preprocessor_lfm3a, b13759).
//
// 16 kHz audio -> log-mel (25 ms periodic Hann window, 10 ms hop, no
// padding but zeros to complete the last hop, Slaney mel with area
// normalization, (log10(max(power, 1e-12)) + 4) / 4) -> three stride-2
// 3 x 3 convolutions (the first full, the others depthwise then pointwise;
// SiLU) -> a linear layer -> an LFM2 stack (short convolution blocks and
// causal attention blocks over the last `window` rows, NeoX RoPE, per-head
// Q/K RMSNorm; SwiGLU feed-forwards) -> RMS norm -> LayerNorm, linear, GELU,
// linear. One row per 80 ms, put in the prompt without markers.

#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "audio/audio_encoder.h"
#include "dynacore/device/device.h"
#include "dynacore/execution/thread_pool.h"
#include "loader/gguf/gguf.h"

namespace dynalm::audio {

struct Lfm3AudioConfig {
  int32_t mels = 0, hidden = 0, ff = 0, layers = 0, heads = 0, kv_heads = 0, window = 0;
  int32_t channels = 0;  // of the convolutions
  int32_t proj_dim = 0;  // output width (the text model's hidden size)
  float eps = 1e-5f;
};

class Lfm3AudioEncoder final : public AudioEncoder {
 public:
  // nullptr result (OK status) when the mmproj has no lfm3a audio encoder.
  static Result<std::unique_ptr<Lfm3AudioEncoder>> load(const std::string& mmproj_path, int threads = 0);
  ~Lfm3AudioEncoder() override;

  const AudioEncoderInfo& info() const override { return info_; }
  const Lfm3AudioConfig& config() const { return cfg_; }
  int32_t rows_for(int64_t samples) const override;
  Result<MediaSegment> encode(std::span<const float> pcm16k) override;
  // The log-mel, [frames][mels] (checks).
  std::vector<float> log_mel(std::span<const float> pcm16k, int64_t& frames) const;

 private:
  Lfm3AudioEncoder() = default;
  struct Layer {
    std::vector<float> ln1, ln2, q_norm, k_norm, conv_dw;  // conv_dw: [hidden][taps]
    TensorView pw1, pw2, q, k, v, o, gate, up, down;
    bool conv = false;
  };
  Status bind(const gguf::GgufFile& f);

  AudioEncoderInfo info_;
  Lfm3AudioConfig cfg_;
  std::unique_ptr<gguf::GgufFile> file_;
  std::vector<Tensor> owned_;
  std::unique_ptr<ThreadPool> pool_;
  std::unique_ptr<Device> cpu_;
  std::mutex mu_;
  std::vector<float> filters_;  // [mels][201]
  std::vector<float> window_;   // [400]
  std::vector<double> cos_, sin_;  // [400]
  // Convolutions: 0 full (1 -> C), 1 and 2 depthwise ([C][3][3]) each followed by a pointwise one ([C][C]).
  std::vector<float> conv_w_[3], conv_b_[3], pw_w_[2], pw_b_[2];
  TensorView pre_out_, mm1_, mm3_;
  std::vector<float> pre_out_b_, post_ln_, mm0_w_, mm0_b_, mm1_b_, mm3_b_;
  std::vector<Layer> layers_;
};

}  // namespace dynalm::audio
