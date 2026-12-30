#pragma once

// Gemma 4 audio input (E2B / E4B): the Conformer audio encoder of the mmproj
// GGUF (clip.audio.projector_type gemma4a), written from llama.cpp's mtmd
// (models/gemma4a.cpp and mtmd_audio_preprocessor_gemma4a, b13759).
//
// 16 kHz audio -> log-mel (20 ms periodic Hann window in a 512-point frame,
// 10 ms hop, 160 samples of left padding, HTK mel, log of the magnitude
// clamped at 0.001), in 30 s segments -> two stride-2 conv + LayerNorm + ReLU
// steps -> Conformer blocks (half-step SiLU feed-forwards, causal attention
// over the last 12 frames with relative positions and a tanh softcap of 50,
// causal depthwise convolution) -> output projection, RMS norm and the
// projection to the text model's width. One row per 40 ms; the rows of all
// segments go between <|audio> and <audio|>.

#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "audio/audio_encoder.h"
#include "dynacore/base/status.h"
#include "dynacore/device/device.h"
#include "dynacore/execution/thread_pool.h"
#include "loader/gguf/gguf.h"
#include "model/media.h"
#include "common/core.h"

namespace dynalm::audio {

struct Gemma4AudioConfig {
  int32_t mels = 0, hidden = 0, ff = 0, layers = 0, heads = 0;
  int32_t proj_dim = 0;  // output width (the text model's hidden size)
  std::string audio_begin = "<|audio>", audio_end = "<audio|>", audio_pad = "<|audio|>";
};

class Gemma4AudioEncoder final : public AudioEncoder {
 public:
  // nullptr result (OK status) when the mmproj has no gemma4a audio encoder.
  static Result<std::unique_ptr<Gemma4AudioEncoder>> load(const std::string& mmproj_path, int threads = 0);
  ~Gemma4AudioEncoder() override;

  const AudioEncoderInfo& info() const override { return info_; }

  const Gemma4AudioConfig& config() const { return cfg_; }
  // Rows the encoder gives for this many 16 kHz samples.
  int32_t rows_for(int64_t samples) const override;
  // 16 kHz mono samples -> one segment of rows ([rows][proj_dim]); `start` is left 0.
  Result<MediaSegment> encode(std::span<const float> pcm16k) override;
  // The log-mel of one 30 s segment, [frames][mels] (checks).
  std::vector<float> log_mel(std::span<const float> pcm16k, int64_t& frames) const;

 private:
  Gemma4AudioEncoder() = default;
  struct Linear {
    TensorView w;
    float in_min = -3.4e38f, in_max = 3.4e38f, out_min = -3.4e38f, out_max = 3.4e38f;
  };
  struct Layer {
    TensorView ff_norm, ff_post_norm, ff1_norm, ff1_post_norm, attn_pre_norm, attn_post_norm, conv_pre_norm,
        conv_post_norm, out_norm, per_dim_scale, conv_dw;
    Linear ff_up, ff_down, ff1_up, ff1_down, q, k, v, o, k_rel, pw1, pw2;
  };
  Status bind(const gguf::GgufFile& f);
  void clamped(const Linear& lin, const TensorView& x, const TensorView& y);
  Result<std::vector<float>> encode_segment(const std::vector<float>& mel, int64_t frames, int64_t& rows);

  Gemma4AudioConfig cfg_;
  AudioEncoderInfo info_;
  std::unique_ptr<gguf::GgufFile> file_;
  std::vector<Tensor> owned_;
  std::unique_ptr<ThreadPool> pool_;
  std::unique_ptr<Device> cpu_;
  std::mutex mu_;
  std::vector<float> clamp_buf_;
  std::vector<float> filters_;  // [mels][257]
  std::vector<float> window_;   // [512]
  TensorView conv_w_[2], conv_norm_[2], inp_proj_, out_proj_b_;
  Linear out_proj_, mm_proj_;
  std::vector<Layer> layers_;
  std::vector<float> rel_pos_;  // [13][hidden]: sinusoids of distances 12 ... 0
};

}  // namespace dynalm::audio
