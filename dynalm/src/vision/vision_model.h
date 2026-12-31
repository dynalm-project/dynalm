#pragma once

// Vision encoders from mmproj GGUF files (llama.cpp's "clip" format): an
// image in, one row per image token out, for the text model to take in place
// of token embeddings (model/media.h).
//
// Supported projectors:
// - qwen3vl_merger (Qwen3-VL, also used by Qwen3.5 and Qwen4 mmproj files): a
//   ViT with 2-D RoPE and learned position embeddings, 2x2 patch merging, and
//   deepstack features from some vision layers;
// - gemma4v (Gemma 4): an RMS-norm ViT with per-head Q/K norms, V norm, 2-D
//   NeoX RoPE, clamped linears and x / y position tables, average pooling of
//   n x n patches and a projection to the text width;
// - gemma4uv (Gemma 4 12B): no ViT; patches of n x n base patches through
//   LayerNorms, one linear and x / y position tables, then the projection.
// The encoder runs on DynaCore's CPU device with its own threads, serialized.

#include <array>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "dynacore/base/status.h"
#include "dynacore/device/device.h"
#include "dynacore/execution/thread_pool.h"
#include "loader/gguf/gguf.h"
#include "model/media.h"
#include "vision/image.h"
#include "common/core.h"

namespace dynalm::vision {

struct VisionConfig {
  std::string projector;  // clip.projector_type
  int32_t image_size = 0, patch_size = 0, merge = 2;
  int32_t hidden = 0, ff = 0, layers = 0, heads = 0;
  int32_t proj_dim = 0;  // output width of the merger (the text model's hidden size)
  float eps = 1e-6f;
  float mean[3] = {0.5f, 0.5f, 0.5f}, std[3] = {0.5f, 0.5f, 0.5f};
  std::vector<int32_t> deepstack;  // vision layers whose output feeds a deepstack merger, ascending
  int64_t min_pixels = 0, max_pixels = 0;
  bool round_half_even = true;  // the sizing rule's rounding (Qwen-VL: Python round)
  float rope_theta = 10000.0f;
  // The text model attends bidirectionally within an image's rows
  // (MediaSegment::bidirectional): Gemma 4 larger than E4B, as llama.cpp.
  bool bidirectional = false;
  // Text-side markers around an image's rows, and the token at its rows.
  std::string image_begin, image_end, image_pad;
  // Values per output row: the merger's and each deepstack merger's.
  int64_t output_width() const { return static_cast<int64_t>(proj_dim) * (1 + static_cast<int64_t>(deepstack.size())); }
};

class VisionModel {
 public:
  static Result<std::unique_ptr<VisionModel>> load(const std::string& mmproj_path, int threads = 0);
  // Whether the mmproj file has a vision encoder (false also when it cannot be read).
  static bool has_vision(const std::string& mmproj_path);
  ~VisionModel();

  const VisionConfig& config() const { return cfg_; }

  // The size the image is resized to before patching (aligned to
  // patch_size * merge, within the model's pixel limits).
  ImageSize target_size(ImageSize in) const;
  // Encodes an image into its rows (grid_w * grid_h rows of output_width()
  // values; MediaSegment::start is left 0).
  Result<MediaSegment> encode(const RgbImage& image);
  // Encodes pixels already resized to target_size and normalized (planar
  // [3][h][w]); for tests and parity checks.
  Result<MediaSegment> encode_pixels(std::span<const float> planar, int32_t width, int32_t height);

 private:
  VisionModel() = default;
  struct Layer {
    TensorView ln1_w, ln1_b, qkv_w, qkv_b, o_w, o_b, ln2_w, ln2_b, up_w, up_b, down_w, down_b;
    int32_t deepstack = -1;  // index into ds_, -1 = none
  };
  struct Merger {  // norm (deepstack only), fc1, GELU, fc2 over 2x2-merged rows
    TensorView norm_w, norm_b, fc1_w, fc1_b, fc2_w, fc2_b;
  };
  Status bind(const gguf::GgufFile& f);
  Status bind_gemma4v(const gguf::GgufFile& f);
  Result<MediaSegment> encode_gemma4v(std::span<const float> planar, int32_t width, int32_t height);
  Status bind_gemma4uv(const gguf::GgufFile& f);
  Result<MediaSegment> encode_gemma4uv(std::span<const float> planar, int32_t width, int32_t height);
  TensorView uv_norm_w_[3], uv_norm_b_[3];  // gemma4uv: patch, embedding and position LayerNorms
  // Gemma 4 clamped linear: y = clamp(clamp(x) W^T) (x unchanged).
  struct Linear {
    TensorView w;
    float in_min = -3.4e38f, in_max = 3.4e38f, out_min = -3.4e38f, out_max = 3.4e38f;
  };
  void clamped(const Linear& lin, const TensorView& x, const TensorView& y);
  struct G4Layer {
    TensorView ln1, ln2, attn_post_norm, ffn_post_norm, q_norm, k_norm;
    Linear q, k, v, o, gate, up, down;
  };
  std::vector<G4Layer> g4_;
  std::vector<float> g4_std_bias_, g4_std_scale_;  // gemma4v (26B-A4B): pooled rows (x - bias) * scale
  std::vector<float> clamp_buf_;
  Linear g4_proj_;
  void merger(const Merger& mg, const TensorView& in, int64_t rows, const TensorView& out, std::vector<float>& tmp);

  VisionConfig cfg_;
  std::unique_ptr<gguf::GgufFile> file_;
  std::vector<Tensor> owned_;  // fp32 copies of small tensors and the patch kernels
  std::unique_ptr<ThreadPool> pool_;
  std::unique_ptr<Device> cpu_;
  std::mutex mu_;  // one encode at a time (the device and scratch are shared)
  TensorView patch_w0_, patch_w1_, patch_b_, pos_embd_, post_ln_w_, post_ln_b_;
  std::vector<Layer> layers_;
  Merger mm_;
  std::vector<Merger> ds_;
};

}  // namespace dynalm::vision
