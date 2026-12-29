#pragma once

// Parameter types of the device ops (norms, activations, RoPE).
//
// They describe *what* an op computes, independent of any model family or
// file format: the model layer fills them from its own configuration and
// hands them to the backend unchanged.

#include <cstdint>

namespace dynacore {

enum class NormType : uint8_t { kRmsNorm, kLayerNorm };
enum class Activation : uint8_t { kSilu, kGelu, kGeluTanh };

enum class RopeStyle : uint8_t {
  kNone,
  kInterleaved,  // rotate adjacent pairs (x0,x1),(x2,x3)...  (Llama-style checkpoints after the Q/K permute)
  kHalfSplit,    // rotate (x_i, x_{i+d/2})                   (NeoX / HF default)
};

enum class RopeScaling : uint8_t { kNone, kLinear, kYarn, kLlama3 };

struct RopeConfig {
  RopeStyle style = RopeStyle::kHalfSplit;
  int32_t dim = 0;              // rotated dims per head (<= head_dim; partial RoPE when smaller)
  float freq_base = 10000.0f;
  RopeScaling scaling = RopeScaling::kNone;
  float scaling_factor = 1.0f;
  int64_t original_context = 0;  // pre-scaling training context (YaRN / Llama3)
  // YaRN / Llama3 parameters (used only when the matching scaling is set).
  float yarn_beta_fast = 32.0f;
  float yarn_beta_slow = 1.0f;
  float llama3_low_freq_factor = 1.0f;
  float llama3_high_freq_factor = 4.0f;
  // cos and sin scaled by this factor, so the rotated dims are (LongRoPE's
  // attention factor, Phi-3/4; ggml's attn_factor). The dims past `dim` of a
  // partial RoPE are left as they are.
  float attn_factor = 1.0f;
  // Multimodal RoPE (ggml_rope_multi, Qwen-VL): each rotated pair takes its
  // angle from one of four position streams (t, h, w, e), so `positions`
  // holds 4 values per row, section-major: [t of every row][h ...][w ...][e ...].
  // Pair i lies in sector i % (sum of sections). Plain M-RoPE gives the
  // sectors to the streams in order; interleaved (Qwen3-VL) gives sector s
  // to h when s % 3 == 1 and s < 3 * sections[1], to w when s % 3 == 2 and
  // s < 3 * sections[2], to t when s % 3 == 0 and s < 3 * sections[0], else
  // to e. The rotation itself is the half-split one. All zero = off.
  int32_t mrope_sections[4] = {0, 0, 0, 0};
  bool mrope_interleaved = false;
  bool mrope() const { return mrope_sections[0] + mrope_sections[1] + mrope_sections[2] + mrope_sections[3] > 0; }
  // The stream (0 = t .. 3 = e) of rotated pair i.
  int32_t mrope_stream(int32_t i) const {
    const int32_t total = mrope_sections[0] + mrope_sections[1] + mrope_sections[2] + mrope_sections[3];
    const int32_t s = i % total;
    if (mrope_interleaved) {
      if (s % 3 == 1 && s < 3 * mrope_sections[1]) return 1;
      if (s % 3 == 2 && s < 3 * mrope_sections[2]) return 2;
      if (s % 3 == 0 && s < 3 * mrope_sections[0]) return 0;
      return 3;
    }
    if (s < mrope_sections[0]) return 0;
    if (s < mrope_sections[0] + mrope_sections[1]) return 1;
    if (s < mrope_sections[0] + mrope_sections[1] + mrope_sections[2]) return 2;
    return 3;
  }
};

}  // namespace dynacore
