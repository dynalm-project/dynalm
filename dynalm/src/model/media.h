#pragma once

// Media rows of a prompt: rows from a vision encoder that take the place of
// token embeddings at their prompt positions (KV slots), with the M-RoPE
// positions the Qwen-VL family gives them (llama.cpp's mtmd MROPE layout).

#include <algorithm>
#include <cstdint>
#include <vector>

#include "common/core.h"

namespace dynalm {

struct MediaSegment {
  int32_t start = 0;               // first prompt position (KV slot) of the rows
  int32_t grid_w = 0, grid_h = 0;  // rows = grid_w * grid_h, row-major
  std::vector<float> embd;         // [rows, MediaInput::width]
  // The rows attend to each other in the text model, not only to earlier
  // rows (llama.cpp's non-causal image batches: Gemma 4 models larger than
  // E4B). Such a segment is computed in one forward pass.
  bool bidirectional = false;
  int32_t rows() const { return grid_w * grid_h; }
  int32_t end() const { return start + rows(); }
  // RoPE positions the segment takes: max(grid_w, grid_h).
  int32_t rope_span() const { return std::max(grid_w, grid_h); }
};

struct MediaInput {
  int64_t width = 0;                  // values per row (ModelConfig::input_embedding_width)
  std::vector<MediaSegment> segments;  // ascending, disjoint

  // The row that replaces prompt position p, or nullptr for a text token.
  const float* row(int32_t p) const {
    for (const MediaSegment& s : segments) {
      if (p >= s.start && p < s.start + s.rows()) return s.embd.data() + static_cast<int64_t>(p - s.start) * width;
      if (p < s.start) break;
    }
    return nullptr;
  }

  // A prompt chunk of n positions from `start`, shortened or lengthened so it
  // does not end inside a bidirectional segment: it stops before the segment
  // when it starts before it, else it runs to the segment's end.
  int32_t fit_chunk(int32_t start, int32_t n) const {
    for (const MediaSegment& s : segments) {
      if (!s.bidirectional || s.end() <= start) continue;
      if (s.start >= start + n) break;
      if (s.end() > start + n) return s.start > start ? s.start - start : s.end() - start;
    }
    return n;
  }

  // M-RoPE position (t, h, w, e) of prompt position p. A segment starting at
  // RoPE position q gives row i (t, h, w) = (q, q + i / grid_w, q + i % grid_w)
  // and moves the RoPE position of what follows to q + rope_span(); text
  // tokens are (q, q, q, 0).
  void rope_position(int32_t p, int32_t out[4]) const { rope_position(this, p, out); }
  static void rope_position(const MediaInput* m, int32_t p, int32_t out[4]) {
    int32_t delta = 0;  // RoPE position minus prompt position
    if (m != nullptr) {
      for (const MediaSegment& s : m->segments) {
        if (p < s.start) break;
        if (p < s.start + s.rows()) {
          const int32_t q = s.start + delta, i = p - s.start;
          out[0] = q;
          out[1] = q + i / s.grid_w;
          out[2] = q + i % s.grid_w;
          out[3] = 0;
          return;
        }
        delta += s.rope_span() - s.rows();
      }
    }
    out[0] = out[1] = out[2] = p + delta;
    out[3] = 0;
  }
};

}  // namespace dynalm
