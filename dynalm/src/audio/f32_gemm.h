#pragma once

// fp32 GEMMs for the speech models: y [m, n] = x [m, k] w [n, k]^T (+ bias).
//
// On CPUs with SME, DynaCore's SME panel GEMM (exact fp32, the qmm tier's
// block kernel); elsewhere the device's matmul (fp32 weights, generic path).
// The CPU device's own matmul takes fp32 weights only on its generic path,
// which is several times slower for prefill-sized inputs.

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

#include "dynacore/device/device.h"
#include "dynacore/execution/thread_pool.h"
#include "common/core.h"

namespace dynalm::audio {

// A weight [n, k] prepared once: SME k-major panels when the CPU has SME, else
// the rows as given.
class F32Weight {
 public:
  F32Weight() = default;
  // `w` row-major [n, k]; `bias` empty or [n].
  F32Weight(std::span<const float> w, int64_t n, int64_t k, std::span<const float> bias, ThreadPool& pool);
  // bf16 rows kept as they are (half the memory); each 32-row panel is widened
  // to fp32 when used, which is exact, so the product equals the fp32 one.
  F32Weight(std::vector<uint16_t> bf16_rows, int64_t n, int64_t k, std::span<const float> bias);

  int64_t n() const { return n_; }
  int64_t k() const { return k_; }
  bool empty() const { return n_ == 0; }
  int64_t bytes() const {
    return static_cast<int64_t>((data_.size() + bias_.size()) * sizeof(float) + bf16_.size() * sizeof(uint16_t));
  }

  // y [m, n] = x [m, k] W^T + bias. `y` must not alias `x`.
  void apply(const float* x, int64_t m, float* y, Device& dev, ThreadPool& pool) const;

  // With SME panels: y [m, n] from x already packed as k-major panels of
  // qmm::kSmePanel rows (`fill(panel_index, panel)` writes one panel of
  // kSmePanel * k floats, zero rows past m). Skips a separate row-major x.
  // Returns false (and does nothing) when the weight has no SME panels.
  template <typename Fill>
  bool apply_panels(int64_t m, Fill&& fill, float* y, ThreadPool& pool) const;
  bool sme_panels() const { return panels_; }

 private:
  int64_t n_ = 0, k_ = 0;
  bool panels_ = false;
  std::vector<float> data_;  // panels or rows
  std::vector<uint16_t> bf16_;  // or bf16 rows
  std::vector<float> bias_;
};

namespace detail {
// One output tile row: x panel `xp` against every w panel, plus bias.
void multiply_panel_row(const float* xp, const float* wp, const float* bias, float* y, int64_t rows, int64_t n, int64_t k);
inline constexpr int64_t kPanel = 32;  // qmm::kSmePanel
}  // namespace detail

template <typename Fill>
bool F32Weight::apply_panels(int64_t m, Fill&& fill, float* y, ThreadPool& pool) const {
  if (!panels_) return false;
  const int64_t mp = (m + detail::kPanel - 1) / detail::kPanel;
  pool.parallel_for(static_cast<size_t>(mp), 1, [&](size_t b, size_t e) {
    thread_local std::vector<float> panel;
    panel.resize(static_cast<size_t>(detail::kPanel * k_));
    for (size_t i = b; i < e; ++i) {
      fill(static_cast<int64_t>(i), panel.data());
      const int64_t rows = std::min<int64_t>(detail::kPanel, m - static_cast<int64_t>(i) * detail::kPanel);
      detail::multiply_panel_row(panel.data(), data_.data(), bias_.empty() ? nullptr : bias_.data(),
                                 y + static_cast<int64_t>(i) * detail::kPanel * n_, rows, n_, k_);
    }
  });
  return true;
}

// y [m, n] = x [m, k] w [n, k]^T for two activations (attention scores and
// values): both packed per call.
void gemm_f32(const float* x, const float* w, float* y, int64_t m, int64_t n, int64_t k, Device& dev, ThreadPool& pool);

}  // namespace dynalm::audio
