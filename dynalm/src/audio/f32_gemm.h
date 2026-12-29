#pragma once

// fp32 GEMMs for the speech models: y [m, n] = x [m, k] w [n, k]^T (+ bias).
//
// On CPUs with SME, DynaCore's SME panel GEMM (exact fp32, the qmm tier's
// block kernel); elsewhere the device's matmul (fp32 weights, generic path).
// The CPU device's own matmul takes fp32 weights only on its generic path,
// which is several times slower for prefill-sized inputs.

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

  int64_t n() const { return n_; }
  int64_t k() const { return k_; }
  bool empty() const { return n_ == 0; }
  int64_t bytes() const { return static_cast<int64_t>((data_.size() + bias_.size()) * sizeof(float)); }

  // y [m, n] = x [m, k] W^T + bias. `y` must not alias `x`.
  void apply(const float* x, int64_t m, float* y, Device& dev, ThreadPool& pool) const;

 private:
  int64_t n_ = 0, k_ = 0;
  bool panels_ = false;
  std::vector<float> data_;  // panels or rows
  std::vector<float> bias_;
};

// y [m, n] = x [m, k] w [n, k]^T for two activations (attention scores and
// values): both packed per call.
void gemm_f32(const float* x, const float* w, float* y, int64_t m, int64_t n, int64_t k, Device& dev, ThreadPool& pool);

}  // namespace dynalm::audio
