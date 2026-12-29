#pragma once

// The log-mel features of NVIDIA NeMo models as transformers computes them
// (ParakeetFeatureExtractor, CohereAsrFeatureExtractor): optional seeded
// dither, pre-emphasis 0.97, a 512-point STFT of the 400-sample symmetric
// Hann window (centred, hop 160), Slaney mel filters, log(x + 2^-24), then
// each mel bin normalized over the frames.

#include <cstdint>
#include <span>
#include <vector>

#include "dynacore/execution/thread_pool.h"
#include "common/core.h"

namespace dynalm::audio {

class NemoFeatures {
 public:
  NemoFeatures() = default;
  explicit NemoFeatures(int n_mels);
  int n_mels() const { return n_mels_; }
  // [frames][n_mels], frames = samples / 160 (transformers' valid frames).
  // `dither` > 0: adds dither * N(0, 1) noise seeded with the sample count,
  // the same numbers as torch.randn with torch.Generator().manual_seed(n).
  std::vector<float> compute(std::span<const float> pcm, float dither, ThreadPool& pool, int& frames) const;

 private:
  int n_mels_ = 0;
  std::vector<float> filters_;  // [n_mels][257]
  std::vector<float> window_;   // [512]
};

// torch.randn(n, generator=torch.Generator().manual_seed(seed)) on the CPU (float32).
std::vector<float> torch_randn(uint64_t seed, size_t n);

}  // namespace dynalm::audio
