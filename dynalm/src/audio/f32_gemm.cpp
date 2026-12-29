#include "audio/f32_gemm.h"

#include <algorithm>
#include <cstring>

#include "dynacore/cpu/qmm.h"
#include "dynacore/tensor/tensor.h"

namespace dynalm::audio {
namespace {

constexpr int64_t P = qmm::kSmePanel;

TensorView view2d(const float* p, int64_t rows, int64_t cols) {
  return TensorView(const_cast<float*>(p), TensorLayout::contiguous(DType::kF32, {rows, cols}).value());
}

void pack(const qmm::SmeGemm& sme, const float* x, int64_t m, int64_t k, float* panels, ThreadPool& pool) {
  const int64_t mp = (m + P - 1) / P;
  pool.parallel_for(static_cast<size_t>(mp), 1, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      sme.pack_x(x, k, m, k, static_cast<int64_t>(i) * P, panels + static_cast<int64_t>(i) * P * k);
    }
  });
}

// y [m, n] from packed x and w panels, plus bias.
void multiply(const qmm::SmeGemm& sme, const float* xp, const float* wp, const float* bias, float* y, int64_t m,
              int64_t n, int64_t k, ThreadPool& pool) {
  const int64_t mp = (m + P - 1) / P, np = (n + P - 1) / P;
  pool.parallel_for(static_cast<size_t>(mp * np), 1, [&](size_t b, size_t e) {
    for (size_t it = b; it < e; ++it) {
      const int64_t i = static_cast<int64_t>(it) / np, j = static_cast<int64_t>(it) % np;
      const int rows = static_cast<int>(std::min<int64_t>(P, m - i * P)), cols = static_cast<int>(std::min<int64_t>(P, n - j * P));
      float* yb = y + i * P * n + j * P;
      sme.block(xp + i * P * k, wp + j * P * k, k, yb, n, rows, cols);
      if (bias != nullptr) {
        for (int r = 0; r < rows; ++r) {
          for (int c = 0; c < cols; ++c) yb[r * n + c] += bias[j * P + c];
        }
      }
    }
  });
}

thread_local std::vector<float> t_xpan, t_wpan;

}  // namespace

F32Weight::F32Weight(std::span<const float> w, int64_t n, int64_t k, std::span<const float> bias, ThreadPool& pool)
    : n_(n), k_(k), bias_(bias.begin(), bias.end()) {
  const qmm::SmeGemm* sme = qmm::sme_gemm();
  panels_ = sme != nullptr;
  if (panels_) {
    data_.resize(static_cast<size_t>((n + P - 1) / P * P * k));
    pack(*sme, w.data(), n, k, data_.data(), pool);
  } else {
    data_.assign(w.begin(), w.end());
  }
}

void F32Weight::apply(const float* x, int64_t m, float* y, Device& dev, ThreadPool& pool) const {
  const qmm::SmeGemm* sme = qmm::sme_gemm();
  if (panels_ && sme != nullptr) {
    t_xpan.resize(static_cast<size_t>((m + P - 1) / P * P * k_));
    pack(*sme, x, m, k_, t_xpan.data(), pool);
    multiply(*sme, t_xpan.data(), data_.data(), bias_.empty() ? nullptr : bias_.data(), y, m, n_, k_, pool);
    return;
  }
  const TensorView w = view2d(data_.data(), n_, k_);
  if (bias_.empty()) {
    dev.matmul(view2d(x, m, k_), w, nullptr, view2d(y, m, n_));
  } else {
    const TensorView b(const_cast<float*>(bias_.data()), TensorLayout::contiguous(DType::kF32, {n_}).value());
    dev.matmul(view2d(x, m, k_), w, &b, view2d(y, m, n_));
  }
}

void detail::multiply_panel_row(const float* xp, const float* wp, const float* bias, float* y, int64_t rows, int64_t n,
                                int64_t k) {
  const qmm::SmeGemm* sme = qmm::sme_gemm();
  const int64_t np = (n + P - 1) / P;
  for (int64_t j = 0; j < np; ++j) {
    const int cols = static_cast<int>(std::min<int64_t>(P, n - j * P));
    float* yb = y + j * P;
    sme->block(xp, wp + j * P * k, k, yb, n, static_cast<int>(rows), cols);
    if (bias != nullptr) {
      for (int64_t r = 0; r < rows; ++r) {
        for (int cc = 0; cc < cols; ++cc) yb[r * n + cc] += bias[j * P + cc];
      }
    }
  }
}

void gemm_f32(const float* x, const float* w, float* y, int64_t m, int64_t n, int64_t k, Device& dev, ThreadPool& pool) {
  const qmm::SmeGemm* sme = qmm::sme_gemm();
  if (sme == nullptr) {
    dev.matmul(view2d(x, m, k), view2d(w, n, k), nullptr, view2d(y, m, n));
    return;
  }
  t_xpan.resize(static_cast<size_t>((m + P - 1) / P * P * k));
  t_wpan.resize(static_cast<size_t>((n + P - 1) / P * P * k));
  pack(*sme, x, m, k, t_xpan.data(), pool);
  pack(*sme, w, n, k, t_wpan.data(), pool);
  multiply(*sme, t_xpan.data(), t_wpan.data(), nullptr, y, m, n, k, pool);
}

}  // namespace dynalm::audio
