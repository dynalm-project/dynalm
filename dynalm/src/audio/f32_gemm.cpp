#include "audio/f32_gemm.h"

#include <algorithm>
#include <cstring>

#include "dynacore/cpu/qmm.h"
#include "dynacore/tensor/fp16.h"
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

F32Weight::F32Weight(std::vector<uint16_t> bf16_rows, int64_t n, int64_t k, std::span<const float> bias)
    : n_(n), k_(k), bf16_(std::move(bf16_rows)), bias_(bias.begin(), bias.end()) {}

namespace {

// bf16 weight rows: y [m, n] = x W^T + bias. Few rows: dot products straight
// from bf16. Otherwise (SME): per 32-row weight panel, widen to fp32 in the
// k-major panel layout, then multiply every x panel by it.
void apply_bf16(const uint16_t* w, const float* bias, int64_t n, int64_t k, const float* x, int64_t m, float* y,
                ThreadPool& pool) {
  const qmm::SmeGemm* sme = qmm::sme_gemm();
  if (sme == nullptr || m < 8) {
    pool.parallel_for(static_cast<size_t>(n), 16, [&](size_t j0, size_t j1) {
      std::vector<float> row(static_cast<size_t>(k));
      for (auto j = static_cast<int64_t>(j0); j < static_cast<int64_t>(j1); ++j) {
        const uint16_t* wr = w + j * k;
        for (int64_t i = 0; i < k; ++i) row[static_cast<size_t>(i)] = bf16_to_fp32(wr[i]);
        for (int64_t r = 0; r < m; ++r) {
          const float* xr = x + r * k;
          float acc = 0;
          for (int64_t i = 0; i < k; ++i) acc += xr[i] * row[static_cast<size_t>(i)];
          y[r * n + j] = acc + (bias != nullptr ? bias[j] : 0.0f);
        }
      }
    });
    return;
  }
  const int64_t mp = (m + P - 1) / P, np = (n + P - 1) / P;
  t_xpan.resize(static_cast<size_t>(mp * P * k));
  pack(*sme, x, m, k, t_xpan.data(), pool);
  const float* xp = t_xpan.data();
  pool.parallel_for(static_cast<size_t>(np), 1, [&](size_t b, size_t e) {
    thread_local std::vector<float> wp;
    wp.resize(static_cast<size_t>(P * k));
    for (size_t jt = b; jt < e; ++jt) {
      const auto j = static_cast<int64_t>(jt);
      const int cols = static_cast<int>(std::min<int64_t>(P, n - j * P));
      for (int64_t kk = 0; kk < k; ++kk) {
        float* dst = wp.data() + kk * P;
        for (int c = 0; c < cols; ++c) dst[c] = bf16_to_fp32(w[(j * P + c) * k + kk]);
        for (int c = cols; c < P; ++c) dst[c] = 0.0f;
      }
      for (int64_t i = 0; i < mp; ++i) {
        const int rows = static_cast<int>(std::min<int64_t>(P, m - i * P));
        float* yb = y + i * P * n + j * P;
        sme->block(xp + i * P * k, wp.data(), k, yb, n, rows, cols);
        if (bias != nullptr) {
          for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) yb[r * n + c] += bias[j * P + c];
          }
        }
      }
    }
  });
}

}  // namespace

void F32Weight::apply(const float* x, int64_t m, float* y, Device& dev, ThreadPool& pool) const {
  if (!bf16_.empty()) {
    apply_bf16(bf16_.data(), bias_.empty() ? nullptr : bias_.data(), n_, k_, x, m, y, pool);
    return;
  }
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
