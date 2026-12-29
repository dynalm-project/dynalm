// Portable reference kernels (the generic ISA tier).
//
// Fused dequantize-and-dot for the common GGUF formats, plus a universal
// fallback that expands a quantized row one 256-element chunk at a time into
// a stack buffer (no full-row fp32 materialization).

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "dynacore/cpu/cpu_kernels.h"
#include "dynacore/hardware/cpu_info.h"
#include "dynacore/tensor/fp16.h"
#include "dynacore/quantization/dequant.h"
#include "dynacore/quantization/quant_formats.h"

namespace dynacore {
namespace {

using namespace quant;

float dot_f32(const float* a, const float* b, int64_t n) {
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  for (; i < n; ++i) s0 += a[i] * b[i];
  return (s0 + s1) + (s2 + s3);
}

void axpy_f32(float a, const float* x, float* y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) y[i] += a * x[i];
}

float dot_f16_f32(const uint16_t* a, const float* b, int64_t n) {
  float s = 0;
  for (int64_t i = 0; i < n; ++i) s += fp16_to_fp32(a[i]) * b[i];
  return s;
}

void axpy_f16(float a, const uint16_t* x, float* y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) y[i] += a * fp16_to_fp32(x[i]);
}

void gemm_panel(const float* w, int nr, const float* x, int64_t x_stride, int64_t m, int64_t k, float* y,
                int64_t y_stride, bool accumulate) {
  for (int64_t i = 0; i < m; ++i) {
    for (int r = 0; r < nr; ++r) {
      const float d = dot_f32(w + r * k, x + i * x_stride, k);
      y[i * y_stride + r] = accumulate ? y[i * y_stride + r] + d : d;
    }
  }
}

// --- fused dequantize-dot, scalar ---

float vec_dot_f32(const void* w, const float* x, int64_t n) { return dot_f32(static_cast<const float*>(w), x, n); }
float vec_dot_f16(const void* w, const float* x, int64_t n) {
  return dot_f16_f32(static_cast<const uint16_t*>(w), x, n);
}

float vec_dot_q8_0(const void* w, const float* x, int64_t n) {
  const auto* b = static_cast<const BlockQ8_0*>(w);
  float sum = 0;
  for (int64_t i = 0; i < n / kQK; ++i, x += kQK) {
    float s = 0;
    for (int j = 0; j < kQK; ++j) s += static_cast<float>(b[i].qs[j]) * x[j];
    sum += fp16_to_fp32(b[i].d) * s;
  }
  return sum;
}

float vec_dot_q4_0(const void* w, const float* x, int64_t n) {
  const auto* b = static_cast<const BlockQ4_0*>(w);
  float sum = 0;
  for (int64_t i = 0; i < n / kQK; ++i, x += kQK) {
    float s = 0;
    for (int j = 0; j < kQK / 2; ++j) {
      s += static_cast<float>((b[i].qs[j] & 0x0F) - 8) * x[j];
      s += static_cast<float>((b[i].qs[j] >> 4) - 8) * x[j + kQK / 2];
    }
    sum += fp16_to_fp32(b[i].d) * s;
  }
  return sum;
}

float vec_dot_q5_0(const void* w, const float* x, int64_t n) {
  const auto* b = static_cast<const BlockQ5_0*>(w);
  float sum = 0;
  for (int64_t i = 0; i < n / kQK; ++i, x += kQK) {
    uint32_t qh;
    std::memcpy(&qh, b[i].qh, 4);
    float s = 0;
    for (int j = 0; j < kQK / 2; ++j) {
      const int x0 = ((b[i].qs[j] & 0x0F) | static_cast<int>(((qh >> j) << 4) & 0x10)) - 16;
      const int x1 = ((b[i].qs[j] >> 4) | static_cast<int>((qh >> (j + 12)) & 0x10)) - 16;
      s += static_cast<float>(x0) * x[j] + static_cast<float>(x1) * x[j + kQK / 2];
    }
    sum += fp16_to_fp32(b[i].d) * s;
  }
  return sum;
}

float vec_dot_q4_K(const void* w, const float* x, int64_t n) {
  const auto* b = static_cast<const BlockQ4_K*>(w);
  float sum = 0;
  for (int64_t i = 0; i < n / kQK_K; ++i) {
    const float d = fp16_to_fp32(b[i].d), dmin = fp16_to_fp32(b[i].dmin);
    const uint8_t* q = b[i].qs;
    for (int j = 0, is = 0; j < kQK_K; j += 64, is += 2, q += 32, x += 64) {
      uint8_t sc, m;
      get_scale_min_k4(is, b[i].scales, sc, m);
      float dot_lo = 0, sum_lo = 0, dot_hi = 0, sum_hi = 0;
      for (int l = 0; l < 32; ++l) {
        dot_lo += static_cast<float>(q[l] & 0xF) * x[l];
        sum_lo += x[l];
        dot_hi += static_cast<float>(q[l] >> 4) * x[l + 32];
        sum_hi += x[l + 32];
      }
      sum += d * sc * dot_lo - dmin * m * sum_lo;
      get_scale_min_k4(is + 1, b[i].scales, sc, m);
      sum += d * sc * dot_hi - dmin * m * sum_hi;
    }
  }
  return sum;
}

float vec_dot_q6_K(const void* w, const float* x, int64_t n) {
  const auto* b = static_cast<const BlockQ6_K*>(w);
  float sum = 0;
  for (int64_t i = 0; i < n / kQK_K; ++i) {
    const float d = fp16_to_fp32(b[i].d);
    const uint8_t* ql = b[i].ql;
    const uint8_t* qh = b[i].qh;
    const int8_t* sc = b[i].scales;
    for (int part = 0; part < 2; ++part, ql += 64, qh += 32, sc += 8, x += 128) {
      float s[8] = {};
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        s[is + 0] += static_cast<float>(q1) * x[l];
        s[is + 2] += static_cast<float>(q2) * x[l + 32];
        s[is + 4] += static_cast<float>(q3) * x[l + 64];
        s[is + 6] += static_cast<float>(q4) * x[l + 96];
      }
      for (int g = 0; g < 8; ++g) sum += d * static_cast<float>(sc[g]) * s[g];
    }
  }
  return sum;
}

// Block-wise attention (DD-056): per position exactly dot / axpy.
void attn_scores_f16(const uint16_t* k, int64_t n, int32_t dim, const float* q, float scale, float* scores) {
  for (int64_t t = 0; t < n; ++t) scores[t] = dot_f16_f32(k + t * dim, q, dim) * scale;
}
void attn_accum_f16(const uint16_t* v, int64_t n, int32_t dim, const float* w, float* acc) {
  for (int64_t t = 0; t < n; ++t) axpy_f16(w[t], v + t * dim, acc, dim);
}
void attn_scores_f32(const float* k, int64_t n, int32_t dim, const float* q, float scale, float* scores) {
  for (int64_t t = 0; t < n; ++t) scores[t] = dot_f32(q, k + t * dim, dim) * scale;
}
void attn_accum_f32(const float* v, int64_t n, int32_t dim, const float* w, float* acc) {
  for (int64_t t = 0; t < n; ++t) axpy_f32(w[t], v + t * dim, acc, dim);
}
void attn_accum_heads_f32(const float* v, int64_t n, int32_t dim, const float* w, int32_t nh, int64_t w_stride,
                          float* acc) {
  for (int32_t h = 0; h < nh; ++h) attn_accum_f32(v, n, dim, w + h * w_stride, acc + static_cast<int64_t>(h) * dim);
}
void attn_scores_heads_f32(const float* k, int64_t n, int32_t dim, const float* q, int32_t nh, float scale,
                           float* scores, int64_t s_stride) {
  for (int32_t h = 0; h < nh; ++h) attn_scores_f32(k, n, dim, q + static_cast<int64_t>(h) * dim, scale, scores + h * s_stride);
}

// --- int8 activation path (DD-053) -------------------------------------------
// Reference integer arithmetic: weight codes times int8 activation codes,
// summed exactly in int32 per sub-block, then scaled once. The AVX2 tier runs
// the same integer sums with SIMD; only the fp32 accumulation order differs.

void quantize_act(const float* x, ActBlockQ8* out, int64_t n) {
  for (int64_t b = 0; b < n / kActQ8Block; ++b, x += kActQ8Block) {
    float amax = 0;
    for (int i = 0; i < kActQ8Block; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float d = amax / 127.0f;
    const float id = d > 0 ? 1.0f / d : 0.0f;
    int32_t sum = 0;
    for (int i = 0; i < kActQ8Block; ++i) {
      // Round to nearest, ties to even: what _mm256_round_ps(..., NEAREST) does.
      // The comparison clamp is a no-op for finite inputs (|x * id| <= 127)
      // and keeps NaN / Inf (a corrupt model) out of the float -> int cast.
      float v = x[i] * id;
      v = v > -127.0f ? (v < 127.0f ? v : 127.0f) : -127.0f;
      const auto q = static_cast<int32_t>(std::nearbyint(v));
      out[b].q[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
      sum += out[b].q[i];
    }
    out[b].d = d;
    out[b].sum = sum;
  }
}

// Integer dot of 32 weight codes (already offset-free, signed) with a block.
inline int32_t idot32(const int8_t* wq, const ActBlockQ8& a) {
  int32_t s = 0;
  for (int i = 0; i < 32; ++i) s += static_cast<int32_t>(wq[i]) * a.q[i];
  return s;
}

void dot_rows_q8_0(const void* w, const ActBlockQ8* const* x, int m, int64_t n, float* out) {
  const auto* b = static_cast<const BlockQ8_0*>(w);
  for (int r = 0; r < m; ++r) {
    float acc = 0;
    for (int64_t i = 0; i < n / kQK; ++i) acc += fp16_to_fp32(b[i].d) * x[r][i].d * static_cast<float>(idot32(b[i].qs, x[r][i]));
    out[r] = acc;
  }
}

void dot_rows_q4_0(const void* w, const ActBlockQ8* const* x, int m, int64_t n, float* out) {
  const auto* b = static_cast<const BlockQ4_0*>(w);
  for (int r = 0; r < m; ++r) {
    float acc = 0;
    for (int64_t i = 0; i < n / kQK; ++i) {
      int8_t q[32];
      for (int j = 0; j < 16; ++j) {
        q[j] = static_cast<int8_t>((b[i].qs[j] & 0x0F) - 8);
        q[j + 16] = static_cast<int8_t>((b[i].qs[j] >> 4) - 8);
      }
      acc += fp16_to_fp32(b[i].d) * x[r][i].d * static_cast<float>(idot32(q, x[r][i]));
    }
    out[r] = acc;
  }
}

// MXFP4: the doubled E2M1 codes are exact int8 levels; the E8M0 half scale
// is a power of two, so d * x.d is exact and the result matches the
// dequantized dot up to the activation rounding.
void dot_rows_mxfp4(const void* w, const ActBlockQ8* const* x, int m, int64_t n, float* out) {
  const auto* b = static_cast<const BlockMXFP4*>(w);
  for (int r = 0; r < m; ++r) {
    float acc = 0;
    for (int64_t i = 0; i < n / kQK; ++i) {
      int8_t q[32];
      for (int j = 0; j < 16; ++j) {
        q[j] = kMXFP4Values[b[i].qs[j] & 0x0F];
        q[j + 16] = kMXFP4Values[b[i].qs[j] >> 4];
      }
      acc += e8m0_to_fp32_half(b[i].e) * x[r][i].d * static_cast<float>(idot32(q, x[r][i]));
    }
    out[r] = acc;
  }
}

void dot_rows_q5_0(const void* w, const ActBlockQ8* const* x, int m, int64_t n, float* out) {
  const auto* b = static_cast<const BlockQ5_0*>(w);
  for (int r = 0; r < m; ++r) {
    float acc = 0;
    for (int64_t i = 0; i < n / kQK; ++i) {
      uint32_t qh;
      std::memcpy(&qh, b[i].qh, 4);
      int8_t q[32];
      for (int j = 0; j < 16; ++j) {
        q[j] = static_cast<int8_t>(((b[i].qs[j] & 0x0F) | (((qh >> j) & 1) << 4)) - 16);
        q[j + 16] = static_cast<int8_t>(((b[i].qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) - 16);
      }
      acc += fp16_to_fp32(b[i].d) * x[r][i].d * static_cast<float>(idot32(q, x[r][i]));
    }
    out[r] = acc;
  }
}

// Q4_K: sub-block j (32 values) of a super-block = d*sc_j*q - dmin*m_j, q in
// 0..15; low nibbles of qs[32*(j/2) ..] hold even j, high nibbles odd j.
void dot_rows_q4_K(const void* w, const ActBlockQ8* const* x, int m, int64_t n, float* out) {
  const auto* b = static_cast<const BlockQ4_K*>(w);
  for (int r = 0; r < m; ++r) {
    float acc = 0;
    for (int64_t i = 0; i < n / kQK_K; ++i) {
      const float d = fp16_to_fp32(b[i].d), dmin = fp16_to_fp32(b[i].dmin);
      for (int j = 0; j < 8; ++j) {
        uint8_t sc, mn;
        get_scale_min_k4(j, b[i].scales, sc, mn);
        const uint8_t* qs = b[i].qs + 32 * (j / 2);
        const ActBlockQ8& a = x[r][i * 8 + j];
        int32_t s = 0;
        for (int t = 0; t < 32; ++t) s += ((j & 1) ? (qs[t] >> 4) : (qs[t] & 0x0F)) * a.q[t];
        acc += a.d * (d * sc * static_cast<float>(s) - dmin * mn * static_cast<float>(a.sum));
      }
    }
    out[r] = acc;
  }
}

// Q6_K: value e of a super-block = d * scales[e / 16] * (q - 32), q in 0..63.
void dot_rows_q6_K(const void* w, const ActBlockQ8* const* x, int m, int64_t n, float* out) {
  const auto* b = static_cast<const BlockQ6_K*>(w);
  for (int r = 0; r < m; ++r) {
    float acc = 0;
    for (int64_t i = 0; i < n / kQK_K; ++i) {
      int8_t q[256];
      for (int p = 0; p < 2; ++p) {
        const uint8_t* ql = b[i].ql + 64 * p;
        const uint8_t* qh = b[i].qh + 32 * p;
        for (int l = 0; l < 32; ++l) {
          q[128 * p + l] = static_cast<int8_t>(((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
          q[128 * p + 32 + l] = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
          q[128 * p + 64 + l] = static_cast<int8_t>(((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
          q[128 * p + 96 + l] = static_cast<int8_t>(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
        }
      }
      const float d = fp16_to_fp32(b[i].d);
      for (int g = 0; g < 8; ++g) {
        const ActBlockQ8& a = x[r][i * 8 + g];
        for (int h = 0; h < 2; ++h) {
          int32_t s = 0;
          for (int t = 0; t < 16; ++t) s += q[32 * g + 16 * h + t] * a.q[16 * h + t];
          acc += a.d * d * b[i].scales[2 * g + h] * static_cast<float>(s);
        }
      }
    }
    out[r] = acc;
  }
}

// Universal fallback: expand 256 elements at a time on the stack.
template <DType T>
float vec_dot_chunked(const void* w, const float* x, int64_t n) {
  constexpr int64_t kChunk = 256;
  float buf[kChunk];
  const int64_t be = dtype_block_elems(T);
  const int64_t step = be >= kChunk ? be : kChunk / be * be;
  const auto* src = static_cast<const std::byte*>(w);
  float sum = 0;
  for (int64_t off = 0; off < n; off += step) {
    const int64_t len = std::min(step, n - off);
    dequantize_row(T, src + dtype_row_bytes(T, off), buf, len);
    sum += dot_f32(buf, x + off, len);
  }
  return sum;
}

template <DType T>
void dequant_ref(const void* w, float* out, int64_t n) {
  dequantize_row(T, w, out, n);
}

// Split-byte int16 activations (ActBlockQ16S): q = 256 * hi + lo exactly.
void split_act16(const ActBlockQ16* in, ActBlockQ16S* out, int64_t nblocks) {
  for (int64_t b = 0; b < nblocks; ++b) {
    out[b].d = in[b].d;
    out[b].sum = in[b].sum;
    for (int t = 0; t < 32; ++t) {
      const int q = in[b].q[t];
      out[b].hi[t] = static_cast<int8_t>(q >> 8);  // arithmetic shift: floor(q / 256)
      out[b].lo[t] = static_cast<uint8_t>(q & 0xFF);
    }
  }
}

}  // namespace

void register_generic_kernels(CpuKernels& k) {
  k.isa = CpuIsa::kGeneric;
  k.dot_f32 = dot_f32;
  k.axpy_f32 = axpy_f32;
  k.dot_f16_f32 = dot_f16_f32;
  k.axpy_f16 = axpy_f16;
  k.gemm_panel = gemm_panel;
  k.split_act16 = split_act16;
  k.attn_scores_f16 = attn_scores_f16;
  k.attn_accum_f16 = attn_accum_f16;
  k.attn_scores_f32 = attn_scores_f32;
  k.attn_accum_f32 = attn_accum_f32;
  k.attn_scores_heads_f32 = attn_scores_heads_f32;
  k.attn_accum_heads_f32 = attn_accum_heads_f32;

  auto set = [&](DType t, VecDotFn vd, DequantFn dq) {
    k.vec_dot[static_cast<size_t>(t)] = vd;
    k.dequant[static_cast<size_t>(t)] = dq;
  };
  set(DType::kF32, vec_dot_f32, dequant_ref<DType::kF32>);
  set(DType::kF16, vec_dot_f16, dequant_ref<DType::kF16>);
  set(DType::kBF16, vec_dot_chunked<DType::kBF16>, dequant_ref<DType::kBF16>);
  set(DType::kQ8_0, vec_dot_q8_0, dequant_ref<DType::kQ8_0>);
  set(DType::kQ4_0, vec_dot_q4_0, dequant_ref<DType::kQ4_0>);
  set(DType::kQ5_0, vec_dot_q5_0, dequant_ref<DType::kQ5_0>);
  set(DType::kQ4_K, vec_dot_q4_K, dequant_ref<DType::kQ4_K>);
  set(DType::kQ6_K, vec_dot_q6_K, dequant_ref<DType::kQ6_K>);
  k.quantize_act = quantize_act;
  k.dot_q8_rows[static_cast<size_t>(DType::kQ8_0)] = dot_rows_q8_0;
  k.dot_q8_rows[static_cast<size_t>(DType::kQ4_0)] = dot_rows_q4_0;
  k.dot_q8_rows[static_cast<size_t>(DType::kQ5_0)] = dot_rows_q5_0;
  k.dot_q8_rows[static_cast<size_t>(DType::kQ4_K)] = dot_rows_q4_K;
  k.dot_q8_rows[static_cast<size_t>(DType::kQ6_K)] = dot_rows_q6_K;
  set(DType::kQ4_1, vec_dot_chunked<DType::kQ4_1>, dequant_ref<DType::kQ4_1>);
  set(DType::kQ5_1, vec_dot_chunked<DType::kQ5_1>, dequant_ref<DType::kQ5_1>);
  set(DType::kQ8_1, vec_dot_chunked<DType::kQ8_1>, dequant_ref<DType::kQ8_1>);
  set(DType::kQ2_K, vec_dot_chunked<DType::kQ2_K>, dequant_ref<DType::kQ2_K>);
  set(DType::kQ3_K, vec_dot_chunked<DType::kQ3_K>, dequant_ref<DType::kQ3_K>);
  set(DType::kQ5_K, vec_dot_chunked<DType::kQ5_K>, dequant_ref<DType::kQ5_K>);
  set(DType::kQ8_K, vec_dot_chunked<DType::kQ8_K>, dequant_ref<DType::kQ8_K>);
  set(DType::kIQ4_NL, vec_dot_chunked<DType::kIQ4_NL>, dequant_ref<DType::kIQ4_NL>);
  set(DType::kIQ4_XS, vec_dot_chunked<DType::kIQ4_XS>, dequant_ref<DType::kIQ4_XS>);
  set(DType::kIQ2_XXS, vec_dot_chunked<DType::kIQ2_XXS>, dequant_ref<DType::kIQ2_XXS>);
  set(DType::kIQ3_S, vec_dot_chunked<DType::kIQ3_S>, dequant_ref<DType::kIQ3_S>);
  set(DType::kIQ1_S, vec_dot_chunked<DType::kIQ1_S>, dequant_ref<DType::kIQ1_S>);
  set(DType::kIQ3_XXS, vec_dot_chunked<DType::kIQ3_XXS>, dequant_ref<DType::kIQ3_XXS>);
  set(DType::kMXFP4, vec_dot_chunked<DType::kMXFP4>, dequant_ref<DType::kMXFP4>);
  set(DType::kIQ2_XS, vec_dot_chunked<DType::kIQ2_XS>, dequant_ref<DType::kIQ2_XS>);
  set(DType::kIQ2_S, vec_dot_chunked<DType::kIQ2_S>, dequant_ref<DType::kIQ2_S>);
  k.dot_q8_rows[static_cast<size_t>(DType::kMXFP4)] = dot_rows_mxfp4;
}

CpuKernels make_cpu_kernels(CpuIsa isa) {
  CpuKernels k;
  register_generic_kernels(k);
  if (isa == CpuIsa::kAvx2 || isa == CpuIsa::kAvx512 || isa == CpuIsa::kAmx) {
    register_avx2_kernels(k);  // AVX-512/AMX tiers build on AVX2 until they have their own kernels
    // AVX-VNNI decode kernel (DD-080) where the CPU has it; opt-in with
    // DYNACORE_VNNI=1 until measured end to end.
    const char* v = std::getenv("DYNACORE_VNNI");
    if (cpu_info().features.avx_vnni && v != nullptr && v[0] == '1') register_avxvnni_kernels(k);
    // The 8-row int16 tiles (used only by the opt-in int16 prefill path) take
    // vpdpwssd where the CPU has AVX-VNNI; DYNACORE_INT16_PREFILL_VNNI=0 keeps
    // the AVX2 tiles (identical results).
    const char* iv = std::getenv("DYNACORE_INT16_PREFILL_VNNI");
    if (cpu_info().features.avx_vnni && !(iv != nullptr && iv[0] == '0')) register_avxvnni_int16_tiles(k);
    // Split-byte int16 tiles: available wherever the CPU has AVX-VNNI; the
    // matmul registry runs them only where its plan enables them.
    if (cpu_info().features.avx_vnni) register_avxvnni_int16_split(k);
  }
  if (isa == CpuIsa::kNeon) {
    register_neon_kernels(k);
    // int8 activation kernels (DD-053) where the CPU has the dot-product
    // instructions (runtime check: cpu_info, not the compiler).
    if (cpu_info().features.arm_dotprod) register_neon_dot_kernels(k);
  }
  return k;
}

}  // namespace dynacore
