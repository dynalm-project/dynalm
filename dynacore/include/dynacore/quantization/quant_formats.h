#pragma once

// GGML-compatible block quantization formats: block layouts and scalar
// reference dequantization.
//
// These are the correctness oracles for the whole quantization subsystem:
// optimized kernels (quantized dot products, SIMD, repacked layouts) are tested
// against them, and they are themselves tested against gguf-py's independent
// NumPy implementations (dynacore/tests/data/quant, tools/make_quant_fixtures.py).

#include <cstdint>
#include <cstring>

namespace dynacore::quant {

inline constexpr int kQK = 32;     // legacy block size
inline constexpr int kQK_K = 256;  // k-quant super-block size

#pragma pack(push, 1)
struct BlockQ4_0 { uint16_t d; uint8_t qs[kQK / 2]; };
struct BlockQ4_1 { uint16_t d, m; uint8_t qs[kQK / 2]; };
struct BlockQ5_0 { uint16_t d; uint8_t qh[4]; uint8_t qs[kQK / 2]; };
struct BlockQ5_1 { uint16_t d, m; uint8_t qh[4]; uint8_t qs[kQK / 2]; };
struct BlockQ8_0 { uint16_t d; int8_t qs[kQK]; };
struct BlockQ8_1 { uint16_t d, s; int8_t qs[kQK]; };
struct BlockQ2_K { uint8_t scales[kQK_K / 16]; uint8_t qs[kQK_K / 4]; uint16_t d, dmin; };
struct BlockQ3_K { uint8_t hmask[kQK_K / 8]; uint8_t qs[kQK_K / 4]; uint8_t scales[12]; uint16_t d; };
struct BlockQ4_K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[kQK_K / 2]; };
struct BlockQ5_K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[kQK_K / 8]; uint8_t qs[kQK_K / 2]; };
struct BlockQ6_K { uint8_t ql[kQK_K / 2]; uint8_t qh[kQK_K / 4]; int8_t scales[kQK_K / 16]; uint16_t d; };
struct BlockQ8_K { float d; int8_t qs[kQK_K]; int16_t bsums[kQK_K / 16]; };
struct BlockIQ4_NL { uint16_t d; uint8_t qs[kQK / 2]; };
struct BlockIQ4_XS { uint16_t d; uint16_t scales_h; uint8_t scales_l[kQK_K / 64]; uint8_t qs[kQK_K / 2]; };
struct BlockIQ2_XXS { uint16_t d; uint16_t qs[kQK_K / 8]; };
struct BlockIQ3_S { uint16_t d; uint8_t qs[kQK_K / 4]; uint8_t qh[kQK_K / 32]; uint8_t signs[kQK_K / 8]; uint8_t scales[kQK_K / 64]; };
struct BlockIQ1_S { uint16_t d; uint8_t qs[kQK_K / 8]; uint16_t qh[kQK_K / 32]; };
// qs: 64 grid indices (4 weights each), then per 32 weights one uint32 of
// 4 x 7 sign-pattern bits and a 4-bit scale.
struct BlockIQ3_XXS { uint16_t d; uint8_t qs[3 * kQK_K / 8]; };
struct BlockMXFP4 { uint8_t e; uint8_t qs[kQK / 2]; };  // e: E8M0 scale
// qs: 9-bit grid index and 7-bit sign pattern per 8 weights; two 4-bit scales per 32.
struct BlockIQ2_XS { uint16_t d; uint16_t qs[kQK_K / 8]; uint8_t scales[kQK_K / 32]; };
// qs: low 8 bits of the grid index per 8 weights, then 8 sign bits per 8 weights;
// qh: the top 2 index bits; two 4-bit scales per 32.
struct BlockIQ2_S {
  uint16_t d;
  uint8_t qs[kQK_K / 4];
  uint8_t qh[kQK_K / 32];
  uint8_t scales[kQK_K / 32];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18 && sizeof(BlockQ4_1) == 20 && sizeof(BlockQ5_0) == 22 &&
              sizeof(BlockQ5_1) == 24 && sizeof(BlockQ8_0) == 34 && sizeof(BlockQ8_1) == 36);
static_assert(sizeof(BlockQ2_K) == 84 && sizeof(BlockQ3_K) == 110 && sizeof(BlockQ4_K) == 144 &&
              sizeof(BlockQ5_K) == 176 && sizeof(BlockQ6_K) == 210 && sizeof(BlockQ8_K) == 292);
static_assert(sizeof(BlockIQ4_NL) == 18 && sizeof(BlockIQ4_XS) == 136);
static_assert(sizeof(BlockIQ2_XXS) == 66 && sizeof(BlockIQ3_S) == 110 && sizeof(BlockIQ1_S) == 50);
static_assert(sizeof(BlockIQ3_XXS) == 98);
static_assert(sizeof(BlockMXFP4) == 17);
static_assert(sizeof(BlockIQ2_XS) == 74 && sizeof(BlockIQ2_S) == 82);

// Dequantize `nb` consecutive blocks into `y` (nb * block_elems floats).
void dequantize_q4_0(const BlockQ4_0* x, float* y, int64_t nb);
void dequantize_q4_1(const BlockQ4_1* x, float* y, int64_t nb);
void dequantize_q5_0(const BlockQ5_0* x, float* y, int64_t nb);
void dequantize_q5_1(const BlockQ5_1* x, float* y, int64_t nb);
void dequantize_q8_0(const BlockQ8_0* x, float* y, int64_t nb);
// x[nb * 32] -> nb Q8_0 blocks: d = max|x| / 127, q = round(x / d) (GGML's rule).
void quantize_q8_0(const float* x, BlockQ8_0* y, int64_t nb);
void dequantize_q8_1(const BlockQ8_1* x, float* y, int64_t nb);
void dequantize_q2_K(const BlockQ2_K* x, float* y, int64_t nb);
void dequantize_q3_K(const BlockQ3_K* x, float* y, int64_t nb);
void dequantize_q4_K(const BlockQ4_K* x, float* y, int64_t nb);
void dequantize_q5_K(const BlockQ5_K* x, float* y, int64_t nb);
void dequantize_q6_K(const BlockQ6_K* x, float* y, int64_t nb);
void dequantize_q8_K(const BlockQ8_K* x, float* y, int64_t nb);
// IQ4 codes index this codebook (GGML kvalues_iq4nl).
inline constexpr int8_t kIQ4Values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
void dequantize_iq4_nl(const BlockIQ4_NL* x, float* y, int64_t nb);
void dequantize_iq4_xs(const BlockIQ4_XS* x, float* y, int64_t nb);
// Codebook formats, as GGML's dequantize_row_iq2_xxs / iq3_s / iq1_s.
void dequantize_iq2_xxs(const BlockIQ2_XXS* x, float* y, int64_t nb);
void dequantize_iq3_s(const BlockIQ3_S* x, float* y, int64_t nb);
void dequantize_iq1_s(const BlockIQ1_S* x, float* y, int64_t nb);
void dequantize_iq3_xxs(const BlockIQ3_XXS* x, float* y, int64_t nb);
void dequantize_iq2_xs(const BlockIQ2_XS* x, float* y, int64_t nb);
void dequantize_iq2_s(const BlockIQ2_S* x, float* y, int64_t nb);
// The codebooks the dequantizers above read (ggml's iq2xxs_grid, iq2xs_grid,
// iq2s_grid, iq1s_grid, ksigns_iq2xs), for kernels that decode the formats
// themselves (qmm). Each grid entry packs 8 weights, one per byte (unsigned
// magnitudes for the IQ2 grids, signed -1/0/1 for IQ1_S); ksigns maps a 7-bit
// sign index to the 8 sign bits (bit j set: weight j is negative).
const uint64_t* iq2xxs_grid();  // 256 entries
const uint64_t* iq2xs_grid();   // 512
const uint64_t* iq2s_grid();    // 1024
const uint64_t* iq1s_grid();    // 2048
const uint8_t* ksigns_iq2xs();  // 128

// MXFP4, as ggml's dequantize_row_mxfp4: the 16 E2M1 values doubled to
// integers (GGML kvalues_mxfp4), and the E8M0 scale halved to compensate
// (GGML_E8M0_TO_FP32_HALF), so y = kMXFP4Values[code] * e8m0_to_fp32_half(e).
inline constexpr int8_t kMXFP4Values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
// 2^(e - 128) as an fp32 bit pattern (subnormal for e < 2), exactly as ggml.
inline float e8m0_to_fp32_half(uint8_t e) {
  const uint32_t bits = e < 2 ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}
void dequantize_mxfp4(const BlockMXFP4* x, float* y, int64_t nb);
// Dot of nb MXFP4 blocks with nb Q8_0 blocks, as ggml-cpu's
// ggml_vec_dot_mxfp4_q8_0 computes it (same integer sums, same float
// expressions and order: the NEON pairwise form on Arm, the scalar form
// elsewhere), so the result matches ggml bit for bit on Arm.
float vec_dot_mxfp4_q8_0(const BlockMXFP4* x, const BlockQ8_0* y, int64_t nb);

// 6-bit scale/min unpacking shared by Q4_K and Q5_K (8 sub-blocks).
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
  }
}

}  // namespace dynacore::quant
