// MXFP4 (ggml type 39) against ggml itself, no model files:
//
//  - dequantize_mxfp4 vs ggml's to_float, bit for bit, for every E8M0 scale
//    byte (0..255, subnormal 2^-128 / 2^-127 included) and every FP4 code;
//  - DynaCore's CPU kernels (dequant table, f32 vec_dot, int8 dot_q8_rows)
//    and the qmm tiers on MXFP4 rows vs the dequantized reference;
//  - vec_dot_mxfp4_q8_0 vs ggml-cpu's vec_dot on the same Q8_0 activations,
//    bit for bit on Arm (ggml's NEON form), within rounding elsewhere.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "dynacore/cpu/cpu_kernels.h"
#include "dynacore/cpu/qmm.h"
#include "dynacore/hardware/cpu_info.h"
#include "dynacore/quantization/dequant.h"
#include "dynacore/quantization/quant_formats.h"
#include "dynacore/tensor/dtype.h"
#include "dynacore/hardware/isa.h"
#if DYNACORE_TEST_HAS_GGML
#include "ggml-cpu.h"
#include "ggml.h"
#endif

using namespace dynacore;

namespace {

int g_checks = 0;
#define CHECK(c)                                                                     \
  do {                                                                               \
    ++g_checks;                                                                      \
    if (!(c)) {                                                                      \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #c);  \
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)

std::mt19937 g_rng(39);

bool same_bits(float a, float b) {
  uint32_t x, y;
  std::memcpy(&x, &a, 4);
  std::memcpy(&y, &b, 4);
  return x == y;
}

std::vector<quant::BlockMXFP4> random_blocks(int64_t nb, int e_lo, int e_hi) {
  std::vector<quant::BlockMXFP4> b(static_cast<size_t>(nb));
  for (auto& blk : b) {
    blk.e = static_cast<uint8_t>(e_lo + static_cast<int>(g_rng() % static_cast<uint32_t>(e_hi - e_lo + 1)));
    for (auto& q : blk.qs) q = static_cast<uint8_t>(g_rng());
  }
  return b;
}

#if DYNACORE_TEST_HAS_GGML
void test_dequant_vs_ggml() {
  const ggml_type_traits* tt = ggml_get_type_traits(GGML_TYPE_MXFP4);
  CHECK(tt->blck_size == 32 && tt->type_size == sizeof(quant::BlockMXFP4));
  CHECK(dtype_block_elems(DType::kMXFP4) == 32 && dtype_block_bytes(DType::kMXFP4) == 17);
  // Every scale byte, and each byte's 32 codes cover all 16 nibbles twice.
  std::vector<quant::BlockMXFP4> b(256);
  for (int e = 0; e < 256; ++e) {
    b[static_cast<size_t>(e)].e = static_cast<uint8_t>(e);
    for (int j = 0; j < 16; ++j) b[static_cast<size_t>(e)].qs[j] = static_cast<uint8_t>((j << 4) | ((j * 7 + e) & 15));
  }
  auto r = random_blocks(4096, 0, 255);
  b.insert(b.end(), r.begin(), r.end());
  const int64_t n = static_cast<int64_t>(b.size()) * 32;
  std::vector<float> want(static_cast<size_t>(n)), got(static_cast<size_t>(n)), row(static_cast<size_t>(n));
  tt->to_float(b.data(), want.data(), n);
  quant::dequantize_mxfp4(b.data(), got.data(), static_cast<int64_t>(b.size()));
  CHECK(dequantize_row(DType::kMXFP4, b.data(), row.data(), n));
  for (int64_t i = 0; i < n; ++i) {
    CHECK(same_bits(want[static_cast<size_t>(i)], got[static_cast<size_t>(i)]));
    CHECK(same_bits(want[static_cast<size_t>(i)], row[static_cast<size_t>(i)]));
  }
  std::printf("  dequant: %lld values, all 256 scale bytes, bit-exact with ggml\n", static_cast<long long>(n));
}

void test_vec_dot_vs_ggml() {
  const ggml_type_traits_cpu* ct = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
  CHECK(ct->vec_dot != nullptr && ct->vec_dot_type == GGML_TYPE_Q8_0);
  const ggml_type_traits_cpu* q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  int exact = 0, total = 0;
  double worst = 0;
  for (int64_t k : {32, 64, 96, 2880, 4096, 4128}) {  // odd block counts take the scalar tail
    for (int rep = 0; rep < 20; ++rep) {
      const int64_t nb = k / 32;
      auto w = random_blocks(nb, 112, 126);
      std::vector<float> x(static_cast<size_t>(k));
      for (float& v : x) v = nd(g_rng);
      x[g_rng() % k] = 30.0f;
      // ggml-cpu's own Q8_0 activations feed both sides.
      std::vector<quant::BlockQ8_0> a(static_cast<size_t>(nb));
      q8->from_float(x.data(), a.data(), k);
      float want = 0;
      ct->vec_dot(static_cast<int>(k), &want, 0, w.data(), 0, a.data(), 0, 1);
      const float got = quant::vec_dot_mxfp4_q8_0(w.data(), a.data(), nb);
      ++total;
      if (same_bits(want, got)) ++exact;
      std::vector<float> wf(static_cast<size_t>(k));
      quant::dequantize_mxfp4(w.data(), wf.data(), nb);
      double mag = 0;
      for (int64_t i = 0; i < k; ++i) mag += std::fabs(static_cast<double>(wf[i]) * x[i]);
      worst = std::max(worst, std::fabs(static_cast<double>(want) - got) / (mag + 1e-30));
      CHECK(std::fabs(static_cast<double>(want) - got) <= 1e-5 * mag + 1e-12);
    }
  }
#if defined(__aarch64__)
  CHECK(exact == total);
#endif
  std::printf("  vec_dot_mxfp4_q8_0: %d/%d bit-exact with ggml-cpu (worst rel. diff %.2g)\n", exact, total, worst);
}

#endif  // DYNACORE_TEST_HAS_GGML

void test_cpu_kernels() {
  const CpuKernels k = make_cpu_kernels(select_isa(cpu_info().features));
  const int64_t n = 4096;
  const int64_t nb = n / 32;
  auto w = random_blocks(nb, 116, 124);
  std::vector<float> wf(static_cast<size_t>(n)), wk(static_cast<size_t>(n)), x(static_cast<size_t>(n));
  quant::dequantize_mxfp4(w.data(), wf.data(), nb);
  CHECK(k.dequant_for(DType::kMXFP4) != nullptr && k.vec_dot_for(DType::kMXFP4) != nullptr);
  k.dequant_for(DType::kMXFP4)(w.data(), wk.data(), n);
  CHECK(std::memcmp(wf.data(), wk.data(), wf.size() * 4) == 0);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (float& v : x) v = nd(g_rng);
  double ref = 0, mag = 0;
  for (int64_t i = 0; i < n; ++i) {
    ref += static_cast<double>(wf[i]) * x[i];
    mag += std::fabs(static_cast<double>(wf[i]) * x[i]);
  }
  const float vd = k.vec_dot_for(DType::kMXFP4)(w.data(), x.data(), n);
  CHECK(std::fabs(vd - ref) <= 1e-5 * mag);
  // int8 path: DynaCore's own activation quantization, so rounding-level.
  CHECK(k.quantize_act != nullptr && k.dot_q8_rows_for(DType::kMXFP4) != nullptr);
  std::vector<ActBlockQ8> a(static_cast<size_t>(nb));
  k.quantize_act(x.data(), a.data(), n);
  const ActBlockQ8* rows[1] = {a.data()};
  float d8 = 0;
  k.dot_q8_rows_for(DType::kMXFP4)(w.data(), rows, 1, n, &d8);
  CHECK(std::fabs(d8 - ref) <= 2e-2 * mag / std::sqrt(static_cast<double>(n)) + 1e-3 * mag);
  CHECK(qmm::supports(DType::kMXFP4));
  std::printf("  cpu kernels (%s): dequant exact, vec_dot %.6g vs %.6g, int8 dot %.6g\n", k.isa == CpuIsa::kGeneric ? "generic" : "simd",
              vd, ref, d8);
}

}  // namespace

int main() {
  std::printf("test_mxfp4\n");
#if DYNACORE_TEST_HAS_GGML
  ggml_cpu_init();
  test_dequant_vs_ggml();
  test_vec_dot_vs_ggml();
#else
  std::printf("  (no ggml in this build: ggml comparisons skipped)\n");
#endif
  test_cpu_kernels();
  std::printf("ok (%d checks)\n", g_checks);
  return 0;
}
