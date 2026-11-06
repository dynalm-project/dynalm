// DeepSeek-V2 / V3 (GGUF arch "deepseek2"; also Kimi-K2 and Moonlight, which
// use the same architecture): multi-head latent attention (MLA), a first few
// dense layers, then mixture-of-experts layers with shared experts. V2 gates
// with a softmax; V3 with sigmoid scores, a selection bias and a scale.
//
// Attention runs in the absorbed form (MlaConfig): the KV cache holds one
// latent row per token, and configure() sets the cache geometry to it.

#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "dynacore/quantization/dequant.h"
#include "dynacore/tensor/fp16.h"
#include "model/architectures.h"
#include "common/core.h"

namespace dynalm {
namespace {

class DeepSeekArchitecture final : public ModelArchitecture {
 public:
  std::string_view name() const override { return "DeepSeek"; }

  std::span<const std::string_view> ids() const override {
    static constexpr std::array<std::string_view, 1> kIds = {"deepseek2"};
    return kIds;
  }

  Status configure(ModelConfig& c, const TensorRegistry& w) const override {
    MlaConfig& a = c.mla;
    if (!a.enabled()) return Unsupported("deepseek2 without attention.kv_lora_rank");
    if (a.qk_rope_dim <= 0 || a.qk_rope_dim % 2 != 0 || a.qk_nope_dim <= 0 || a.v_head_dim <= 0) {
      return Corrupt("deepseek2: invalid MLA head dims");
    }
    c.norm = NormType::kRmsNorm;
    c.activation = Activation::kSilu;
    c.mlp = MlpType::kGated;
    c.rope.style = RopeStyle::kInterleaved;  // llama.cpp LLAMA_ROPE_TYPE_NORM
    c.rope.dim = a.qk_rope_dim;
    c.tied_embeddings = !w.has(TensorRole::kOutput);
    if (c.moe.num_experts > 0 && c.moe.shared_intermediate_size == 0) {
      c.moe.shared_intermediate_size = c.moe.expert_intermediate_size * std::max(1, c.moe.num_shared_experts);
    }

    // Attention scale and the YaRN magnitude, as llama.cpp computes them for
    // deepseek2: cos/sin end up unscaled (attn_factor cancels YaRN's
    // 1 + 0.1 ln s), and the scores are scaled by mscale^2 / sqrt(qk dims)
    // with mscale = 1 + 0.1 * yarn_log_mul * ln s.
    float mscale = 1.0f;
    if (c.rope.scaling == RopeScaling::kYarn && c.rope.scaling_factor > 1.0f) {
      const float ln_s = std::log(c.rope.scaling_factor);
      c.rope.attn_factor = 1.0f / (1.0f + 0.1f * ln_s);
      mscale = 1.0f + 0.1f * a.yarn_log_mul * ln_s;
    }
    c.attn_scale = mscale * mscale / std::sqrt(static_cast<float>(a.qk_nope_dim + a.qk_rope_dim));

    // The KV cache holds [RoPE key | latent] and the latent as V, for one
    // "KV head" that every query head attends to.
    c.num_kv_heads = 1;
    c.head_dim = a.qk_rope_dim + a.kv_lora_rank;
    c.head_dim_v = a.kv_lora_rank;
    return Status::Ok();
  }

  // Older GGUFs keep the K and V up-projections as one attn_kv_b; split it
  // into attn_k_b (transposed, F16: the absorbed Q multiplies it from the
  // other side) and attn_v_b (the V rows, bytes unchanged).
  Status prepare_weights(const ModelConfig& c, TensorRegistry& w) const override {
    const MlaConfig& a = c.mla;
    const int64_t nh = c.num_heads, nope = a.qk_nope_dim, vd = a.v_head_dim, lr = a.kv_lora_rank;
    for (int l = 0; l < c.num_layers; ++l) {
      if (w.has(TensorRole::kAttnKB, l) && w.has(TensorRole::kAttnVB, l)) continue;
      std::optional<Tensor> kvb = w.take(TensorRole::kAttnKvB, l);
      if (!kvb) return NotFound("deepseek2 layer " + std::to_string(l) + ": no attn_kv_b or attn_k_b / attn_v_b");
      if (kvb->shape().rank() != 2 || kvb->shape()[0] != nh * (nope + vd) || kvb->shape()[1] != lr) {
        return Corrupt("deepseek2 layer " + std::to_string(l) + ": attn_kv_b shape");
      }
      const DType t = kvb->dtype();
      const int64_t row_bytes = dtype_row_bytes(t, lr);
      const auto* src = static_cast<const std::byte*>(kvb->data());
      std::vector<float> row(static_cast<size_t>(lr));
      ENGINE_ASSIGN_OR_RETURN(Tensor kb, Tensor::empty(DType::kF16, {nh, lr, nope}));
      ENGINE_ASSIGN_OR_RETURN(Tensor vb, Tensor::empty(t, {nh, vd, lr}));
      auto* kd = kb.data_as<uint16_t>();
      auto* vdst = static_cast<std::byte*>(vb.data());
      for (int64_t h = 0; h < nh; ++h) {
        const std::byte* head = src + h * (nope + vd) * row_bytes;
        for (int64_t i = 0; i < nope; ++i) {
          if (!dequantize_row(t, head + i * row_bytes, row.data(), lr)) {
            return Unsupported("deepseek2: attn_kv_b type " + std::string(dtype_name(t)));
          }
          for (int64_t j = 0; j < lr; ++j) kd[(h * lr + j) * nope + i] = fp32_to_fp16(row[static_cast<size_t>(j)]);
        }
        std::memcpy(vdst + h * vd * row_bytes, head + nope * row_bytes, static_cast<size_t>(vd * row_bytes));
      }
      ENGINE_RETURN_IF_ERROR(w.add(TensorRole::kAttnKB, l, std::move(kb)));
      ENGINE_RETURN_IF_ERROR(w.add(TensorRole::kAttnVB, l, std::move(vb)));
    }
    return Status::Ok();
  }

  Status validate(const ModelConfig& c, const TensorRegistry& w) const override {
    const MlaConfig& a = c.mla;
    const int64_t nh = c.num_heads, H = c.hidden_size, qh = a.qk_nope_dim + a.qk_rope_dim;
    auto need = [&](TensorRole r, int l, std::initializer_list<int64_t> shape) -> Status {
      const Tensor* t = w.find(r, l);
      if (t == nullptr) {
        return NotFound("deepseek2 layer " + std::to_string(l) + ": missing " + std::string(tensor_role_name(r)));
      }
      const TensorShape want(shape);
      if (shape.size() > 0 && !(t->shape() == want)) {
        return Corrupt("deepseek2 layer " + std::to_string(l) + ": " + std::string(tensor_role_name(r)) + " has shape " +
                       t->shape().to_string() + ", expected " + want.to_string());
      }
      return Status::Ok();
    };
    if (!w.has(TensorRole::kTokenEmbedding)) return NotFound("missing token_embedding");
    for (int l = 0; l < c.num_layers; ++l) {
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnNorm, l, {H}));
      if (a.q_lora_rank > 0) {
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQA, l, {a.q_lora_rank, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQANorm, l, {a.q_lora_rank}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQB, l, {nh * qh, a.q_lora_rank}));
      } else {
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQ, l, {nh * qh, H}));
      }
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnKvA, l, {a.kv_lora_rank + a.qk_rope_dim, H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnKvANorm, l, {a.kv_lora_rank}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnKB, l, {nh, a.kv_lora_rank, a.qk_nope_dim}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnVB, l, {nh, a.v_head_dim, a.kv_lora_rank}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnOutput, l, {H, nh * a.v_head_dim}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnNorm, l, {H}));
      if (l < c.moe.dense_layers || c.moe.num_experts == 0) {
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnGate, l, {c.intermediate_size, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnUp, l, {c.intermediate_size, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnDown, l, {H, c.intermediate_size}));
      } else {
        const int64_t ne = c.moe.num_experts, fe = c.moe.expert_intermediate_size;
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnRouter, l, {ne, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnGateExperts, l, {ne, fe, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnUpExperts, l, {ne, fe, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnDownExperts, l, {ne, H, fe}));
        if (c.moe.sigmoid_gating) ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnExpertBias, l, {ne}));
        if (c.moe.num_shared_experts > 0) {
          const int64_t fs = c.moe.shared_intermediate_size;
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnGateShared, l, {fs, H}));
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnUpShared, l, {fs, H}));
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnDownShared, l, {H, fs}));
        }
      }
    }
    return Status::Ok();
  }
};

}  // namespace

const ModelArchitecture& deepseek_architecture() {
  static const DeepSeekArchitecture a;
  return a;
}

}  // namespace dynalm
