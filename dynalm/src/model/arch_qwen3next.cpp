// Qwen3-Next (GGUF arch "qwen3next"): a hybrid of Gated DeltaNet linear
// attention (DeltaNetConfig; three of every four layers) and full attention
// whose Q projection also gives a per-head output gate, each followed by a
// mixture of experts with a sigmoid-gated shared expert. As llama.cpp's
// converter writes it: norm weights already include Qwen3-Next's +1, and the
// pre-FFN norm is stored as post_attention_norm.

#include <array>
#include <string>

#include "model/architectures.h"
#include "common/core.h"

namespace dynalm {
namespace {

class Qwen3NextArchitecture final : public ModelArchitecture {
 public:
  std::string_view name() const override { return "Qwen3-Next"; }

  std::span<const std::string_view> ids() const override {
    static constexpr std::array<std::string_view, 1> kIds = {"qwen3next"};
    return kIds;
  }

  Status configure(ModelConfig& c, const TensorRegistry& w) const override {
    if (!c.delta_net.enabled()) return Unsupported("qwen3next without ssm.conv_kernel");
    if (c.moe.num_experts == 0) return Unsupported("qwen3next without experts");
    c.norm = NormType::kRmsNorm;
    c.activation = Activation::kSilu;
    c.mlp = MlpType::kGated;
    c.rope.style = RopeStyle::kHalfSplit;  // llama.cpp LLAMA_ROPE_TYPE_NEOX
    c.attn_qk_norm = true;
    c.attn_output_gate = true;
    c.moe.normalize_topk = true;
    c.tied_embeddings = !w.has(TensorRole::kOutput);
    return Status::Ok();
  }

  // The pre-FFN norm is named post_attention_norm in these files.
  Status prepare_weights(const ModelConfig& c, TensorRegistry& w) const override {
    for (int l = 0; l < c.num_layers; ++l) {
      if (w.has(TensorRole::kFfnNorm, l)) continue;
      std::optional<Tensor> t = w.take(TensorRole::kPostAttnNorm, l);
      if (!t) return NotFound("qwen3next layer " + std::to_string(l) + ": no post_attention_norm");
      ENGINE_RETURN_IF_ERROR(w.add(TensorRole::kFfnNorm, l, std::move(*t)));
    }
    return Status::Ok();
  }

  Status validate(const ModelConfig& c, const TensorRegistry& w) const override {
    const DeltaNetConfig& d = c.delta_net;
    const int64_t H = c.hidden_size, nh = c.num_heads, hd = c.head_dim, kd = d.key_dim(), vd = d.value_dim();
    auto need = [&](TensorRole r, int l, std::initializer_list<int64_t> shape) -> Status {
      const Tensor* t = w.find(r, l);
      if (t == nullptr) {
        return NotFound("qwen3next layer " + std::to_string(l) + ": missing " + std::string(tensor_role_name(r)));
      }
      const TensorShape want(shape);
      if (!(t->shape() == want)) {
        return Corrupt("qwen3next layer " + std::to_string(l) + ": " + std::string(tensor_role_name(r)) + " has shape " +
                       t->shape().to_string() + ", expected " + want.to_string());
      }
      return Status::Ok();
    };
    if (!w.has(TensorRole::kTokenEmbedding)) return NotFound("missing token_embedding");
    if (c.head_dim != c.head_dim_v) return Corrupt("qwen3next: key_length != value_length");
    for (int l = 0; l < c.num_layers; ++l) {
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnNorm, l, {H}));
      if (d.is_recurrent(l)) {
        if (w.has(TensorRole::kSsmIn, l)) {
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmIn, l, {2 * kd + 2 * vd, H}));
        } else {
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQkv, l, {2 * kd + vd, H}));
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnGate, l, {vd, H}));
        }
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmConv1d, l, {d.conv_channels(), d.conv_kernel}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmDtBias, l, {d.v_heads}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmA, l, {d.v_heads}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmBetaAlpha, l, {2 * d.v_heads, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmNorm, l, {d.head_dim}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmOut, l, {H, vd}));
      } else {
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQ, l, {2 * nh * hd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnK, l, {c.num_kv_heads * hd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnV, l, {c.num_kv_heads * hd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnOutput, l, {H, nh * hd}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQNorm, l, {hd}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnKNorm, l, {hd}));
      }
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnNorm, l, {H}));
      const int64_t ne = c.moe.num_experts, fe = c.moe.expert_intermediate_size;
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnRouter, l, {ne, H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnGateExperts, l, {ne, fe, H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnUpExperts, l, {ne, fe, H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnDownExperts, l, {ne, H, fe}));
      if (w.has(TensorRole::kFfnUpShared, l)) {
        const int64_t fs = c.moe.shared_intermediate_size;
        if (fs <= 0) return Corrupt("qwen3next: shared expert without expert_shared_feed_forward_length");
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnGateShared, l, {fs, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnUpShared, l, {fs, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnDownShared, l, {H, fs}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnSharedRouter, l, {H}));
      }
    }
    return Status::Ok();
  }
};

}  // namespace

const ModelArchitecture& qwen3next_architecture() {
  static const Qwen3NextArchitecture a;
  return a;
}

}  // namespace dynalm
