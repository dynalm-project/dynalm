// LFM3 (GGUF arch "lfm3", Liquid AI): a hybrid of short convolution layers
// (ShortConvConfig: attention.head_count_kv[l] == 0) and grouped-query
// attention layers with per-head Q/K RMSNorm and a per-head sigmoid output
// gate (attn_gate). Some attention layers use a sliding window with their
// own RoPE base (rope.freq_base_swa); rope_freqs factors apply to the full
// attention layers only. Every block has sandwich norms (post_attention_norm,
// post_ffw_norm) when the file has them, and a SwiGLU FFN. As llama.cpp
// b13759 runs it (src/models/lfm3.cpp, lfm-base.cpp).
#include <array>
#include <string>

#include "model/architectures.h"
#include "common/core.h"

namespace dynalm {
namespace {

class Lfm3Architecture final : public ModelArchitecture {
 public:
  std::string_view name() const override { return "LFM3"; }
  std::span<const std::string_view> ids() const override {
    static constexpr std::array<std::string_view, 1> kIds = {"lfm3"};
    return kIds;
  }

  Status configure(ModelConfig& c, const TensorRegistry& w) const override {
    if (!c.shortconv.enabled()) return Unsupported("lfm3 without per-layer attention.head_count_kv");
    if (c.sliding_window <= 0 || c.sliding_layers.empty()) return Unsupported("lfm3 without sliding window layers");
    if (!c.causal_attention) return Unsupported("lfm3 with attention.causal = false (the non-causal decision mode)");
    c.norm = NormType::kRmsNorm;
    c.activation = Activation::kSilu;
    c.mlp = MlpType::kGated;
    c.rope.style = RopeStyle::kHalfSplit;  // llama.cpp LLAMA_ROPE_TYPE_NEOX
    c.attn_qk_norm = true;
    c.attn_head_gate = true;
    c.rope_freqs_global_only = true;
    c.post_attn_norm = w.has(TensorRole::kPostAttnNorm, 0);
    c.post_ffn_norm = c.post_attn_norm;
    c.tied_embeddings = !w.has(TensorRole::kOutput);
    return Status::Ok();
  }

  Status validate(const ModelConfig& c, const TensorRegistry& w) const override {
    const int64_t H = c.hidden_size, nh = c.num_heads, hd = c.head_dim, K = c.shortconv.l_cache;
    auto need = [&](TensorRole r, int l, std::initializer_list<int64_t> shape) -> Status {
      const Tensor* t = w.find(r, l);
      if (t == nullptr) return NotFound("lfm3 layer " + std::to_string(l) + ": missing " + std::string(tensor_role_name(r)));
      const TensorShape want(shape);
      if (!(t->shape() == want)) {
        return Corrupt("lfm3 layer " + std::to_string(l) + ": " + std::string(tensor_role_name(r)) + " has shape " +
                       t->shape().to_string() + ", expected " + want.to_string());
      }
      return Status::Ok();
    };
    if (!w.has(TensorRole::kTokenEmbedding)) return NotFound("missing token_embedding");
    if (c.head_dim != c.head_dim_v) return Corrupt("lfm3: key_length != value_length");
    for (int l = 0; l < c.num_layers; ++l) {
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnNorm, l, {H}));
      if (c.shortconv.on(l)) {
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmIn, l, {3 * H, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmConv1d, l, {H, K}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmOut, l, {H, H}));
      } else {
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQ, l, {nh * hd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnK, l, {c.num_kv_heads * hd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnV, l, {c.num_kv_heads * hd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnOutput, l, {H, nh * hd}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQNorm, l, {hd}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnKNorm, l, {hd}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnGate, l, {nh, H}));
      }
      if (c.post_attn_norm) {
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kPostAttnNorm, l, {H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kPostFfnNorm, l, {H}));
      }
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnNorm, l, {H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnGate, l, {c.intermediate_size, H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnUp, l, {c.intermediate_size, H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnDown, l, {H, c.intermediate_size}));
    }
    return Status::Ok();
  }
};

}  // namespace

const ModelArchitecture& lfm3_architecture() {
  static const Lfm3Architecture a;
  return a;
}

}  // namespace dynalm
