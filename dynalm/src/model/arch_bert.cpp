// BERT / Nomic-BERT embedding family (`nomic-bert`, `bert`).
//
// Post-LayerNorm bidirectional encoder with optional token-type embeddings,
// learned position embeddings (`bert`), embedding LayerNorm, fused or separate
// Q/K/V, optional RoPE (`nomic-bert` NEOX half-split), and SwiGLU or plain
// GELU FFN.

#include <array>
#include <cmath>
#include <optional>
#include <string>

#include "model/architectures.h"
#include "common/core.h"

namespace dynalm {
namespace {

Status expect_shape(const TensorRegistry& w, TensorRole role, int layer, const TensorShape& want,
                    bool required = true) {
  const Tensor* t = w.find(role, layer);
  if (!t) {
    if (!required) return Status::Ok();
    const std::string where = layer >= 0 ? " in layer " + std::to_string(layer) : "";
    return NotFound("missing weight " + std::string(tensor_role_name(role)) + where);
  }
  if (!(t->shape() == want)) {
    const std::string where = layer >= 0 ? " (layer " + std::to_string(layer) + ")" : "";
    return InvalidArgument("weight " + std::string(tensor_role_name(role)) + where + " has shape " +
                           t->shape().to_string() + ", expected " + want.to_string());
  }
  return Status::Ok();
}

class BertArchitecture final : public ModelArchitecture {
 public:
  std::string_view name() const override { return "Bert"; }

  std::span<const std::string_view> ids() const override {
    static constexpr std::array<std::string_view, 2> kIds = {"nomic-bert", "bert"};
    return kIds;
  }

  Status configure(ModelConfig& c, const TensorRegistry& w) const override {
    const bool nomic = c.architecture == "nomic-bert";
    c.norm = NormType::kLayerNorm;
    c.activation = nomic ? Activation::kSilu : Activation::kGelu;
    c.mlp = nomic ? MlpType::kGated : MlpType::kPlain;
    c.rope.style = nomic ? RopeStyle::kHalfSplit : RopeStyle::kNone;
    c.attn_scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    c.attn_qkv_bias = w.has(TensorRole::kAttnQkvBias, 0) || w.has(TensorRole::kAttnQBias, 0);
    c.attn_output_bias = w.has(TensorRole::kAttnOutputBias, 0);
    c.causal_attention = false;
    if (c.pooling == PoolingType::kNone) c.pooling = nomic ? PoolingType::kMean : PoolingType::kCls;
    c.tied_embeddings = true;
    c.post_norm = true;
    c.token_embd_norm = w.has(TensorRole::kTokenEmbdNorm);
    return Status::Ok();
  }

  // XLM-RoBERTa conversions (bge-m3) store the single token-type row as [hidden]: make it [1, hidden].
  Status prepare_weights(const ModelConfig& c, TensorRegistry& w) const override {
    const Tensor* tt = w.find(TensorRole::kTokenTypes);
    if (tt == nullptr || tt->shape().rank() != 1 || tt->shape()[0] != c.hidden_size) return Status::Ok();
    std::optional<Tensor> t = w.take(TensorRole::kTokenTypes);
    ENGINE_ASSIGN_OR_RETURN(Tensor r, t->reshape(TensorShape{1, c.hidden_size}));
    return w.add(TensorRole::kTokenTypes, -1, std::move(r));
  }

  Status validate(const ModelConfig& c, const TensorRegistry& w) const override {
    ENGINE_RETURN_IF_ERROR(c.validate());
    const int64_t d = c.hidden_size;
    const int64_t q_dim = static_cast<int64_t>(c.num_heads) * c.head_dim;
    const int64_t k_dim = static_cast<int64_t>(c.num_kv_heads) * c.head_dim;
    const int64_t v_dim = static_cast<int64_t>(c.num_kv_heads) * c.head_dim_v;
    const int64_t o_dim = static_cast<int64_t>(c.num_heads) * c.head_dim_v;
    const int64_t ff = c.intermediate_size;

    ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kTokenEmbedding, -1, {c.vocab_size, d}));
    if (const Tensor* tt = w.find(TensorRole::kTokenTypes); tt != nullptr) {
      if (tt->shape().rank() != 2 || tt->shape()[1] != d) {
        return InvalidArgument("weight token_types has shape " + tt->shape().to_string() +
                               ", expected [types, " + std::to_string(d) + "]");
      }
    }
    if (const Tensor* pe = w.find(TensorRole::kPositionEmbedding); pe != nullptr) {
      if (pe->shape().rank() != 2 || pe->shape()[1] != d) {
        return InvalidArgument("weight position_embedding has shape " + pe->shape().to_string() +
                               ", expected [ctx, " + std::to_string(d) + "]");
      }
      // Inputs are capped at context_length and each position reads its own row.
      if (pe->shape()[0] < c.context_length) {
        return InvalidArgument("weight position_embedding has " + std::to_string(pe->shape()[0]) +
                               " rows, fewer than context_length " +
                               std::to_string(c.context_length));
      }
    }
    if (c.token_embd_norm) {
      ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kTokenEmbdNorm, -1, {d}));
      ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kTokenEmbdNormBias, -1, {d}, false));
    }

    for (int l = 0; l < c.num_layers; ++l) {
      if (w.has(TensorRole::kAttnQkv, l)) {
        ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kAttnQkv, l, {q_dim + k_dim + v_dim, d}));
        ENGINE_RETURN_IF_ERROR(
            expect_shape(w, TensorRole::kAttnQkvBias, l, {q_dim + k_dim + v_dim}, c.attn_qkv_bias));
      } else {
        ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kAttnQ, l, {q_dim, d}));
        ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kAttnK, l, {k_dim, d}));
        ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kAttnV, l, {v_dim, d}));
        if (c.attn_qkv_bias) {
          ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kAttnQBias, l, {q_dim}));
          ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kAttnKBias, l, {k_dim}));
          ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kAttnVBias, l, {v_dim}));
        }
      }
      ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kAttnOutput, l, {d, o_dim}));
      ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kAttnOutputBias, l, {d}, c.attn_output_bias));
      ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kAttnOutputNorm, l, {d}));
      ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kAttnOutputNormBias, l, {d}, false));
      if (c.mlp == MlpType::kGated) {
        ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kFfnGate, l, {ff, d}));
      }
      ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kFfnUp, l, {ff, d}));
      ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kFfnUpBias, l, {ff}, false));
      ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kFfnDown, l, {d, ff}));
      ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kFfnDownBias, l, {d}, false));
      ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kLayerOutputNorm, l, {d}));
      ENGINE_RETURN_IF_ERROR(expect_shape(w, TensorRole::kLayerOutputNormBias, l, {d}, false));
    }
    return Status::Ok();
  }
};

}  // namespace

const ModelArchitecture& bert_architecture() {
  static const BertArchitecture a;
  return a;
}

}  // namespace dynalm
