// NemoChonk (GGUF arch "nemochonk", Mistral 5 Nano Preview 95B-A7B), as
// llama.cpp's graph (src/models/nemochonk.cpp, b13759): three residual
// streams with static hyper-connections (NemoChonkConfig), a gated delta
// product on 32 of the 40 layers (DeltaNetConfig::householder), NoPE
// multi-query attention with a lightning indexer on the others, and after
// each mixer a clamped squared-ReLU FFN, a latent mixture of experts or
// nothing. Not run: the multi-token prediction layer (a separate file) and
// the vision encoder.

#include <array>
#include <string>

#include "model/architectures.h"
#include "common/core.h"

namespace dynalm {
namespace {

class NemoChonkArchitecture final : public ModelArchitecture {
 public:
  std::string_view name() const override { return "NemoChonk"; }

  std::span<const std::string_view> ids() const override {
    static constexpr std::array<std::string_view, 1> kIds = {"nemochonk"};
    return kIds;
  }

  Status configure(ModelConfig& c, const TensorRegistry& w) const override {
    if (!c.nemochonk.enabled() || !c.delta_net.enabled()) return Unsupported("nemochonk: missing hyper-connections or ssm.*");
    if (c.moe.num_experts == 0) return Unsupported("nemochonk without experts");
    c.norm = NormType::kRmsNorm;
    c.mlp = MlpType::kPlain;
    c.rope.style = RopeStyle::kNone;  // NoPE attention
    c.tied_embeddings = !w.has(TensorRole::kOutput);
    if (c.tied_embeddings) return Corrupt("nemochonk: missing output.weight");
    return Status::Ok();
  }

  Status validate(const ModelConfig& c, const TensorRegistry& w) const override {
    const DeltaNetConfig& d = c.delta_net;
    const NemoChonkConfig& n = c.nemochonk;
    const int64_t H = c.hidden_size, S = n.streams, nh = c.num_heads, hd = c.head_dim;
    const int64_t kd = d.key_dim(), vd = d.value_dim(), r = d.householder;
    auto need = [&](TensorRole role, int l, std::initializer_list<int64_t> shape) -> Status {
      const std::string where = l >= 0 ? "nemochonk layer " + std::to_string(l) : std::string("nemochonk");
      const Tensor* t = w.find(role, l);
      if (t == nullptr) return NotFound(where + ": missing " + std::string(tensor_role_name(role)));
      const TensorShape want(shape);
      if (!(t->shape() == want)) {
        return Corrupt(where + ": " + std::string(tensor_role_name(role)) + " has shape " + t->shape().to_string() +
                       ", expected " + want.to_string());
      }
      return Status::Ok();
    };
    if (c.head_dim != c.head_dim_v) return Corrupt("nemochonk: key_length != value_length");
    ENGINE_RETURN_IF_ERROR(need(TensorRole::kTokenEmbedding, -1, {c.vocab_size, H}));
    ENGINE_RETURN_IF_ERROR(need(TensorRole::kOutput, -1, {c.vocab_size, H}));
    ENGINE_RETURN_IF_ERROR(need(TensorRole::kOutputNorm, -1, {H}));
    ENGINE_RETURN_IF_ERROR(need(TensorRole::kHcHeadRead, -1, {S}));
    for (int l = 0; l < c.num_layers; ++l) {
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnNorm, l, {H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kHcAttnRead, l, {S}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kHcAttnWrite, l, {S}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kHcAttnMix, l, {S, S}));
      if (d.is_recurrent(l)) {
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQ, l, {kd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnK, l, {kd * r, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnV, l, {vd * r, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnGate, l, {vd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnOutput, l, {H, vd}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmConv1d, l, {d.conv_channels(), d.conv_kernel}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmAlpha, l, {d.v_heads, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmBeta, l, {d.v_heads * r, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmA, l, {d.v_heads}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmDtBias, l, {d.v_heads}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmNorm, l, {vd}));
      } else {
        const int64_t ih = n.idx_heads, id = n.idx_dim;
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQ, l, {nh * hd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnK, l, {hd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnV, l, {hd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnOutput, l, {H, nh * hd}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kIdxQProj, l, {ih * id, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kIdxKProj, l, {id, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kIdxProj, l, {ih, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kIdxQNorm, l, {H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kIdxQNormBias, l, {H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kIdxKNorm, l, {id}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kIdxKNormBias, l, {id}));
      }
      if (!n.has_ffn(l)) continue;
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnNorm, l, {H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kHcFfnRead, l, {S}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kHcFfnWrite, l, {S}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kHcFfnMix, l, {S, S}));
      if (!n.is_moe(l)) {
        const int64_t f = n.ffn[static_cast<size_t>(l)];
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnUp, l, {f, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnDown, l, {H, f}));
        continue;
      }
      const int64_t ne = c.moe.num_experts, f = n.ffn_exp[static_cast<size_t>(l)], L = n.latent;
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kHcMoeRead, l, {S}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnPreExpNorm, l, {H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnRouter, l, {ne, H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnExpertBias, l, {ne}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnLatentDown, l, {L, H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnLatentUp, l, {H, L}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnRoutedNorm, l, {L}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnUpExperts, l, {ne, f, L}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnDownExperts, l, {ne, L, f}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnUpShared, l, {f, H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnDownShared, l, {H, f}));
    }
    return Status::Ok();
  }
};

}  // namespace

const ModelArchitecture& nemochonk_architecture() {
  static const NemoChonkArchitecture a;
  return a;
}

}  // namespace dynalm
