// Qwen4 experimental (GGUF arch "qwen4exp", Qwen4-35B-A3B): the Qwen3-Next
// layer stack (Gated DeltaNet on three of every four layers, gated full
// attention with per-head Q/K norm and partial NeoX RoPE, a mixture of experts
// with a sigmoid-gated shared expert) with hyper-connections in place of the
// pre-norms and the plain residual (HyperConnConfig), and a DeltaNet that
// differs from Qwen3-Next's (DeltaNetConfig: tiled heads, beta|alpha halves,
// sigmoid gate), and per-layer n-gram embeddings (PleConfig: PLE / engram)
// before one recurrent layer. As llama.cpp's converter writes it: the mixer
// and PLE gammas already include the +1, and pairs of projections may be
// merged into one weight.
//
// The full-attention layers run the sparse attention indexer (QsaConfig).
// The multi-token prediction layer is kept apart by the loader
// (LoadedModel::mtp_weights) and runs only as a speculative drafter
// (Transformer::enable_mtp, MtpDrafter).

#include <algorithm>
#include <array>
#include <string>

#include "logging/log.h"
#include "model/architectures.h"
#include "common/core.h"

namespace dynalm {
namespace {

class Qwen4ExpArchitecture final : public ModelArchitecture {
 public:
  std::string_view name() const override { return "Qwen4-exp"; }

  std::span<const std::string_view> ids() const override {
    static constexpr std::array<std::string_view, 1> kIds = {"qwen4exp"};
    return kIds;
  }

  Status configure(ModelConfig& c, const TensorRegistry& w) const override {
    if (!c.delta_net.enabled()) return Unsupported("qwen4exp without ssm.conv_kernel");
    if (c.moe.num_experts == 0) return Unsupported("qwen4exp without experts");
    if (!c.hyper.enabled()) return Unsupported("qwen4exp without hyper_connection.count");
    for (int32_t l : c.ple.layers) {
      // The PLE conv history lives in the recurrent state, as in llama.cpp.
      if (!c.delta_net.is_recurrent(l)) return Corrupt("qwen4exp: PLE layer " + std::to_string(l) + " is not recurrent");
    }
    if (!c.ple.enabled()) {
      for (int l = 0; l < c.num_layers; ++l) {
        if (w.has(TensorRole::kPleKey, l)) return Corrupt("qwen4exp: PLE tensors without ple.layers");
      }
    }
    c.norm = NormType::kRmsNorm;
    c.activation = Activation::kSilu;
    c.mlp = MlpType::kGated;
    c.rope.style = RopeStyle::kHalfSplit;  // text positions: interleaved M-RoPE == NeoX (checked by the loader)
    c.attn_qk_norm = true;
    c.attn_output_gate = true;
    c.moe.normalize_topk = true;
    c.tied_embeddings = !w.has(TensorRole::kOutput);
    for (int l = 0; l < c.num_layers; ++l) {
      if (c.qsa.on(l) && c.delta_net.is_recurrent(l)) {
        return Corrupt("qwen4exp: compress_ratios marks recurrent layer " + std::to_string(l));
      }
    }
    return Status::Ok();
  }

  Status validate(const ModelConfig& c, const TensorRegistry& w) const override {
    const DeltaNetConfig& d = c.delta_net;
    const int64_t H = c.hidden_size, nh = c.num_heads, hd = c.head_dim, vd = d.value_dim(), cc = d.conv_channels();
    const int64_t S = c.hyper.streams, D = S * H, r = c.hyper.low_rank;
    auto need = [&](TensorRole role, int l, std::initializer_list<int64_t> shape) -> Status {
      const std::string where = l >= 0 ? "qwen4exp layer " + std::to_string(l) : std::string("qwen4exp");
      const Tensor* t = w.find(role, l);
      if (t == nullptr) return NotFound(where + ": missing " + std::string(tensor_role_name(role)));
      const TensorShape want(shape);
      if (!(t->shape() == want)) {
        return Corrupt(where + ": " + std::string(tensor_role_name(role)) + " has shape " + t->shape().to_string() +
                       ", expected " + want.to_string());
      }
      return Status::Ok();
    };
    // A mixer: gammas, up, and the merged down|inject weight or the separate ones.
    auto mixer = [&](TensorRole norm, TensorRole down, TensorRole up, TensorRole inject, TensorRole merged,
                     int l) -> Status {
      ENGINE_RETURN_IF_ERROR(need(norm, l, {D}));
      ENGINE_RETURN_IF_ERROR(need(up, l, {D, r}));
      if (merged != TensorRole::kCount && w.has(merged, l)) return need(merged, l, {r + S, D});
      ENGINE_RETURN_IF_ERROR(need(down, l, {r, D}));
      return inject == TensorRole::kCount ? Status::Ok() : need(inject, l, {S, D});
    };
    if (!w.has(TensorRole::kTokenEmbedding)) return NotFound("missing token_embedding");
    if (c.head_dim != c.head_dim_v) return Corrupt("qwen4exp: key_length != value_length");
    ENGINE_RETURN_IF_ERROR(mixer(TensorRole::kHcHeadNorm, TensorRole::kHcHeadDown, TensorRole::kHcHeadUp,
                                 TensorRole::kCount, TensorRole::kCount, -1));
    if (c.ple.enabled()) {
      const PleConfig& p = c.ple;
      const int64_t pw = static_cast<int64_t>(p.num_heads()) * p.head_dim;
      const Tensor* t = w.find(TensorRole::kPerLayerTokenEmbd);
      if (t == nullptr) return NotFound("qwen4exp: missing per_layer_token_embd (the PLE / engram table)");
      int64_t rows = 0;
      for (int32_t h = 0; h < p.num_heads(); ++h) {
        rows = std::max(rows, p.head_offsets[static_cast<size_t>(h)] + p.head_vocab_sizes[static_cast<size_t>(h)]);
      }
      if (t->shape().rank() != 2 || t->shape()[1] != p.head_dim || t->shape()[0] < rows) {
        return Corrupt("qwen4exp: per_layer_token_embd has shape " + t->shape().to_string() + ", expected at least " +
                       std::to_string(rows) + " rows of " + std::to_string(p.head_dim));
      }
      for (int32_t l : p.layers) {
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kPleKey, l, {D, pw}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kPleValue, l, {H, pw}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kPleNormKey, l, {D}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kPleNormQuery, l, {D}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kPleNormConv, l, {D}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kPleConv1d, l, {D, p.conv_kernel}));
      }
    }
    for (int l = 0; l < c.num_layers; ++l) {
      ENGINE_RETURN_IF_ERROR(mixer(TensorRole::kHcAttnNorm, TensorRole::kHcAttnDown, TensorRole::kHcAttnUp,
                                   TensorRole::kHcAttnInject, TensorRole::kHcAttnDownInject, l));
      ENGINE_RETURN_IF_ERROR(mixer(TensorRole::kHcFfnNorm, TensorRole::kHcFfnDown, TensorRole::kHcFfnUp,
                                   TensorRole::kHcFfnInject, TensorRole::kHcFfnDownInject, l));
      if (d.is_recurrent(l)) {
        if (w.has(TensorRole::kAttnQkvGate, l)) {
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQkvGate, l, {cc + vd, H}));
        } else {
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQkv, l, {cc, H}));
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnGate, l, {vd, H}));
        }
        if (w.has(TensorRole::kSsmBetaAlphaCat, l)) {
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmBetaAlphaCat, l, {2 * d.v_heads, H}));
        } else {
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmBeta, l, {d.v_heads, H}));
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmAlpha, l, {d.v_heads, H}));
        }
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmConv1d, l, {cc, d.conv_kernel}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmDtBias, l, {d.v_heads}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmA, l, {d.v_heads}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmNorm, l, {d.head_dim}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kSsmOut, l, {H, vd}));
      } else {
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQ, l, {2 * nh * hd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnK, l, {c.num_kv_heads * hd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnV, l, {c.num_kv_heads * hd, H}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnOutput, l, {H, nh * hd}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnQNorm, l, {hd}));
        ENGINE_RETURN_IF_ERROR(need(TensorRole::kAttnKNorm, l, {hd}));
        if (c.qsa.on(l)) {
          const int64_t ih = c.qsa.heads, id = c.qsa.head_dim;
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kIdxQProj, l, {ih * id, H}));
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kIdxKProj, l, {id, H}));
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kIdxQNorm, l, {id}));
          ENGINE_RETURN_IF_ERROR(need(TensorRole::kIdxKNorm, l, {id}));
          if (c.rope.dim > id) return Corrupt("qwen4exp: the indexer head is smaller than the rotary dimensions");
        }
      }
      const int64_t ne = c.moe.num_experts, fe = c.moe.expert_intermediate_size;
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnRouter, l, {ne, H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnGateExperts, l, {ne, fe, H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnUpExperts, l, {ne, fe, H}));
      ENGINE_RETURN_IF_ERROR(need(TensorRole::kFfnDownExperts, l, {ne, H, fe}));
      if (w.has(TensorRole::kFfnUpShared, l)) {
        const int64_t fs = c.moe.shared_intermediate_size;
        if (fs <= 0) return Corrupt("qwen4exp: shared expert without expert_shared_feed_forward_length");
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

const ModelArchitecture& qwen4exp_architecture() {
  static const Qwen4ExpArchitecture a;
  return a;
}

}  // namespace dynalm
