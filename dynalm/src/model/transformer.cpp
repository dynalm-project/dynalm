#include "model/transformer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>

#include "dynacore/base/timer.h"
#include "dynacore/memory/mapped_file.h"
#include "dynacore/quantization/dequant.h"
#include "dynacore/tensor/fp16.h"
#include "common/core.h"

namespace dynalm {
namespace {

// 2-D fp32 view over raw memory with an explicit row stride (bytes).
TensorView view2d(void* data, int64_t rows, int64_t cols, int64_t row_stride_bytes) {
  TensorLayout l;
  l.dtype = DType::kF32;
  l.shape = TensorShape{rows, cols};
  l.strides = {row_stride_bytes, 4, 0, 0};
  return TensorView(data, l);
}

// First `rows` rows of a [max_batch, cols] scratch tensor.
TensorView rows_of(const Tensor& t, int64_t rows) {
  return view2d(t.data(), rows, t.shape()[1], t.view().stride(0));
}

// Columns [c0, c0 + n) of a 2-D view (strided rows, no copy).
TensorView cols_of(const TensorView& v, int64_t c0, int64_t n) {
  return view2d(static_cast<float*>(v.data()) + c0, v.dim(0), n, v.stride(0));
}

bool present(const TensorView& v) { return v.data() != nullptr; }

}  // namespace

Result<std::unique_ptr<Transformer>> Transformer::create(const ModelConfig& config, const TensorRegistry& weights,
                                                         Device& backend, int32_t max_batch_tokens,
                                                         int64_t context_tokens) {
  ENGINE_RETURN_IF_ERROR(config.validate());
  if (max_batch_tokens <= 0) return InvalidArgument("max_batch_tokens must be > 0");
  // Gemma 4 MoE routes on the host (moe_mlp); Device::moe_ffn has no router
  // input scale or per-expert output scale.
  if (config.moe.dual_ffn && backend.supports_moe_ffn()) {
    return Unsupported("Gemma 4 mixture-of-experts runs on DynaLM's CPU kernels only (--cpu)");
  }
  if ((config.mla.enabled() || config.moe.sigmoid_gating) && (!backend.host_accessible() || backend.supports_moe_ffn())) {
    return Unsupported("multi-head latent attention and DeepSeek-V3 routing run on DynaLM's CPU kernels only (--cpu)");
  }
  if ((config.has_recurrent() || config.attn_output_gate || config.attn_head_gate || config.hyper.enabled()) &&
      (!backend.host_accessible() || backend.supports_moe_ffn())) {
    return Unsupported("recurrent layers, gated attention and hyper-connections (Qwen3-Next, qwen4exp, LFM3) run on "
                       "DynaLM's CPU kernels only (--cpu)");
  }
  std::unique_ptr<Transformer> t(new Transformer(config, backend));
  t->context_tokens_ = context_tokens;
  ENGINE_RETURN_IF_ERROR(t->init(weights, max_batch_tokens));
  // One-time weight preparation for multi-row decode (DD-078): the backend
  // keeps interleaved copies of the weights it has kernels for.
  for (const Layer& L : t->layers_) {
    for (const TensorView* w : {&L.wq, &L.wk, &L.wv, &L.wqkv, &L.wo, &L.w_gate, &L.w_up, &L.w_gate_up, &L.wq_a, &L.wq_b,
                                &L.wkv_a}) {
      if (w->data() != nullptr) backend.prepack_weight(*w);
    }
    // The down projection runs with int16 activations (DD-076).
    if (L.w_down.data() != nullptr) backend.prepack_weight(L.w_down, /*int16_activations=*/true);
    // 3-D expert tensors, only for a device that routes MoE itself
    // (Device::moe_ffn reads them whole); others use the per-expert views.
    if (backend.supports_moe_ffn()) {
      for (const TensorView* w : {&L.gate_exps, &L.up_exps, &L.down_exps}) {
        if (w->data() != nullptr) backend.prepack_weight(*w);
      }
    }
  }
  if (t->lm_head_.data() != nullptr) backend.prepack_weight(t->lm_head_);
  t->planner_ = std::make_unique<BatchPlanner>(config, HardwareProfile::detect(backend.parallelism(), backend.name()));
  return t;
}

Status Transformer::enable_expert_cache(const ExpertCache::Options& options) {
  if (backend_.supports_moe_ffn()) {
    return Unsupported("the expert cache needs DynaCore's CPU kernels (--backend cpu --mode exact), not " +
                       std::string(backend_.name()));
  }
  std::vector<std::vector<ExpertCache::Parts>> experts;
  for (const Layer& L : layers_) experts.push_back(L.experts);
  ENGINE_ASSIGN_OR_RETURN(expert_cache_, ExpertCache::create(experts, options));
  const char* pf = std::getenv("DYNALM_EXPERT_PREFETCH");
  expert_prefetch_ = !(pf != nullptr && pf[0] == '0');
  return Status::Ok();
}

void Transformer::top_k(const float* lg, int32_t ne, int32_t k) {
  for (int32_t e = 0; e < ne; ++e) route_scratch_[static_cast<size_t>(e)] = {lg[e], e};
  std::partial_sort(route_scratch_.begin(), route_scratch_.begin() + k, route_scratch_.end(),
                    [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
}

void Transformer::set_kernel_base(const KernelPlan& base) {
  planner_ = std::make_unique<BatchPlanner>(config_, planner_->hardware(), base);
}

Result<TensorView> Transformer::f32_vector(const Tensor& t) {
  Tensor f = t;
  if (t.dtype() != DType::kF32) {
    ENGINE_ASSIGN_OR_RETURN(f, Tensor::empty(DType::kF32, {t.numel()}));
    if (!dequantize_row(t.dtype(), t.data(), f.data_as<float>(), t.numel())) {
      return Unsupported("cannot convert " + std::string(dtype_name(t.dtype())) + " vector to f32");
    }
  }
  return device_weight(f);
}

// A weight in backend memory: zero-copy on host-accessible backends, an
// upload otherwise (DD-045). The Transformer keeps the device copy alive.
Result<TensorView> Transformer::device_weight(const Tensor& host) {
  if (backend_.host_accessible()) {
    owned_.push_back(host);
    return host.view();
  }
  ENGINE_ASSIGN_OR_RETURN(Tensor dev, backend_.upload(host));
  owned_.push_back(dev);
  return dev.view();
}

// Uninitialized fp32 scratch [rows, cols] in backend memory.
Result<Tensor> Transformer::device_scratch(int64_t rows, int64_t cols) {
  ENGINE_ASSIGN_OR_RETURN(TensorLayout layout, TensorLayout::contiguous(DType::kF32, {rows, cols}));
  ENGINE_ASSIGN_OR_RETURN(auto storage, backend_.allocate(static_cast<size_t>(layout.span_bytes())));
  ENGINE_ASSIGN_OR_RETURN(Tensor t, Tensor::from_storage(storage, TensorView(storage->data(), layout, backend_.device())));
  backend_.fill(t.view(), 0.0f);
  return t;
}

Status Transformer::init(const TensorRegistry& w, int32_t max_batch) {
  const ModelConfig& c = config_;
  max_batch_ = max_batch;
  if (c.nemochonk.enabled()) return init_nemochonk(w, max_batch);

  auto weight = [&](TensorRole role, int layer, TensorView& out) -> Status {
    const Tensor* t = w.find(role, layer);
    if (!t) return Status::Ok();
    if (!backend_.supports_weight_type(t->dtype())) {
      return Unsupported("backend " + std::string(backend_.name()) + " cannot run " +
                         std::string(dtype_name(t->dtype())) + " weight " + std::string(tensor_role_name(role)));
    }
    ENGINE_ASSIGN_OR_RETURN(out, device_weight(*t));
    return Status::Ok();
  };
  auto vec = [&](TensorRole role, int layer, TensorView& out) -> Status {
    const Tensor* t = w.find(role, layer);
    if (!t) return Status::Ok();
    ENGINE_ASSIGN_OR_RETURN(out, f32_vector(*t));
    return Status::Ok();
  };

  ENGINE_RETURN_IF_ERROR(weight(TensorRole::kTokenEmbedding, -1, tok_embd_));
  ENGINE_RETURN_IF_ERROR(vec(TensorRole::kOutputNorm, -1, output_norm_));
  ENGINE_RETURN_IF_ERROR(vec(TensorRole::kOutputNormBias, -1, output_norm_b_));
  ENGINE_RETURN_IF_ERROR(weight(TensorRole::kOutput, -1, lm_head_));
  if (!present(lm_head_)) lm_head_ = tok_embd_;  // tied embeddings
  ENGINE_RETURN_IF_ERROR(weight(TensorRole::kDense2Out, -1, dense2_out_));
  ENGINE_RETURN_IF_ERROR(weight(TensorRole::kDense3Out, -1, dense3_out_));
  if (c.is_rerank()) ENGINE_RETURN_IF_ERROR(load_cls_head(w));
  ENGINE_RETURN_IF_ERROR(weight(TensorRole::kTokenTypes, -1, token_types_));
  ENGINE_RETURN_IF_ERROR(weight(TensorRole::kPositionEmbedding, -1, pos_embd_));
  ENGINE_RETURN_IF_ERROR(vec(TensorRole::kTokenEmbdNorm, -1, token_embd_norm_));
  ENGINE_RETURN_IF_ERROR(vec(TensorRole::kTokenEmbdNormBias, -1, token_embd_norm_b_));
  if (c.is_embedding() && (present(dense2_out_) || present(dense3_out_))) {
    ENGINE_ASSIGN_OR_RETURN(embed_pool_dev_, device_scratch(1, c.hidden_size));
    if (present(dense2_out_)) {
      ENGINE_ASSIGN_OR_RETURN(dense2_dev_, device_scratch(1, dense2_out_.dim(0)));
    }
    if (present(dense3_out_)) {
      ENGINE_ASSIGN_OR_RETURN(dense3_dev_, device_scratch(1, dense3_out_.dim(0)));
    }
  }
  // LongRoPE picks its factors by context once, as llama.cpp does: the long
  // ones when a sequence can exceed the original training context.
  const Tensor* long_f = w.find(TensorRole::kRopeFreqsLong);
  const bool use_long = long_f != nullptr && c.rope.original_context > 0 && context_tokens_ > c.rope.original_context;
  if (const Tensor* f = use_long ? long_f : w.find(TensorRole::kRopeFreqs)) {
    rope_freq_factors_.resize(static_cast<size_t>(f->numel()));
    if (!dequantize_row(f->dtype(), f->data(), rope_freq_factors_.data(), f->numel())) {
      return Unsupported("rope_freqs dtype");
    }
  }

  // Hyper-connection mixers: the gammas on the host, the merged down|inject
  // weight or the separate ones.
  auto hc_mixer = [&](TensorRole norm_r, TensorRole down_r, TensorRole up_r, TensorRole inject_r, TensorRole merged_r,
                      int layer, HcMixer& M) -> Status {
    const int64_t D = static_cast<int64_t>(c.hyper.streams) * c.hidden_size;
    const Tensor* g = w.find(norm_r, layer);
    M.norm.resize(static_cast<size_t>(D));
    if (g == nullptr || g->numel() != D || !dequantize_row(g->dtype(), g->data(), M.norm.data(), D)) {
      return InvalidArgument("hyper-connection layer " + std::to_string(layer) + ": " +
                             std::string(tensor_role_name(norm_r)));
    }
    ENGINE_RETURN_IF_ERROR(weight(up_r, layer, M.up));
    if (merged_r != TensorRole::kCount) ENGINE_RETURN_IF_ERROR(weight(merged_r, layer, M.down_inject));
    if (!present(M.down_inject)) {
      ENGINE_RETURN_IF_ERROR(weight(down_r, layer, M.down));
      if (inject_r != TensorRole::kCount) ENGINE_RETURN_IF_ERROR(weight(inject_r, layer, M.inject));
    }
    const bool has_inject = inject_r == TensorRole::kCount || present(M.down_inject) || present(M.inject);
    if (!present(M.up) || (!present(M.down_inject) && !present(M.down)) || !has_inject) {
      return InvalidArgument("hyper-connection layer " + std::to_string(layer) + " is missing projection weights");
    }
    return Status::Ok();
  };
  if (c.hyper.enabled()) {
    ENGINE_RETURN_IF_ERROR(hc_mixer(TensorRole::kHcHeadNorm, TensorRole::kHcHeadDown, TensorRole::kHcHeadUp,
                                    TensorRole::kCount, TensorRole::kCount, -1, hc_head_));
  }
  if (c.ple.enabled()) {
    // The n-gram table: rows are read at random, a few per token, so no read-ahead.
    if (!c.hyper.enabled() || !c.has_recurrent()) {
      return InvalidArgument("PLE needs hyper-connections and a recurrent model");
    }
    const Tensor* t = w.find(TensorRole::kPerLayerTokenEmbd);
    if (t == nullptr || t->shape().rank() != 2 || t->shape()[1] != c.ple.head_dim) {
      return InvalidArgument("PLE: missing or misshaped per_layer_token_embd");
    }
    for (int32_t h = 0; h < c.ple.num_heads(); ++h) {
      const int64_t off = c.ple.head_offsets[static_cast<size_t>(h)], n = c.ple.head_vocab_sizes[static_cast<size_t>(h)];
      if (off < 0 || n <= 0 || off + n > t->shape()[0] || off + n > INT32_MAX) {
        return InvalidArgument("PLE head " + std::to_string(h) + " rows are outside per_layer_token_embd");
      }
    }
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kPerLayerTokenEmbd, -1, ple_table_));
    dynacore::advise_file_pages(ple_table_.data(), static_cast<size_t>(t->view().span_bytes()),
                                dynacore::PageAdvice::kRandom);
    const char* pf = std::getenv("DYNALM_PLE_PREFETCH");
    ple_prefetch_ = !(pf != nullptr && pf[0] == '0');
  }

  layers_.resize(static_cast<size_t>(c.num_layers));
  int32_t kv_layers = 0;
  for (int l = 0; l < c.num_layers; ++l) {
    Layer& L = layers_[static_cast<size_t>(l)];
    if (c.kv_source(l) != l) {  // KV sharing: the source layer's KV
      L.kv_owner = false;
      L.kv_index = layers_[static_cast<size_t>(c.kv_source(l))].kv_index;
    } else if (!c.is_recurrent_layer(l)) {
      L.kv_index = kv_layers++;
    }
    if (c.per_layer_input_dim > 0) {
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kPerLayerInpGate, l, L.pl_gate));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kPerLayerProj, l, L.pl_proj));
      ENGINE_RETURN_IF_ERROR(vec(TensorRole::kPerLayerPostNorm, l, L.pl_post_norm));
    }
    if (const Tensor* s = w.find(TensorRole::kLayerOutScale, l)) {
      if (s->numel() != 1 || !dequantize_row(s->dtype(), s->data(), &L.out_scale, 1)) {
        return InvalidArgument("layer " + std::to_string(l) + ": bad layer_out_scale");
      }
    }
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnNorm, l, L.attn_norm));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnNormBias, l, L.attn_norm_b));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnQ, l, L.wq));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnK, l, L.wk));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnV, l, L.wv));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnQkv, l, L.wqkv));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnOutput, l, L.wo));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnQBias, l, L.bq));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnKBias, l, L.bk));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnVBias, l, L.bv));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnQkvBias, l, L.bqkv));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnOutputBias, l, L.bo));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnQNorm, l, L.q_norm));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnKNorm, l, L.k_norm));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kPostAttnNorm, l, L.post_attn_norm));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnOutputNorm, l, L.attn_output_norm));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnOutputNormBias, l, L.attn_output_norm_b));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kLayerOutputNorm, l, L.layer_output_norm));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kLayerOutputNormBias, l, L.layer_output_norm_b));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kFfnNorm, l, L.ffn_norm));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kFfnNormBias, l, L.ffn_norm_b));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnGate, l, L.w_gate));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnUp, l, L.w_up));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnGateUp, l, L.w_gate_up));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnDown, l, L.w_down));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kFfnGateBias, l, L.b_gate));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kFfnUpBias, l, L.b_up));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kFfnDownBias, l, L.b_down));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kPostFfnNorm, l, L.post_ffn_norm));
    if (c.shortconv.on(l)) {
      L.rec_index = num_recurrent_++;
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kSsmIn, l, L.ssm_in));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kSsmOut, l, L.ssm_out));
      const Tensor* cw = w.find(TensorRole::kSsmConv1d, l);
      const int64_t n = c.hidden_size * c.shortconv.l_cache;
      L.conv_w.resize(static_cast<size_t>(n));
      if (cw == nullptr || cw->numel() != n || !dequantize_row(cw->dtype(), cw->data(), L.conv_w.data(), n) ||
          !present(L.ssm_in) || !present(L.ssm_out)) {
        return InvalidArgument("short convolution layer " + std::to_string(l) + " is missing or has misshaped weights");
      }
    } else if (c.attn_head_gate) {
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnGate, l, L.attn_gate));
      if (!present(L.attn_gate)) return InvalidArgument("attention layer " + std::to_string(l) + " has no attn_gate");
    }
    if (c.delta_net.is_recurrent(l)) {
      // Recurrent layers: attn_qkv is the DeltaNet [Q | K | V] projection.
      const DeltaNetConfig& d = c.delta_net;
      L.ssm_qkv = L.wqkv;
      L.wqkv = TensorView();
      L.rec_index = num_recurrent_++;
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kSsmIn, l, L.ssm_in));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnGate, l, L.ssm_z));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnQkvGate, l, L.ssm_qkvz));
      // beta|alpha: per K head (Qwen3-Next), or all beta then all alpha (qwen4exp), merged or separate.
      ENGINE_RETURN_IF_ERROR(weight(d.ba_concat ? TensorRole::kSsmBetaAlphaCat : TensorRole::kSsmBetaAlpha, l, L.ssm_ba));
      if (d.ba_concat && !present(L.ssm_ba)) {
        ENGINE_RETURN_IF_ERROR(weight(TensorRole::kSsmBeta, l, L.ssm_beta));
        ENGINE_RETURN_IF_ERROR(weight(TensorRole::kSsmAlpha, l, L.ssm_alpha));
      }
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kSsmOut, l, L.ssm_out));
      auto host_vec = [&](TensorRole role, int64_t n, std::vector<float>& out) -> Status {
        const Tensor* t = w.find(role, l);
        out.resize(static_cast<size_t>(n));
        if (t == nullptr || t->numel() != n || !dequantize_row(t->dtype(), t->data(), out.data(), n)) {
          return InvalidArgument("DeltaNet layer " + std::to_string(l) + ": " + std::string(tensor_role_name(role)));
        }
        return Status::Ok();
      };
      ENGINE_RETURN_IF_ERROR(host_vec(TensorRole::kSsmConv1d, d.conv_channels() * d.conv_kernel, L.conv_w));
      ENGINE_RETURN_IF_ERROR(host_vec(TensorRole::kSsmDtBias, d.v_heads, L.dt_bias));
      ENGINE_RETURN_IF_ERROR(host_vec(TensorRole::kSsmA, d.v_heads, L.ssm_a));
      ENGINE_RETURN_IF_ERROR(host_vec(TensorRole::kSsmNorm, d.head_dim, L.ssm_norm));
      const bool has_in = present(L.ssm_in) || present(L.ssm_qkvz) || (present(L.ssm_qkv) && present(L.ssm_z));
      const bool has_ba = present(L.ssm_ba) || (present(L.ssm_beta) && present(L.ssm_alpha));
      if (!has_in || !has_ba || !present(L.ssm_out)) {
        return InvalidArgument("DeltaNet layer " + std::to_string(l) + " is missing projection weights");
      }
    }
    if (c.qsa.on(l)) {
      if (c.is_recurrent_layer(l)) return InvalidArgument("sparse attention on recurrent layer " + std::to_string(l));
      L.qsa_index = num_qsa_++;
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kIdxQProj, l, L.idx_q));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kIdxKProj, l, L.idx_k));
      ENGINE_RETURN_IF_ERROR(vec(TensorRole::kIdxQNorm, l, L.idx_q_norm));
      ENGINE_RETURN_IF_ERROR(vec(TensorRole::kIdxKNorm, l, L.idx_k_norm));
      if (!present(L.idx_q) || !present(L.idx_k) || !present(L.idx_q_norm) || !present(L.idx_k_norm)) {
        return InvalidArgument("sparse attention layer " + std::to_string(l) + " is missing indexer weights");
      }
    }
    L.fused_qkv = present(L.wqkv);
    L.fused_gate_up = present(L.w_gate_up);
    if (std::find(c.ple.layers.begin(), c.ple.layers.end(), l) != c.ple.layers.end()) {
      const int64_t D = static_cast<int64_t>(c.hyper.streams) * c.hidden_size;
      L.ple_index = num_ple_++;
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kPleKey, l, L.ple_key));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kPleValue, l, L.ple_value));
      auto host_vec = [&](TensorRole role, int64_t n, std::vector<float>& out) -> Status {
        const Tensor* t = w.find(role, l);
        out.resize(static_cast<size_t>(n));
        if (t == nullptr || t->numel() != n || !dequantize_row(t->dtype(), t->data(), out.data(), n)) {
          return InvalidArgument("PLE layer " + std::to_string(l) + ": " + std::string(tensor_role_name(role)));
        }
        return Status::Ok();
      };
      ENGINE_RETURN_IF_ERROR(host_vec(TensorRole::kPleNormKey, D, L.ple_norm_key));
      ENGINE_RETURN_IF_ERROR(host_vec(TensorRole::kPleNormQuery, D, L.ple_norm_query));
      ENGINE_RETURN_IF_ERROR(host_vec(TensorRole::kPleNormConv, D, L.ple_norm_conv));
      ENGINE_RETURN_IF_ERROR(host_vec(TensorRole::kPleConv1d, D * c.ple.conv_kernel, L.ple_conv_w));
      if (!present(L.ple_key) || !present(L.ple_value)) {
        return InvalidArgument("PLE layer " + std::to_string(l) + " is missing projection weights");
      }
    }
    if (c.hyper.enabled()) {
      ENGINE_RETURN_IF_ERROR(hc_mixer(TensorRole::kHcAttnNorm, TensorRole::kHcAttnDown, TensorRole::kHcAttnUp,
                                      TensorRole::kHcAttnInject, TensorRole::kHcAttnDownInject, l, L.hc_attn));
      ENGINE_RETURN_IF_ERROR(hc_mixer(TensorRole::kHcFfnNorm, TensorRole::kHcFfnDown, TensorRole::kHcFfnUp,
                                      TensorRole::kHcFfnInject, TensorRole::kHcFfnDownInject, l, L.hc_ffn));
    }
    if (c.mla.enabled()) {
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnQA, l, L.wq_a));
      ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnQANorm, l, L.q_a_norm));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnQB, l, L.wq_b));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnKvA, l, L.wkv_a));
      ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnKvANorm, l, L.kv_a_norm));
      TensorView kb3, vb3;
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnKB, l, kb3));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnVB, l, vb3));
      if (!present(L.wkv_a) || !present(kb3) || !present(vb3) || !present(L.wo)) {
        return InvalidArgument("MLA layer " + std::to_string(l) + " is missing attention weights");
      }
      for (int32_t h = 0; h < c.num_heads; ++h) {
        ENGINE_ASSIGN_OR_RETURN(TensorView kh, kb3.select(0, h));
        ENGINE_ASSIGN_OR_RETURN(TensorView vh, vb3.select(0, h));
        L.k_b.push_back(kh);
        L.v_b.push_back(vh);
      }
    }

    if (c.moe.num_experts > 0 && l >= c.moe.dense_layers) {
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnRouter, l, L.router));
      TensorView gate3, up3, down3;
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnGateExperts, l, gate3));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnUpExperts, l, up3));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnDownExperts, l, down3));
      if (!present(L.router) || !present(gate3) || !present(up3) || !present(down3)) {
        return InvalidArgument("MoE layer " + std::to_string(l) + " is missing router or expert weights");
      }
      L.gate_exps = gate3;
      L.up_exps = up3;
      L.down_exps = down3;
      L.experts.resize(static_cast<size_t>(c.moe.num_experts));
      for (int32_t e = 0; e < c.moe.num_experts; ++e) {
        ENGINE_ASSIGN_OR_RETURN(L.experts[static_cast<size_t>(e)][0], gate3.select(0, e));
        ENGINE_ASSIGN_OR_RETURN(L.experts[static_cast<size_t>(e)][1], up3.select(0, e));
        ENGINE_ASSIGN_OR_RETURN(L.experts[static_cast<size_t>(e)][2], down3.select(0, e));
      }
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnGateShared, l, L.sh_gate));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnUpShared, l, L.sh_up));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnDownShared, l, L.sh_down));
      if (w.has(TensorRole::kFfnSharedRouter, l)) {
        TensorView v;
        ENGINE_RETURN_IF_ERROR(vec(TensorRole::kFfnSharedRouter, l, v));
        ENGINE_ASSIGN_OR_RETURN(L.sh_router, v.reshape({1, c.hidden_size}));  // matmul weight [1, hidden]
      }
      if (c.moe.dual_ffn) {
        // Gemma 4: the dense FFN loaded above runs too; the router input is
        // rms_norm(x) * scale / sqrt(hidden) (the 1/sqrt folded into the
        // weight), and each expert's down output is scaled.
        L.dual_ffn = true;
        ENGINE_RETURN_IF_ERROR(vec(TensorRole::kFfnPreNorm2, l, L.pre_ffn_norm2));
        ENGINE_RETURN_IF_ERROR(vec(TensorRole::kPostFfnNorm1, l, L.post_ffn_norm1));
        ENGINE_RETURN_IF_ERROR(vec(TensorRole::kPostFfnNorm2, l, L.post_ffn_norm2));
        const Tensor* rs = w.find(TensorRole::kFfnRouterScale, l);
        const Tensor* es = w.find(TensorRole::kFfnDownExpScale, l);
        if (!present(L.pre_ffn_norm2) || !present(L.post_ffn_norm1) || !present(L.post_ffn_norm2) || rs == nullptr ||
            rs->numel() != c.hidden_size || !present(L.w_gate) || !present(L.w_up) || !present(L.w_down)) {
          return InvalidArgument("Gemma 4 MoE layer " + std::to_string(l) + " is missing its dense FFN, norms or router scale");
        }
        ENGINE_ASSIGN_OR_RETURN(Tensor ri, Tensor::empty(DType::kF32, TensorShape{c.hidden_size}));
        if (!dequantize_row(rs->dtype(), rs->data(), ri.data_as<float>(), c.hidden_size)) {
          return InvalidArgument("Gemma 4 MoE layer " + std::to_string(l) + ": bad router scale");
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(c.hidden_size));
        for (int64_t i = 0; i < c.hidden_size; ++i) ri.data_as<float>()[i] *= inv;
        ENGINE_ASSIGN_OR_RETURN(L.router_in, f32_vector(ri));
        if (es != nullptr) {
          L.expert_scale.resize(static_cast<size_t>(c.moe.num_experts));
          if (es->numel() != c.moe.num_experts ||
              !dequantize_row(es->dtype(), es->data(), L.expert_scale.data(), es->numel())) {
            return InvalidArgument("Gemma 4 MoE layer " + std::to_string(l) + ": bad expert scale");
          }
        }
      }
      if (const Tensor* b = w.find(TensorRole::kFfnExpertBias, l)) {
        L.expert_bias.resize(static_cast<size_t>(c.moe.num_experts));
        if (b->numel() != c.moe.num_experts || !dequantize_row(b->dtype(), b->data(), L.expert_bias.data(), b->numel())) {
          return InvalidArgument("MoE layer " + std::to_string(l) + ": expert bias");
        }
      }
    }
  }

  // Gemma 4 per-layer inputs and the V norm's unit weights.
  if (c.per_layer_input_dim > 0) {
    const int64_t pd = c.per_layer_input_dim, all = pd * c.num_layers;
    if (!c.per_layer_input_no_table) ENGINE_RETURN_IF_ERROR(weight(TensorRole::kPerLayerTokenEmbd, -1, pl_tok_));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kPerLayerModelProj, -1, pl_model_proj_));
    const Tensor* pn = w.find(TensorRole::kPerLayerProjNorm);
    if ((!present(pl_tok_) && !c.per_layer_input_no_table) || !present(pl_model_proj_) || pn == nullptr ||
        pn->numel() != pd) {
      return InvalidArgument("per-layer inputs: missing or malformed tensors");
    }
    ENGINE_ASSIGN_OR_RETURN(Tensor norm_w, Tensor::empty(DType::kF32, TensorShape{pd}));
    if (!dequantize_row(pn->dtype(), pn->data(), norm_w.data_as<float>(), pd)) {
      return InvalidArgument("per-layer inputs: bad per_layer_proj_norm");
    }
    if (!c.per_layer_input_no_table) {
      for (int64_t i = 0; i < pd; ++i) norm_w.data_as<float>()[i] *= 1.0f / std::sqrt(2.0f);  // per_layer_input_scale
    }
    ENGINE_ASSIGN_OR_RETURN(pl_proj_norm_, f32_vector(norm_w));
    ENGINE_ASSIGN_OR_RETURN(pl_in_, device_scratch(max_batch, all));
    ENGINE_ASSIGN_OR_RETURN(pl_tmp_, device_scratch(max_batch, all));
    ENGINE_ASSIGN_OR_RETURN(pl_gate_, device_scratch(max_batch, pd));
  }
  if (c.v_norm) {
    ENGINE_ASSIGN_OR_RETURN(Tensor one, Tensor::empty(DType::kF32, TensorShape{c.head_dim}));
    std::fill_n(one.data_as<float>(), c.head_dim, 1.0f);
    ENGINE_ASSIGN_OR_RETURN(ones_, f32_vector(one));
  }

  // Scratch. qkv holds Q|K|V side by side; ff_a/ff_b hold gate/up (or a
  // fused gate|up of width 2*ff).
  const int64_t q_dim = static_cast<int64_t>(c.num_heads) * c.head_dim;
  const int64_t k_dim = static_cast<int64_t>(c.num_kv_heads) * c.head_dim;
  const int64_t v_dim = static_cast<int64_t>(c.num_kv_heads) * c.head_dim_v;
  const int64_t o_dim = static_cast<int64_t>(c.num_heads) * c.head_dim_v;
  auto scratch = [&](int64_t cols, Tensor& t) -> Status {
    ENGINE_ASSIGN_OR_RETURN(t, device_scratch(max_batch, cols));
    return Status::Ok();
  };
  ENGINE_RETURN_IF_ERROR(scratch(c.hidden_size, x_));
  ENGINE_RETURN_IF_ERROR(scratch(c.hidden_size, xn_));
  if (c.mla.enabled()) {
    // MLA: Q / latent projections, the absorbed Q [heads x (rope | latent)],
    // K [rope | latent], V [latent] and the heads' V up-projected outputs.
    const MlaConfig& a = c.mla;
    ENGINE_RETURN_IF_ERROR(scratch(1, qkv_));
    ENGINE_RETURN_IF_ERROR(scratch(static_cast<int64_t>(c.num_heads) * (a.qk_nope_dim + a.qk_rope_dim), mla_q_));
    if (a.q_lora_rank > 0) ENGINE_RETURN_IF_ERROR(scratch(a.q_lora_rank, mla_qa_));
    ENGINE_RETURN_IF_ERROR(scratch(a.kv_lora_rank + a.qk_rope_dim, mla_kva_));
    ENGINE_RETURN_IF_ERROR(scratch(q_dim, mla_qc_));
    ENGINE_RETURN_IF_ERROR(scratch(c.head_dim, mla_k_));
    ENGINE_RETURN_IF_ERROR(scratch(c.head_dim_v, mla_v_));
    ENGINE_RETURN_IF_ERROR(scratch(static_cast<int64_t>(c.num_heads) * a.v_head_dim, mla_o_));
    head_jobs_.reserve(static_cast<size_t>(c.num_heads));
  } else {
    ENGINE_RETURN_IF_ERROR(scratch(q_dim + k_dim + v_dim, qkv_));
  }
  // Per-head Q/K norm with separate Q, K weights: Q and K in their own
  // contiguous rows, so the norm is one call over [rows x heads, head_dim]
  // instead of one per row (on a GPU, 2 graph nodes per layer instead of 2 x rows).
  bool any_fused = false;
  for (const Layer& L : layers_) any_fused = any_fused || L.fused_qkv;
  if (c.attn_qk_norm && !any_fused) {
    ENGINE_RETURN_IF_ERROR(scratch(q_dim, q_sep_));
    ENGINE_RETURN_IF_ERROR(scratch(k_dim, k_sep_));
  }
  if (c.attn_output_gate) {
    if (q_sep_.data() == nullptr) return InvalidArgument("gated attention needs separate Q/K weights and Q/K norms");
    ENGINE_RETURN_IF_ERROR(scratch(2 * q_dim, qg_));
  }
  if (c.attn_head_gate) ENGINE_RETURN_IF_ERROR(scratch(c.num_heads, hg_));
  if (c.shortconv.enabled()) ENGINE_RETURN_IF_ERROR(scratch(3 * c.hidden_size, sc_proj_));
  if (num_qsa_ > 0) {
    ENGINE_RETURN_IF_ERROR(scratch(static_cast<int64_t>(c.qsa.heads) * c.qsa.head_dim, idx_q_));
    ENGINE_RETURN_IF_ERROR(scratch(c.qsa.head_dim, idx_k_));
    ENGINE_RETURN_IF_ERROR(scratch(c.qsa.head_dim, idx_pool_));
  }
  if (c.delta_net.enabled()) {
    const DeltaNetConfig& d = c.delta_net;
    ENGINE_RETURN_IF_ERROR(scratch(2 * d.key_dim() + 2 * d.value_dim(), dn_proj_));
    ENGINE_RETURN_IF_ERROR(scratch(d.conv_channels(), dn_mix_));
    ENGINE_RETURN_IF_ERROR(scratch(d.value_dim(), dn_z_));
    ENGINE_RETURN_IF_ERROR(scratch(2 * d.v_heads, dn_ba_));
    ENGINE_RETURN_IF_ERROR(scratch(d.value_dim(), dn_o_));
    dn_conv_.resize(static_cast<size_t>(max_batch * d.conv_channels()));
    dn_beta_.resize(static_cast<size_t>(max_batch * d.v_heads));
    dn_decay_.resize(static_cast<size_t>(max_batch * d.v_heads));
  }
  if (c.hyper.enabled()) {
    const int64_t S = c.hyper.streams, D = S * c.hidden_size, r = c.hyper.low_rank;
    ENGINE_RETURN_IF_ERROR(scratch(D, hc_res_));
    ENGINE_RETURN_IF_ERROR(scratch(D, hc_xn_));
    ENGINE_RETURN_IF_ERROR(scratch(r, hc_lo_));
    ENGINE_RETURN_IF_ERROR(scratch(D, hc_gate_));
    ENGINE_RETURN_IF_ERROR(scratch(r + S, hc_di_));
    hc_w_.resize(static_cast<size_t>(max_batch * S));
    if (c.ple.enabled()) {
      ENGINE_RETURN_IF_ERROR(scratch(static_cast<int64_t>(c.ple.num_heads()) * c.ple.head_dim, ple_emb_));
      ENGINE_RETURN_IF_ERROR(scratch(D, ple_key_));
      ENGINE_RETURN_IF_ERROR(scratch(c.hidden_size, ple_val_));
      ple_rows_.resize(static_cast<size_t>(max_batch) * static_cast<size_t>(c.ple.num_heads()));
      ple_g_.resize(static_cast<size_t>(max_batch * D));
      ple_cn_.resize(static_cast<size_t>(max_batch * D));
    }
  }
  ENGINE_RETURN_IF_ERROR(scratch(o_dim, attn_));
  ENGINE_RETURN_IF_ERROR(scratch(c.hidden_size, o_));
  ENGINE_RETURN_IF_ERROR(scratch(std::max<int64_t>(1, 2 * c.intermediate_size), ff_a_));
  ENGINE_RETURN_IF_ERROR(scratch(std::max<int64_t>(1, c.intermediate_size), ff_b_));
  if (c.moe.num_experts > 0) {
    const int64_t fw = std::max(c.moe.expert_intermediate_size, c.moe.shared_intermediate_size);
    // Packed routed rows: up to max_batch * experts_per_token (>= max_batch for the shared expert).
    const int64_t packed = static_cast<int64_t>(max_batch) * std::max(1, c.moe.experts_per_token);
    auto packed_scratch = [&](int64_t cols, Tensor& t) -> Status {
      ENGINE_ASSIGN_OR_RETURN(t, device_scratch(packed, cols));
      return Status::Ok();
    };
    ENGINE_RETURN_IF_ERROR(scratch(c.moe.num_experts, router_));
    ENGINE_RETURN_IF_ERROR(packed_scratch(c.hidden_size, moe_x_));
    ENGINE_RETURN_IF_ERROR(packed_scratch(2 * fw, moe_a_));
    ENGINE_RETURN_IF_ERROR(packed_scratch(fw, moe_b_));
    ENGINE_RETURN_IF_ERROR(packed_scratch(c.hidden_size, moe_y_));
    up_jobs_.reserve(static_cast<size_t>(2 * c.moe.num_experts));
    down_jobs_.reserve(static_cast<size_t>(c.moe.num_experts));
    ENGINE_RETURN_IF_ERROR(scratch(1, sh_gate_));
    expert_rows_.resize(static_cast<size_t>(c.moe.num_experts));
    for (auto& v : expert_rows_) v.reserve(static_cast<size_t>(max_batch));
    route_scratch_.resize(static_cast<size_t>(c.moe.num_experts));
    if (c.moe.dual_ffn) {
      ENGINE_RETURN_IF_ERROR(scratch(c.hidden_size, moe_in_));
      ENGINE_RETURN_IF_ERROR(scratch(c.hidden_size, moe_rx_));
      ENGINE_RETURN_IF_ERROR(scratch(c.hidden_size, moe_out_));
    }
  }
  return Status::Ok();
}

// Routed mixture of experts (DD-042). Routing decisions are host-side; all
// tensor data moves through backend ops (gather/scatter/matmul), so device
// backends run it unchanged (DD-045).
void Transformer::moe_mlp(const Layer& L, const TensorView& xn, const TensorView& out, int64_t m,
                          const TensorView* rx) {
  const ModelConfig& c = config_;
  const int32_t ne = c.moe.num_experts, k = c.moe.experts_per_token;
  const auto row = [](const TensorView& t, int64_t r) {
    return reinterpret_cast<float*>(static_cast<std::byte*>(t.data()) + r * t.stride(0));
  };

  // A device that routes on the device (GPU): the whole routed block is one
  // op, with no host round trip (Device::moe_ffn); then the shared expert.
  if (backend_.supports_moe_ffn()) {
    MoeFfnParams p;
    p.x = xn;
    p.router = L.router;
    p.gate = L.gate_exps;
    p.up = L.up_exps;
    p.down = L.down_exps;
    p.out = out;
    p.experts = ne;
    p.top_k = k;
    p.normalize_topk = c.moe.normalize_topk;
    p.act = c.activation;
    if (present(L.sh_up)) {  // shared expert (Qwen2-MoE), in the same op
      p.sh_gate = L.sh_gate;
      p.sh_up = L.sh_up;
      p.sh_down = L.sh_down;
      if (present(L.sh_router)) p.sh_router = L.sh_router;
    }
    backend_.moe_ffn(p);
    mark(ForwardOp::kMoeExperts);
    return;
  }

  // 1. Router logits -> softmax -> top-k (ties: lower expert id) -> weights.
  const TensorView logits = rows_of(router_, m);
  backend_.matmul(rx != nullptr ? *rx : xn, L.router, nullptr, logits);
  // Routing decisions are made on the host: m * experts floats come back
  // (a device backend downloads them; a fused device top-k is a later op).
  router_host_.resize(static_cast<size_t>(m * ne));
  if (backend_.host_accessible()) {
    for (int64_t r = 0; r < m; ++r) std::copy_n(row(logits, r), ne, router_host_.data() + r * ne);
  } else {
    backend_.download(logits, router_host_);
  }
  for (auto& v : expert_rows_) v.clear();
  for (int64_t r = 0; r < m && c.moe.sigmoid_gating; ++r) {
    // DeepSeek-V3: sigmoid scores; pick by score + bias (ties: lower id),
    // weight by the score, optionally renormalized, then scaled.
    const float* lg = router_host_.data() + r * ne;
    sig_scratch_.resize(static_cast<size_t>(ne));
    for (int32_t e = 0; e < ne; ++e) {
      const float p = 1.0f / (1.0f + std::exp(-lg[e]));
      sig_scratch_[static_cast<size_t>(e)] = p;
      route_scratch_[static_cast<size_t>(e)] = {L.expert_bias.empty() ? p : p + L.expert_bias[static_cast<size_t>(e)], e};
    }
    std::partial_sort(route_scratch_.begin(), route_scratch_.begin() + k, route_scratch_.end(),
                      [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    double kept = 0;
    for (int32_t j = 0; j < k; ++j) kept += sig_scratch_[static_cast<size_t>(route_scratch_[static_cast<size_t>(j)].second)];
    const double denom = c.moe.normalize_topk ? std::max(kept, 6.103515625e-5) : 1.0;  // llama.cpp's clamp
    for (int32_t j = 0; j < k; ++j) {
      const int32_t e = route_scratch_[static_cast<size_t>(j)].second;
      const double wgt = sig_scratch_[static_cast<size_t>(e)] / denom * c.moe.weights_scale;
      expert_rows_[static_cast<size_t>(e)].emplace_back(static_cast<int32_t>(r), static_cast<float>(wgt));
    }
  }
  for (int64_t r = 0; r < m && !c.moe.sigmoid_gating; ++r) {
    const float* lg = router_host_.data() + r * ne;
    float mx = lg[0];
    for (int32_t e = 1; e < ne; ++e) mx = std::max(mx, lg[e]);
    double sum = 0;
    for (int32_t e = 0; e < ne; ++e) {
      const float p = std::exp(lg[e] - mx);
      route_scratch_[static_cast<size_t>(e)] = {p, e};
      sum += p;
    }
    std::partial_sort(route_scratch_.begin(), route_scratch_.begin() + k, route_scratch_.end(),
                      [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    double kept = 0;
    for (int32_t j = 0; j < k; ++j) kept += route_scratch_[static_cast<size_t>(j)].first;
    const double denom = c.moe.normalize_topk ? kept : sum;
    for (int32_t j = 0; j < k; ++j) {
      const auto& [p, e] = route_scratch_[static_cast<size_t>(j)];
      // Gemma 4's per-expert output scale is linear in the expert's output: folded into its weight.
      const double es = L.expert_scale.empty() ? 1.0 : L.expert_scale[static_cast<size_t>(e)];
      expert_rows_[static_cast<size_t>(e)].emplace_back(static_cast<int32_t>(r),
                                                        static_cast<float>(p / denom * c.moe.weights_scale * es));
    }
  }
  mark(ForwardOp::kMoeRoute);

  // Expert cache: make this step's experts resident (read from the file on a
  // miss); their views replace the mapped ones below, same bytes and layout.
  if (expert_cache_ != nullptr) {
    active_experts_.clear();
    for (int32_t e = 0; e < ne; ++e) {
      if (!expert_rows_[static_cast<size_t>(e)].empty()) active_experts_.push_back(e);
    }
    const auto li = static_cast<int32_t>(&L - layers_.data());
    if (Status st = expert_cache_->acquire(li, active_experts_, cached_parts_); !st.ok()) {
      if (moe_error_.ok()) moe_error_ = st;
      backend_.fill(out, 0.0f);
      return;
    }
    cached_by_expert_.assign(static_cast<size_t>(ne), nullptr);
    for (size_t i = 0; i < active_experts_.size(); ++i) {
      cached_by_expert_[static_cast<size_t>(active_experts_[i])] = cached_parts_[i];
    }
    // Predict the next MoE layer's experts from this layer's FFN input and
    // start reading them; they arrive while this layer and the next layer's
    // attention compute. A wrong guess costs a read, never a result.
    const auto next = static_cast<size_t>(li) + 1;
    if (expert_prefetch_ && next < layers_.size() && !layers_[next].experts.empty() &&
        layers_[next].experts.size() == static_cast<size_t>(ne)) {
      const TensorView nl = rows_of(router_, m);  // this layer's logits are on the host already
      backend_.matmul(rx != nullptr ? *rx : xn, layers_[next].router, nullptr, nl);
      predict_host_.resize(static_cast<size_t>(m * ne));
      if (backend_.host_accessible()) {
        for (int64_t r = 0; r < m; ++r) std::copy_n(row(nl, r), ne, predict_host_.data() + r * ne);
      } else {
        backend_.download(nl, predict_host_);
      }
      predict_mark_.assign(static_cast<size_t>(ne), 0);
      predict_ids_.clear();
      const Layer& NL = layers_[next];
      if (c.moe.sigmoid_gating && !NL.expert_bias.empty()) {
        for (int64_t r = 0; r < m; ++r) {
          float* lg = predict_host_.data() + r * ne;
          for (int32_t e = 0; e < ne; ++e) lg[e] = 1.0f / (1.0f + std::exp(-lg[e])) + NL.expert_bias[static_cast<size_t>(e)];
        }
      }
      for (int64_t r = 0; r < m; ++r) {
        top_k(predict_host_.data() + r * ne, ne, k);
        for (int32_t j = 0; j < k; ++j) {
          const int32_t e = route_scratch_[static_cast<size_t>(j)].second;
          if (predict_mark_[static_cast<size_t>(e)] == 0) {
            predict_mark_[static_cast<size_t>(e)] = 1;
            predict_ids_.push_back(e);
          }
        }
      }
      expert_cache_->prefetch(static_cast<int32_t>(next), predict_ids_);
    }
  }

  // 2. Pack the routed rows by expert into one buffer ([sum of counts, d]),
  //    run every active expert's gate+up as one batch of matmuls, one
  //    activation over all packed rows, every down projection as one batch,
  //    then scatter-add with the routing weights. Each active expert reads
  //    its weights once per step however many rows it serves.
  backend_.fill(out, 0.0f);
  const int64_t fe = c.moe.expert_intermediate_size;
  int64_t total = 0;
  for (const auto& rows : expert_rows_) total += static_cast<int64_t>(rows.size());
  const TensorView xp = rows_of(moe_x_, total), ap = rows_of(moe_a_, total), bp = rows_of(moe_b_, total);
  const TensorView yp = rows_of(moe_y_, total);
  auto slice = [](const TensorView& v, int64_t r0, int64_t n) {
    return view2d(reinterpret_cast<std::byte*>(v.data()) + r0 * v.stride(0), n, v.dim(1), v.stride(0));
  };
  up_jobs_.clear();
  down_jobs_.clear();
  gather_idx_.clear();
  scatter_w_.clear();
  int64_t off = 0;
  for (int32_t e = 0; e < ne; ++e) {
    const auto& rows = expert_rows_[static_cast<size_t>(e)];
    if (rows.empty()) continue;
    const auto cnt = static_cast<int64_t>(rows.size());
    for (const auto& [r, wgt] : rows) {
      gather_idx_.push_back(r);
      scatter_w_.push_back(wgt);
    }
    const auto& W = expert_cache_ != nullptr ? *cached_by_expert_[static_cast<size_t>(e)] : L.experts[static_cast<size_t>(e)];
    const TensorView xe = slice(xp, off, cnt), ae = slice(ap, off, cnt), be = slice(bp, off, cnt);
    up_jobs_.push_back({xe, W[0], cols_of(ae, 0, fe)});
    up_jobs_.push_back({xe, W[1], cols_of(ae, fe, fe)});
    down_jobs_.push_back({cols_of(be, 0, fe), W[2], slice(yp, off, cnt)});
    off += cnt;
  }
  backend_.gather_rows(xn, gather_idx_, xp);
  mark(ForwardOp::kMoeScatter);
  backend_.matmul_many(up_jobs_);
  backend_.act_mul(c.activation, cols_of(ap, 0, fe), cols_of(ap, fe, fe), cols_of(bp, 0, fe));
  // Same int8 exclusion as the dense down projection (outlier channels, DD-053),
  // with the same int16 replacement (DD-076).
  const bool down_switch = !kernels_.int8_ffn_down && kernels_.int8_decode_max_rows > 0;
  if (down_switch) {
    KernelPlan down = kernels_;
    if (kernels_.int16_ffn_down) {
      down.int16_decode_max_rows = std::max(kernels_.int8_decode_max_rows, kernels_.int8_superblock_max_rows);
    }
    down.int8_decode_max_rows = 0;
    backend_.set_kernel_plan(down);
  }
  backend_.matmul_many(down_jobs_);
  if (down_switch) backend_.set_kernel_plan(kernels_);
  mark(ForwardOp::kMoeExperts);
  backend_.scatter_add_rows(yp, gather_idx_, scatter_w_, out);
  mark(ForwardOp::kMoeScatter);

  // 3. Shared expert (all rows), optionally scaled by sigmoid(x . w_router).
  if (present(L.sh_up)) {
    const int64_t fs = c.moe.shared_intermediate_size;
    const TensorView a = rows_of(moe_a_, m), b = rows_of(moe_b_, m), ys = rows_of(moe_y_, m);
    const TensorView gate = cols_of(a, 0, fs), up = cols_of(a, fs, fs), act = cols_of(b, 0, fs);
    backend_.matmul(xn, L.sh_gate, nullptr, gate);
    backend_.matmul(xn, L.sh_up, nullptr, up);
    backend_.act_mul(c.activation, gate, up, act);
    backend_.matmul(act, L.sh_down, nullptr, ys);
    // Gate sigmoid(x . w) per row, computed from m downloaded scalars.
    gather_idx_.resize(static_cast<size_t>(m));
    scatter_w_.assign(static_cast<size_t>(m), 1.0f);
    std::iota(gather_idx_.begin(), gather_idx_.end(), 0);
    if (present(L.sh_router)) {
      const TensorView g = rows_of(sh_gate_, m);
      backend_.matmul(xn, L.sh_router, nullptr, g);
      if (backend_.host_accessible()) {
        for (int64_t r = 0; r < m; ++r) scatter_w_[static_cast<size_t>(r)] = row(g, r)[0];
      } else {
        backend_.download(g, scatter_w_);
      }
      for (float& w : scatter_w_) w = 1.0f / (1.0f + std::exp(-w));
    }
    backend_.scatter_add_rows(ys, gather_idx_, scatter_w_, out);
  }
}

// Multi-head latent attention, absorbed (MlaConfig; llama.cpp's deepseek2
// graph with split K/V up-projections). Per head h, with q = [q_nope | q_pe]:
//   Q_h = [rope(q_pe_h) | W_kb_h q_nope_h],  K = [rope(k_pe) | norm(latent)],  V = norm(latent),
// so Q_h . K = q_nope_h . k_nope_h + q_pe_h . k_pe as in the expanded form;
// every head attends to the one cached row, and its output (in latent space)
// is mapped to v_head_dim by W_vb_h before the output projection.
void Transformer::mla_attention(int l, const Layer& L, const TensorView& xn, std::span<const SeqBatch> seqs,
                                KvBlockPool& cache, const TensorView& attn_out, int64_t m) {
  const ModelConfig& c = config_;
  const MlaConfig& a = c.mla;
  const int32_t nh = c.num_heads;
  const int64_t R = a.qk_rope_dim, N = a.qk_nope_dim, Lr = a.kv_lora_rank, Vd = a.v_head_dim;
  const int64_t QH = N + R, KH = R + Lr;
  const TensorView q = rows_of(mla_q_, m), kva = rows_of(mla_kva_, m);
  const TensorView qc = rows_of(mla_qc_, m), kc = rows_of(mla_k_, m), vc = rows_of(mla_v_, m);
  const TensorView attn = rows_of(attn_, m), ho = rows_of(mla_o_, m);

  if (present(L.wq_a)) {
    const TensorView qa = rows_of(mla_qa_, m);
    backend_.matmul(xn, L.wq_a, nullptr, qa);
    backend_.rms_norm(qa, L.q_a_norm, c.norm_eps, qa);
    backend_.matmul(qa, L.wq_b, nullptr, q);
  } else {
    backend_.matmul(xn, L.wq, nullptr, q);
  }
  backend_.matmul(xn, L.wkv_a, nullptr, kva);
  mark(ForwardOp::kQkv);
  const TensorView latent = cols_of(kva, 0, Lr), k_pe = cols_of(kva, Lr, R);
  backend_.rms_norm(latent, L.kv_a_norm, c.norm_eps, latent);

  // K = [k_pe | latent], V = latent; Q's RoPE dims for every (row, head) in one
  // copy over the [rows x heads] view of the contiguous Q buffers.
  if (static_cast<int64_t>(iota_.size()) < m * nh) {
    iota_.resize(static_cast<size_t>(m * nh));
    std::iota(iota_.begin(), iota_.end(), 0);
  }
  const std::span<const int32_t> rows_m(iota_.data(), static_cast<size_t>(m));
  backend_.gather_rows(k_pe, rows_m, cols_of(kc, 0, R));
  backend_.gather_rows(latent, rows_m, cols_of(kc, R, Lr));
  backend_.gather_rows(latent, rows_m, vc);
  const TensorView q_heads = view2d(q.data(), m * nh, QH, QH * 4);
  const TensorView qc_heads = view2d(qc.data(), m * nh, KH, KH * 4);
  backend_.gather_rows(cols_of(q_heads, N, R), std::span<const int32_t>(iota_.data(), static_cast<size_t>(m * nh)),
                       cols_of(qc_heads, 0, R));
  // Absorb: Q_h latent part = q_nope_h . W_kb_h^T, one matmul per head.
  head_jobs_.clear();
  for (int32_t h = 0; h < nh; ++h) {
    const TensorView xh = view2d(static_cast<float*>(q.data()) + h * QH, m, N, q.stride(0));
    const TensorView yh = view2d(static_cast<float*>(qc.data()) + h * KH + R, m, Lr, qc.stride(0));
    head_jobs_.push_back({xh, L.k_b[static_cast<size_t>(h)], yh});
  }
  backend_.matmul_many(head_jobs_);
  const RopeConfig& rope = c.layer_rope(l);
  backend_.rope(qc, nh, static_cast<int32_t>(KH), batch_pos_, rope, nullptr);
  backend_.rope(kc, 1, static_cast<int32_t>(KH), batch_pos_, rope, nullptr);
  mark(ForwardOp::kRope);

  kv_views_.clear();
  for (const SeqBatch& sb : seqs) kv_views_.push_back(cache.layer_view(L.kv_index, sb.block_table));
  backend_.kv_store(kc, vc, batch_pos_, batch_seq_, kv_views_);
  mark(ForwardOp::kKvStore);

  AttentionParams ap;
  ap.q = qc;
  ap.out = attn;
  ap.positions = batch_pos_;
  ap.row_seq = batch_seq_;
  ap.kv = kv_views_;
  ap.num_heads = nh;
  ap.scale = c.attn_scale;
  backend_.attention(ap);
  mark(ForwardOp::kAttention);

  // Each head's latent output -> v_head_dim, then the output projection.
  head_jobs_.clear();
  for (int32_t h = 0; h < nh; ++h) {
    const TensorView xh = view2d(static_cast<float*>(attn.data()) + h * Lr, m, Lr, attn.stride(0));
    const TensorView yh = view2d(static_cast<float*>(ho.data()) + h * Vd, m, Vd, ho.stride(0));
    head_jobs_.push_back({xh, L.v_b[static_cast<size_t>(h)], yh});
  }
  backend_.matmul_many(head_jobs_);
  backend_.matmul(ho, L.wo, nullptr, attn_out);
}

// Sparse attention (QSA), as llama.cpp's qwen4exp build_qsa_sel and
// build_qsa_mask (b13741). The indexer keys are kept as fp16, as in
// llama.cpp's indexer cache (F16 by default): the raw key of every token and
// the key of every complete block. Ties in the top-k block choice go to the
// earlier block (ggml's top-k leaves their order open).
bool Transformer::qsa_select(int l, const Layer& L, const TensorView& xn, std::span<const SeqBatch> seqs,
                             std::span<const int32_t> positions, int64_t m) {
  const ModelConfig& c = config_;
  const QsaConfig& Q = c.qsa;
  const int64_t hd = Q.head_dim, kp = Q.kpool, nh = Q.heads, top = Q.top_blocks();
  const auto qi = static_cast<size_t>(L.qsa_index);
  const RopeConfig& rope = c.layer_rope(l);
  const float* freq_factors = rope_freq_factors_.empty() ? nullptr : rope_freq_factors_.data();
  auto row = [](const TensorView& v, int64_t r) {
    return reinterpret_cast<float*>(static_cast<std::byte*>(v.data()) + r * v.stride(0));
  };

  // The raw keys of the rows, and the mean key of every block they complete.
  const TensorView kr = rows_of(idx_k_, m);
  backend_.matmul(xn, L.idx_k, nullptr, kr);
  const TensorView pool = rows_of(idx_pool_, m);
  idx_pool_pos_.clear();
  idx_pool_media_.clear();
  bool need = false;
  int64_t r0 = 0, n_new = 0;
  for (size_t si = 0; si < seqs.size(); ++si) {
    const SeqBatch& sb = seqs[si];
    RecurrentState& st = *batch_rec_[si];
    std::vector<uint16_t>& raw = st.idx_raw[qi];
    const auto n = static_cast<int64_t>(sb.tokens.size());
    const int64_t end = sb.start_pos + n;
    raw.resize(static_cast<size_t>(end * hd));
    for (int64_t i = 0; i < n; ++i) {
      const float* k = row(kr, r0 + i);
      uint16_t* dst = raw.data() + (sb.start_pos + i) * hd;
      for (int64_t d = 0; d < hd; ++d) dst[d] = dynacore::fp32_to_fp16(k[d]);
    }
    for (int64_t b = static_cast<int64_t>(st.idx_pool[qi].size()) / hd; b < end / kp; ++b, ++n_new) {
      float* out = row(pool, n_new);
      for (int64_t d = 0; d < hd; ++d) {
        float sum = dynacore::fp16_to_fp32(raw[static_cast<size_t>(b * kp * hd + d)]);
        for (int64_t j = 1; j < kp; ++j) sum += dynacore::fp16_to_fp32(raw[static_cast<size_t>((b * kp + j) * hd + d)]);
        out[d] = sum * (1.0f / static_cast<float>(kp));
      }
      idx_pool_pos_.push_back(static_cast<int32_t>(b * kp));  // rotated to the block's first position
      if (rope.mrope()) idx_pool_media_.push_back(sb.media);
    }
    for (int64_t i = 0; i < n; ++i) need = need || (sb.start_pos + i + 1) / kp > top;
    r0 += n;
  }
  if (n_new > 0) {
    const TensorView fresh = rows_of(idx_pool_, n_new);
    backend_.rms_norm(fresh, L.idx_k_norm, c.norm_eps, fresh);
    if (rope.mrope()) {
      // M-RoPE: the block's first token's (t, h, w) position, as llama.cpp's
      // pooled keys (an image row's own position, text (p, p, p)).
      const size_t nb = idx_pool_pos_.size();
      std::vector<int32_t> p4(4 * nb);
      for (size_t i = 0; i < nb; ++i) {
        int32_t q[4];
        MediaInput::rope_position(idx_pool_media_[i], idx_pool_pos_[i], q);
        for (size_t s = 0; s < 4; ++s) p4[s * nb + i] = q[s];
      }
      backend_.rope(fresh, 1, static_cast<int32_t>(hd), p4, rope, freq_factors);
    } else {
      backend_.rope(fresh, 1, static_cast<int32_t>(hd), idx_pool_pos_, rope, freq_factors);
    }
    int64_t j = 0;
    for (size_t si = 0; si < seqs.size(); ++si) {
      std::vector<float>& pk = batch_rec_[si]->idx_pool[qi];
      const int64_t end = seqs[si].start_pos + static_cast<int64_t>(seqs[si].tokens.size());
      for (int64_t b = static_cast<int64_t>(pk.size()) / hd; b < end / kp; ++b, ++j) {
        const float* k = row(fresh, j);
        for (int64_t d = 0; d < hd; ++d) pk.push_back(dynacore::fp16_to_fp32(dynacore::fp32_to_fp16(k[d])));
      }
    }
  }
  if (!need) return false;  // every row keeps all its blocks: dense causal attention

  // The indexer queries: per-head RMS norm and RoPE.
  const TensorView qv = rows_of(idx_q_, m);
  backend_.matmul(xn, L.idx_q, nullptr, qv);
  const TensorView qh = view2d(qv.data(), m * nh, hd, hd * 4);
  backend_.rms_norm(qh, L.idx_q_norm, c.norm_eps, qh);
  backend_.rope(qv, static_cast<int32_t>(nh), static_cast<int32_t>(hd),
                rope.mrope() ? std::span<const int32_t>(batch_rope_pos_) : positions, rope, freq_factors);

  int32_t longest = 0;
  for (int32_t p : positions) longest = std::max(longest, p + 1);
  qsa_stride_ = longest;
  qsa_keep_.assign(static_cast<size_t>(m * qsa_stride_), 0);
  std::vector<int64_t> first_row(seqs.size() + 1, 0);
  for (size_t si = 0; si < seqs.size(); ++si) first_row[si + 1] = first_row[si] + static_cast<int64_t>(seqs[si].tokens.size());
  const float w = 1.0f / std::sqrt(static_cast<float>(hd));
  backend_.host_parallel_for(static_cast<size_t>(m), [&](size_t a, size_t e) {
    thread_local std::vector<float> score;
    thread_local std::vector<int32_t> order;
    for (size_t r = a; r < e; ++r) {
      const auto si = static_cast<size_t>(std::upper_bound(first_row.begin(), first_row.end(), static_cast<int64_t>(r)) -
                                          first_row.begin() - 1);
      const int64_t t = positions[r];
      uint8_t* keep = qsa_keep_.data() + static_cast<int64_t>(r) * qsa_stride_;
      const int64_t nb = (t + 1) / kp;  // complete blocks, all at or before t
      if (nb <= top) {
        std::fill(keep, keep + t + 1, uint8_t{1});
        continue;
      }
      const float* pk = batch_rec_[si]->idx_pool[qi].data();
      const float* q = row(qv, static_cast<int64_t>(r));
      score.resize(static_cast<size_t>(nb));
      for (int64_t b = 0; b < nb; ++b) {
        const float* k = pk + b * hd;
        float s = 0.0f;
        for (int64_t h = 0; h < nh; ++h) {
          const float* qh_ = q + h * hd;
          float dot = 0.0f;
          for (int64_t d = 0; d < hd; ++d) dot += qh_[d] * k[d];
          s += std::max(dot, 0.0f) * w;
        }
        score[static_cast<size_t>(b)] = s;
      }
      order.resize(static_cast<size_t>(nb));
      std::iota(order.begin(), order.end(), 0);
      std::nth_element(order.begin(), order.begin() + top - 1, order.end(), [&](int32_t x, int32_t y) {
        const float sx = score[static_cast<size_t>(x)], sy = score[static_cast<size_t>(y)];
        return sx > sy || (sx == sy && x < y);
      });
      for (int64_t i = 0; i < top; ++i) std::fill_n(keep + order[static_cast<size_t>(i)] * kp, kp, uint8_t{1});
      std::fill(keep + nb * kp, keep + t + 1, uint8_t{1});  // the row's own incomplete block
    }
  });
  return true;
}

Status Transformer::bind_recurrent_states(std::span<const SeqBatch> seqs) {
  const DeltaNetConfig& d = config_.delta_net;
  batch_rec_.clear();
  batch_rec_end_.clear();
  batch_snap_.clear();
  batch_snap_t_.clear();
  batch_snap_pos_.clear();
  const bool sc = config_.shortconv.enabled();
  const int64_t K = sc ? config_.shortconv.l_cache : d.conv_kernel;
  const auto conv_n = static_cast<size_t>(num_recurrent_ * (K - 1) * (sc ? config_.hidden_size : d.conv_channels()));
  const auto ssm_n = sc ? size_t{0}
                        : static_cast<size_t>(num_recurrent_) * static_cast<size_t>(d.v_heads) *
                              static_cast<size_t>(d.head_dim) * static_cast<size_t>(d.head_dim);
  ++rec_clock_;
  for (const SeqBatch& sb : seqs) {
    const uint64_t key = sb.seq_id != 0 ? sb.seq_id
                                        : (uint64_t{1} << 63) | static_cast<uint32_t>(sb.block_table[0]);
    auto it = rec_states_.find(key);
    if (sb.start_pos == 0) {
      if (it == rec_states_.end()) it = rec_states_.emplace(key, RecurrentState{}).first;
      RecurrentState& st = it->second;
      st.conv.assign(conv_n, 0.0f);
      st.ssm.assign(ssm_n, 0.0f);
      st.idx_raw.assign(static_cast<size_t>(num_qsa_), {});
      st.idx_pool.assign(static_cast<size_t>(num_qsa_), {});
      if (config_.ple.enabled()) {
        const PleConfig& p = config_.ple;
        st.ple_prev.assign(static_cast<size_t>(p.ngram_size - 1), -1);
        st.ple_conv.assign(static_cast<size_t>(num_ple_) * static_cast<size_t>(p.conv_history()) *
                               static_cast<size_t>(config_.hyper.streams * config_.hidden_size),
                           0.0f);
      }
    } else if (it == rec_states_.end() || it->second.next_pos != sb.start_pos) {
      return InvalidArgument("recurrent state of a sequence is not at position " +
                                std::to_string(sb.start_pos) +
                                ": hybrid models cannot share prompt prefixes, roll back or evict their state");
    }
    RecurrentState& st = it->second;
    if (std::find(batch_rec_.begin(), batch_rec_.end(), &st) != batch_rec_.end()) {
      return InvalidArgument("forward: two sequences of one batch share a first KV block");
    }
    st.next_pos = -1;  // invalid until this pass completes
    st.last_use = rec_clock_;
    batch_rec_.push_back(&st);
    batch_rec_end_.push_back(sb.start_pos + static_cast<int32_t>(sb.tokens.size()));
    RecurrentState* snap = nullptr;
    if (rec_ckpt_max_ > 0 && sb.snapshot_at > sb.start_pos && sb.snapshot_at <= batch_rec_end_.back()) {
      snap = &rec_snap_[key];
      snap->next_pos = -1;  // valid once this pass completes
      snap->conv.resize(st.conv.size());
      snap->ssm.resize(st.ssm.size());
      snap->ple_prev.resize(st.ple_prev.size());
      snap->ple_conv.resize(st.ple_conv.size());
    }
    batch_snap_.push_back(snap);
    batch_snap_t_.push_back(snap != nullptr ? sb.snapshot_at - sb.start_pos - 1 : -1);
    batch_snap_pos_.push_back(snap != nullptr ? sb.snapshot_at : 0);
  }
  // Keep at most rec_slots_ states (never one of this batch): least recently used first.
  while (rec_states_.size() > static_cast<size_t>(std::max<int32_t>(rec_slots_, static_cast<int32_t>(seqs.size())))) {
    auto victim = rec_states_.end();
    for (auto it = rec_states_.begin(); it != rec_states_.end(); ++it) {
      if (it->second.last_use != rec_clock_ && (victim == rec_states_.end() || it->second.last_use < victim->second.last_use)) {
        victim = it;
      }
    }
    if (victim == rec_states_.end()) break;
    rec_states_.erase(victim);
  }
  return Status::Ok();
}

void Transformer::set_recurrent_checkpoints(int32_t n) {
  rec_ckpt_max_ = std::max(0, n);
  while (static_cast<int32_t>(rec_ckpts_.size()) > rec_ckpt_max_) rec_ckpts_.erase(rec_ckpts_.begin());
  rec_ckpt_stats_.kept = static_cast<int32_t>(rec_ckpts_.size());
}

namespace {
bool starts_with(std::span<const TokenId> s, std::span<const TokenId> prefix) {
  return prefix.size() <= s.size() && std::equal(prefix.begin(), prefix.end(), s.begin());
}
}  // namespace

void Transformer::save_recurrent_checkpoint(uint64_t seq_id, std::span<const TokenId> prefix) {
  const auto n = static_cast<int32_t>(prefix.size());
  if (const auto s = rec_snap_.find(seq_id); s != rec_snap_.end() && s->second.next_pos == n) {
    keep_checkpoint(s->second, prefix);
    rec_snap_.erase(s);
    return;
  }
  const auto it = rec_states_.find(seq_id);
  if (it != rec_states_.end() && it->second.next_pos == n) keep_checkpoint(it->second, prefix);
}

void Transformer::keep_checkpoint(const RecurrentState& st, std::span<const TokenId> prefix) {
  if (rec_ckpt_max_ == 0 || prefix.empty()) return;
  for (RecurrentCheckpoint& c : rec_ckpts_) {
    if (c.tokens.size() == prefix.size() && std::equal(prefix.begin(), prefix.end(), c.tokens.begin())) {
      c.last_use = ++rec_ckpt_clock_;  // already kept
      return;
    }
  }
  if (static_cast<int32_t>(rec_ckpts_.size()) >= rec_ckpt_max_) {
    rec_ckpts_.erase(std::min_element(rec_ckpts_.begin(), rec_ckpts_.end(),
                                      [](const RecurrentCheckpoint& x, const RecurrentCheckpoint& y) {
                                        return x.last_use < y.last_use;
                                      }));
  }
  RecurrentCheckpoint& c = rec_ckpts_.emplace_back();
  c.tokens.assign(prefix.begin(), prefix.end());
  c.state = st;
  c.last_use = ++rec_ckpt_clock_;
  ++rec_ckpt_stats_.saved;
  rec_ckpt_stats_.kept = static_cast<int32_t>(rec_ckpts_.size());
}

void Transformer::stage_recurrent(uint64_t seq_id) {
  if (rec_ckpt_max_ == 0) return;
  const auto it = rec_states_.find(seq_id);
  if (it == rec_states_.end() || it->second.next_pos <= 0) return;
  rec_staged_[seq_id] = it->second;  // vector assignment reuses the copy's buffers
}

void Transformer::commit_recurrent_stage(uint64_t seq_id, std::span<const TokenId> tokens) {
  const auto st = rec_staged_.find(seq_id);
  if (st == rec_staged_.end()) return;
  const int32_t p = st->second.next_pos;
  if (p > 0 && p <= static_cast<int32_t>(tokens.size())) keep_checkpoint(st->second, tokens.first(static_cast<size_t>(p)));
  rec_staged_.erase(st);
}

int32_t Transformer::find_recurrent_checkpoint(std::span<const TokenId> tokens, int32_t max_tokens) const {
  int32_t best = 0;
  for (const RecurrentCheckpoint& c : rec_ckpts_) {
    const auto n = static_cast<int32_t>(c.tokens.size());
    if (n > best && n <= max_tokens && starts_with(tokens, c.tokens)) best = n;
  }
  return best;
}

int32_t Transformer::restore_recurrent_checkpoint(uint64_t seq_id, std::span<const TokenId> tokens, int32_t max_tokens) {
  RecurrentCheckpoint* best = nullptr;
  for (RecurrentCheckpoint& c : rec_ckpts_) {
    const auto n = static_cast<int32_t>(c.tokens.size());
    if (n <= max_tokens && (best == nullptr || n > static_cast<int32_t>(best->tokens.size())) &&
        starts_with(tokens, c.tokens)) {
      best = &c;
    }
  }
  if (best == nullptr) return 0;
  best->last_use = ++rec_ckpt_clock_;
  RecurrentState& st = rec_states_[seq_id];
  st = best->state;
  st.next_pos = static_cast<int32_t>(best->tokens.size());
  st.last_use = rec_clock_;
  ++rec_ckpt_stats_.restored;
  rec_ckpt_stats_.restored_tokens += best->tokens.size();
  return st.next_pos;
}

void Transformer::release_recurrent(uint64_t seq_id) {
  rec_states_.erase(seq_id);
  rec_staged_.erase(seq_id);
  rec_snap_.erase(seq_id);
}

// Gated DeltaNet, as llama.cpp's qwen3next graph with its recurrent
// (token-by-token) delta rule. Per token of a sequence:
//   [Q | K | V] = silu(causal depthwise conv(last conv_kernel inputs)),
//   Q, K L2-normalized per head (Q also by 1/sqrt(head_dim)),
//   per V head h (K/Q head h / (v_heads / k_heads)), with the state S (row i
//   holds the weights that give output i):
//     S *= exp(softplus(alpha_h + dt_bias_h) * A_h)
//     S_i += K * beta_h (V_i - S_i . K),   out_i = S_i . Q,  beta_h = sigmoid(b_h);
//   out = rms_norm(out_h) * norm_w * silu(z_h), then the output projection.
// qwen4exp (llama.cpp's qwen4exp graph) differs in four places: one merged
// [Q | K | V | z] projection, V head h reads K/Q head h % k_heads, beta|alpha
// is all beta then all alpha, and the gate is sigmoid(z_h).
void Transformer::short_conv(const Layer& L, const TensorView& xn, std::span<const SeqBatch> seqs, const TensorView& out,
                             int64_t m) {
  const int64_t H = config_.hidden_size, K = config_.shortconv.l_cache;
  const auto row = [](const TensorView& t, int64_t r) {
    return reinterpret_cast<float*>(static_cast<std::byte*>(t.data()) + r * t.stride(0));
  };
  const TensorView p = rows_of(sc_proj_, m);
  backend_.matmul(xn, L.ssm_in, nullptr, p);
  backend_.synchronize();
  mark(ForwardOp::kQkv);
  // In place: row [b | c | x] becomes [b * x | c | y], y = c * conv(b * x);
  // the kept inputs (oldest first) are the last K - 1 values of b * x.
  const int64_t ri = L.rec_index;
  int64_t r0 = 0;
  for (size_t si = 0; si < seqs.size(); ++si) {
    RecurrentState& st = *batch_rec_[si];
    float* cs = st.conv.data() + ri * (K - 1) * H;
    const auto n = static_cast<int64_t>(seqs[si].tokens.size());
    RecurrentState* snap = batch_snap_[si];
    const int64_t snap_t = batch_snap_t_[si];
    for (int64_t t = 0; t < n; ++t) {
      float* pr = row(p, r0 + t);
      float *b = pr, *cg = pr + H, *x = pr + 2 * H;
      for (int64_t ch = 0; ch < H; ++ch) b[ch] *= x[ch];
      for (int64_t ch = 0; ch < H; ++ch) {
        const float* wc = L.conv_w.data() + ch * K;
        float acc = 0.0f;
        for (int64_t k = 0; k + 1 < K; ++k) acc += cs[k * H + ch] * wc[k];
        acc += b[ch] * wc[K - 1];
        x[ch] = cg[ch] * acc;
      }
      std::copy(cs + H, cs + (K - 1) * H, cs);
      std::copy_n(b, H, cs + (K - 2) * H);
      if (snap != nullptr && t == snap_t) std::copy_n(cs, (K - 1) * H, snap->conv.data() + ri * (K - 1) * H);
    }
    r0 += n;
  }
  backend_.matmul(cols_of(p, 2 * H, H), L.ssm_out, nullptr, out);
}

void Transformer::delta_net(const Layer& L, const TensorView& xn, std::span<const SeqBatch> seqs, const TensorView& out,
                            int64_t m) {
  const DeltaNetConfig& d = config_.delta_net;
  const int64_t hd = d.head_dim, nk = d.k_heads, nv = d.v_heads, rep = nv / nk;
  const int64_t kd = d.key_dim(), C = d.conv_channels(), K = d.conv_kernel;
  const auto row = [](const TensorView& t, int64_t r) {
    return reinterpret_cast<float*>(static_cast<std::byte*>(t.data()) + r * t.stride(0));
  };
  TensorView mix = rows_of(dn_mix_, m), z = rows_of(dn_z_, m);
  const TensorView ba = rows_of(dn_ba_, m), o = rows_of(dn_o_, m);
  if (present(L.ssm_qkvz)) {
    // qwen4exp: one projection, [Q | K | V] then z; both read in place.
    const TensorView p = rows_of(dn_proj_, m);
    backend_.matmul(xn, L.ssm_qkvz, nullptr, p);
    mix = cols_of(p, 0, C);
    z = cols_of(p, C, d.value_dim());
  } else if (present(L.ssm_in)) {
    // Older GGUFs: one projection, per K head [q | k | v (rep heads) | z (rep heads)].
    const TensorView p = rows_of(dn_proj_, m);
    backend_.matmul(xn, L.ssm_in, nullptr, p);
    const int64_t gw = 2 * hd + 2 * rep * hd;
    for (int64_t r = 0; r < m; ++r) {
      const float* src = row(p, r);
      float* dst = row(mix, r);
      float* zr = row(z, r);
      for (int64_t g = 0; g < nk; ++g) {
        const float* sg = src + g * gw;
        std::copy_n(sg, hd, dst + g * hd);
        std::copy_n(sg + hd, hd, dst + kd + g * hd);
        std::copy_n(sg + 2 * hd, rep * hd, dst + 2 * kd + g * rep * hd);
        std::copy_n(sg + 2 * hd + rep * hd, rep * hd, zr + g * rep * hd);
      }
    }
  } else {
    backend_.matmul(xn, L.ssm_qkv, nullptr, mix);
    backend_.matmul(xn, L.ssm_z, nullptr, z);
  }
  if (present(L.ssm_ba)) {
    backend_.matmul(xn, L.ssm_ba, nullptr, ba);
  } else {
    backend_.matmul(xn, L.ssm_beta, nullptr, cols_of(ba, 0, nv));
    backend_.matmul(xn, L.ssm_alpha, nullptr, cols_of(ba, nv, nv));
  }
  mark(ForwardOp::kQkv);

  const float eps = config_.norm_eps, q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
  const auto sigmoid = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
  // The K/Q head of V head h, and where its beta and alpha are in a beta|alpha row.
  const auto k_head = [&](int64_t h) { return d.tiled_heads ? h % nk : h / rep; };
  const auto beta_at = [&](int64_t h) { return d.ba_concat ? h : (h / rep) * 2 * rep + h % rep; };
  const auto alpha_at = [&](int64_t h) { return d.ba_concat ? nv + h : (h / rep) * 2 * rep + rep + h % rep; };
  const auto l2_normalize = [&](float* v, float extra) {
    double ss = 0;
    for (int64_t i = 0; i < hd; ++i) ss += static_cast<double>(v[i]) * v[i];
    const float inv = extra / std::sqrt(static_cast<float>(ss) + eps);  // llama.cpp: rms_norm(eps / n) / sqrt(n)
    for (int64_t i = 0; i < hd; ++i) v[i] *= inv;
  };
  const int64_t ri = L.rec_index;
  int64_t r0 = 0;
  for (size_t si = 0; si < seqs.size(); ++si) {
    RecurrentState& st = *batch_rec_[si];
    float* cs = st.conv.data() + ri * (K - 1) * C;
    float* S = st.ssm.data() + ri * nv * hd * hd;
    const auto n = static_cast<int64_t>(seqs[si].tokens.size());
    RecurrentState* snap = batch_snap_[si];
    const int64_t snap_t = batch_snap_t_[si];
    // 1. In token order: the convolution (its window moves token by token),
    //    Q/K normalization, and each head's beta and decay.
    for (int64_t t = 0; t < n; ++t) {
      const int64_t r = r0 + t;
      const float* xr = row(mix, r);
      float* y = dn_conv_.data() + r * C;
      // Causal depthwise convolution: taps 0..K-2 over the kept inputs (oldest first), tap K-1 over this one.
      for (int64_t ch = 0; ch < C; ++ch) {
        const float* wc = L.conv_w.data() + ch * K;
        float acc = wc[K - 1] * xr[ch];
        for (int64_t k = 0; k + 1 < K; ++k) acc += wc[k] * cs[k * C + ch];
        y[ch] = silu(acc);
      }
      if (K > 1) {
        std::copy(cs + C, cs + (K - 1) * C, cs);
        std::copy_n(xr, C, cs + (K - 2) * C);
        if (snap != nullptr && t == snap_t) std::copy_n(cs, (K - 1) * C, snap->conv.data() + ri * (K - 1) * C);
      }
      for (int64_t g = 0; g < nk; ++g) {
        l2_normalize(y + g * hd, q_scale);
        l2_normalize(y + kd + g * hd, 1.0f);
      }
      const float* bar = row(ba, r);
      for (int64_t h = 0; h < nv; ++h) {
        const float a = bar[alpha_at(h)] + L.dt_bias[static_cast<size_t>(h)];
        const float softplus = a > 20.0f ? a : std::log1p(std::exp(a));
        dn_beta_[static_cast<size_t>(r * nv + h)] = sigmoid(bar[beta_at(h)]);
        dn_decay_[static_cast<size_t>(r * nv + h)] = std::exp(softplus * L.ssm_a[static_cast<size_t>(h)]);
      }
    }
    // 2. The heads are independent: each runs the delta rule over the tokens
    //    in order, then its gated RMSNorm.
    backend_.host_parallel_for(static_cast<size_t>(nv), [&](size_t h0, size_t h1) {
      for (auto h = static_cast<int64_t>(h0); h < static_cast<int64_t>(h1); ++h) {
        const int64_t g = k_head(h);
        float* Sh = S + h * hd * hd;
        for (int64_t t = 0; t < n; ++t) {
          const int64_t r = r0 + t;
          const float* y = dn_conv_.data() + r * C;
          const float* q = y + g * hd;
          const float* k = y + kd + g * hd;
          const float* v = y + 2 * kd + h * hd;
          const float beta = dn_beta_[static_cast<size_t>(r * nv + h)];
          const float decay = dn_decay_[static_cast<size_t>(r * nv + h)];
          float* oh = row(o, r) + h * hd;
          for (int64_t i = 0; i < hd; ++i) {
            float* si_row = Sh + i * hd;
            float sk = 0.0f;
            for (int64_t c = 0; c < hd; ++c) {
              si_row[c] *= decay;
              sk += si_row[c] * k[c];
            }
            const float delta = (v[i] - sk) * beta;
            float acc = 0.0f;
            for (int64_t c = 0; c < hd; ++c) {
              si_row[c] += k[c] * delta;
              acc += si_row[c] * q[c];
            }
            oh[i] = acc;
          }
          double ss = 0;
          for (int64_t i = 0; i < hd; ++i) ss += static_cast<double>(oh[i]) * oh[i];
          const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(hd)) + eps);
          const float* zh = row(z, r) + h * hd;
          for (int64_t i = 0; i < hd; ++i) {
            oh[i] = oh[i] * inv * L.ssm_norm[static_cast<size_t>(i)] * (d.gate_sigmoid ? sigmoid(zh[i]) : silu(zh[i]));
          }
          if (snap != nullptr && t == snap_t) std::copy_n(Sh, hd * hd, snap->ssm.data() + (ri * nv + h) * hd * hd);
        }
      }
    });
    r0 += n;
  }
  mark(ForwardOp::kAttention);
  backend_.matmul(o, L.ssm_out, nullptr, out);
}

// Hyper-connection mixer, as llama.cpp's qwen4exp build_hc_mix. Per row, with
// the residual as `streams` parallel rows R_s of `hidden`:
//   xn_s = rms_norm(R_s) * gamma_s  (the converter folded gamma to 1 + w),
//   lo = silu(W_down xn / streams),  gate = W_up lo,
//   out_i = mean_s(xn_s,i * sigmoid(gate_s,i)),
//   inject = W_inject xn, and the block output's weight on stream s is
//   2 * sigmoid(inject_s / streams) (a zero inject is a plain residual add).
void Transformer::hc_mix(const HcMixer& M, const TensorView& res, const TensorView& out, int64_t m, bool inject) {
  const int64_t H = config_.hidden_size, S = config_.hyper.streams, r = config_.hyper.low_rank;
  const float eps = config_.norm_eps, inv_s = 1.0f / static_cast<float>(S);
  const auto row = [](const TensorView& t, int64_t i) {
    return reinterpret_cast<float*>(static_cast<std::byte*>(t.data()) + i * t.stride(0));
  };
  const auto sigmoid = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
  const TensorView xn = rows_of(hc_xn_, m), lo = rows_of(hc_lo_, m), gate = rows_of(hc_gate_, m);
  backend_.host_parallel_for(static_cast<size_t>(m), [&](size_t r0, size_t r1) {
    for (auto i = static_cast<int64_t>(r0); i < static_cast<int64_t>(r1); ++i) {
      const float* src = row(res, i);
      float* dst = row(xn, i);
      for (int64_t s = 0; s < S; ++s) {
        double ss = 0;
        for (int64_t j = 0; j < H; ++j) ss += static_cast<double>(src[s * H + j]) * src[s * H + j];
        const float k = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(H)) + eps);
        for (int64_t j = 0; j < H; ++j) dst[s * H + j] = src[s * H + j] * k * M.norm[static_cast<size_t>(s * H + j)];
      }
    }
  });
  const TensorView di = rows_of(hc_di_, m);
  if (present(M.down_inject)) {
    backend_.matmul(xn, M.down_inject, nullptr, di);  // down rows, then inject rows
    for (int64_t i = 0; i < m; ++i) std::copy_n(row(di, i), r, row(lo, i));
  } else {
    backend_.matmul(xn, M.down, nullptr, lo);
    if (inject) backend_.matmul(xn, M.inject, nullptr, cols_of(di, r, S));
  }
  for (int64_t i = 0; i < m; ++i) {
    float* li = row(lo, i);
    for (int64_t j = 0; j < r; ++j) {
      const float v = li[j] * inv_s;
      li[j] = v / (1.0f + std::exp(-v));
    }
  }
  backend_.matmul(lo, M.up, nullptr, gate);
  backend_.host_parallel_for(static_cast<size_t>(m), [&](size_t r0, size_t r1) {
    for (auto i = static_cast<int64_t>(r0); i < static_cast<int64_t>(r1); ++i) {
      const float* x = row(xn, i);
      const float* g = row(gate, i);
      float* y = row(out, i);
      for (int64_t j = 0; j < H; ++j) {
        float acc = x[j] * sigmoid(g[j]);
        for (int64_t s = 1; s < S; ++s) acc += x[s * H + j] * sigmoid(g[s * H + j]);
        y[j] = acc * inv_s;
      }
      if (inject) {
        const float* inj = row(di, i) + r;
        for (int64_t s = 0; s < S; ++s) hc_w_[static_cast<size_t>(i * S + s)] = 2.0f * sigmoid(inj[s] * inv_s);
      }
    }
  });
}

void Transformer::hc_combine(const TensorView& y, int64_t m) {
  const int64_t H = config_.hidden_size, S = config_.hyper.streams;
  const TensorView res = rows_of(hc_res_, m);
  backend_.host_parallel_for(static_cast<size_t>(m), [&](size_t r0, size_t r1) {
    for (auto i = static_cast<int64_t>(r0); i < static_cast<int64_t>(r1); ++i) {
      const auto* yi = reinterpret_cast<const float*>(static_cast<const std::byte*>(y.data()) + i * y.stride(0));
      auto* ri = reinterpret_cast<float*>(static_cast<std::byte*>(res.data()) + i * res.stride(0));
      for (int64_t s = 0; s < S; ++s) {
        const float w = hc_w_[static_cast<size_t>(i * S + s)];
        for (int64_t j = 0; j < H; ++j) ri[s * H + j] += yi[j] * w;
      }
    }
  });
}

// PLE n-gram hashing, as llama.cpp's qwen4exp PLE input (host side, uint64
// with wraparound): the token's context is itself then its predecessors in
// the sequence, newest first; a missing predecessor (sequence start) or an
// EOS cuts the context there, and the cut positions read as EOS (an EOS token
// does not cut its own context).
void Transformer::ple_hash(std::span<const SeqBatch> seqs) {
  const PleConfig& p = config_.ple;
  const int64_t n_prev = p.ngram_size - 1, nh = p.num_heads(), per = p.heads_per_ngram, eos = p.eos_token;
  std::array<int64_t, 16> ctx{};
  std::array<int32_t, 16> tail{};
  int64_t r = 0;
  for (size_t si = 0; si < seqs.size(); ++si) {
    RecurrentState& st = *batch_rec_[si];
    const std::span<const TokenId> toks = seqs[si].tokens;
    const auto n = static_cast<int64_t>(toks.size());
    // Token i of the batch, or (i < 0) of the sequence's earlier tokens.
    const auto token_at = [&](int64_t i) -> int64_t {
      return i >= 0 ? toks[static_cast<size_t>(i)] : st.ple_prev[static_cast<size_t>(n_prev + i)];
    };
    for (int64_t t = 0; t < n; ++t, ++r) {
      ctx[0] = toks[static_cast<size_t>(t)];
      bool cut = false;
      for (int64_t s = 1; s <= n_prev; ++s) {
        const int64_t v = cut ? -1 : token_at(t - s);
        cut = cut || v < 0 || v == eos;
        ctx[static_cast<size_t>(s)] = cut ? eos : v;
      }
      for (int64_t g = 2; g <= p.ngram_size; ++g) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * static_cast<uint64_t>(p.layer_multipliers[0]);
        for (int64_t j = 1; j < g; ++j) {
          mixed ^= static_cast<uint64_t>(ctx[static_cast<size_t>(j)]) * static_cast<uint64_t>(p.layer_multipliers[static_cast<size_t>(j)]);
        }
        for (int64_t k = 0; k < per; ++k) {
          const auto h = static_cast<size_t>((g - 2) * per + k);
          ple_rows_[static_cast<size_t>(r * nh) + h] = static_cast<TokenId>(
              mixed % static_cast<uint64_t>(p.head_vocab_sizes[h]) + static_cast<uint64_t>(p.head_offsets[h]));
        }
      }
    }
    if (RecurrentState* snap = batch_snap_[si]) {
      const int64_t end = batch_snap_t_[si] + 1;
      for (int64_t k = 0; k < n_prev; ++k) snap->ple_prev[static_cast<size_t>(k)] = static_cast<int32_t>(token_at(end - n_prev + k));
    }
    for (int64_t k = 0; k < n_prev; ++k) tail[static_cast<size_t>(k)] = static_cast<int32_t>(token_at(n - n_prev + k));
    std::copy_n(tail.begin(), n_prev, st.ple_prev.begin());
  }
  // The rows are needed at the first PLE layer: start reading them now.
  if (ple_prefetch_) {
    const int64_t row_bytes = p.head_dim / dtype_block_elems(ple_table_.dtype()) * dtype_block_bytes(ple_table_.dtype());
    const auto* base = static_cast<const std::byte*>(ple_table_.data());
    for (int64_t i = 0; i < r * nh; ++i) {
      dynacore::advise_file_pages(base + static_cast<int64_t>(ple_rows_[static_cast<size_t>(i)]) * row_bytes,
                                  static_cast<size_t>(row_bytes), dynacore::PageAdvice::kWillNeed);
    }
  }
}

// PLE block, as llama.cpp's qwen4exp build_ple. Per row, with e the gathered
// rows, the streams R_s and grouped (per-stream) RMSNorms:
//   key = W_key e, value = W_value e,
//   score_s = (norm(key)_s . norm(R)_s) / sqrt(hidden),
//   gate_s = sigmoid(sign(score_s) sqrt(max(|score_s|, 1e-6))),  G_s = value * gate_s,
//   c = silu(causal depthwise conv(norm(G)), kernel conv_kernel, dilation ngram_size),
//   R_s += G_s + c_s.
void Transformer::ple_block(const Layer& L, std::span<const SeqBatch> seqs, int64_t m) {
  const ModelConfig& c = config_;
  const PleConfig& p = c.ple;
  const int64_t H = c.hidden_size, S = c.hyper.streams, D = S * H, nh = p.num_heads(), hd = p.head_dim;
  const int64_t K = p.conv_kernel, dil = p.ngram_size, hist = p.conv_history();
  const float eps = c.norm_eps, inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
  const auto row = [](const TensorView& t, int64_t i) {
    return reinterpret_cast<float*>(static_cast<std::byte*>(t.data()) + i * t.stride(0));
  };
  const auto rms_inv = [&](const float* x) {
    double ss = 0;
    for (int64_t j = 0; j < H; ++j) ss += static_cast<double>(x[j]) * x[j];
    return 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(H)) + eps);
  };
  const TensorView emb = rows_of(ple_emb_, m), key = rows_of(ple_key_, m), val = rows_of(ple_val_, m);
  const TensorView res = rows_of(hc_res_, m);
  backend_.embedding(ple_table_, std::span<const TokenId>(ple_rows_).first(static_cast<size_t>(m * nh)),
                     view2d(emb.data(), m * nh, hd, hd * 4));
  backend_.matmul(emb, L.ple_key, nullptr, key);
  backend_.matmul(emb, L.ple_value, nullptr, val);
  backend_.host_parallel_for(static_cast<size_t>(m), [&](size_t r0, size_t r1) {
    for (auto i = static_cast<int64_t>(r0); i < static_cast<int64_t>(r1); ++i) {
      const float* k = row(key, i);
      const float* q = row(res, i);
      const float* v = row(val, i);
      float* g = ple_g_.data() + i * D;
      float* cn = ple_cn_.data() + i * D;
      for (int64_t s = 0; s < S; ++s) {
        const int64_t o = s * H;
        const float ki = rms_inv(k + o), qi = rms_inv(q + o);
        double dot = 0;
        for (int64_t j = 0; j < H; ++j) {
          dot += static_cast<double>(k[o + j] * ki * L.ple_norm_key[static_cast<size_t>(o + j)]) *
                 (q[o + j] * qi * L.ple_norm_query[static_cast<size_t>(o + j)]);
        }
        const float sc = static_cast<float>(dot) * inv_sqrt_h;
        const float sgn = sc > 0 ? 1.0f : (sc < 0 ? -1.0f : 0.0f);
        const float gate = 1.0f / (1.0f + std::exp(-sgn * std::sqrt(std::max(std::fabs(sc), 1e-6f))));
        for (int64_t j = 0; j < H; ++j) g[o + j] = v[j] * gate;
        const float gi = rms_inv(g + o);
        for (int64_t j = 0; j < H; ++j) cn[o + j] = g[o + j] * gi * L.ple_norm_conv[static_cast<size_t>(o + j)];
      }
    }
  });
  // The convolution runs over each sequence's tokens after its kept history.
  int64_t r0 = 0;
  for (size_t si = 0; si < seqs.size(); ++si) {
    float* hs = batch_rec_[si]->ple_conv.data() + L.ple_index * hist * D;
    const auto n = static_cast<int64_t>(seqs[si].tokens.size());
    float* snap_hs = batch_snap_[si] != nullptr ? batch_snap_[si]->ple_conv.data() + L.ple_index * hist * D : nullptr;
    const int64_t snap_end = batch_snap_t_[si] + 1;
    backend_.host_parallel_for(static_cast<size_t>(D), [&](size_t c0, size_t c1) {
      for (auto ch = static_cast<int64_t>(c0); ch < static_cast<int64_t>(c1); ++ch) {
        const float* wc = L.ple_conv_w.data() + ch * K;
        const auto x_at = [&](int64_t t) { return t >= 0 ? ple_cn_[static_cast<size_t>((r0 + t) * D + ch)] : hs[(hist + t) * D + ch]; };
        for (int64_t t = 0; t < n; ++t) {
          float acc = x_at(t - (K - 1) * dil) * wc[0];
          for (int64_t k = 1; k < K; ++k) acc += x_at(t - (K - 1 - k) * dil) * wc[k];
          const float conv = acc / (1.0f + std::exp(-acc));
          row(res, r0 + t)[ch] += ple_g_[static_cast<size_t>((r0 + t) * D + ch)] + conv;
        }
        if (snap_hs != nullptr) {
          for (int64_t e = 0; e < hist; ++e) snap_hs[e * D + ch] = x_at(snap_end - hist + e);
        }
        // Keep the last `hist` normalized inputs (reads run ahead of writes).
        for (int64_t e = 0; e < hist; ++e) hs[e * D + ch] = x_at(n - hist + e);
      }
    });
    r0 += n;
  }
}

void Transformer::norm(const TensorView& x, const TensorView& w, const TensorView& b, const TensorView& y) {
  if (config_.norm == NormType::kRmsNorm) {
    backend_.rms_norm(x, w, config_.norm_eps, y);
  } else {
    backend_.layer_norm(x, w, present(b) ? &b : nullptr, config_.norm_eps, y);
  }
}

std::string_view forward_op_name(ForwardOp op) {
  static constexpr std::string_view kNames[] = {"embed",   "norm",     "qkv",     "rope+qknorm", "kv_store", "attention",
                                                "attn_out", "mlp_up",   "act",     "mlp_down",    "moe_route", "moe_experts",
                                                "moe_gather_scatter", "lm_head"};
  static_assert(std::size(kNames) == static_cast<size_t>(ForwardOp::kCount));
  return kNames[static_cast<size_t>(op)];
}

void Transformer::mark(ForwardOp op) {
  if (!profiling_) return;
  const int64_t now = now_ns();
  profile_.ns[static_cast<size_t>(op)] += now - mark_ns_;
  mark_ns_ = now;
}

Status Transformer::forward(std::span<const TokenId> tokens, std::span<const int32_t> positions, KvBlockPool& cache,
                            std::span<const int32_t> block_table, std::span<float> logits) {
  if (tokens.empty() || positions.size() != tokens.size()) return InvalidArgument("forward: empty or mismatched batch");
  for (size_t i = 1; i < positions.size(); ++i) {
    if (positions[i] != positions[0] + static_cast<int32_t>(i)) {
      return InvalidArgument("forward: positions must be consecutive");
    }
  }
  const SeqBatch one{tokens, positions[0], block_table, true};
  return forward_batch({&one, 1}, cache, logits);
}

Status Transformer::forward_batch(std::span<const SeqBatch> seqs, KvBlockPool& cache, std::span<float> logits,
                                  const ExecutionPlan* plan) {
  return forward_impl(seqs, cache, logits, {}, plan);
}

Status Transformer::load_cls_head(const TensorRegistry& w) {
  const ModelConfig& c = config_;
  auto host = [](const Tensor& t, std::vector<float>& out) -> Status {
    out.resize(static_cast<size_t>(t.numel()));
    if (!dequantize_row(t.dtype(), t.data(), out.data(), t.numel())) {
      return Unsupported("classifier head dtype " + std::string(dtype_name(t.dtype())));
    }
    return Status::Ok();
  };
  int64_t in = c.hidden_size;
  if (const Tensor* d = w.find(TensorRole::kClsDense)) {
    if (d->shape().rank() != 2 || d->shape()[1] != in) {
      return InvalidArgument("weight cls_dense has shape " + d->shape().to_string() + ", expected [n, " +
                             std::to_string(in) + "]");
    }
    ENGINE_RETURN_IF_ERROR(host(*d, cls_w_));
    in = d->shape()[0];
    if (const Tensor* b = w.find(TensorRole::kClsDenseBias)) {
      if (b->numel() != in) return InvalidArgument("weight cls_dense_bias has shape " + b->shape().to_string());
      ENGINE_RETURN_IF_ERROR(host(*b, cls_b_));
    }
  }
  cls_hidden_ = in;
  const Tensor* o = w.find(TensorRole::kClsOut);
  if (o == nullptr) return NotFound("reranker without a classifier head (cls.output.weight)");
  // [labels, in], or [in] for a single label (ms-marco-MiniLM).
  if (o->numel() != static_cast<int64_t>(c.cls_out_count) * in || o->shape()[o->shape().rank() - 1] != in) {
    return InvalidArgument("weight cls_out has shape " + o->shape().to_string() + ", expected [" +
                           std::to_string(c.cls_out_count) + ", " + std::to_string(in) + "]");
  }
  ENGINE_RETURN_IF_ERROR(host(*o, cls_out_w_));
  if (const Tensor* b = w.find(TensorRole::kClsOutBias)) {
    if (b->numel() != c.cls_out_count) return InvalidArgument("weight cls_out_bias has shape " + b->shape().to_string());
    ENGINE_RETURN_IF_ERROR(host(*b, cls_out_b_));
  }
  return Status::Ok();
}

Status Transformer::forward_embed(std::span<const TokenId> tokens, KvBlockPool& cache,
                                  std::span<const int32_t> block_table, std::span<float> out,
                                  std::span<const int32_t> token_types) {
  if (!config_.is_embedding()) {
    return Unsupported("model is not an embedding model (no pooling_type configured)");
  }
  if (tokens.empty()) return InvalidArgument("embed: empty token list");
  const auto dim = static_cast<size_t>(config_.embedding_dim());
  if (out.size() != dim) {
    return InvalidArgument("embed: output buffer must have length " + std::to_string(dim));
  }
  if (!token_types.empty()) {
    if (token_types.size() != tokens.size()) return InvalidArgument("embed: one token type per token");
    for (int32_t t : token_types) {
      if (t < 0 || t >= token_type_count()) return InvalidArgument("embed: token type out of range");
    }
  }
  const SeqBatch one{tokens, 0, block_table, /*want_logits=*/false};
  embed_token_types_ = token_types;
  Status st = forward_impl({&one, 1}, cache, {}, out, nullptr);
  embed_token_types_ = {};
  return st;
}

Status Transformer::forward_impl(std::span<const SeqBatch> seqs, KvBlockPool& cache, std::span<float> logits,
                                 std::span<float> embed_out, const ExecutionPlan* plan) {
  const ModelConfig& c = config_;
  const bool do_embed = !embed_out.empty();
  // --- validate and flatten the batch ---
  batch_tokens_.clear();
  batch_pos_.clear();
  batch_seq_.clear();
  batch_seq_len_.clear();
  logit_rows_.clear();
  media_rows_.clear();
  batch_key_end_.clear();
  const int32_t bs = cache.geometry().block_size;
  for (size_t si = 0; si < seqs.size(); ++si) {
    const SeqBatch& sb = seqs[si];
    if (sb.tokens.empty()) return InvalidArgument("forward: sequence with no tokens");
    if (batch_tokens_.size() + sb.tokens.size() > static_cast<size_t>(max_batch_)) {
      return InvalidArgument("forward: batch exceeds max_batch_tokens (" + std::to_string(max_batch_) + ")");
    }
    const int64_t last = static_cast<int64_t>(sb.start_pos) + static_cast<int64_t>(sb.tokens.size()) - 1;
    if (sb.start_pos < 0 || last / bs >= static_cast<int64_t>(sb.block_table.size())) {
      return InvalidArgument("forward: position " + std::to_string(last) + " has no KV block");
    }
    for (size_t i = 0; i < sb.tokens.size(); ++i) {
      const TokenId t = sb.tokens[i];
      if (t < 0 || t >= c.vocab_size) return InvalidArgument("forward: token id " + std::to_string(t) + " out of range");
      batch_tokens_.push_back(t);
      batch_pos_.push_back(sb.start_pos + static_cast<int32_t>(i));
      batch_seq_.push_back(static_cast<int32_t>(si));
      if (sb.media != nullptr) {
        if (const float* row = sb.media->row(batch_pos_.back())) {
          media_rows_.emplace_back(static_cast<int64_t>(batch_tokens_.size()) - 1, row);
        }
      }
    }
    if (sb.media != nullptr && sb.media->width != c.input_embedding_width()) {
      return InvalidArgument("forward: image rows have " + std::to_string(sb.media->width) + " values, the model takes " +
                             std::to_string(c.input_embedding_width()));
    }
    // Bidirectional media rows: every row of the segment sees the whole
    // segment, so the segment must be in this pass whole.
    if (sb.media != nullptr && !do_embed) {
      const int32_t first = sb.start_pos, end = sb.start_pos + static_cast<int32_t>(sb.tokens.size());
      for (const MediaSegment& seg : sb.media->segments) {
        if (!seg.bidirectional || seg.end() <= first || seg.start >= end) continue;
        if (seg.start < first || seg.end() > end) {
          return InvalidArgument("forward: an image whose rows attend to each other must be in one pass (rows " +
                                 std::to_string(seg.start) + ".." + std::to_string(seg.end() - 1) + ", pass " +
                                 std::to_string(first) + ".." + std::to_string(end - 1) + ")");
        }
        if (batch_key_end_.empty()) {
          batch_key_end_.resize(batch_pos_.size());
          for (size_t r = 0; r < batch_pos_.size(); ++r) batch_key_end_[r] = batch_pos_[r] + 1;
        }
      }
      if (!batch_key_end_.empty()) {
        batch_key_end_.resize(batch_pos_.size());
        const size_t base = batch_pos_.size() - sb.tokens.size();
        for (size_t i = 0; i < sb.tokens.size(); ++i) {
          const int32_t p = batch_pos_[base + i];
          int32_t ke = p + 1;
          for (const MediaSegment& seg : sb.media->segments) {
            if (p < seg.start) break;
            if (seg.bidirectional && p < seg.end()) ke = seg.end();
          }
          batch_key_end_[base + i] = ke;
        }
      }
    } else if (!batch_key_end_.empty()) {
      batch_key_end_.resize(batch_pos_.size());
      const size_t base = batch_pos_.size() - sb.tokens.size();
      for (size_t i = 0; i < sb.tokens.size(); ++i) batch_key_end_[base + i] = batch_pos_[base + i] + 1;
    }
    batch_seq_len_.push_back(static_cast<int32_t>(sb.tokens.size()));
    if (sb.want_logits && !do_embed) {
      if (sb.logits_last < 1 || static_cast<size_t>(sb.logits_last) > sb.tokens.size()) {
        return InvalidArgument("forward: logits_last must be in [1, tokens]");
      }
      const auto end = static_cast<int32_t>(batch_tokens_.size());
      for (int32_t r = end - sb.logits_last; r < end; ++r) logit_rows_.push_back(r);
    }
  }
  if (batch_tokens_.empty()) return InvalidArgument("forward: empty batch");
  // Image rows are written on the host, into device memory that lives there
  // (the CPU device, or the recorder over it after a sync point).
  if (!media_rows_.empty() && backend_.device().type != DeviceType::kCpu) {
    return Unsupported("image input runs on the CPU only");
  }
  if (c.rope.mrope()) {
    // Section-major: [t of every row][h ...][w ...][e ...].
    const size_t n = batch_pos_.size();
    batch_rope_pos_.resize(4 * n);
    size_t r = 0;
    for (const SeqBatch& sb : seqs) {
      for (size_t i = 0; i < sb.tokens.size(); ++i, ++r) {
        int32_t p4[4];
        MediaInput::rope_position(sb.media, batch_pos_[r], p4);
        for (size_t s = 0; s < 4; ++s) batch_rope_pos_[s * n + r] = p4[s];
      }
    }
  }
  if (c.has_recurrent()) ENGINE_RETURN_IF_ERROR(bind_recurrent_states(seqs));
  if (c.ple.enabled()) ple_hash(seqs);
  if (!do_embed && logits.size() != logit_rows_.size() * static_cast<size_t>(c.vocab_size)) {
    return InvalidArgument("forward: logits buffer must hold " + std::to_string(logit_rows_.size()) + " rows");
  }
  const auto m = static_cast<int64_t>(batch_tokens_.size());
  // How this exact batch runs on this hardware (DD-051).
  kernels_ = plan ? plan->kernels : planner_->plan(seqs).kernels;
  backend_.set_kernel_plan(kernels_);
  // The down projection may run without int8 activations (outlier channels).
  KernelPlan down_kernels = kernels_;
  if (!kernels_.int8_ffn_down) {
    // int16 activations instead, while int8 decode is on (DD-076), for as
    // many rows as the int8 decode kernels take (a speculative step verifies
    // k + 1 rows; the int16 kernels compute each row independently).
    if (kernels_.int16_ffn_down && kernels_.int8_decode_max_rows > 0) {
      down_kernels.int16_decode_max_rows = std::max(kernels_.int8_decode_max_rows, kernels_.int8_superblock_max_rows);
    }
    down_kernels.int8_decode_max_rows = 0;
  }
  const bool switch_for_down = !(down_kernels == kernels_);
  const std::span<const TokenId> tokens = batch_tokens_;
  const std::span<const int32_t> positions = batch_pos_;
  const std::span<const int32_t> row_seq = batch_seq_;

  const int64_t q_dim = static_cast<int64_t>(c.num_heads) * c.head_dim;
  const int64_t k_dim = static_cast<int64_t>(c.num_kv_heads) * c.head_dim;
  const int64_t v_dim = static_cast<int64_t>(c.num_kv_heads) * c.head_dim_v;
  const float attn_scale = c.attn_scale > 0 ? c.attn_scale : 1.0f / std::sqrt(static_cast<float>(c.head_dim));
  const float* freq_factors = rope_freq_factors_.empty() ? nullptr : rope_freq_factors_.data();

  const TensorView x = rows_of(x_, m), xn = rows_of(xn_, m), qkv = rows_of(qkv_, m);
  const TensorView attn_full = rows_of(attn_, m), o = rows_of(o_, m);
  const TensorView ff_a_full = rows_of(ff_a_, m), ff_b_full = rows_of(ff_b_, m);
  TensorView attn = attn_full, ff_a = ff_a_full, ff_b = ff_b_full;
  const bool qk_sep = q_sep_.data() != nullptr;
  const TensorView q_full = qk_sep ? rows_of(q_sep_, m) : cols_of(qkv, 0, q_dim);
  const TensorView k_full = qk_sep ? rows_of(k_sep_, m) : cols_of(qkv, q_dim, k_dim);
  const TensorView v_full = cols_of(qkv, q_dim + k_dim, v_dim);
  TensorView q = q_full, k = k_full, v = v_full;
  int64_t ff = c.intermediate_size;
  int32_t hd = c.head_dim, nkv = c.num_kv_heads;

  if (profiling_) {
    mark_ns_ = now_ns();
    ++profile_.calls;
    profile_.rows += static_cast<uint64_t>(m);
  }
  backend_.embedding(tok_embd_, tokens, x);
  if (c.embedding_scale != 1.0f) backend_.scale(x, c.embedding_scale);
  if (present(token_types_)) {
    if (embed_token_types_.size() == static_cast<size_t>(m)) {
      token_type_zeros_.assign(embed_token_types_.begin(), embed_token_types_.end());
    } else {
      token_type_zeros_.assign(static_cast<size_t>(m), 0);
    }
    backend_.embedding(token_types_, token_type_zeros_, xn);
    backend_.add(x, xn, x);
  }
  if (present(pos_embd_)) {
    backend_.embedding(pos_embd_, positions, xn);
    backend_.add(x, xn, x);
  }
  if (present(token_embd_norm_)) norm(x, token_embd_norm_, token_embd_norm_b_, x);
  // Image rows replace the token embeddings (unscaled, as llama.cpp feeds them).
  if (!media_rows_.empty()) backend_.synchronize();
  for (const auto& [r, row] : media_rows_) {
    std::copy_n(row, c.hidden_size, reinterpret_cast<float*>(static_cast<std::byte*>(x.data()) + r * x.stride(0)));
  }
  // Gemma 4 per-layer inputs: table rows * sqrt(dim / 2) plus the embedding's
  // projection, RMS-normed per layer (the 1 / sqrt(hidden) projection scale
  // folded into the epsilon, as llama.cpp) times norm_w / sqrt(2).
  if (c.per_layer_input_dim > 0) {
    const int64_t pd = c.per_layer_input_dim, nl = c.num_layers;
    const TensorView pin = rows_of(pl_in_, m), pp = rows_of(pl_tmp_, m);
    if (c.per_layer_input_no_table) {
      // EmbeddingGemma-2: RMS norm of proj(x) / sqrt(hidden) alone.
      backend_.matmul(x, pl_model_proj_, nullptr, pin);
      backend_.scale(pin, 1.0f / std::sqrt(static_cast<float>(c.hidden_size)));
      const TensorView pinl = view2d(pin.data(), m * nl, pd, pd * 4);
      backend_.rms_norm(pinl, pl_proj_norm_, c.norm_eps, pinl);
    } else {
    // Image rows take the padding token's (id 0) row, as llama.cpp.
    std::span<const TokenId> pl_ids = tokens;
    if (!media_rows_.empty()) {
      pl_tokens_.assign(tokens.begin(), tokens.end());
      for (const auto& mr : media_rows_) pl_tokens_[static_cast<size_t>(mr.first)] = 0;
      pl_ids = pl_tokens_;
    }
    backend_.embedding(pl_tok_, pl_ids, pin);
    backend_.scale(pin, std::sqrt(static_cast<float>(pd)) / std::sqrt(2.0f));
    backend_.matmul(x, pl_model_proj_, nullptr, pp);
    const TensorView ppl = view2d(pp.data(), m * nl, pd, pd * 4);
    backend_.rms_norm(ppl, pl_proj_norm_, c.norm_eps * static_cast<float>(c.hidden_size), ppl);
    backend_.add(pin, pp, pin);
    }
  }
  // Hyper-connections: every residual stream starts as the embedding; the
  // blocks then read and write the streams (hc_mix / hc_combine), not x.
  const bool hc = c.hyper.enabled();
  const TensorView hc_res = hc ? rows_of(hc_res_, m) : TensorView();
  if (hc) {
    const int64_t H = c.hidden_size;
    for (int64_t r = 0; r < m; ++r) {
      const auto* src = reinterpret_cast<const float*>(static_cast<const std::byte*>(x.data()) + r * x.stride(0));
      auto* dst = reinterpret_cast<float*>(static_cast<std::byte*>(hc_res.data()) + r * hc_res.stride(0));
      for (int32_t s = 0; s < c.hyper.streams; ++s) std::copy_n(src, H, dst + s * H);
    }
  }
  const auto residual_add = [&](const TensorView& y) {
    if (hc) {
      hc_combine(y, m);
    } else {
      backend_.add(x, y, x);
    }
  };
  mark(ForwardOp::kEmbed);

  // Devices that execute deferred (compiled steps, GPU) report a failed step
  // here: its logits must not be used.
  const auto finish = [&]() -> Status {
    // Devices that execute deferred (compiled steps, GPU) report a failed step
    // here: its logits must not be used.
    Status dev_error = moe_error_.ok() ? backend_.take_error() : Status::Ok();
    if (moe_error_.ok() && dev_error.ok()) {
      // The recurrent states now hold every token of this batch.
      for (size_t i = 0; i < batch_rec_.size(); ++i) batch_rec_[i]->next_pos = batch_rec_end_[i];
      // Snapshots: the sparse-attention keys are per token and per complete
      // block, so the ones before the snapshot position are its share.
      for (size_t i = 0; i < batch_snap_.size(); ++i) {
        RecurrentState* snap = batch_snap_[i];
        if (snap == nullptr) continue;
        const RecurrentState& st = *batch_rec_[i];
        const int64_t p = batch_snap_pos_[i], hd = config_.nemochonk.enabled() ? config_.nemochonk.idx_dim : config_.qsa.head_dim;
        const int64_t kp = std::max<int64_t>(1, config_.qsa.kpool);
        snap->idx_raw.resize(st.idx_raw.size());
        snap->idx_pool.resize(st.idx_pool.size());
        for (size_t q = 0; q < st.idx_raw.size(); ++q) {
          const auto& raw = st.idx_raw[q];
          const auto& pool = st.idx_pool[q];
          snap->idx_raw[q].assign(raw.begin(), raw.begin() + std::min<int64_t>(static_cast<int64_t>(raw.size()), p * hd));
          snap->idx_pool[q].assign(pool.begin(),
                                   pool.begin() + std::min<int64_t>(static_cast<int64_t>(pool.size()), p / kp * hd));
        }
        snap->next_pos = static_cast<int32_t>(p);
      }
    }
    batch_rec_.clear();
    if (!moe_error_.ok()) {
      Status st = moe_error_;
      moe_error_ = Status::Ok();
      (void)backend_.take_error();
      return st;
    }
    return dev_error;
  };

  // NemoChonk: its own layer stack; the output read replaces the output norm.
  if (c.nemochonk.enabled()) {
    nemochonk_layers(seqs, cache, positions, row_seq, xn, m);
    if (!logit_rows_.empty()) {
      const auto n_out = static_cast<int64_t>(logit_rows_.size());
      const TensorView normed = rows_of(o_, n_out);
      backend_.gather_rows(xn, logit_rows_, normed);
      backend_.matmul(normed, lm_head_, nullptr, view2d(logits.data(), n_out, c.vocab_size, c.vocab_size * 4));
      mark(ForwardOp::kLmHead);
    }
    return finish();
  }

  const auto n_cap = static_cast<int64_t>(capture_layers_.size());
  if (n_cap > 0) captured_.assign(static_cast<size_t>(m * n_cap * c.hidden_size), 0.0f);
  for (int l = 0; l < c.num_layers; ++l) {
    const Layer& L = layers_[static_cast<size_t>(l)];

    // Per-layer sizes (Gemma 4): narrower heads on the sliding-window layers,
    // per-layer FFN widths. The views pack the narrower rows contiguously.
    hd = c.layer_head_dim(l);
    nkv = c.layer_num_kv_heads(l);
    ff = c.layer_intermediate(l);
    if (hd != c.head_dim || nkv != c.num_kv_heads) {
      const int64_t qn = static_cast<int64_t>(c.num_heads) * hd, kn = static_cast<int64_t>(nkv) * hd;
      q = view2d(q_sep_.data(), m, qn, qn * 4);
      k = view2d(k_sep_.data(), m, kn, kn * 4);
      v = cols_of(qkv, q_dim + k_dim, kn);
      attn = view2d(attn_.data(), m, qn, qn * 4);
    } else {
      q = q_full, k = k_full, v = v_full, attn = attn_full;
    }
    ff_a = cols_of(ff_a_full, 0, std::min<int64_t>(ff_a_full.dim(1), L.fused_gate_up ? 2 * ff : ff));
    ff_b = cols_of(ff_b_full, 0, ff);

    // Deepstack (Qwen3-VL): slice l of an image row is added to the output of
    // layer l - 1 (text rows add zeros, so they are skipped).
    if (l >= 1 && l <= c.deepstack_layers && !media_rows_.empty()) {
      backend_.synchronize();
      for (const auto& [r, row] : media_rows_) {
        auto* xr = reinterpret_cast<float*>(static_cast<std::byte*>(x.data()) + r * x.stride(0));
        const float* ds = row + static_cast<int64_t>(l) * c.hidden_size;
        for (int64_t i = 0; i < c.hidden_size; ++i) xr[i] += ds[i];
      }
    }

    // EAGLE-3 features: the residual stream entering this layer.
    for (int64_t j = 0; j < n_cap; ++j) {
      if (capture_layers_[static_cast<size_t>(j)] != l) continue;
      const int64_t H = c.hidden_size, w = n_cap * H;
      if (backend_.host_accessible()) {
        for (int64_t r = 0; r < m; ++r) {
          const auto* src = reinterpret_cast<const float*>(static_cast<const std::byte*>(x.data()) + r * x.stride(0));
          std::copy_n(src, H, captured_.data() + r * w + j * H);
        }
      } else {
        capture_row_.resize(static_cast<size_t>(m * H));
        backend_.download(x, capture_row_);
        for (int64_t r = 0; r < m; ++r) std::copy_n(capture_row_.data() + r * H, H, captured_.data() + r * w + j * H);
      }
    }

    // --- attention ---
    TensorView attn_in = xn;
    if (L.ple_index >= 0) ple_block(L, seqs, m);
    if (hc) {
      hc_mix(L.hc_attn, hc_res, xn, m, /*inject=*/true);
      mark(ForwardOp::kNorm);
    } else if (c.post_norm) {
      attn_in = x;
    } else {
      norm(x, L.attn_norm, L.attn_norm_b, xn);
      mark(ForwardOp::kNorm);
    }
    if (L.rec_index >= 0) {
      if (c.shortconv.enabled()) {
        short_conv(L, attn_in, seqs, o, m);
      } else {
        delta_net(L, attn_in, seqs, o, m);
      }
      if (present(L.post_attn_norm)) backend_.rms_norm(o, L.post_attn_norm, c.norm_eps, o);
      residual_add(o);
      mark(ForwardOp::kAttnOut);
    } else if (c.mla.enabled()) {
      mla_attention(l, L, attn_in, seqs, cache, o, m);
      backend_.add(x, o, x);
      mark(ForwardOp::kAttnOut);
    } else {
      if (c.attn_output_gate) {
        // Q projection rows: per head [Q | gate]; Q goes to its contiguous buffer.
        const TensorView qg = rows_of(qg_, m);
        backend_.matmul(attn_in, L.wq, present(L.bq) ? &L.bq : nullptr, qg);
        for (int64_t r = 0; r < m; ++r) {
          const auto* src = reinterpret_cast<const float*>(static_cast<const std::byte*>(qg.data()) + r * qg.stride(0));
          auto* dst = reinterpret_cast<float*>(static_cast<std::byte*>(q.data()) + r * q.stride(0));
          for (int32_t h = 0; h < c.num_heads; ++h) std::copy_n(src + 2 * h * c.head_dim, c.head_dim, dst + h * c.head_dim);
        }
        backend_.matmul(attn_in, L.wk, present(L.bk) ? &L.bk : nullptr, k);
        backend_.matmul(attn_in, L.wv, present(L.bv) ? &L.bv : nullptr, v);
      } else if (L.fused_qkv) {
        backend_.matmul(attn_in, L.wqkv, present(L.bqkv) ? &L.bqkv : nullptr, qkv);
      } else {
        backend_.matmul(attn_in, L.wq, present(L.bq) ? &L.bq : nullptr, q);
        if (L.kv_owner) {  // KV-sharing layers read an earlier layer's K / V
          backend_.matmul(attn_in, L.wk, present(L.bk) ? &L.bk : nullptr, k);
          // Without V weights (Gemma 4), V is the K projection (before K's norm).
          backend_.matmul(attn_in, present(L.wv) ? L.wv : L.wk, present(L.bv) ? &L.bv : nullptr, v);
        }
      }
      mark(ForwardOp::kQkv);
      if (c.attn_qk_norm && qk_sep) {
        // Per-head RMSNorm over contiguous rows: one call on [rows x heads, head_dim]
        // (row-wise, so identical to the per-row form; one graph node on a GPU).
        const TensorView qh = view2d(q.data(), m * c.num_heads, hd, hd * 4);
        const TensorView kh = view2d(k.data(), m * nkv, hd, hd * 4);
        backend_.rms_norm(qh, L.q_norm, c.norm_eps, qh);
        if (L.kv_owner) backend_.rms_norm(kh, L.k_norm, c.norm_eps, kh);
      } else if (c.attn_qk_norm) {
        // Per-head RMSNorm: view each row's heads as [heads, head_dim].
        for (int64_t r = 0; r < m; ++r) {
          auto* qr = reinterpret_cast<float*>(static_cast<std::byte*>(q.data()) + r * q.stride(0));
          auto* kr = reinterpret_cast<float*>(static_cast<std::byte*>(k.data()) + r * k.stride(0));
          const TensorView qh = view2d(qr, c.num_heads, c.head_dim, c.head_dim * 4);
          const TensorView kh = view2d(kr, c.num_kv_heads, c.head_dim, c.head_dim * 4);
          backend_.rms_norm(qh, L.q_norm, c.norm_eps, qh);
          backend_.rms_norm(kh, L.k_norm, c.norm_eps, kh);
        }
      }
      // Gemma 4: V is RMS-normalized per head, without a weight.
      if (c.v_norm && L.kv_owner) {
        for (int32_t h = 0; h < nkv; ++h) {
          const TensorView vh = view2d(static_cast<float*>(v.data()) + static_cast<int64_t>(h) * hd, m, hd, v.stride(0));
          backend_.rms_norm(vh, cols_of(ones_, 0, hd), c.norm_eps, vh);
        }
      }
      const RopeConfig& rope = c.layer_rope(l);
      if (rope.style != RopeStyle::kNone) {
        const std::span<const int32_t> rope_pos = rope.mrope() ? std::span<const int32_t>(batch_rope_pos_) : positions;
        const float* ff_l = c.rope_freqs_global_only && c.layer_uses_sliding_window(l) ? nullptr : freq_factors;
        backend_.rope(q, c.num_heads, hd, rope_pos, rope, ff_l);
        if (L.kv_owner) backend_.rope(k, nkv, hd, rope_pos, rope, ff_l);
      }
      mark(ForwardOp::kRope);

      kv_views_.clear();
      for (const SeqBatch& sb : seqs) kv_views_.push_back(cache.layer_view(L.kv_index, sb.block_table));
      if (L.kv_owner) backend_.kv_store(k, v, positions, row_seq, kv_views_);
      mark(ForwardOp::kKvStore);
      const bool sparse = L.qsa_index >= 0 && qsa_select(l, L, attn_in, seqs, positions, m);

      AttentionParams ap;
      ap.q = q;
      ap.out = attn;
      ap.positions = positions;
      ap.row_seq = row_seq;
      ap.kv = kv_views_;
      ap.num_heads = c.num_heads;
      ap.scale = attn_scale;
      ap.prescale_q = c.attn_prescale_q;
      ap.softcap = c.attn_logit_softcap;
      ap.sliding_window = c.layer_uses_sliding_window(l) ? c.sliding_window : 0;
      if (do_embed) {
        ap.causal = c.causal_attention;
        ap.seq_len = batch_seq_len_;
      }
      if (sparse) {
        ap.key_keep = qsa_keep_;
        ap.key_keep_stride = qsa_stride_;
      }
      if (!do_embed && !batch_key_end_.empty()) ap.key_end = batch_key_end_;
      backend_.attention(ap);
      mark(ForwardOp::kAttention);
      if (c.attn_output_gate) {
        // attn *= sigmoid(gate), the second half of each head's Q projection.
        const TensorView qg = rows_of(qg_, m);
        for (int64_t r = 0; r < m; ++r) {
          const auto* g = reinterpret_cast<const float*>(static_cast<const std::byte*>(qg.data()) + r * qg.stride(0));
          auto* a = reinterpret_cast<float*>(static_cast<std::byte*>(attn.data()) + r * attn.stride(0));
          for (int32_t h = 0; h < c.num_heads; ++h) {
            for (int32_t i = 0; i < c.head_dim; ++i) {
              a[h * c.head_dim + i] *= 1.0f / (1.0f + std::exp(-g[(2 * h + 1) * c.head_dim + i]));
            }
          }
        }
      }

      if (c.attn_head_gate) {
        // attn *= sigmoid(attn_gate x), one gate per head.
        const TensorView hg = rows_of(hg_, m);
        backend_.matmul(attn_in, L.attn_gate, nullptr, hg);
        backend_.synchronize();
        for (int64_t r = 0; r < m; ++r) {
          const auto* g = reinterpret_cast<const float*>(static_cast<const std::byte*>(hg.data()) + r * hg.stride(0));
          auto* a = reinterpret_cast<float*>(static_cast<std::byte*>(attn.data()) + r * attn.stride(0));
          for (int32_t h = 0; h < c.num_heads; ++h) {
            const float s = 1.0f / (1.0f + std::exp(-g[h]));
            for (int32_t i = 0; i < c.head_dim; ++i) a[h * c.head_dim + i] *= s;
          }
        }
      }
      backend_.matmul(attn, L.wo, present(L.bo) ? &L.bo : nullptr, o);
      if (present(L.post_attn_norm)) backend_.rms_norm(o, L.post_attn_norm, c.norm_eps, o);
      if (c.residual_scale != 1.0f) backend_.scale(o, c.residual_scale);
      residual_add(o);
      if (c.post_norm && present(L.attn_output_norm)) norm(x, L.attn_output_norm, L.attn_output_norm_b, x);
      mark(ForwardOp::kAttnOut);
    }

    // --- MLP ---
    TensorView mlp_in = xn;
    if (hc) {
      hc_mix(L.hc_ffn, hc_res, xn, m, /*inject=*/true);
      mark(ForwardOp::kNorm);
    } else if (c.post_norm) {
      mlp_in = x;
    } else {
      norm(x, L.ffn_norm, L.ffn_norm_b, xn);
      mark(ForwardOp::kNorm);
    }
    if (!L.experts.empty() && !L.dual_ffn) {
      moe_mlp(L, mlp_in, o, m);
      if (present(L.post_ffn_norm)) backend_.rms_norm(o, L.post_ffn_norm, c.norm_eps, o);
      if (c.residual_scale != 1.0f) backend_.scale(o, c.residual_scale);
      residual_add(o);
      if (c.post_norm && present(L.layer_output_norm)) norm(x, L.layer_output_norm, L.layer_output_norm_b, x);
      mark(ForwardOp::kMlpDown);
      continue;
    }
    if (c.mlp == MlpType::kGated) {
      TensorView gate, up;
      if (L.fused_gate_up) {
        backend_.matmul(mlp_in, L.w_gate_up, nullptr, ff_a);
        gate = cols_of(ff_a, 0, ff);
        up = cols_of(ff_a, ff, ff);
      } else {
        gate = cols_of(ff_a, 0, ff);
        up = ff_b;
        backend_.matmul(mlp_in, L.w_gate, present(L.b_gate) ? &L.b_gate : nullptr, gate);
        backend_.matmul(mlp_in, L.w_up, present(L.b_up) ? &L.b_up : nullptr, up);
      }
      mark(ForwardOp::kMlpUp);
      backend_.act_mul(c.activation, gate, up, ff_b);
      mark(ForwardOp::kAct);
    } else {
      backend_.matmul(mlp_in, L.w_up, present(L.b_up) ? &L.b_up : nullptr, ff_b);
      mark(ForwardOp::kMlpUp);
      backend_.activation(c.activation, ff_b, ff_b);
      mark(ForwardOp::kAct);
    }
    if (switch_for_down) backend_.set_kernel_plan(down_kernels);
    backend_.matmul(ff_b, L.w_down, present(L.b_down) ? &L.b_down : nullptr, o);
    if (switch_for_down) backend_.set_kernel_plan(kernels_);
    if (L.dual_ffn) {
      // Gemma 4 MoE: o = post_norm_1(dense FFN) + post_norm_2(experts(pre_norm_2(x))),
      // routed on rms_norm(x) * router_in; post_ffn_norm follows on the sum.
      backend_.rms_norm(o, L.post_ffn_norm1, c.norm_eps, o);
      const TensorView ein = rows_of(moe_in_, m), rin = rows_of(moe_rx_, m), eout = rows_of(moe_out_, m);
      backend_.rms_norm(x, L.pre_ffn_norm2, c.norm_eps, ein);
      backend_.rms_norm(x, L.router_in, c.norm_eps, rin);
      moe_mlp(L, ein, eout, m, &rin);
      backend_.rms_norm(eout, L.post_ffn_norm2, c.norm_eps, eout);
      backend_.add(o, eout, o);
    }
    if (present(L.post_ffn_norm)) backend_.rms_norm(o, L.post_ffn_norm, c.norm_eps, o);
    if (c.residual_scale != 1.0f) backend_.scale(o, c.residual_scale);
    residual_add(o);
    if (c.post_norm && present(L.layer_output_norm)) norm(x, L.layer_output_norm, L.layer_output_norm_b, x);
    // Gemma 4 per-layer input: x += norm(proj(gelu(gate(x)) * input_l)); then the layer scale.
    if (c.per_layer_input_dim > 0) {
      const int64_t pd = c.per_layer_input_dim;
      const TensorView g = rows_of(pl_gate_, m);
      backend_.matmul(x, L.pl_gate, nullptr, g);
      backend_.act_mul(Activation::kGeluTanh, g, cols_of(rows_of(pl_in_, m), static_cast<int64_t>(l) * pd, pd), g);
      backend_.matmul(g, L.pl_proj, nullptr, o);
      backend_.rms_norm(o, L.pl_post_norm, c.norm_eps, o);
      backend_.add(x, o, x);
    }
    if (L.out_scale != 1.0f) backend_.scale(x, L.out_scale);
    mark(ForwardOp::kMlpDown);
  }

  // Embedding path: optional output norm over all rows, pool, optional dense heads, L2 norm.
  if (do_embed) {
    TensorView final_v = x;
    if (present(output_norm_)) {
      norm(x, output_norm_, output_norm_b_, xn);
      final_v = xn;
    }
    Status dev_error = moe_error_.ok() ? backend_.take_error() : Status::Ok();
    if (!moe_error_.ok()) {
      Status st = moe_error_;
      moe_error_ = Status::Ok();
      (void)backend_.take_error();
      return st;
    }
    if (!dev_error.ok()) return dev_error;

    const int64_t h = c.hidden_size;
    embed_host_.resize(static_cast<size_t>(m * h));
    if (backend_.host_accessible()) {
      for (int64_t r = 0; r < m; ++r) {
        const auto* src = reinterpret_cast<const float*>(static_cast<const std::byte*>(final_v.data()) + r * final_v.stride(0));
        std::copy_n(src, h, embed_host_.data() + r * h);
      }
    } else {
      backend_.download(final_v, embed_host_);
    }

    // Reranker: the classifier head on one row, as llama.cpp's build_pooling (RANK): the first
    // token, or the last for a causal model; no L2 normalization.
    if (c.is_rerank()) {
      const float* row = embed_host_.data() + (c.causal_attention ? m - 1 : 0) * h;
      std::vector<float> hid(row, row + h);
      if (!cls_w_.empty()) {
        std::vector<float> y(static_cast<size_t>(cls_hidden_));
        for (int64_t j = 0; j < cls_hidden_; ++j) {
          double acc = cls_b_.empty() ? 0.0 : cls_b_[static_cast<size_t>(j)];
          const float* wr = cls_w_.data() + j * h;
          for (int64_t i = 0; i < h; ++i) acc += static_cast<double>(wr[i]) * hid[static_cast<size_t>(i)];
          y[static_cast<size_t>(j)] = std::tanh(static_cast<float>(acc));
        }
        hid = std::move(y);
      }
      const int64_t in = cls_hidden_;
      for (int32_t j = 0; j < c.cls_out_count; ++j) {
        double acc = cls_out_b_.empty() ? 0.0 : cls_out_b_[static_cast<size_t>(j)];
        const float* wr = cls_out_w_.data() + j * in;
        for (int64_t i = 0; i < in; ++i) acc += static_cast<double>(wr[i]) * hid[static_cast<size_t>(i)];
        embed_out[static_cast<size_t>(j)] = static_cast<float>(acc);
      }
      if (c.cls_softmax) {
        const float mx = *std::max_element(embed_out.begin(), embed_out.end());
        double sum = 0.0;
        for (float& e : embed_out) sum += (e = std::exp(e - mx));
        for (float& e : embed_out) e = static_cast<float>(e / sum);
      }
      batch_rec_.clear();
      return Status::Ok();
    }

    // Pool into the first `h` floats (either embed_out directly or temp buffer for dense heads).
    const bool has_dense = present(dense2_out_);
    std::vector<float> pooled_tmp;
    float* pooled = nullptr;
    if (has_dense) {
      pooled_tmp.assign(static_cast<size_t>(h), 0.0f);
      pooled = pooled_tmp.data();
    } else {
      std::fill(embed_out.begin(), embed_out.end(), 0.0f);
      pooled = embed_out.data();
    }
    switch (c.pooling) {
      case PoolingType::kMean: {
        const float inv = 1.0f / static_cast<float>(m);
        for (int64_t r = 0; r < m; ++r) {
          const float* row = embed_host_.data() + r * h;
          for (int64_t i = 0; i < h; ++i) pooled[i] += row[i];
        }
        for (int64_t i = 0; i < h; ++i) pooled[i] *= inv;
        break;
      }
      case PoolingType::kCls:
        std::copy_n(embed_host_.data(), h, pooled);
        break;
      case PoolingType::kLast:
        std::copy_n(embed_host_.data() + (m - 1) * h, h, pooled);
        break;
      case PoolingType::kNone:
      case PoolingType::kRank:
        return Internal("embed called with PoolingType::kNone");
    }

    if (has_dense) {
      TensorView in_v = rows_of(embed_pool_dev_, 1);
      Tensor up_keep;
      if (backend_.host_accessible()) {
        std::copy_n(pooled, h, static_cast<float*>(in_v.data()));
      } else {
        ENGINE_ASSIGN_OR_RETURN(Tensor host_in, Tensor::empty(DType::kF32, TensorShape{1, h}));
        std::copy_n(pooled, h, static_cast<float*>(host_in.data()));
        ENGINE_ASSIGN_OR_RETURN(up_keep, backend_.upload(host_in));
        in_v = up_keep.view();
      }
      TensorView out_v = rows_of(dense2_dev_, 1);
      backend_.matmul(in_v, dense2_out_, nullptr, out_v);
      if (present(dense3_out_)) {
        const TensorView out3 = rows_of(dense3_dev_, 1);
        backend_.matmul(out_v, dense3_out_, nullptr, out3);
        out_v = out3;
      }
      Status proj_err = backend_.take_error();
      if (!proj_err.ok()) return proj_err;
      if (backend_.host_accessible()) {
        std::copy_n(static_cast<const float*>(out_v.data()), embed_out.size(), embed_out.data());
      } else {
        backend_.download(out_v, embed_out);
      }
    }

    // L2 normalize so cosine similarity equals dot product.
    double sq = 0.0;
    for (float val : embed_out) sq += static_cast<double>(val) * static_cast<double>(val);
    const float norm_val = static_cast<float>(std::sqrt(sq));
    const float inv_norm = norm_val > 1e-12f ? 1.0f / norm_val : 0.0f;
    for (float& val : embed_out) val *= inv_norm;
    batch_rec_.clear();
    return Status::Ok();
  }

  // Logits only for requested rows: gather them into contiguous scratch,
  // then final norm + LM head on just those rows.
  if (!logit_rows_.empty()) {
    const auto n_out = static_cast<int64_t>(logit_rows_.size());
    const TensorView gathered = rows_of(o_, n_out);  // o_ is free after the last layer
    const TensorView normed = rows_of(xn_, n_out);
    if (hc) {
      // The output head mixer replaces the output norm (all rows, then the wanted ones).
      hc_mix(hc_head_, hc_res, x, m, /*inject=*/false);
      backend_.gather_rows(x, logit_rows_, normed);
    } else {
      backend_.gather_rows(x, logit_rows_, gathered);
      norm(gathered, output_norm_, output_norm_b_, normed);
    }
    // Host-accessible backends write logits in place; device backends write
    // to device scratch and download (the sampler runs on the host).
    TensorView out = view2d(logits.data(), n_out, c.vocab_size, c.vocab_size * 4);
    if (!backend_.host_accessible()) {
      if (logits_dev_.shape().rank() == 0 || logits_dev_.shape()[0] < n_out) {
        ENGINE_ASSIGN_OR_RETURN(logits_dev_, device_scratch(n_out, c.vocab_size));
      }
      out = rows_of(logits_dev_, n_out);
    }
    backend_.matmul(normed, lm_head_, nullptr, out);
    if (c.logit_scale != 1.0f) backend_.scale(out, 1.0f / c.logit_scale);
    if (c.final_logit_softcap > 0) backend_.softcap(out, c.final_logit_softcap);
    if (!backend_.host_accessible()) backend_.download(out, logits);
    mark(ForwardOp::kLmHead);
  }
  return finish();
}

}  // namespace dynalm
