// NemoChonk's layer stack (NemoChonkConfig), as llama.cpp's graph
// (src/models/nemochonk.cpp, b13759), on DynaCore's CPU device:
//
//   streams = [emb, emb, emb]
//   per layer: x = read(attn), routed = read(moe) (MoE layers, before the mixer),
//              write(attn_mix, attn_write, mixer(x)),
//              then (layers with an FFN) x = read(ffn), write(ffn_mix, ffn_write, ffn(x, routed))
//   logits = output @ read(head)
//
// with read(w, gamma) = rms_norm(sum_s w[s] * stream_s) * gamma and
// write(mix, w, u): stream_j = sum_s mix[j][s] * stream_s + w[j] * u.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <string>

#include "dynacore/quantization/dequant.h"
#include "dynacore/tensor/fp16.h"
#include "model/transformer.h"
#include "common/core.h"

namespace dynalm {
namespace {

TensorView view2d(void* data, int64_t rows, int64_t cols, int64_t row_stride_bytes) {
  TensorLayout l;
  l.dtype = DType::kF32;
  l.shape = TensorShape{rows, cols};
  l.strides = {row_stride_bytes, 4, 0, 0};
  return TensorView(data, l);
}

TensorView rows_of(const Tensor& t, int64_t rows) { return view2d(t.data(), rows, t.shape()[1], t.view().stride(0)); }

TensorView cols_of(const TensorView& v, int64_t c0, int64_t n) {
  return view2d(static_cast<float*>(v.data()) + c0, v.dim(0), n, v.stride(0));
}

bool present(const TensorView& v) { return v.data() != nullptr; }

float* row_ptr(const TensorView& t, int64_t r) {
  return reinterpret_cast<float*>(static_cast<std::byte*>(t.data()) + r * t.stride(0));
}

// The clamped squared ReLU, as llama.cpp's build_relu_clamp then ggml_sqr:
// relu(c * tanh(x / c))^2, with x / c as a multiplication by 1 / c.
void relu2(const TensorView& x, float clamp, int64_t m) {
  const float inv = 1.0f / clamp;
  const int64_t n = x.dim(1);
  for (int64_t r = 0; r < m; ++r) {
    float* v = row_ptr(x, r);
    for (int64_t i = 0; i < n; ++i) {
      const float t = std::max(std::tanh(v[i] * inv) * clamp, 0.0f);
      v[i] = t * t;
    }
  }
}

}  // namespace

Status Transformer::init_nemochonk(const TensorRegistry& w, int32_t max_batch) {
  const ModelConfig& c = config_;
  const NemoChonkConfig& n = c.nemochonk;
  const DeltaNetConfig& d = c.delta_net;
  const int64_t H = c.hidden_size, S = n.streams;
  if (!backend_.host_accessible() || backend_.supports_moe_ffn()) {
    return Unsupported("NemoChonk runs on DynaLM's CPU kernels only (--cpu)");
  }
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
  auto host = [&](TensorRole role, int layer, int64_t count, std::vector<float>& out) -> Status {
    const Tensor* t = w.find(role, layer);
    out.resize(static_cast<size_t>(count));
    if (t == nullptr || t->numel() != count || !dequantize_row(t->dtype(), t->data(), out.data(), count)) {
      return InvalidArgument("nemochonk layer " + std::to_string(layer) + ": " + std::string(tensor_role_name(role)));
    }
    return Status::Ok();
  };

  ENGINE_RETURN_IF_ERROR(weight(TensorRole::kTokenEmbedding, -1, tok_embd_));
  ENGINE_RETURN_IF_ERROR(vec(TensorRole::kOutputNorm, -1, output_norm_));
  ENGINE_RETURN_IF_ERROR(weight(TensorRole::kOutput, -1, lm_head_));
  ENGINE_RETURN_IF_ERROR(host(TensorRole::kHcHeadRead, -1, S, nc_head_read_));

  layers_.resize(static_cast<size_t>(c.num_layers));
  int32_t kv_layers = 0;
  for (int l = 0; l < c.num_layers; ++l) {
    Layer& L = layers_[static_cast<size_t>(l)];
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kAttnNorm, l, L.attn_norm));
    ENGINE_RETURN_IF_ERROR(host(TensorRole::kHcAttnRead, l, S, L.nc_attn_read));
    ENGINE_RETURN_IF_ERROR(host(TensorRole::kHcAttnWrite, l, S, L.nc_attn_write));
    ENGINE_RETURN_IF_ERROR(host(TensorRole::kHcAttnMix, l, S * S, L.nc_attn_mix));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnQ, l, L.wq));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnK, l, L.wk));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnV, l, L.wv));
    if (d.is_recurrent(l)) {
      L.rec_index = num_recurrent_++;
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnGate, l, L.ssm_z));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnOutput, l, L.ssm_out));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kSsmBeta, l, L.ssm_beta));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kSsmAlpha, l, L.ssm_alpha));
      ENGINE_RETURN_IF_ERROR(host(TensorRole::kSsmConv1d, l, d.conv_channels() * d.conv_kernel, L.conv_w));
      ENGINE_RETURN_IF_ERROR(host(TensorRole::kSsmDtBias, l, d.v_heads, L.dt_bias));
      ENGINE_RETURN_IF_ERROR(host(TensorRole::kSsmA, l, d.v_heads, L.ssm_a));
      ENGINE_RETURN_IF_ERROR(host(TensorRole::kSsmNorm, l, d.value_dim(), L.ssm_norm));
      if (!present(L.wq) || !present(L.wk) || !present(L.wv) || !present(L.ssm_z) || !present(L.ssm_out) ||
          !present(L.ssm_beta) || !present(L.ssm_alpha)) {
        return InvalidArgument("nemochonk layer " + std::to_string(l) + " is missing delta product weights");
      }
    } else {
      L.kv_index = kv_layers++;
      L.qsa_index = num_qsa_++;  // its indexer keys live in the recurrent state (idx_raw)
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kAttnOutput, l, L.wo));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kIdxQProj, l, L.idx_q));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kIdxKProj, l, L.idx_k));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kIdxProj, l, L.idx_proj));
      ENGINE_RETURN_IF_ERROR(vec(TensorRole::kIdxQNorm, l, L.idx_q_norm));
      ENGINE_RETURN_IF_ERROR(vec(TensorRole::kIdxQNormBias, l, L.idx_q_norm_b));
      ENGINE_RETURN_IF_ERROR(vec(TensorRole::kIdxKNorm, l, L.idx_k_norm));
      ENGINE_RETURN_IF_ERROR(vec(TensorRole::kIdxKNormBias, l, L.idx_k_norm_b));
      if (!present(L.wq) || !present(L.wk) || !present(L.wv) || !present(L.wo) || !present(L.idx_q) ||
          !present(L.idx_k) || !present(L.idx_proj) || !present(L.idx_q_norm) || !present(L.idx_k_norm)) {
        return InvalidArgument("nemochonk layer " + std::to_string(l) + " is missing attention weights");
      }
    }
    if (!n.has_ffn(l)) continue;
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kFfnNorm, l, L.ffn_norm));
    ENGINE_RETURN_IF_ERROR(host(TensorRole::kHcFfnRead, l, S, L.nc_ffn_read));
    ENGINE_RETURN_IF_ERROR(host(TensorRole::kHcFfnWrite, l, S, L.nc_ffn_write));
    ENGINE_RETURN_IF_ERROR(host(TensorRole::kHcFfnMix, l, S * S, L.nc_ffn_mix));
    if (!n.is_moe(l)) {
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnUp, l, L.w_up));
      ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnDown, l, L.w_down));
      if (!present(L.w_up) || !present(L.w_down)) {
        return InvalidArgument("nemochonk layer " + std::to_string(l) + " is missing FFN weights");
      }
      continue;
    }
    ENGINE_RETURN_IF_ERROR(host(TensorRole::kHcMoeRead, l, S, L.nc_moe_read));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kFfnPreExpNorm, l, L.pre_exp_norm));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnRouter, l, L.router));
    ENGINE_RETURN_IF_ERROR(host(TensorRole::kFfnExpertBias, l, c.moe.num_experts, L.expert_bias));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnLatentDown, l, L.latent_down));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnLatentUp, l, L.latent_up));
    ENGINE_RETURN_IF_ERROR(vec(TensorRole::kFfnRoutedNorm, l, L.routed_norm));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnUpExperts, l, L.up_exps));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnDownExperts, l, L.down_exps));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnUpShared, l, L.sh_up));
    ENGINE_RETURN_IF_ERROR(weight(TensorRole::kFfnDownShared, l, L.sh_down));
    if (!present(L.pre_exp_norm) || !present(L.router) || !present(L.latent_down) || !present(L.latent_up) ||
        !present(L.routed_norm) || !present(L.up_exps) || !present(L.down_exps) || !present(L.sh_up) ||
        !present(L.sh_down)) {
      return InvalidArgument("nemochonk layer " + std::to_string(l) + " is missing MoE weights");
    }
    // Ungated experts: [gate (none), up, down] per expert.
    L.experts.resize(static_cast<size_t>(c.moe.num_experts));
    for (int32_t e = 0; e < c.moe.num_experts; ++e) {
      ENGINE_ASSIGN_OR_RETURN(L.experts[static_cast<size_t>(e)][1], L.up_exps.select(0, e));
      ENGINE_ASSIGN_OR_RETURN(L.experts[static_cast<size_t>(e)][2], L.down_exps.select(0, e));
    }
  }

  const int64_t q_dim = static_cast<int64_t>(c.num_heads) * c.head_dim, kv_dim = c.head_dim;
  const int64_t fe = c.moe.expert_intermediate_size, L = n.latent;
  auto scratch = [&](int64_t cols, Tensor& t) -> Status {
    ENGINE_ASSIGN_OR_RETURN(t, device_scratch(max_batch, cols));
    return Status::Ok();
  };
  ENGINE_RETURN_IF_ERROR(scratch(H, x_));
  ENGINE_RETURN_IF_ERROR(scratch(H, xn_));
  ENGINE_RETURN_IF_ERROR(scratch(H, o_));
  ENGINE_RETURN_IF_ERROR(scratch(S * H, hc_res_));
  ENGINE_RETURN_IF_ERROR(scratch(q_dim + 2 * kv_dim, qkv_));
  ENGINE_RETURN_IF_ERROR(scratch(q_dim, attn_));
  ENGINE_RETURN_IF_ERROR(scratch(std::max({c.intermediate_size, fe, H}), ff_a_));
  ENGINE_RETURN_IF_ERROR(scratch(H, ff_b_));
  // Gated delta product: [Q | K | V], z, beta (householder per head) | alpha, the output.
  ENGINE_RETURN_IF_ERROR(scratch(d.conv_channels(), dn_mix_));
  ENGINE_RETURN_IF_ERROR(scratch(d.value_dim(), dn_z_));
  ENGINE_RETURN_IF_ERROR(scratch(static_cast<int64_t>(d.v_heads) * (d.householder + 1), dn_ba_));
  ENGINE_RETURN_IF_ERROR(scratch(d.value_dim(), dn_o_));
  dn_conv_.resize(static_cast<size_t>(max_batch * d.conv_channels()));
  dn_beta_.resize(static_cast<size_t>(max_batch * d.v_heads * d.householder));
  dn_decay_.resize(static_cast<size_t>(max_batch * d.v_heads));
  // Indexer: keys, queries, the LayerNorm of the block input, the head weights.
  ENGINE_RETURN_IF_ERROR(scratch(n.idx_dim, idx_k_));
  ENGINE_RETURN_IF_ERROR(scratch(static_cast<int64_t>(n.idx_heads) * n.idx_dim, idx_q_));
  ENGINE_RETURN_IF_ERROR(scratch(H, nc_ln_));
  ENGINE_RETURN_IF_ERROR(scratch(n.idx_heads, nc_hw_));
  // Latent MoE: the router input, its latent, the routed sum; packed rows.
  ENGINE_RETURN_IF_ERROR(scratch(H, nc_routed_));
  ENGINE_RETURN_IF_ERROR(scratch(L, nc_lat_));
  ENGINE_RETURN_IF_ERROR(scratch(L, nc_lat_out_));
  ENGINE_RETURN_IF_ERROR(scratch(c.moe.num_experts, router_));
  const int64_t packed = static_cast<int64_t>(max_batch) * std::max(1, c.moe.experts_per_token);
  ENGINE_ASSIGN_OR_RETURN(moe_x_, device_scratch(packed, L));
  ENGINE_ASSIGN_OR_RETURN(moe_a_, device_scratch(packed, fe));
  ENGINE_ASSIGN_OR_RETURN(moe_y_, device_scratch(packed, L));
  up_jobs_.reserve(static_cast<size_t>(c.moe.num_experts));
  down_jobs_.reserve(static_cast<size_t>(c.moe.num_experts));
  expert_rows_.resize(static_cast<size_t>(c.moe.num_experts));
  for (auto& v : expert_rows_) v.reserve(static_cast<size_t>(max_batch));
  route_scratch_.resize(static_cast<size_t>(c.moe.num_experts));
  return Status::Ok();
}

void Transformer::nc_read(std::span<const float> w, const TensorView& gamma, const TensorView& out, int64_t m) {
  const int64_t H = config_.hidden_size, S = config_.nemochonk.streams;
  const TensorView res = rows_of(hc_res_, m);
  backend_.host_parallel_for(static_cast<size_t>(m), [&](size_t r0, size_t r1) {
    for (auto r = static_cast<int64_t>(r0); r < static_cast<int64_t>(r1); ++r) {
      const float* src = row_ptr(res, r);
      float* dst = row_ptr(out, r);
      for (int64_t j = 0; j < H; ++j) {
        // ggml_vec_dot_f32 over the streams: float products, a double sum.
        double acc = 0;
        for (int64_t s = 0; s < S; ++s) acc += static_cast<double>(w[static_cast<size_t>(s)] * src[s * H + j]);
        dst[j] = static_cast<float>(acc);
      }
    }
  });
  backend_.rms_norm(out, gamma, config_.norm_eps, out);
}

void Transformer::nc_write(std::span<const float> mix, std::span<const float> w, const TensorView& u, int64_t m) {
  const int64_t H = config_.hidden_size, S = config_.nemochonk.streams;
  const TensorView res = rows_of(hc_res_, m);
  backend_.host_parallel_for(static_cast<size_t>(m), [&](size_t r0, size_t r1) {
    float old[64];
    for (auto r = static_cast<int64_t>(r0); r < static_cast<int64_t>(r1); ++r) {
      float* R = row_ptr(res, r);
      const float* ur = row_ptr(u, r);
      for (int64_t j = 0; j < H; ++j) {
        for (int64_t s = 0; s < S; ++s) old[s] = R[s * H + j];
        for (int64_t t = 0; t < S; ++t) {
          double acc = 0;
          for (int64_t s = 0; s < S; ++s) acc += static_cast<double>(mix[static_cast<size_t>(t * S + s)] * old[s]);
          R[t * H + j] = static_cast<float>(acc) + w[static_cast<size_t>(t)] * ur[j];
        }
      }
    }
  });
}

void Transformer::nc_ffn(const TensorView& x, const TensorView& up, const TensorView& down, const TensorView& out,
                         int64_t m) {
  const TensorView a = cols_of(rows_of(ff_a_, m), 0, up.dim(0));
  backend_.matmul(x, up, nullptr, a);
  mark(ForwardOp::kMlpUp);
  relu2(a, config_.nemochonk.relu_clamp, m);
  mark(ForwardOp::kAct);
  // The int8 exclusion of the dense down projection (outlier channels, DD-053).
  const bool down_switch = !kernels_.int8_ffn_down && kernels_.int8_decode_max_rows > 0;
  if (down_switch) {
    KernelPlan p = kernels_;
    if (kernels_.int16_ffn_down) p.int16_decode_max_rows = std::max(kernels_.int8_decode_max_rows, kernels_.int8_superblock_max_rows);
    p.int8_decode_max_rows = 0;
    backend_.set_kernel_plan(p);
  }
  backend_.matmul(a, down, nullptr, out);
  if (down_switch) backend_.set_kernel_plan(kernels_);
  mark(ForwardOp::kMlpDown);
}

// The latent MoE, as llama.cpp's NemoChonk build_moe: sigmoid router scores
// from `routed`, experts picked by score + exp_probs_b, weighted by the
// normalized scores times expert_weights_scale; each expert runs
// down(relu2(up(latent))) on latent = latent_down @ routed; the weighted sum
// is RMS-normed, projected back up and added to the shared expert of `x`.
void Transformer::nc_moe(const Layer& L, const TensorView& x, const TensorView& routed, const TensorView& out,
                         int64_t m) {
  const ModelConfig& c = config_;
  const int32_t ne = c.moe.num_experts, k = c.moe.experts_per_token;
  const TensorView logits = rows_of(router_, m);
  backend_.matmul(routed, L.router, nullptr, logits);
  for (auto& v : expert_rows_) v.clear();
  sig_scratch_.resize(static_cast<size_t>(ne));
  for (int64_t r = 0; r < m; ++r) {
    const float* lg = row_ptr(logits, r);
    for (int32_t e = 0; e < ne; ++e) {
      const float p = 1.0f / (1.0f + std::exp(-lg[e]));
      sig_scratch_[static_cast<size_t>(e)] = p;
      route_scratch_[static_cast<size_t>(e)] = {p + L.expert_bias[static_cast<size_t>(e)], e};
    }
    std::partial_sort(route_scratch_.begin(), route_scratch_.begin() + k, route_scratch_.end(),
                      [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    float kept = 0;
    for (int32_t j = 0; j < k; ++j) kept += sig_scratch_[static_cast<size_t>(route_scratch_[static_cast<size_t>(j)].second)];
    const float denom = c.moe.normalize_topk ? std::max(kept, 6.103515625e-5f) : 1.0f;  // llama.cpp's clamp
    for (int32_t j = 0; j < k; ++j) {
      const int32_t e = route_scratch_[static_cast<size_t>(j)].second;
      const float wgt = sig_scratch_[static_cast<size_t>(e)] / denom * c.moe.weights_scale;
      expert_rows_[static_cast<size_t>(e)].emplace_back(static_cast<int32_t>(r), wgt);
    }
  }
  mark(ForwardOp::kMoeRoute);
  const TensorView lat = rows_of(nc_lat_, m), lat_out = rows_of(nc_lat_out_, m);
  backend_.matmul(routed, L.latent_down, nullptr, lat);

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
    // Guess the next MoE layer's experts from this layer's router input and
    // start reading them (a wrong guess costs a read, never a result).
    auto next = static_cast<size_t>(li) + 1;
    while (next < layers_.size() && layers_[next].experts.empty()) ++next;
    if (expert_prefetch_ && next < layers_.size()) {
      const Layer& NL = layers_[next];
      backend_.matmul(routed, NL.router, nullptr, logits);
      predict_mark_.assign(static_cast<size_t>(ne), 0);
      predict_ids_.clear();
      for (int64_t r = 0; r < m; ++r) {
        float* lg = row_ptr(logits, r);
        for (int32_t e = 0; e < ne; ++e) lg[e] = 1.0f / (1.0f + std::exp(-lg[e])) + NL.expert_bias[static_cast<size_t>(e)];
        top_k(lg, ne, k);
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

  // Routed rows packed by expert: one batch of up projections, relu2 over all
  // of them, one batch of down projections, the weighted scatter-add.
  int64_t total = 0;
  for (const auto& rows : expert_rows_) total += static_cast<int64_t>(rows.size());
  const TensorView xp = rows_of(moe_x_, total), ap = rows_of(moe_a_, total), yp = rows_of(moe_y_, total);
  auto slice = [](const TensorView& v, int64_t r0, int64_t cnt) {
    return view2d(reinterpret_cast<std::byte*>(v.data()) + r0 * v.stride(0), cnt, v.dim(1), v.stride(0));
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
    const TensorView ae = slice(ap, off, cnt);
    up_jobs_.push_back({slice(xp, off, cnt), W[1], cols_of(ae, 0, W[1].dim(0))});
    down_jobs_.push_back({cols_of(ae, 0, W[1].dim(0)), W[2], slice(yp, off, cnt)});
    off += cnt;
  }
  backend_.gather_rows(lat, gather_idx_, xp);
  mark(ForwardOp::kMoeScatter);
  backend_.matmul_many(up_jobs_);
  relu2(cols_of(ap, 0, L.up_exps.dim(1)), c.nemochonk.relu_clamp, total);
  const bool down_switch = !kernels_.int8_ffn_down && kernels_.int8_decode_max_rows > 0;
  if (down_switch) {
    KernelPlan p = kernels_;
    if (kernels_.int16_ffn_down) p.int16_decode_max_rows = std::max(kernels_.int8_decode_max_rows, kernels_.int8_superblock_max_rows);
    p.int8_decode_max_rows = 0;
    backend_.set_kernel_plan(p);
  }
  backend_.matmul_many(down_jobs_);
  if (down_switch) backend_.set_kernel_plan(kernels_);
  mark(ForwardOp::kMoeExperts);
  backend_.fill(lat_out, 0.0f);
  backend_.scatter_add_rows(yp, gather_idx_, scatter_w_, lat_out);
  backend_.rms_norm(lat_out, L.routed_norm, c.norm_eps, lat_out);
  mark(ForwardOp::kMoeScatter);

  // The shared expert on x, plus the routed sum projected back up.
  nc_ffn(x, L.sh_up, L.sh_down, out, m);
  const TensorView up = rows_of(ff_b_, m);
  backend_.matmul(lat_out, L.latent_up, nullptr, up);
  backend_.add(out, up, out);
}

// The gated delta product (llama.cpp's NemoChonk build_gdp). Per token and
// head h (head_dim d, value_head_dim v, r = householder steps):
//   [q | k_0..k_{r-1} | v_0..v_{r-1}] = silu(causal conv(Wq x | Wk x | Wv x)),
//   q, k_j L2-normalized (eps 1e-6), beta_j = sigmoid(Wbeta x)_{j, h},
//   g = softplus(Walpha x + dt_bias) * A (clamped to [decay_min, 0] if set);
//   r delta-rule steps on the [v x d] state S (row i gives output i):
//     step j: (j == 0: S *= exp(g))  S_i += k_j * beta_j (v_j,i - S_i . k_j),
//   out_i = S_i . q / sqrt(d) after the last step (llama.cpp pads v to d with
//   zeros, so the state's other rows stay zero and are not kept);
//   out = rms_norm_v(out * silu(Wz x)) * norm, then the output projection.
void Transformer::nc_delta_product(const Layer& L, const TensorView& xn, std::span<const SeqBatch> seqs,
                                   const TensorView& out, int64_t m) {
  const DeltaNetConfig& d = config_.delta_net;
  const int64_t hd = d.head_dim, nh = d.v_heads, vh = d.value_head_dim, R = d.householder;
  const int64_t kd = d.key_dim(), vd = d.value_dim(), C = d.conv_channels(), K = d.conv_kernel;
  const TensorView mix = rows_of(dn_mix_, m), z = rows_of(dn_z_, m), ba = rows_of(dn_ba_, m), o = rows_of(dn_o_, m);
  // The six input projections share xn: one grouped call (one parallel
  // region, the activations quantized once), each with its own kernel.
  head_jobs_.clear();
  head_jobs_.push_back({xn, L.wq, cols_of(mix, 0, kd)});
  head_jobs_.push_back({xn, L.wk, cols_of(mix, kd, kd * R)});
  head_jobs_.push_back({xn, L.wv, cols_of(mix, kd + kd * R, vd * R)});
  head_jobs_.push_back({xn, L.ssm_z, z});
  head_jobs_.push_back({xn, L.ssm_beta, cols_of(ba, 0, nh * R)});
  head_jobs_.push_back({xn, L.ssm_alpha, cols_of(ba, nh * R, nh)});
  backend_.matmul_many(head_jobs_);
  mark(ForwardOp::kQkv);

  const float eps = config_.norm_eps, scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const float decay_min = config_.nemochonk.decay_min;
  const auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
  const auto l2_normalize = [&](float* v) {  // llama.cpp: rms_norm(eps / n) / sqrt(n), eps 1e-6
    double ss = 0;
    for (int64_t i = 0; i < hd; ++i) ss += static_cast<double>(v[i] * v[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss) + 1e-6f);
    for (int64_t i = 0; i < hd; ++i) v[i] *= inv;
  };
  const int64_t ri = L.rec_index;
  int64_t r0 = 0;
  for (size_t si = 0; si < seqs.size(); ++si) {
    RecurrentState& st = *batch_rec_[si];
    float* cs = st.conv.data() + ri * (K - 1) * C;
    float* S = st.ssm.data() + ri * nh * hd * hd;
    const auto n = static_cast<int64_t>(seqs[si].tokens.size());
    RecurrentState* snap = batch_snap_[si];  // prompt cache: the state after token snap_t
    const int64_t snap_t = batch_snap_t_[si];
    // 1. In token order: the convolution, the normalization, beta and decay.
    for (int64_t t = 0; t < n; ++t) {
      const int64_t r = r0 + t;
      const float* xr = row_ptr(mix, r);
      float* y = dn_conv_.data() + r * C;
      for (int64_t ch = 0; ch < C; ++ch) {
        const float* wc = L.conv_w.data() + ch * K;
        float acc = 0.0f;
        for (int64_t k = 0; k + 1 < K; ++k) acc += wc[k] * cs[k * C + ch];
        acc += wc[K - 1] * xr[ch];
        y[ch] = silu(acc);
      }
      if (K > 1) {
        std::copy(cs + C, cs + (K - 1) * C, cs);
        std::copy_n(xr, C, cs + (K - 2) * C);
        if (snap != nullptr && t == snap_t) std::copy_n(cs, (K - 1) * C, snap->conv.data() + ri * (K - 1) * C);
      }
      for (int64_t h = 0; h < nh * (1 + R); ++h) l2_normalize(y + h * hd);  // q, then every k
      const float* bar = row_ptr(ba, r);
      for (int64_t j = 0; j < nh * R; ++j) dn_beta_[static_cast<size_t>(r * nh * R + j)] = 1.0f / (1.0f + std::exp(-bar[j]));
      for (int64_t h = 0; h < nh; ++h) {
        const float a = bar[nh * R + h] + L.dt_bias[static_cast<size_t>(h)];
        float g = (a > 20.0f ? a : std::log1p(std::exp(a))) * L.ssm_a[static_cast<size_t>(h)];
        if (decay_min < 0.0f) g = std::clamp(g, decay_min, 0.0f);
        dn_decay_[static_cast<size_t>(r * nh + h)] = std::exp(g);
      }
    }
    // 2. The heads are independent: each runs its steps over the tokens in order.
    backend_.host_parallel_for(static_cast<size_t>(nh), [&](size_t h0, size_t h1) {
      for (auto h = static_cast<int64_t>(h0); h < static_cast<int64_t>(h1); ++h) {
        float* Sh = S + h * hd * hd;
        for (int64_t t = 0; t < n; ++t) {
          const int64_t r = r0 + t;
          const float* y = dn_conv_.data() + r * C;
          const float* q = y + h * hd;
          float* oh = row_ptr(o, r) + h * vh;
          for (int64_t j = 0; j < R; ++j) {
            const float* k = y + kd + j * kd + h * hd;
            const float* v = y + kd + R * kd + j * vd + h * vh;
            const float beta = dn_beta_[static_cast<size_t>(r * nh * R + j * nh + h)];
            const float decay = j == 0 ? dn_decay_[static_cast<size_t>(r * nh + h)] : 1.0f;
            for (int64_t i = 0; i < vh; ++i) {
              float* si_row = Sh + i * hd;
              float sk = 0.0f;
              if (j == 0) {
                for (int64_t c = 0; c < hd; ++c) si_row[c] *= decay;
              }
              for (int64_t c = 0; c < hd; ++c) sk += si_row[c] * k[c];
              const float delta = (v[i] - sk) * beta;
              for (int64_t c = 0; c < hd; ++c) si_row[c] += k[c] * delta;
              if (j == R - 1) {
                float acc = 0.0f;
                for (int64_t c = 0; c < hd; ++c) acc += si_row[c] * q[c];
                oh[i] = acc * scale;
              }
            }
          }
          const float* zh = row_ptr(z, r) + h * vh;
          double ss = 0;
          for (int64_t i = 0; i < vh; ++i) {
            oh[i] *= silu(zh[i]);
            ss += static_cast<double>(oh[i] * oh[i]);
          }
          const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(vh)) + eps);
          for (int64_t i = 0; i < vh; ++i) oh[i] = oh[i] * inv * L.ssm_norm[static_cast<size_t>(h * vh + i)];
          if (snap != nullptr && t == snap_t) std::copy_n(Sh, hd * hd, snap->ssm.data() + (ri * nh + h) * hd * hd);
        }
      }
    });
    r0 += n;
  }
  mark(ForwardOp::kAttention);
  backend_.matmul(o, L.ssm_out, nullptr, out);
}

// NoPE multi-query attention with the lightning indexer (llama.cpp's
// build_mqa / build_indexer_top_k). Every token's indexer key
// LayerNorm(Wk_idx x) (fp16, as llama.cpp's cache keeps it) is kept; a query
// that sees more than top_k tokens attends only to the top_k of them by
//   score_j = sum_h w_h * relu(q_h . key_j),
//   q = Wq_idx LayerNorm(x),  w = (Wproj x) / sqrt(heads * key_length);
// up to top_k tokens it attends to all of them (dense causal attention).
void Transformer::nc_attention(const Layer& L, const TensorView& xn, std::span<const SeqBatch> seqs,
                               KvBlockPool& cache, std::span<const int32_t> positions,
                               std::span<const int32_t> row_seq, const TensorView& out, int64_t m) {
  const ModelConfig& c = config_;
  const NemoChonkConfig& n = c.nemochonk;
  const int64_t q_dim = static_cast<int64_t>(c.num_heads) * c.head_dim, hd = c.head_dim;
  const int64_t id = n.idx_dim, ih = n.idx_heads, top = n.idx_top_k;
  const TensorView qkv = rows_of(qkv_, m), attn = rows_of(attn_, m);
  const TensorView q = cols_of(qkv, 0, q_dim), k = cols_of(qkv, q_dim, hd), v = cols_of(qkv, q_dim + hd, hd);
  const TensorView kr = rows_of(idx_k_, m);
  head_jobs_.clear();
  head_jobs_.push_back({xn, L.wq, q});
  head_jobs_.push_back({xn, L.wk, k});
  head_jobs_.push_back({xn, L.wv, v});
  head_jobs_.push_back({xn, L.idx_k, kr});  // the indexer key (normalized below)
  backend_.matmul_many(head_jobs_);
  mark(ForwardOp::kQkv);
  kv_views_.clear();
  for (const SeqBatch& sb : seqs) kv_views_.push_back(cache.layer_view(L.kv_index, sb.block_table));
  backend_.kv_store(k, v, positions, row_seq, kv_views_);
  mark(ForwardOp::kKvStore);

  backend_.layer_norm(kr, L.idx_k_norm, &L.idx_k_norm_b, n.layer_norm_eps, kr);
  const auto qi = static_cast<size_t>(L.qsa_index);
  bool need = false;
  int64_t r0 = 0;
  for (size_t si = 0; si < seqs.size(); ++si) {
    const SeqBatch& sb = seqs[si];
    std::vector<uint16_t>& raw = batch_rec_[si]->idx_raw[qi];
    const auto cnt = static_cast<int64_t>(sb.tokens.size());
    raw.resize(static_cast<size_t>((sb.start_pos + cnt) * id));
    for (int64_t i = 0; i < cnt; ++i) {
      const float* kv = row_ptr(kr, r0 + i);
      uint16_t* dst = raw.data() + (sb.start_pos + i) * id;
      for (int64_t e = 0; e < id; ++e) dst[e] = dynacore::fp32_to_fp16(kv[e]);
      need = need || sb.start_pos + i + 1 > top;
    }
    r0 += cnt;
  }
  if (need) {
    const TensorView ln = rows_of(nc_ln_, m), iq = rows_of(idx_q_, m), hw = rows_of(nc_hw_, m);
    backend_.layer_norm(xn, L.idx_q_norm, &L.idx_q_norm_b, n.layer_norm_eps, ln);
    backend_.matmul(ln, L.idx_q, nullptr, iq);
    backend_.matmul(xn, L.idx_proj, nullptr, hw);
    int32_t longest = 0;
    for (int32_t p : positions) longest = std::max(longest, p + 1);
    qsa_stride_ = longest;
    qsa_keep_.assign(static_cast<size_t>(m * qsa_stride_), 0);
    const float wscale = 1.0f / std::sqrt(static_cast<float>(id * ih));
    backend_.host_parallel_for(static_cast<size_t>(m), [&](size_t a, size_t e) {
      thread_local std::vector<float> score, key;
      thread_local std::vector<int32_t> order;
      for (size_t r = a; r < e; ++r) {
        const int64_t t = positions[r];
        uint8_t* keep = qsa_keep_.data() + static_cast<int64_t>(r) * qsa_stride_;
        if (t + 1 <= top) {
          std::fill(keep, keep + t + 1, uint8_t{1});
          continue;
        }
        const uint16_t* keys = batch_rec_[static_cast<size_t>(row_seq[r])]->idx_raw[qi].data();
        const float* qr = row_ptr(iq, static_cast<int64_t>(r));
        const float* wr = row_ptr(hw, static_cast<int64_t>(r));
        score.resize(static_cast<size_t>(t + 1));
        key.resize(static_cast<size_t>(id));
        for (int64_t j = 0; j <= t; ++j) {
          for (int64_t i = 0; i < id; ++i) key[static_cast<size_t>(i)] = dynacore::fp16_to_fp32(keys[j * id + i]);
          float s = 0.0f;
          for (int64_t h = 0; h < ih; ++h) {
            float dot = 0.0f;
            for (int64_t i = 0; i < id; ++i) dot += qr[h * id + i] * key[static_cast<size_t>(i)];
            s += std::max(dot, 0.0f) * (wr[h] * wscale);
          }
          score[static_cast<size_t>(j)] = s;
        }
        order.resize(static_cast<size_t>(t + 1));
        std::iota(order.begin(), order.end(), 0);
        std::nth_element(order.begin(), order.begin() + top - 1, order.end(), [&](int32_t x, int32_t y) {
          const float sx = score[static_cast<size_t>(x)], sy = score[static_cast<size_t>(y)];
          return sx > sy || (sx == sy && x < y);
        });
        for (int64_t i = 0; i < top; ++i) keep[order[static_cast<size_t>(i)]] = 1;
      }
    });
  }

  AttentionParams ap;
  ap.q = q;
  ap.out = attn;
  ap.positions = positions;
  ap.row_seq = row_seq;
  ap.kv = kv_views_;
  ap.num_heads = c.num_heads;
  ap.scale = 1.0f / std::sqrt(static_cast<float>(hd));
  if (need) {
    ap.key_keep = qsa_keep_;
    ap.key_keep_stride = qsa_stride_;
  }
  backend_.attention(ap);
  mark(ForwardOp::kAttention);
  backend_.matmul(attn, L.wo, nullptr, out);
  mark(ForwardOp::kAttnOut);
}

void Transformer::nemochonk_layers(std::span<const SeqBatch> seqs, KvBlockPool& cache,
                                   std::span<const int32_t> positions, std::span<const int32_t> row_seq,
                                   const TensorView& out, int64_t m) {
  const ModelConfig& c = config_;
  const NemoChonkConfig& n = c.nemochonk;
  const int64_t H = c.hidden_size, S = n.streams;
  const TensorView x = rows_of(x_, m), xn = rows_of(xn_, m), o = rows_of(o_, m), res = rows_of(hc_res_, m);
  const TensorView routed = rows_of(nc_routed_, m);
  for (int64_t r = 0; r < m; ++r) {
    const float* src = row_ptr(x, r);
    float* dst = row_ptr(res, r);
    for (int64_t s = 0; s < S; ++s) std::copy_n(src, H, dst + s * H);
  }
  for (int l = 0; l < c.num_layers; ++l) {
    const Layer& L = layers_[static_cast<size_t>(l)];
    nc_read(L.nc_attn_read, L.attn_norm, xn, m);
    if (n.is_moe(l)) nc_read(L.nc_moe_read, L.pre_exp_norm, routed, m);
    mark(ForwardOp::kNorm);
    if (L.rec_index >= 0) {
      nc_delta_product(L, xn, seqs, o, m);
    } else {
      nc_attention(L, xn, seqs, cache, positions, row_seq, o, m);
    }
    nc_write(L.nc_attn_mix, L.nc_attn_write, o, m);
    if (!n.has_ffn(l)) continue;
    nc_read(L.nc_ffn_read, L.ffn_norm, xn, m);
    mark(ForwardOp::kNorm);
    if (n.is_moe(l)) {
      nc_moe(L, xn, routed, o, m);
    } else {
      nc_ffn(xn, L.w_up, L.w_down, o, m);
    }
    nc_write(L.nc_ffn_mix, L.nc_ffn_write, o, m);
  }
  nc_read(nc_head_read_, output_norm_, out, m);
}

}  // namespace dynalm
