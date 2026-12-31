#pragma once

// Generic decoder-only transformer.
//
// One implementation for every supported family: all variation (RoPE style,
// norms, biases, fused QKV / gate-up, QK-norm, sandwich norms, soft-capping,
// sliding windows, tied embeddings) comes from ModelConfig. Weights are
// resolved into per-layer views once at construction, and all activation
// scratch is preallocated for `max_batch_tokens`, so forward() does no weight
// lookups and no allocation.

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <string_view>
#include <span>
#include <unordered_map>
#include <vector>

#include "dynacore/device/device.h"
#include "dynacore/base/status.h"
#include "execution/batch_planner.h"
#include "kv_cache/kv_cache.h"
#include "model/expert_cache.h"
#include "model_ir/model_config.h"
#include "model/seq_batch.h"
#include "model_ir/tensor_registry.h"
#include "tokenizer/tokenizer.h"
#include "common/core.h"

namespace dynalm {

// Optional per-op timing of forward passes (off by default; profiling adds
// one timestamp per op).
enum class ForwardOp : uint8_t {
  kEmbed, kNorm, kQkv, kRope, kKvStore, kAttention, kAttnOut, kMlpUp, kAct, kMlpDown, kMoeRoute, kMoeExperts,
  kMoeScatter, kLmHead, kCount
};
std::string_view forward_op_name(ForwardOp op);

struct ForwardProfile {
  std::array<int64_t, static_cast<size_t>(ForwardOp::kCount)> ns{};
  uint64_t calls = 0;
  uint64_t rows = 0;
  int64_t total_ns() const {
    int64_t t = 0;
    for (int64_t v : ns) t += v;
    return t;
  }
};

class Transformer {
 public:
  // `context_tokens`: the longest sequence this instance serves (0 = unknown);
  // selects LongRoPE's long factors when above rope.original_context.
  static Result<std::unique_ptr<Transformer>> create(const ModelConfig& config, const TensorRegistry& weights,
                                                     Device& backend, int32_t max_batch_tokens,
                                                     int64_t context_tokens = 0);

  const ModelConfig& config() const { return config_; }
  int32_t max_batch_tokens() const { return max_batch_; }

  // Runs tokens[i] at positions[i] (1 <= size <= max_batch_tokens) for one
  // sequence whose KV lives at `block_table`, writing K/V for every token and
  // the logits of the LAST token into `logits` (size vocab_size).
  Status forward(std::span<const TokenId> tokens, std::span<const int32_t> positions, KvBlockPool& cache,
                 std::span<const int32_t> block_table, std::span<float> logits);

  // Batched forward over several sequences (total tokens <= max_batch_tokens).
  // Every weight is read once for the whole batch. Logits for the last
  // `logits_last` tokens of each sequence with want_logits are written to
  // `logits` in order, one row of vocab_size floats each.
  // `plan` comes from the scheduler's planner call; null = plan here with
  // planner() (direct callers: generator, speculative decoding, tests).
  Status forward_batch(std::span<const SeqBatch> seqs, KvBlockPool& cache, std::span<float> logits,
                       const ExecutionPlan* plan = nullptr);

  // Embedding models (config().is_embedding()): runs all layers with the
  // model's attention causality (bidirectional for gemma-embedding), applies
  // output norm, pooling, optional dense projection heads, and L2
  // normalization. `out` must have length config().embedding_dim().
  // `token_types`: BERT segment ids per token (empty: all 0), for cross-encoder rerankers.
  Status forward_embed(std::span<const TokenId> tokens, KvBlockPool& cache,
                       std::span<const int32_t> block_table, std::span<float> out,
                       std::span<const int32_t> token_types = {});
  // Rows in the model's token-type (segment) table; 0 when it has none.
  int64_t token_type_count() const { return token_types_.data() != nullptr ? token_types_.dim(0) : 0; }

  // Plans batches for this model on this backend (DD-051).
  const BatchPlanner& planner() const { return *planner_; }
  // Replaces the planner's base kernel settings (before serving starts).
  void set_kernel_base(const KernelPlan& base);

  // MoE models: read the routed experts from the model file into a RAM cache
  // (ExpertCache) instead of through the mapping. Needs a device that routes
  // on the host (DynaCore's CPU device); outputs are unchanged.
  Status enable_expert_cache(const ExpertCache::Options& options);
  const ExpertCache* expert_cache() const { return expert_cache_.get(); }

  // EAGLE-3 drafting: the residual stream entering each of `layers` (in
  // order), for every row of each forward pass, kept on the host as
  // [rows, layers.size() * hidden] (captured()). Empty = off. Unsupported on
  // hyper-connection models, whose residual is several streams.
  Status set_capture_layers(std::vector<int32_t> layers) {
    if (!layers.empty() && config_.hyper.enabled()) {
      return Unsupported("EAGLE-3 drafting needs a single residual stream; this model has hyper-connections");
    }
    capture_layers_ = std::move(layers);
    return Status::Ok();
  }
  std::span<const float> captured() const { return captured_; }
  // The token embedding table (the EAGLE-3 head embeds with the target's).
  const TensorView& token_embedding() const { return tok_embd_; }

  // Gated DeltaNet models: how many sequences keep a recurrent state (at
  // least the scheduler's concurrent sequences; the least recently used is
  // dropped beyond this, and that sequence then fails rather than continue
  // from a wrong state).
  void set_recurrent_slots(int32_t n) { rec_slots_ = std::max(1, n); }

  // Recurrent-state checkpoints (Gated DeltaNet models): a copy of a
  // sequence's state after exactly the tokens of a prefix, so a later prompt
  // with that prefix starts from it instead of position 0 (its KV comes from
  // the prefix cache). At most `n` are kept, least recently used dropped;
  // 0 = off. Sequences are named by SeqBatch::seq_id.
  void set_recurrent_checkpoints(int32_t n);
  bool recurrent_checkpoints() const { return rec_ckpt_max_ > 0; }
  // Saves sequence `seq_id`'s state as it was after exactly `prefix`: its
  // current state, or the copy its last pass took at SeqBatch::snapshot_at.
  void save_recurrent_checkpoint(uint64_t seq_id, std::span<const TokenId> prefix);
  // Copies sequence `seq_id`'s current state aside (overwriting the previous
  // copy); commit_recurrent_stage saves that copy as a checkpoint later.
  void stage_recurrent(uint64_t seq_id);
  // Saves the staged copy of `seq_id` (taken after tokens[0, p)) as a
  // checkpoint of tokens[0, p).
  void commit_recurrent_stage(uint64_t seq_id, std::span<const TokenId> tokens);
  // The longest checkpoint that is a prefix of `tokens`, at most `max_tokens`
  // long; 0 = none.
  int32_t find_recurrent_checkpoint(std::span<const TokenId> tokens, int32_t max_tokens) const;
  // Starts sequence `seq_id` from that checkpoint; returns its length (0 =
  // none, and nothing changes).
  int32_t restore_recurrent_checkpoint(uint64_t seq_id, std::span<const TokenId> tokens, int32_t max_tokens);
  // Drops sequence `seq_id`'s state and staged copy (it is finished).
  void release_recurrent(uint64_t seq_id);
  struct RecurrentCheckpointStats {
    uint64_t saved = 0, restored = 0, restored_tokens = 0;
    int32_t kept = 0;
  };
  const RecurrentCheckpointStats& recurrent_checkpoint_stats() const { return rec_ckpt_stats_; }

  void set_profiling(bool on) { profiling_ = on; }
  const ForwardProfile& profile() const { return profile_; }
  void reset_profile() { profile_ = ForwardProfile{}; }

 private:
  Status load_cls_head(const TensorRegistry& w);  // reranker classifier head (PoolingType::kRank)
  // A hyper-connection mixer: per-stream RMSNorm gammas (host), the low-rank
  // down / up projections and the per-stream inject projection, or one merged
  // down|inject weight. No inject for the output head.
  struct HcMixer {
    std::vector<float> norm;
    TensorView down, up, inject, down_inject;
  };
  struct Layer {
    TensorView attn_norm, attn_norm_b;
    TensorView wq, wk, wv, wqkv, wo;
    TensorView bq, bk, bv, bqkv, bo;
    TensorView q_norm, k_norm, post_attn_norm;
    TensorView attn_output_norm, attn_output_norm_b;
    TensorView layer_output_norm, layer_output_norm_b;
    TensorView ffn_norm, ffn_norm_b;
    TensorView w_gate, w_up, w_gate_up, w_down;
    TensorView b_gate, b_up, b_down;
    TensorView post_ffn_norm;
    bool fused_qkv = false, fused_gate_up = false;
    // MoE: router [experts, hidden]; per-expert 2-D views of the 3-D expert
    // tensors (gate, up, down); optional shared expert with sigmoid gate.
    TensorView router;
    std::vector<std::array<TensorView, 3>> experts;
    TensorView gate_exps, up_exps, down_exps;  // the 3-D expert tensors (Device::moe_ffn)
    TensorView sh_router, sh_gate, sh_up, sh_down;
    std::vector<float> expert_bias;  // DeepSeek-V3: added to the scores to pick experts (host)
    // Gemma 4 MoE: the dense FFN and the routed experts run side by side on
    // the same input (each with its own norms), and their sum is the FFN
    // output. The router reads rms_norm(x) * router_in (the scale vector
    // over sqrt(hidden)); each expert's output is scaled by expert_scale.
    bool dual_ffn = false;
    TensorView pre_ffn_norm2, post_ffn_norm1, post_ffn_norm2, router_in;
    std::vector<float> expert_scale;
    // Multi-head latent attention (MlaConfig): Q (one projection, or a
    // low-rank pair with a norm), the latent|RoPE-key projection and its norm,
    // and per-head 2-D views of the K and V up-projections.
    TensorView wq_a, q_a_norm, wq_b, wkv_a, kv_a_norm;
    std::vector<TensorView> k_b, v_b;
    // Gated DeltaNet (DeltaNetConfig): the input projection (ssm_in: per K
    // head [q | k | v | z]; or ssm_qkv [Q | K | V] with ssm_z), beta|alpha,
    // the output projection, and the small per-channel / per-head constants
    // on the host.
    TensorView ssm_in, ssm_qkv, ssm_z, ssm_ba, ssm_out;
    TensorView ssm_qkvz, ssm_beta, ssm_alpha;  // qwen4exp: merged [Q | K | V | z]; separate beta, alpha
    std::vector<float> conv_w, dt_bias, ssm_a, ssm_norm;
    // Short convolution layers (ShortConvConfig) reuse ssm_in ([b | c | x]),
    // conv_w ([hidden][l_cache]) and ssm_out. Attention layers: attn_gate
    // ([heads, hidden]) when ModelConfig::attn_head_gate.
    TensorView attn_gate;
    // Hyper-connection mixers (HyperConnConfig) before the token mixer and the FFN.
    HcMixer hc_attn, hc_ffn;
    // PLE block (PleConfig) before this layer's mixer: key / value projections
    // of the gathered rows; on the host the grouped norm gammas and the conv
    // kernel [hc * hidden][conv_kernel]. ple_index: among the PLE layers, -1 = none.
    TensorView ple_key, ple_value;
    std::vector<float> ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv_w;
    int32_t ple_index = -1;
    // Sparse attention indexer (QsaConfig): q / k projections, per-head norm
    // gammas. qsa_index: among the sparse attention layers, -1 = none.
    TensorView idx_q, idx_k, idx_q_norm, idx_k_norm;
    int32_t qsa_index = -1;
    // NemoChonk (NemoChonkConfig): the static hyper-connection weights (host:
    // stream reads and writes [streams], mixes [streams x streams]); the latent
    // MoE (router input read, latent projections, the expert sum's norm); the
    // lightning indexer's score weights and LayerNorm biases.
    std::vector<float> nc_attn_read, nc_attn_write, nc_attn_mix, nc_ffn_read, nc_ffn_write, nc_ffn_mix, nc_moe_read;
    TensorView pre_exp_norm, latent_down, latent_up, routed_norm;
    TensorView idx_proj, idx_q_norm_b, idx_k_norm_b;
    // Gemma 4 per-layer input: gate [dim, hidden], projection [hidden, dim],
    // its norm; the layer's output scale; whether it has a KV of its own
    // (false: it reads an earlier layer's, kv_index is that layer's).
    TensorView pl_gate, pl_proj, pl_post_norm;
    float out_scale = 1.0f;
    bool kv_owner = true;
    int32_t rec_index = -1;  // index among the recurrent layers, -1 for attention layers
    int32_t kv_index = -1;   // layer index in the KV pool (ModelConfig::kv_layers), -1 for recurrent layers
  };
  // Gated DeltaNet for rows of `xn` into `out` ([m, hidden]), advancing each
  // sequence's recurrent state (batch_rec_) token by token.
  void delta_net(const Layer& L, const TensorView& xn, std::span<const SeqBatch> seqs, const TensorView& out, int64_t m);
  // Short convolution (LFM2/LFM3) for rows of `xn` into `out`, advancing each
  // sequence's kept inputs (batch_rec_).
  void short_conv(const Layer& L, const TensorView& xn, std::span<const SeqBatch> seqs, const TensorView& out, int64_t m);
  // Finds or starts each sequence's recurrent state (batch_rec_); fails when
  // a sequence continues at a position its state has not reached.
  Status bind_recurrent_states(std::span<const SeqBatch> seqs);
  // Sparse attention (QSA) of layer `l`: stores the rows' indexer keys and
  // the keys of the blocks they complete in each sequence's state, then, when
  // some row has more complete blocks than it may keep, each row's kept keys
  // into qsa_keep_ (row stride qsa_stride_). False: every row attends densely.
  bool qsa_select(int l, const Layer& L, const TensorView& xn, std::span<const SeqBatch> seqs,
                  std::span<const int32_t> positions, int64_t m);
  // MLA attention for rows of `xn` into `attn_out` ([m, hidden], before the residual).
  void mla_attention(int layer, const Layer& L, const TensorView& xn, std::span<const SeqBatch> seqs,
                     KvBlockPool& cache, const TensorView& attn_out, int64_t m);
  // Hyper-connections: the block input `out` ([m, hidden]) from the residual
  // streams `res` ([m, streams * hidden]); with `inject`, also each row's
  // stream weights for hc_combine (hc_w_).
  void hc_mix(const HcMixer& M, const TensorView& res, const TensorView& out, int64_t m, bool inject);
  // Adds a block output `y` ([m, hidden]) to every residual stream, weighted.
  void hc_combine(const TensorView& y, int64_t m);
  // PLE: each row's table rows (ple_rows_) from its sequence's last tokens,
  // advancing the per-sequence token history; prefetches the rows' pages.
  void ple_hash(std::span<const SeqBatch> seqs);
  // The PLE block of layer L on the residual streams (hc_res_), advancing
  // each sequence's conv history.
  void ple_block(const Layer& L, std::span<const SeqBatch> seqs, int64_t m);
  // Routed MoE MLP for rows of `xn`, accumulated into `out` (zeroed first).
  // rx: the router input when it differs from xn (Gemma 4); nullptr: xn.
  void moe_mlp(const Layer& L, const TensorView& xn, const TensorView& out, int64_t m,
               const TensorView* rx = nullptr);

  // NemoChonk (transformer_nemochonk.cpp): weights and scratch; the layer stack
  // from the embedded rows in x_ to the output read in `out` ([m, hidden]).
  Status init_nemochonk(const TensorRegistry& w, int32_t max_batch);
  void nemochonk_layers(std::span<const SeqBatch> seqs, KvBlockPool& cache, std::span<const int32_t> positions,
                        std::span<const int32_t> row_seq, const TensorView& out, int64_t m);
  // out = rms_norm(sum_s w[s] * stream_s) * gamma, for every row.
  void nc_read(std::span<const float> w, const TensorView& gamma, const TensorView& out, int64_t m);
  // stream_j = sum_s mix[j][s] * stream_s + w[j] * u, for every row.
  void nc_write(std::span<const float> mix, std::span<const float> w, const TensorView& u, int64_t m);
  // The gated delta product of a recurrent layer, rows of `xn` into `out`.
  void nc_delta_product(const Layer& L, const TensorView& xn, std::span<const SeqBatch> seqs, const TensorView& out,
                        int64_t m);
  // Multi-query attention with the lightning indexer, rows of `xn` into `out`.
  void nc_attention(const Layer& L, const TensorView& xn, std::span<const SeqBatch> seqs, KvBlockPool& cache,
                    std::span<const int32_t> positions, std::span<const int32_t> row_seq, const TensorView& out,
                    int64_t m);
  // down(relu2(up(x))) into `out`.
  void nc_ffn(const TensorView& x, const TensorView& up, const TensorView& down, const TensorView& out, int64_t m);
  // The latent MoE: router and latent input from `routed`, the shared expert from `x`.
  void nc_moe(const Layer& L, const TensorView& x, const TensorView& routed, const TensorView& out, int64_t m);

  Status forward_impl(std::span<const SeqBatch> seqs, KvBlockPool& cache, std::span<float> logits,
                      std::span<float> embed_out, const ExecutionPlan* plan);

  Transformer(const ModelConfig& c, Device& b) : config_(c), backend_(b) {}
  Status init(const TensorRegistry& weights, int32_t max_batch);
  // fp32 copy of a small vector weight (norms, biases), owned by the model.
  Result<TensorView> f32_vector(const Tensor& t);
  // Weights and scratch in backend memory (DD-045).
  Result<TensorView> device_weight(const Tensor& host);
  Result<Tensor> device_scratch(int64_t rows, int64_t cols);
  void norm(const TensorView& x, const TensorView& w, const TensorView& b, const TensorView& y);

  ModelConfig config_;
  Device& backend_;
  int32_t max_batch_ = 0;
  std::unique_ptr<BatchPlanner> planner_;
  KernelPlan kernels_;  // applied for the current forward pass

  TensorView tok_embd_, output_norm_, output_norm_b_, lm_head_;
  TensorView dense2_out_, dense3_out_;  // optional EmbeddingGemma dense projection heads
  // Reranker classification head (PoolingType::kRank), dequantized to f32 rows on the host:
  // optional pooler [cls_hidden_, hidden] + bias + tanh, then [cls_out_count, cls_hidden_] + bias.
  std::vector<float> cls_w_, cls_b_, cls_out_w_, cls_out_b_;
  int64_t cls_hidden_ = 0;
  TensorView token_types_, pos_embd_, token_embd_norm_, token_embd_norm_b_;  // BERT / Nomic-BERT
  std::vector<int32_t> token_type_zeros_;
  // Gemma 4 per-layer inputs: the token table, the embedding's projection and
  // its norm (times 1/sqrt(2)); scratch [rows, layers * dim] for the inputs
  // and the projection, [rows, dim] for a layer's gate; a vector of ones (V norm).
  TensorView pl_tok_, pl_model_proj_, pl_proj_norm_, ones_;
  Tensor pl_in_, pl_tmp_, pl_gate_;
  std::vector<TokenId> pl_tokens_;
  std::span<const int32_t> embed_token_types_;  // set for one forward_embed call
  std::vector<float> rope_freq_factors_;
  int64_t context_tokens_ = 0;
  std::vector<Layer> layers_;
  std::vector<Tensor> owned_;  // fp32 conversions + scratch

  // Scratch [max_batch, ...]
  Tensor x_, xn_, qkv_, attn_, o_, ff_a_, ff_b_;
  Tensor q_sep_, k_sep_;  // per-head Q/K norm models: contiguous Q and K (else empty)
  // MoE scratch: router logits, gathered rows, expert intermediates/outputs.
  Tensor router_, moe_x_, moe_a_, moe_b_, moe_y_, sh_gate_;
  Tensor moe_in_, moe_rx_, moe_out_;  // Gemma 4 MoE: expert input, router input, expert sum
  Tensor mla_q_, mla_qa_, mla_kva_, mla_qc_, mla_k_, mla_v_, mla_o_;  // MLA scratch
  Tensor qg_;                                       // gated attention: [Q | gate] per head
  Tensor hg_;                                       // per-head attention gates [rows, heads]
  Tensor sc_proj_;                                  // short convolution: [b | c | x] rows
  Tensor dn_proj_, dn_mix_, dn_z_, dn_ba_, dn_o_;   // DeltaNet scratch
  // Hyper-connections: the residual streams, their normalized copy, the
  // low-rank activations, the stream gates, the inject projections; the
  // output head mixer; per row and stream, the weight of the block output.
  Tensor hc_res_, hc_xn_, hc_lo_, hc_gate_, hc_di_;
  HcMixer hc_head_;
  std::vector<float> hc_w_;
  // PLE: the n-gram table, gathered rows [rows, heads * head_dim], key and
  // value projections; per row the table rows; host [rows, hc * hidden] gated
  // values and their normalized copies.
  TensorView ple_table_;
  Tensor ple_emb_, ple_key_, ple_val_;
  std::vector<TokenId> ple_rows_;
  std::vector<float> ple_g_, ple_cn_;
  int32_t num_ple_ = 0;
  bool ple_prefetch_ = true;
  // Sparse attention: indexer q [rows, heads * head_dim], k [rows, head_dim],
  // the new block keys [rows, head_dim] and their positions; the keep mask.
  Tensor idx_q_, idx_k_, idx_pool_;
  std::vector<int32_t> idx_pool_pos_;
  std::vector<const MediaInput*> idx_pool_media_;  // M-RoPE: each new block's sequence media
  std::vector<uint8_t> qsa_keep_;
  int64_t qsa_stride_ = 0;
  int32_t num_qsa_ = 0;
  // NemoChonk scratch: the residual streams (hc_res_), the router input
  // read, the latent rows, the output head's stream weights, the indexer's
  // normalized block inputs and score weights.
  Tensor nc_routed_, nc_lat_, nc_lat_out_, nc_ln_, nc_hw_;
  std::vector<float> nc_head_read_;
  std::vector<float> dn_conv_;                      // [rows, channels]: convolved, normalized [Q | K | V]
  std::vector<float> dn_beta_, dn_decay_;           // [rows, v heads]
  // Per-sequence DeltaNet state, keyed by SeqBatch::seq_id (or, without one,
  // by the sequence's first KV block). A sequence that starts again at
  // position 0 starts a fresh state.
  struct RecurrentState {
    int32_t next_pos = 0;  // -1 while a forward pass is updating it
    uint64_t last_use = 0;
    std::vector<float> conv;  // [recurrent layers][conv_kernel - 1][conv channels] (short conv: [l_cache - 1][hidden])
    std::vector<float> ssm;   // [recurrent layers][v heads][head_dim][head_dim]
    std::vector<int32_t> ple_prev;  // PLE: the last ngram_size - 1 tokens, oldest first; -1 = none
    std::vector<float> ple_conv;    // PLE: [PLE layers][conv history][hc * hidden], oldest first
    // Sparse attention, per QSA layer: every token's indexer key (fp16,
    // [tokens][head_dim]) and every complete block's key (fp16 values as
    // fp32, [blocks][head_dim]).
    std::vector<std::vector<uint16_t>> idx_raw;
    std::vector<std::vector<float>> idx_pool;
  };
  std::unordered_map<uint64_t, RecurrentState> rec_states_;
  std::unordered_map<uint64_t, RecurrentState> rec_staged_;  // stage_recurrent copies
  std::unordered_map<uint64_t, RecurrentState> rec_snap_;    // SeqBatch::snapshot_at copies
  std::vector<RecurrentState*> batch_snap_;  // per sequence of the current batch, or null
  std::vector<int64_t> batch_snap_t_;        // the batch token after which it is taken
  std::vector<int32_t> batch_snap_pos_;      // its position (SeqBatch::snapshot_at)
  struct RecurrentCheckpoint {
    std::vector<TokenId> tokens;  // the prefix the state holds
    RecurrentState state;
    uint64_t last_use = 0;
  };
  std::vector<RecurrentCheckpoint> rec_ckpts_;
  int32_t rec_ckpt_max_ = 0;
  uint64_t rec_ckpt_clock_ = 0;
  RecurrentCheckpointStats rec_ckpt_stats_;
  void keep_checkpoint(const RecurrentState& st, std::span<const TokenId> prefix);
  std::vector<RecurrentState*> batch_rec_;  // per sequence of the current batch
  std::vector<int32_t> batch_rec_end_;      // its position after this batch
  uint64_t rec_clock_ = 0;
  int32_t rec_slots_ = 8;
  int32_t num_recurrent_ = 0;
  std::vector<int32_t> iota_;
  std::vector<float> sig_scratch_;
  std::vector<Device::MatmulJob> head_jobs_;
  std::vector<std::vector<std::pair<int32_t, float>>> expert_rows_;  // per expert: (row, weight)
  std::vector<std::pair<float, int32_t>> route_scratch_;
  std::vector<Device::MatmulJob> up_jobs_, down_jobs_;
  std::vector<int32_t> gather_idx_;  // host-side row indices for gather/scatter ops
  std::vector<float> scatter_w_, router_host_;
  // Expert cache (enable_expert_cache): the experts of the current layer.
  std::unique_ptr<ExpertCache> expert_cache_;
  std::vector<int32_t> active_experts_;
  std::vector<const ExpertCache::Parts*> cached_parts_;
  std::vector<const ExpertCache::Parts*> cached_by_expert_;  // [expert] -> its cached views this step
  // Expert prediction (DYNALM_EXPERT_PREFETCH=0 turns it off): the next
  // layer's router applied to this layer's FFN input picks experts to read
  // ahead, while this layer computes.
  bool expert_prefetch_ = true;
  std::vector<float> predict_host_;
  std::vector<uint8_t> predict_mark_;
  std::vector<int32_t> predict_ids_;
  // Top-k of one row of router logits (ties: lower id), into route_scratch_.
  void top_k(const float* logits, int32_t ne, int32_t k);
  Status moe_error_;  // the first expert-cache failure of this forward pass
  std::vector<int32_t> capture_layers_;
  std::vector<float> captured_, capture_row_;
  Tensor logits_dev_;                // device logits rows (non-host-accessible backends)
  Tensor embed_pool_dev_, dense2_dev_, dense3_dev_;  // scratch for embedding pooling/projection
  std::vector<float> embed_host_;
  // Per-call batch metadata (reused, capacity max_batch).
  std::vector<TokenId> batch_tokens_;
  std::vector<int32_t> batch_pos_, batch_seq_, batch_seq_len_, logit_rows_;
  // M-RoPE models: 4 RoPE positions per row, section-major (RopeConfig::mrope_sections).
  std::vector<int32_t> batch_rope_pos_;
  // Rows of the batch that take an image row (SeqBatch::media), and its values.
  std::vector<std::pair<int64_t, const float*>> media_rows_;
  // Per row, the end of the keys it attends to (AttentionParams::key_end);
  // empty unless the batch has rows of a bidirectional media segment.
  std::vector<int32_t> batch_key_end_;
  std::vector<KvLayerView> kv_views_;

  void mark(ForwardOp op);
  bool profiling_ = false;
  int64_t mark_ns_ = 0;
  ForwardProfile profile_;
};

}  // namespace dynalm
