#include "runtime/speculative.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <numeric>
#include <string>
#include "runtime/sequence.h"
#include "common/core.h"

namespace dynalm {

// Ids usable for drafting: [0, shared) minus `blocked` (ascending).
struct SharedVocab {
  int32_t shared = 0;
  std::vector<TokenId> blocked;
};

namespace {

// GGUF files often pad the vocabulary to a round size, so a draft and a target of
// one family can differ by a few unused ids (Qwen2.5 0.5B has 151936, 7B 152064).
// That is accepted when the ids both have carry the same texts; the drafters then
// never feed the draft an id it lacks and never propose one the target lacks.
constexpr int32_t kMaxVocabPadding = 128;

bool never_text(TokenType t) {
  return t == TokenType::kControl || t == TokenType::kUnused || t == TokenType::kUndefined;
}

// The ids [0, shared) are valid, with the same texts, in both models, except
// `blocked`: ids whose texts differ but that are control or unused tokens in
// both (padding renamed by another converter, e.g. <|PAD_TOKEN|> / [PAD151665]),
// which drafting never uses.
Result<SharedVocab> shared_vocab(const Transformer& draft, const Tokenizer& draft_tok, const Tokenizer& target_tok) {
  const int32_t nd = draft_tok.vocab_size(), nt = target_tok.vocab_size();
  if (std::abs(nd - nt) > kMaxVocabPadding) {
    return InvalidArgument("draft model vocabulary (" + std::to_string(nd) + ") differs from the target's (" +
                           std::to_string(nt) + ")");
  }
  SharedVocab v;
  v.shared = std::min({nd, nt, static_cast<int32_t>(draft.config().vocab_size)});
  for (TokenId id = 0; id < v.shared; ++id) {
    if (draft_tok.token_text(id) == target_tok.token_text(id)) continue;
    if (!never_text(draft_tok.token_type(id)) || !never_text(target_tok.token_type(id))) {
      return InvalidArgument("draft and target vocabularies differ at token " + std::to_string(id));
    }
    v.blocked.push_back(id);
  }
  return v;
}

bool usable(TokenId t, const SharedVocab& v) {
  return t >= 0 && t < v.shared && !std::binary_search(v.blocked.begin(), v.blocked.end(), t);
}

bool all_usable(std::span<const TokenId> tokens, const SharedVocab& v) {
  return std::all_of(tokens.begin(), tokens.end(), [&](TokenId t) { return usable(t, v); });
}

}  // namespace

// --- NgramDrafter ---------------------------------------------------------------

void NgramDrafter::propose(std::span<const TokenId> ctx, int32_t k, std::vector<TokenId>& out) {
  out.clear();
  const auto len = static_cast<int64_t>(ctx.size());
  for (int32_t n = std::min<int32_t>(max_n_, static_cast<int32_t>(len) - 1); n >= min_n_ && k > 0; --n) {
    const std::span<const TokenId> suffix = ctx.subspan(static_cast<size_t>(len - n));
    // Latest earlier occurrence of the suffix whose continuation exists.
    for (int64_t start = len - n - 1; start >= 0; --start) {
      if (!std::equal(suffix.begin(), suffix.end(), ctx.begin() + start)) continue;
      const int64_t from = start + n;
      const int64_t count = std::min<int64_t>(k, len - from);
      out.assign(ctx.begin() + from, ctx.begin() + from + count);
      return;
    }
  }
}

// --- ModelDrafter -----------------------------------------------------------------

ModelDrafter::ModelDrafter(Transformer& draft, KvBlockPool& cache, SharedVocab vocab)
    : model_(draft), kv_(cache), vocab_(std::make_unique<SharedVocab>(std::move(vocab))), logits_(static_cast<size_t>(draft.config().vocab_size)),
      positions_(static_cast<size_t>(draft.max_batch_tokens())) {}

Result<std::unique_ptr<ModelDrafter>> ModelDrafter::create(Transformer& draft, KvBlockPool& cache,
                                                           const Tokenizer& draft_tok, const Tokenizer& target_tok) {
  ENGINE_ASSIGN_OR_RETURN(SharedVocab shared, shared_vocab(draft, draft_tok, target_tok));
  return std::unique_ptr<ModelDrafter>(new ModelDrafter(draft, cache, std::move(shared)));
}

// Computes K/V for `tokens` (appended after computed_) and returns the
// draft's greedy next token.
Status ModelDrafter::feed(std::span<const TokenId> tokens, TokenId& next) {
  size_t done = 0;
  while (done < tokens.size()) {
    const auto n = std::min<size_t>(tokens.size() - done, static_cast<size_t>(model_.max_batch_tokens()));
    const auto start = static_cast<int32_t>(computed_.size());
    ENGINE_RETURN_IF_ERROR(kv_.reserve(start + static_cast<int64_t>(n)));
    std::iota(positions_.begin(), positions_.begin() + static_cast<std::ptrdiff_t>(n), start);
    ENGINE_RETURN_IF_ERROR(model_.forward(tokens.subspan(done, n), {positions_.data(), n}, kv_.pool(),
                                          kv_.block_table(), logits_));
    computed_.insert(computed_.end(), tokens.begin() + static_cast<std::ptrdiff_t>(done),
                     tokens.begin() + static_cast<std::ptrdiff_t>(done + n));
    done += n;
  }
  next = sample_greedy(logits_);
  return Status::Ok();
}

void ModelDrafter::propose(std::span<const TokenId> ctx, int32_t k, std::vector<TokenId>& out) {
  out.clear();
  if (k <= 0 || ctx.empty() || !status_.ok()) return;
  // Roll back to the longest prefix shared with what the draft has computed
  // (rejected drafts and their K/V are dropped). Keep >= 1 token to feed.
  size_t common = 0;
  while (common < computed_.size() && common < ctx.size() && computed_[common] == ctx[common]) ++common;
  common = std::min(common, ctx.size() - 1);
  computed_.resize(common);
  kv_.truncate(static_cast<int64_t>(common));
  if (static_cast<int64_t>(ctx.size()) + k > model_.config().context_length) return;
  if (!all_usable(ctx.subspan(common), *vocab_)) return;  // an id the draft cannot take

  TokenId next;
  if (Status s = feed(ctx.subspan(common), next); !s.ok()) {
    status_ = s;  // drafting is an optimization: stop proposing, never fail the request
    return;
  }
  if (!usable(next, *vocab_)) return;
  out.push_back(next);
  while (static_cast<int32_t>(out.size()) < k) {
    const TokenId last = out.back();
    if (Status s = feed({&last, 1}, next); !s.ok()) {
      status_ = s;
      return;
    }
    if (!usable(next, *vocab_)) return;
    out.push_back(next);
  }
}

// --- MtpDrafter ----------------------------------------------------------------------

MtpDrafter::MtpDrafter(Transformer& target, std::unique_ptr<KvBlockPool> pool)
    : model_(target), pool_(std::move(pool)), kv_(*pool_) {}

MtpDrafter::~MtpDrafter() = default;

Result<std::unique_ptr<MtpDrafter>> MtpDrafter::create(Transformer& target, Device& device, int64_t context_tokens) {
  if (!target.has_mtp()) return InvalidArgument("MtpDrafter: the model has no MTP layer enabled (Transformer::enable_mtp)");
  KvGeometry g = kv_geometry_for(target.config(), DType::kF16, 16, std::max<int64_t>(context_tokens, 16) + 16);
  g.num_layers = 1;
  ENGINE_ASSIGN_OR_RETURN(auto pool, KvBlockPool::create(g, device));
  return std::unique_ptr<MtpDrafter>(new MtpDrafter(target, std::move(pool)));
}

// One MTP pass over rows at positions start_pos.. (chunked to the batch
// size); afterwards next_ / h_last_ come from its last row.
Status MtpDrafter::run(std::span<const TokenId> tokens, int32_t start_pos, std::span<const float> h) {
  const int64_t D = model_.hidden_width();
  const auto vocab = static_cast<size_t>(model_.config().vocab_size);
  logits_.resize(vocab);
  size_t done = 0;
  while (done < tokens.size()) {
    const auto n = std::min<size_t>(tokens.size() - done, static_cast<size_t>(model_.max_batch_tokens()));
    const int32_t pos = start_pos + static_cast<int32_t>(done);
    ENGINE_RETURN_IF_ERROR(kv_.reserve(pos + static_cast<int64_t>(n)));
    h_out_.resize(n * static_cast<size_t>(D));
    const bool last = done + n == tokens.size();
    const SeqBatch b{tokens.subspan(done, n), pos, kv_.block_table(), last, 1};
    ENGINE_RETURN_IF_ERROR(model_.forward_mtp({&b, 1}, *pool_, h.subspan(done * static_cast<size_t>(D), n * static_cast<size_t>(D)),
                                              std::span<float>(logits_.data(), last ? vocab : 0), h_out_));
    ++passes_;
    done += n;
    if (last) h_last_.assign(h_out_.end() - D, h_out_.end());
  }
  next_ = sample_greedy(logits_);
  next_pos_ = start_pos + static_cast<int32_t>(tokens.size());
  return Status::Ok();
}

void MtpDrafter::observe(int32_t start_pos, std::span<const float> hidden, std::span<const TokenId> next_tokens) {
  ready_ = false;
  if (!status_.ok() || next_tokens.empty()) return;
  if (start_pos > len_) {  // rows the MTP never saw (drafting was off): no draft until it catches up
    status_ = InvalidArgument("MtpDrafter: rows skipped");
    return;
  }
  // Rows from start_pos on replace whatever the MTP cache held there (its own
  // chained drafts, or rejected rows).
  len_ = start_pos;
  kv_.truncate(len_);
  if (Status st = run(next_tokens, start_pos, hidden); !st.ok()) {
    status_ = st;
    return;
  }
  len_ = start_pos + static_cast<int32_t>(next_tokens.size());
  ready_ = true;
}

void MtpDrafter::propose(std::span<const TokenId> context, int32_t k, std::vector<TokenId>& out) {
  (void)context;
  out.clear();
  if (k <= 0 || !ready_ || !status_.ok()) return;
  if (next_pos_ + k > model_.config().context_length) return;
  out.push_back(next_);
  // Chained drafts: the MTP's own h with the token it just drafted. Their
  // cache rows lie past len_ and are replaced by the next observe().
  std::vector<float> h = h_last_;
  while (static_cast<int32_t>(out.size()) < k) {
    const TokenId t = out.back();
    if (Status st = run({&t, 1}, next_pos_, h); !st.ok()) {
      status_ = st;
      return;
    }
    out.push_back(next_);
    h = h_last_;
  }
}

// --- BatchDrafter --------------------------------------------------------------------

BatchDrafter::BatchDrafter(Transformer& draft, KvBlockPool& cache, SharedVocab vocab)
    : model_(draft), cache_(cache), vocab_(std::make_unique<SharedVocab>(std::move(vocab))) {}

BatchDrafter::~BatchDrafter() = default;
ModelDrafter::~ModelDrafter() = default;

Result<std::unique_ptr<BatchDrafter>> BatchDrafter::create(Transformer& draft, KvBlockPool& cache,
                                                           const Tokenizer& draft_tok, const Tokenizer& target_tok) {
  ENGINE_ASSIGN_OR_RETURN(SharedVocab shared, shared_vocab(draft, draft_tok, target_tok));
  return std::unique_ptr<BatchDrafter>(new BatchDrafter(draft, cache, std::move(shared)));
}

BatchDrafter::Stream& BatchDrafter::stream(uint64_t id) {
  auto& s = streams_[id];
  if (!s) s = std::make_unique<Stream>(cache_);
  return *s;
}

void BatchDrafter::release(uint64_t id) { streams_.erase(id); }

Status BatchDrafter::run(std::span<const SeqBatch> batch, size_t rows_with_logits) {
  logits_.resize(rows_with_logits * static_cast<size_t>(model_.config().vocab_size));
  ++passes_;
  return model_.forward_batch(batch, cache_, logits_);
}

void BatchDrafter::propose(std::span<const Request> requests) {
  for (const Request& r : requests) r.out->clear();
  if (!status_.ok() || requests.empty()) return;
  const auto vocab = static_cast<size_t>(model_.config().vocab_size);
  const int32_t cap = model_.max_batch_tokens();
  struct Live {
    const Request* r;
    Stream* s;
    size_t fed = 0;      // catch-up tokens of r->context already computed this round
    bool stopped = false;  // drew an id the target cannot take
  };
  std::vector<Live> live;
  for (const Request& r : requests) {
    if (r.k <= 0 || r.context.empty() ||
        static_cast<int64_t>(r.context.size()) + r.k > model_.config().context_length) {
      continue;
    }
    Stream& s = stream(r.id);
    size_t common = 0;
    while (common < s.computed.size() && common < r.context.size() && s.computed[common] == r.context[common]) ++common;
    common = std::min(common, r.context.size() - 1);  // keep >= 1 token to feed
    if (!all_usable(r.context.subspan(common), *vocab_)) continue;  // an id the draft cannot take
    s.computed.resize(common);
    s.kv.truncate(static_cast<int64_t>(common));
    live.push_back({&r, &s, common});
  }
  auto fail = [&](Status st) {
    status_ = std::move(st);  // drafting is an optimization: stop, never fail a request
    for (const Request& r : requests) r.out->clear();
  };
  std::vector<SeqBatch> batch;
  std::vector<Live*> owner;
  // Catch-up: every stream's missing tokens, in passes of at most `cap` rows;
  // a stream gets logits in the pass that completes its catch-up.
  for (;;) {
    batch.clear();
    owner.clear();
    int32_t rows = 0;
    size_t with_logits = 0;
    for (Live& l : live) {
      const size_t left = l.r->context.size() - l.fed;
      if (left == 0 || rows >= cap) continue;
      const auto n = static_cast<int32_t>(std::min<size_t>(left, static_cast<size_t>(cap - rows)));
      if (Status st = l.s->kv.reserve(static_cast<int64_t>(l.fed) + n); !st.ok()) return fail(st);
      const bool last = static_cast<size_t>(n) == left;
      batch.push_back({l.r->context.subspan(l.fed, static_cast<size_t>(n)), static_cast<int32_t>(l.fed),
                       l.s->kv.block_table(), last});
      owner.push_back(&l);
      with_logits += last ? 1 : 0;
      rows += n;
    }
    if (batch.empty()) break;
    if (Status st = run(batch, with_logits); !st.ok()) return fail(st);
    size_t li = 0;
    for (size_t b = 0; b < batch.size(); ++b) {
      Live& l = *owner[b];
      l.s->computed.insert(l.s->computed.end(), batch[b].tokens.begin(), batch[b].tokens.end());
      l.fed += batch[b].tokens.size();
      if (!batch[b].want_logits) continue;
      const TokenId t = sample_greedy({logits_.data() + li++ * vocab, vocab});
      if (usable(t, *vocab_)) l.r->out->push_back(t);
    }
  }
  // Then one token per stream and pass until each has k drafts.
  for (;;) {
    batch.clear();
    owner.clear();
    for (Live& l : live) {
      if (l.stopped || l.r->out->empty() || static_cast<int32_t>(l.r->out->size()) >= l.r->k ||
          static_cast<int32_t>(batch.size()) >= cap) {
        continue;
      }
      const auto pos = static_cast<int64_t>(l.s->computed.size());
      if (Status st = l.s->kv.reserve(pos + 1); !st.ok()) return fail(st);
      batch.push_back({std::span<const TokenId>(&l.r->out->back(), 1), static_cast<int32_t>(pos), l.s->kv.block_table(),
                       true});
      owner.push_back(&l);
    }
    if (batch.empty()) break;
    if (Status st = run(batch, batch.size()); !st.ok()) return fail(st);
    for (size_t b = 0; b < batch.size(); ++b) {
      Live& l = *owner[b];
      l.s->computed.push_back(batch[b].tokens[0]);
      const TokenId t = sample_greedy({logits_.data() + b * vocab, vocab});
      if (usable(t, *vocab_)) {
        l.r->out->push_back(t);
      } else {
        l.stopped = true;
      }
    }
  }
}

// --- SpecController ----------------------------------------------------------------

SpecController::SpecController(int32_t max_k) {
  for (int32_t k : {max_k, std::min(3, max_k), 0}) {
    if (k < 0) continue;
    if (std::none_of(arms_.begin(), arms_.end(), [&](const Arm& a) { return a.k == k; })) arms_.push_back({k});
  }
}

double SpecController::rate(int32_t k) const {
  for (const Arm& a : arms_) {
    if (a.k == k) return a.ms > 0 ? a.tok / a.ms : 0;
  }
  return 0;
}

size_t SpecController::best_index() const {
  size_t best = 0;
  for (size_t i = 1; i < arms_.size(); ++i) {
    if (rate(arms_[i].k) > rate(arms_[best].k)) best = i;
  }
  return best;
}

int32_t SpecController::best_k() const { return arms_[best_index()].k; }

int32_t SpecController::next_k() {
  for (const Arm& a : arms_) {
    if (a.samples < kWarmupRounds) return a.k;
  }
  if (probe_left_ > 0) {
    --probe_left_;
    return arms_[probe_arm_].k;
  }
  const size_t best = best_index();
  if (probing_) {  // a probe finished: back off while it confirms the best arm
    probing_ = false;
    interval_ = arms_[best].k == probe_best_k_ ? std::min(2 * interval_, kReprobeMax) : kReprobeMin;
    next_probe_ = round_ + interval_;
  }
  if (next_probe_ < 0) next_probe_ = round_ + interval_;
  if (arms_.size() > 1 && round_ >= next_probe_) {
    size_t oldest = best == 0 ? 1 : 0;
    for (size_t i = 0; i < arms_.size(); ++i) {
      if (i != best && arms_[i].last_round < arms_[oldest].last_round) oldest = i;
    }
    probe_arm_ = oldest;
    probe_left_ = kProbeRounds - 1;
    probing_ = true;
    probe_best_k_ = arms_[best].k;
    return arms_[oldest].k;
  }
  return arms_[best].k;
}

void SpecController::record(int32_t k, int32_t emitted, double ms) {
  const bool catch_up = k > 0 && last_k_ == 0;
  last_k_ = k;
  for (Arm& a : arms_) {
    if (catch_up) {
      if (a.k == k) a.last_round = round_;
      continue;
    }
    if (a.k != k) continue;
    if (a.samples == 0) {
      a.tok = emitted;
      a.ms = ms;
    } else {
      a.tok += kAlpha * (emitted - a.tok);
      a.ms += kAlpha * (ms - a.ms);
    }
    ++a.samples;
    a.last_round = round_;
  }
  ++round_;
}

// --- SpeculativeGenerator -------------------------------------------------------------

Status SpeculativeGenerator::generate(std::span<const TokenId> prompt, const GenerateOptions& opts,
                                      const SpeculativeOptions& spec, FunctionRef<bool(TokenId)> on_token,
                                      SpeculativeStats* stats_out) {
  if (prompt.empty()) return InvalidArgument("empty prompt");
  if (spec.draft_tokens < 0 || spec.draft_tokens + 1 > model_.max_batch_tokens()) {
    return InvalidArgument("draft_tokens must be in [0, max_batch_tokens - 1]");
  }
  ENGINE_RETURN_IF_ERROR(spec.sampling.validate());
  const ModelConfig& c = model_.config();
  const auto vocab = static_cast<size_t>(c.vocab_size);
  if (static_cast<int64_t>(prompt.size()) + opts.max_new_tokens > c.context_length) {
    return InvalidArgument("prompt + max_new_tokens exceeds context length " + std::to_string(c.context_length));
  }

  std::vector<TokenId> tokens(prompt.begin(), prompt.end());
  KvBlockTable kv(cache_);
  const bool recurrent = c.delta_net.enabled();
  const bool hidden = drafter_.needs_hidden();
  model_.set_capture_hidden(hidden);
  const int64_t hw = hidden ? model_.hidden_width() : 0;
  std::vector<float> keep;        // prefill: hidden rows not yet reported to the drafter
  std::vector<TokenId> next_tok;  // the token after each reported row
  Sampler sampler(spec.sampling);
  std::vector<float> logits(static_cast<size_t>(spec.draft_tokens + 1) * vocab);
  std::vector<TokenId> drafts;
  SpeculativeStats st;

  // Prefill; logits of the last prompt token give the first token.
  int64_t computed = 0;
  while (computed < static_cast<int64_t>(tokens.size())) {
    const int64_t n = std::min<int64_t>(static_cast<int64_t>(tokens.size()) - computed, model_.max_batch_tokens());
    ENGINE_RETURN_IF_ERROR(kv.reserve(computed + n));
    const bool last_chunk = computed + n == static_cast<int64_t>(tokens.size());
    const SeqBatch b{std::span<const TokenId>(tokens).subspan(static_cast<size_t>(computed), static_cast<size_t>(n)),
                     static_cast<int32_t>(computed), kv.block_table(), last_chunk, 1};
    ENGINE_RETURN_IF_ERROR(model_.forward_batch({&b, 1}, cache_, std::span<float>(logits.data(), last_chunk ? vocab : 0)));
    if (hidden) keep.insert(keep.end(), model_.hidden().begin(), model_.hidden().begin() + n * hw);
    computed += n;
  }

  // Emits one token; false when generation must stop after it.
  bool stop = false;
  auto emit = [&](TokenId t) {
    tokens.push_back(t);
    ++st.generated;
    if (!on_token(t)) stop = true;
    if (opts.stop_at_eog && tokenizer_.is_eog(t)) stop = true;
    if (st.generated >= opts.max_new_tokens) stop = true;
    return !stop;
  };
  emit(sampler.sample(std::span<float>(logits.data(), vocab), tokens));
  if (hidden && !stop) {  // every prompt row, each with the token after it
    next_tok.assign(tokens.begin() + 1, tokens.end());
    drafter_.observe(0, keep, next_tok);
    keep = {};
  }

  SpecController ctrl(spec.draft_tokens);
  using Clock = std::chrono::steady_clock;
  while (!stop) {
    // tokens[computed] is the last emitted token, not yet in the KV cache.
    const int32_t room = opts.max_new_tokens - st.generated;  // tokens we may still emit (>= 1)
    const int32_t k = spec.adaptive ? ctrl.next_k() : spec.draft_tokens;
    const Clock::time_point t0 = Clock::now();
    const int32_t emitted_before = st.generated;
    drafts.clear();
    if (k > 0) drafter_.propose(tokens, std::min(k, room - 1), drafts);
    if (k == 0) ++st.plain_passes;
    const auto nd = static_cast<int32_t>(drafts.size());
    std::vector<TokenId>& feed = drafts;  // reuse: [last token, drafts...]
    feed.insert(feed.begin(), tokens.back());
    ENGINE_RETURN_IF_ERROR(kv.reserve(computed + nd + 1));
    if (recurrent) model_.set_recurrent_checkpoints(nd);
    const SeqBatch b{feed, static_cast<int32_t>(computed), kv.block_table(), true, nd + 1};
    ENGINE_RETURN_IF_ERROR(
        model_.forward_batch({&b, 1}, cache_, std::span<float>(logits.data(), static_cast<size_t>(nd + 1) * vocab)));
    ++st.target_passes;
    st.drafted += nd;

    // Row i scores the token after feed[i]: accept drafts while they match.
    int32_t accepted = 0;
    for (int32_t i = 0; i <= nd && !stop; ++i) {
      const std::span<float> row(logits.data() + static_cast<size_t>(i) * vocab, vocab);
      if (i < nd) {
        bool ok = false;
        const TokenId t = sampler.sample_speculative(row, tokens, feed[static_cast<size_t>(i) + 1], ok);
        emit(t);
        if (!ok) break;
        ++accepted;
      } else {
        emit(sampler.sample(row, tokens));  // all drafts accepted: bonus token
      }
    }
    st.accepted += accepted;
    // A recurrent state holds every fed row: back to the last accepted one.
    if (recurrent && accepted < nd) ENGINE_RETURN_IF_ERROR(model_.restore_recurrent(kv.block_table()[0], accepted));
    // The kept rows (the fed token and the accepted drafts), each with the
    // token now after it, for a drafter reading hidden states.
    if (hidden && !stop) {
      next_tok.assign(tokens.end() - (accepted + 1), tokens.end());
      drafter_.observe(static_cast<int32_t>(computed),
                       model_.hidden().first(static_cast<size_t>((accepted + 1) * hw)), next_tok);
    }
    // Valid K/V: the fed last token and the accepted drafts. Roll back the rest.
    computed += accepted + 1;
    kv.truncate(computed);
    if (spec.adaptive) {
      ctrl.record(k, st.generated - emitted_before,
                  std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
  }
  st.final_k = spec.adaptive ? ctrl.best_k() : spec.draft_tokens;
  model_.set_capture_hidden(false);
  if (stats_out) *stats_out = st;
  return Status::Ok();
}

}  // namespace dynalm
