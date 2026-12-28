// Phase 27: speculative decoding speed-up (single sequence, greedy).
//
//   bench_speculative <target.gguf> [draft.gguf | mtp | -] [threads] [k]
//
// For two chat prompts — one that quotes its input (prompt lookup's best
// case) and an open-ended one — compares plain greedy decoding with the
// n-gram drafter and (if given) a draft model sharing the target's
// vocabulary, or ("mtp") the target's own multi-token prediction layer.
// Reports decode tok/s, acceptance, tokens per target pass, and whether the
// output equals plain greedy.
//
// Environment: BENCH_EXPERT_CACHE_MB=N reads the target's experts from the
// file into an N MiB cache (models larger than RAM, as --experts-from-disk);
// BENCH_TOKENS=N new tokens per run (default 96); BENCH_ADAPTIVE=0 fixes the
// draft length at k (default: chosen per round from measured speed);
// BENCH_NGRAM=0 skips the n-gram drafter; BENCH_ORACLE=1 adds a drafter that
// proposes the plain greedy tokens (all accepted: isolates the cost and the
// arithmetic of multi-row verification); BENCH_INT8_ROWS=N sets the int8
// activation rows (default: the engine's).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "dynacore/cpu/cpu_device.h"
#include "dynacore/base/timer.h"
#include "loader/model_loader.h"
#include "dynacore/hardware/cpu_info.h"
#include "dynacore/hardware/isa.h"
#include "runtime/generator.h"
#include "runtime/sequence.h"
#include "runtime/engine.h"
#include "runtime/speculative.h"
#include "dynacore/cpu/qmm.h"
#include "common/core.h"

using namespace dynalm;

namespace {

struct Model {
  std::unique_ptr<LoadedModel> m;
  std::unique_ptr<KvBlockPool> kv;
  std::unique_ptr<Transformer> tf;
};

int64_t env_int(const char* name, int64_t fallback) {
  const char* v = std::getenv(name);
  return v != nullptr && *v != '\0' ? std::atoll(v) : fallback;
}

bool load(const std::string& path, CpuDevice& be, Model& out, bool mtp = false, int64_t expert_cache_mb = 0) {
  auto m = load_model(path);
  if (!m.ok()) return std::fprintf(stderr, "%s\n", m.status().to_string().c_str()), false;
  out.m = std::move(*m);
  auto kv = KvBlockPool::create(kv_geometry_for(out.m->config, DType::kF16, 16, 4096), be);
  auto tf = Transformer::create(out.m->config, out.m->weights, be, 64, 4096);
  if (!kv.ok() || !tf.ok()) {
    std::fprintf(stderr, "%s\n", (!kv.ok() ? kv.status() : tf.status()).to_string().c_str());
    return false;
  }
  out.kv = std::move(*kv);
  out.tf = std::move(*tf);
  // The engine's int8 activation rows (EngineOptions::int8_decode_rows; on
  // ARM64 every row count with the qmm kernels), so verification passes run
  // the decode arithmetic per row. BENCH_INT8_ROWS=N overrides (-1: the plan default).
  int64_t int8_rows = env_int("BENCH_INT8_ROWS", -2);
  if (int8_rows == -2) {
#if defined(__aarch64__) || defined(_M_ARM64)
    int8_rows = dynacore::qmm::accelerated() && KernelPlan::defaults().qmm ? kQmmInt8Rows : kNeonInt8Rows;
#else
    int8_rows = -1;
#endif
  }
  if (int8_rows >= 0) {
    KernelPlan base = KernelPlan::defaults();
    base.int8_decode_max_rows = static_cast<int32_t>(int8_rows);
    out.tf->set_kernel_base(base);
  }
  if (mtp) {
    if (Status st = out.tf->enable_mtp(out.m->mtp_weights); !st.ok()) {
      return std::fprintf(stderr, "MTP: %s\n", st.to_string().c_str()), false;
    }
  }
  if (expert_cache_mb > 0) {
    ExpertCache::Options eo;
    eo.budget_bytes = expert_cache_mb << 20;
    if (Status st = out.tf->enable_expert_cache(eo); !st.ok()) {
      return std::fprintf(stderr, "expert cache: %s\n", st.to_string().c_str()), false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return std::fprintf(stderr, "usage: bench_speculative <target.gguf> [draft.gguf] [threads] [k]\n"), 1;
  const int threads = argc > 3 ? std::atoi(argv[3]) : cpu_info().physical_cores;
  const int k = argc > 4 ? std::atoi(argv[4]) : 4;
  ThreadPool pool(threads);
  CpuDevice be(pool, select_best_isa(cpu_info().features));
  Model target, draft;
  const bool use_mtp = argc > 2 && std::string(argv[2]) == "mtp";
  if (!load(argv[1], be, target, use_mtp, env_int("BENCH_EXPERT_CACHE_MB", 0))) return 1;
  const bool have_draft = argc > 2 && !use_mtp && std::string(argv[2]) != "-" && load(argv[2], be, draft);
  const bool adaptive = env_int("BENCH_ADAPTIVE", 1) != 0, with_ngram = env_int("BENCH_NGRAM", 1) != 0;

  const std::string paragraph =
      "The library opens at nine in the morning and closes at six in the evening. Visitors may borrow up to five "
      "books at a time for three weeks. Late returns are charged ten cents per day, and lost books must be "
      "replaced or paid for at the current price.";
  const std::pair<const char*, std::string> prompts[] = {
      {"quote", "Repeat the following text exactly, then stop:\n\n" + paragraph},
      {"open", "Write a short story about a lighthouse keeper who finds a message in a bottle."},
  };
  const auto kTokens = static_cast<int32_t>(env_int("BENCH_TOKENS", 96));
  std::printf("target %s, draft %s, %d threads, k = %d%s, %d new tokens (greedy)\n\n", argv[1],
              have_draft || use_mtp ? argv[2] : "(none)", threads, k, adaptive ? " (adaptive)" : " (fixed)", kTokens);
  std::printf("%-6s %-8s %9s %9s %11s %10s %7s\n", "prompt", "drafter", "tok/s", "speedup", "acceptance", "tok/pass",
              "exact");

  for (const auto& [name, text] : prompts) {
    const ChatMessage msgs[] = {{"user", text}};
    auto chat = target.m->chat_template->apply(msgs, true);
    if (!chat.ok()) return 1;
    const std::vector<TokenId> prompt = target.m->tokenizer->encode(*chat, true, true);
    GenerateOptions o;
    o.max_new_tokens = kTokens;
    o.stop_at_eog = false;

    Generator plain(*target.tf, *target.kv, *target.m->tokenizer);
    std::vector<TokenId> ref;
    (void)plain.generate(prompt, o, [&](TokenId t) { ref.push_back(t); return true; });  // warm-up
    const std::vector<TokenId> warm = ref;
    ref.clear();
    GenerationStats gs;
    (void)plain.generate(prompt, o, [&](TokenId t) { ref.push_back(t); return true; }, &gs);
    const double base = gs.decode_tok_per_s();
    if (std::getenv("BENCH_CONSIST") != nullptr) {
      size_t w = 0;
      while (w < warm.size() && w < ref.size() && warm[w] == ref[w]) ++w;
      std::printf("  consist %s: two plain runs agree for %zu of %zu tokens\n", name, w, ref.size());
      // Plain decoding against one prefill pass of the same tokens: the
      // token decoding chose at i, and the prefill's choice there.
      for (size_t i = 8; i < ref.size(); i += 8) {
        std::vector<TokenId> ctx(prompt);
        ctx.insert(ctx.end(), ref.begin(), ref.begin() + static_cast<std::ptrdiff_t>(i));
        KvBlockTable kt(*target.kv);
        std::vector<float> lg(static_cast<size_t>(target.m->config.vocab_size));
        bool ok = kt.reserve(static_cast<int64_t>(ctx.size())).ok();
        for (size_t b = 0; ok && b < ctx.size(); b += 64) {
          const size_t n = std::min<size_t>(64, ctx.size() - b);
          const SeqBatch sb{std::span(ctx).subspan(b, n), static_cast<int32_t>(b), kt.block_table(), b + n == ctx.size(), 1};
          ok = target.tf->forward_batch({&sb, 1}, *target.kv, std::span(lg).first(b + n == ctx.size() ? lg.size() : 0)).ok();
        }
        const auto am = static_cast<TokenId>(std::max_element(lg.begin(), lg.end()) - lg.begin());
        if (am != ref[i]) {
          // The same context as prefill of all but the last token, then a 1-row step.
          KvBlockTable k2(*target.kv);
          std::vector<float> l1(lg.size());
          bool ok2 = k2.reserve(static_cast<int64_t>(ctx.size())).ok();
          const size_t n0 = ctx.size() - 1;
          for (size_t b = 0; ok2 && b < n0; b += 64) {
            const size_t n = std::min<size_t>(64, n0 - b);
            const SeqBatch sb{std::span(ctx).subspan(b, n), static_cast<int32_t>(b), k2.block_table(), false, 1};
            ok2 = target.tf->forward_batch({&sb, 1}, *target.kv, {}).ok();
          }
          const SeqBatch s1{std::span(ctx).subspan(n0, 1), static_cast<int32_t>(n0), k2.block_table(), true, 1};
          ok2 = ok2 && target.tf->forward_batch({&s1, 1}, *target.kv, l1).ok();
          size_t nd = 0;
          float md = 0;
          std::string first;
          for (size_t j = 0; j < l1.size(); ++j) {
            const float d = std::fabs(l1[j] - lg[j]);
            if (d > 1e-4f) {
              if (nd < 6) first += " " + std::to_string(j) + ":" + std::to_string(l1[j]) + "/" + std::to_string(lg[j]);
              ++nd;
            }
            md = std::max(md, d);
          }
          std::printf("    1-row vs prefill logits: %zu of %zu differ (max %.4f):%s\n", nd, l1.size(), md, first.c_str());
        }
        std::printf("  consist %s pos %zu: decode %d (%.3f) prefill %d (%.3f)%s\n", name, ctx.size(), ref[i],
                    lg[static_cast<size_t>(ref[i])], am, lg[static_cast<size_t>(am)], am == ref[i] ? "" : "  DIFFER");
      }
    }
    std::printf("%-6s %-8s %9.1f %9s %11s %10s %7s\n", name, "none", base, "1.00x", "-", "1.00", "-");

    auto run = [&](Drafter& d) {
      SpeculativeGenerator sg(*target.tf, *target.kv, *target.m->tokenizer, d);
      SpeculativeOptions so;
      so.draft_tokens = k;
      so.adaptive = adaptive;
      std::vector<TokenId> out;
      SpeculativeStats st;
      int64_t t_first = 0;
      const int64_t t0 = now_ns();
      (void)sg.generate(prompt, o, so,
                        [&](TokenId t) {
                          if (out.empty()) t_first = now_ns();
                          out.push_back(t);
                          return true;
                        },
                        &st);
      const double secs = static_cast<double>(now_ns() - (t_first ? t_first : t0)) * 1e-9;
      const double tps = secs > 0 ? static_cast<double>(out.size() - 1) / secs : 0;
      std::printf("%-6s %-8s %9.1f %8.2fx %10.0f%% %10.2f %7s  (k %d)\n", name, std::string(d.name()).c_str(), tps,
                  tps / base, 100 * st.acceptance(), st.tokens_per_pass(), out == ref ? "yes" : "NO", st.final_k);
      if (out != ref) {
        // Where they part, and how close plain decoding's top two were there
        // (recomputed by one prefill pass; a near tie is summation order).
        size_t i = 0;
        while (i < out.size() && i < ref.size() && out[i] == ref[i]) ++i;
        std::vector<TokenId> ctx(prompt);
        ctx.insert(ctx.end(), ref.begin(), ref.begin() + static_cast<std::ptrdiff_t>(i));
        KvBlockTable kt(*target.kv);
        std::vector<float> lg(static_cast<size_t>(target.m->config.vocab_size));
        bool ok = kt.reserve(static_cast<int64_t>(ctx.size())).ok();
        for (size_t b = 0; ok && b < ctx.size(); b += 64) {
          const size_t n = std::min<size_t>(64, ctx.size() - b);
          const SeqBatch sb{std::span(ctx).subspan(b, n), static_cast<int32_t>(b), kt.block_table(), b + n == ctx.size(), 1};
          ok = target.tf->forward_batch({&sb, 1}, *target.kv, std::span(lg).first(b + n == ctx.size() ? lg.size() : 0)).ok();
        }
        if (ok && i < out.size() && i < ref.size()) {
          std::printf("       first difference at token %zu: plain %d (%.4f), speculative %d (%.4f)\n", i, ref[i],
                      lg[static_cast<size_t>(ref[i])], out[i], lg[static_cast<size_t>(out[i])]);
        }
      }
    };
    if (with_ngram) {
      NgramDrafter ngram;
      run(ngram);
    }
    if (env_int("BENCH_ORACLE", 0) != 0) {
      // Drafts the plain greedy tokens themselves: every draft is accepted, so
      // any difference comes from verifying several rows per pass.
      struct Oracle final : Drafter {
        const std::vector<TokenId>& want;
        size_t base;
        Oracle(const std::vector<TokenId>& w, size_t n) : want(w), base(n) {}
        std::string_view name() const override { return "oracle"; }
        void propose(std::span<const TokenId> ctx, int32_t kk, std::vector<TokenId>& out) override {
          out.clear();
          for (size_t i = ctx.size() - base; i < want.size() && static_cast<int32_t>(out.size()) < kk; ++i) {
            out.push_back(want[i]);
          }
        }
      } oracle(ref, prompt.size());
      run(oracle);
    }
    if (use_mtp) {
      auto md = MtpDrafter::create(*target.tf, be, 4096);
      if (!md.ok()) return std::fprintf(stderr, "%s\n", md.status().to_string().c_str()), 1;
      run(**md);
      if (!(*md)->status().ok()) std::fprintf(stderr, "MTP drafter stopped: %s\n", (*md)->status().to_string().c_str());
    }
    if (have_draft) {
      auto md = ModelDrafter::create(*draft.tf, *draft.kv, *draft.m->tokenizer, *target.m->tokenizer);
      if (!md.ok()) return std::fprintf(stderr, "%s\n", md.status().to_string().c_str()), 1;
      run(**md);
    }
  }
  return 0;
}
