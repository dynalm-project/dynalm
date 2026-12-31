// Engine end to end on the tiny synthetic GGUF model (dynalm/tests/tiny_gguf.h):
// loader, tokenizer, chat template, scheduler, KV cache and prefix cache, on
// the CPU and (when built and available) on the Metal GPU. No model download.
//
//   1. deterministic greedy generation;
//   2. isolation: concurrent requests (with and without shared prefixes) give
//      exactly the text each gives alone (CPU, int8 activations off: the
//      DD-031 batch-invariance condition);
//   3. prefix cache: hits give the same text as an engine without it;
//   4. cancellation and deadlines end the request; later requests unaffected;
//   5. invalid requests fail and do not corrupt later ones;
//   6. solo prefill (GPU default): a long prompt never stalls a decoding
//      stream: every step while it decodes carries its decode row, and solo
//      steps never carry decode rows (scheduler trace, not timing);
//   7. bounded memory over repeated requests;
//   8. GPU: generation completes, is deterministic, concurrent requests and
//      shared prefixes run; layouts head/slot agree on greedy text for the
//      deterministic prompt set within the documented tolerance policy.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "api/json.h"
#include "api/openai.h"
#include "audio/gemma4_audio.h"
#include "audio/lfm3_audio.h"
#include "bench/cpu_report.h"
#include "chat_template/chat_template.h"
#include "sampling/json_constraint.h"
#include "common/process.h"
#include "common/sha256.h"
#include "diagnostics/doctor.h"
#include "dynacore/cpu/qmm.h"
#include "dynacore/gpu/ggml_device.h"
#include "dynacore/hardware/process_stats.h"
#include "loader/model_loader.h"
#include "dynacore/device/device_registry.h"
#include "kv_cache/kv_cache.h"
#include "model/expert_cache.h"
#include "prefix_cache/prefix_cache.h"
#include "model/transformer.h"
#include "runtime/sequence.h"
#include "model/architecture.h"
#include "loader/model_source.h"
#include "loader/gguf/gguf_tokenizer.h"
#include "loader/gguf/gguf.h"
#include "runtime/autotune.h"
#include "tokenizer/pretokenizer.h"
#include "runtime/engine.h"
#include "runtime/reasoning.h"
#include "sampling/sampler.h"
#include "tests/tiny_gguf.h"
#include "dynacore/quantization/dequant.h"
#include "vision/image.h"
#include "vision/vision_model.h"

using namespace dynalm;

namespace {

int g_checks = 0;
#define CHECK(cond)                                                                    \
  do {                                                                                 \
    ++g_checks;                                                                        \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::_Exit(1);                                                                   \
    }                                                                                  \
  } while (0)

std::string g_model;
// ggml's CPU kernels are built in AND this CPU runs them (x86-64: AVX2, FMA,
// F16C); a build without them, or e.g. Rosetta without AVX, uses the native CPU.
bool ggml_cpu_usable() {
  static const bool usable = dynacore::ggml_gpu_compiled(dynacore::DeviceType::kCpu) &&
                             dynacore::create_ggml_gpu_device(dynacore::DeviceType::kCpu).ok();
  return usable;
}

std::unique_ptr<Engine> make_engine(DeviceKind dev, bool prefix_cache = true, int32_t solo = -1, bool trace = false) {
  EngineOptions o;
  o.model_path = g_model;
  o.backend = dev;
  o.threads = 2;
  o.kv_tokens = 2048;
  o.int8_decode_rows = 0;  // batch invariance on the CPU (DD-031)
  o.scheduler.enable_prefix_cache = prefix_cache;
  o.scheduler.solo_prefill_chunk = solo;
  o.scheduler.trace = trace;
  auto e = Engine::create(o);
  if (!e.ok()) {
    std::fprintf(stderr, "engine: %s\n", e.status().to_string().c_str());
    CHECK(false);
  }
  return std::move(*e);
}

struct Out {
  std::string text;
  StreamFinish finish = StreamFinish::kNone;
  Status error;
  int32_t tokens = 0;
};

Out drain(const std::shared_ptr<RequestStream>& s) {
  Out o;
  StreamEvent ev;
  while (s->next(ev, std::chrono::milliseconds(120000))) {
    o.text += ev.text;
    if (ev.done) {
      o.finish = ev.finish;
      o.error = ev.error;
      o.tokens = ev.completion_tokens;
      break;
    }
  }
  return o;
}

GenerateParams greedy(int32_t n) {
  GenerateParams p;
  p.max_tokens = n;
  p.stop_at_eog = false;  // fixed lengths: comparisons see every token
  return p;
}

Out gen(Engine& e, const std::string& prompt, int32_t n) {
  auto s = e.generate_text(prompt, false, greedy(n));
  CHECK(s.ok());
  return drain(*s);
}

const std::vector<std::string> kPrompts = {
    "The quick brown fox jumps over the lazy dog.",
    "Paged attention keeps KV in blocks of sixteen tokens.",
    "Hello, world! 1234567890 ~!@#$%^&*()",
    "A much longer prompt that spans several KV blocks so the scheduler has to chunk it across more than one "
    "forward pass and the prefix cache can share whole blocks between requests.",
};
const std::string kShared = std::string(200, 'x') + " shared system preamble. ";

// Structured output through the scheduler: an enum ends right after its
// value; free-form JSON streams (sampled, batched with an unconstrained
// request) are always a valid prefix, and a valid document when they stop.
void test_structured_output(Engine& e) {
  auto compile = [](const char* schema) {
    auto v = json::parse(schema);
    CHECK(v.ok());
    auto g = JsonGrammar::compile(&*v);
    CHECK(g.ok());
    return *g;
  };
  GenerateParams p;
  p.max_tokens = 16;
  p.json = compile(R"({"enum":["yes","no"]})");
  auto s = e.generate_text(kPrompts[0], false, p);
  CHECK(s.ok());
  Out o = drain(*s);
  CHECK(o.finish == StreamFinish::kStop && (o.text == "\"yes\"" || o.text == "\"no\""));

  auto any_object = JsonGrammar::compile(nullptr);
  CHECK(any_object.ok());
  auto check_vocab = VocabBytes::from_bytes({"", "x"});
  std::vector<std::shared_ptr<RequestStream>> streams;
  for (int i = 0; i < 4; ++i) {
    GenerateParams q;
    q.max_tokens = 200;
    q.json = i == 3 ? compile(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"array","items":{"type":"boolean"}}},"required":["a","b"],"additionalProperties":false})")
                    : *any_object;
    q.sampling.temperature = 1.0f;
    q.sampling.seed = 11 + static_cast<uint64_t>(i);
    q.sampling.has_seed = true;
    auto r = e.generate_text(kPrompts[static_cast<size_t>(i) % kPrompts.size()], false, q);
    CHECK(r.ok());
    streams.push_back(*r);
  }
  auto plain = e.generate_text(kPrompts[1], false, greedy(40));  // unconstrained, same batches
  CHECK(plain.ok());
  int stopped = 0;
  for (size_t i = 0; i < streams.size(); ++i) {
    const Out r = drain(streams[i]);
    CHECK(r.finish == StreamFinish::kStop || r.finish == StreamFinish::kLength);
    JsonConstraint c(i == 3 ? compile(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"array","items":{"type":"boolean"}}},"required":["a","b"],"additionalProperties":false})")
                            : *any_object,
                     check_vocab, {0});
    JsonConstraint::State st = c.state();
    bool prefix = true;
    for (char ch : r.text) prefix = prefix && c.feed(st, static_cast<uint8_t>(ch));
    CHECK(prefix);
    if (r.finish == StreamFinish::kStop) {
      ++stopped;
      CHECK(c.can_finish(st) && json::parse(r.text).ok());
    }
  }
  CHECK(drain(*plain).tokens == 40);
  std::printf("  structured output: enum ends after its value; %d of 4 sampled JSON streams completed, all valid prefixes\n",
              stopped);
}

void test_basic_and_isolation(Engine& e, const char* label) {
  // 1. determinism
  const Out a = gen(e, kPrompts[0], 24), b = gen(e, kPrompts[0], 24);
  CHECK(a.finish == StreamFinish::kLength && a.tokens == 24);
  CHECK(a.text == b.text);
  // 2. concurrent vs alone (incl. two requests sharing a long prefix)
  std::vector<std::string> prompts = kPrompts;
  prompts.push_back(kShared + "first question");
  prompts.push_back(kShared + "second question");
  std::vector<std::string> alone;
  for (const auto& p : prompts) alone.push_back(gen(e, p, 20).text);
  std::vector<std::shared_ptr<RequestStream>> streams;
  for (const auto& p : prompts) {
    auto s = e.generate_text(p, false, greedy(20));
    CHECK(s.ok());
    streams.push_back(*s);
  }
  for (size_t i = 0; i < streams.size(); ++i) {
    const Out o = drain(streams[i]);
    CHECK(o.finish == StreamFinish::kLength);
    if (o.text != alone[i]) std::fprintf(stderr, "%s: request %zu differs when batched\n", label, i);
    CHECK(o.text == alone[i]);
  }
}

void test_prefix_cache_equivalence() {
  auto with = make_engine(DeviceKind::kCpu, true), without = make_engine(DeviceKind::kCpu, false);
  for (const char* q : {"alpha", "beta", "gamma"}) {
    const std::string p = kShared + q;
    CHECK(gen(*with, p, 16).text == gen(*without, p, 16).text);
  }
  CHECK(with->stats().prefix.hit_tokens > 0);  // the cache actually served blocks
}

void test_cancel_deadline_errors(Engine& e) {
  const std::string baseline = gen(e, kPrompts[1], 16).text;
  // cancellation
  auto s = e.generate_text(kPrompts[2], false, greedy(400));
  CHECK(s.ok());
  StreamEvent ev;
  CHECK((*s)->next(ev, std::chrono::milliseconds(60000)));
  (*s)->cancel();
  const Out c = drain(*s);
  CHECK(c.finish == StreamFinish::kCancelled || c.finish == StreamFinish::kLength);
  // deadline: 1 ms cannot cover prefill + 400 tokens
  GenerateParams p = greedy(400);
  p.timeout_ms = 1;
  auto d = e.generate_text(kPrompts[3], false, p);
  CHECK(d.ok());
  const Out dl = drain(*d);
  CHECK(dl.finish == StreamFinish::kError && dl.error.code() == StatusCode::kDeadlineExceeded);
  // invalid: prompt beyond the KV capacity, and max_tokens <= 0
  auto big = e.generate_text(std::string(5000, 'y'), false, greedy(4));
  if (big.ok()) {
    const Out o = drain(*big);
    CHECK(o.finish == StreamFinish::kError);
  }
  CHECK(!e.generate_text("x", false, greedy(0)).ok());
  // later requests unaffected
  CHECK(gen(e, kPrompts[1], 16).text == baseline);
}

void test_solo_prefill_never_stalls_decode(DeviceKind dev) {
  auto e = make_engine(dev, false, /*solo=*/256, /*trace=*/true);
  auto a = e->generate_text(kPrompts[0], false, greedy(120));
  CHECK(a.ok());
  StreamEvent ev;
  CHECK((*a)->next(ev, std::chrono::milliseconds(60000)));  // A is decoding
  auto b = e->generate_text(std::string(900, 'z'), false, greedy(4));  // long prompt
  CHECK(b.ok());
  const Out oa = drain(*a), ob = drain(*b);
  CHECK(oa.finish == StreamFinish::kLength && ob.finish == StreamFinish::kLength);
  const auto steps = e->take_step_trace();
  CHECK(!steps.empty());
  const uint64_t a_id = (*a)->id();
  bool a_started = false, a_done = false;
  int solo_steps = 0, b_rows_while_a = 0;
  for (const StepTrace& st : steps) {
    if (st.solo) {
      ++solo_steps;
      CHECK(st.decode_rows == 0);  // solo steps never carry decode rows
    }
    bool has_a = false;
    for (const StepTraceRow& r : st.rows) {
      if (r.request_id == a_id && r.decode) has_a = true;
      if (r.request_id != a_id && !r.decode && a_started && !a_done) b_rows_while_a += r.rows;
    }
    if (has_a) a_started = true;
    if (a_started && !a_done && !has_a) {
      // A has no decode row in this step: only allowed once A finished.
      a_done = true;
    }
    if (a_done) CHECK(!has_a);  // A never reappears after a gap: no step skipped A mid-stream
  }
  CHECK(b_rows_while_a > 0);  // B's prompt was prefilled while A decoded (mixed steps)
  (void)solo_steps;
}

// Prefill bursts (SchedulerConfig::prefill_burst_max_stall_ms): while B's
// prompt prefills, steps carry no decode rows (A waits) as long as A has not
// waited for the bound; with a 1 ms bound A is served in mixed steps instead.
// Either way A's greedy text is what it is alone, and A is never dropped.
void test_prefill_burst(DeviceKind dev) {
  const std::string alone = [&] {
    auto e = make_engine(dev);
    return gen(*e, kPrompts[0], 120).text;
  }();
  for (int32_t bound : {600000, 1}) {
    EngineOptions o;
    o.model_path = g_model;
    o.backend = dev;
    o.threads = 2;
    o.kv_tokens = 2048;
    o.int8_decode_rows = 0;
    o.scheduler.solo_prefill_chunk = 128;
    o.scheduler.prefill_burst_max_stall_ms = bound;
    o.scheduler.trace = true;
    auto e = Engine::create(o);
    CHECK(e.ok());
    CHECK((*e)->scheduler_config().prefill_burst_max_stall_ms == bound);
    auto a = (*e)->generate_text(kPrompts[0], false, greedy(120));
    CHECK(a.ok());
    StreamEvent ev;
    CHECK((*a)->next(ev, std::chrono::milliseconds(60000)));  // A is decoding
    std::string text_a = ev.text;
    auto b = (*e)->generate_text(std::string(900, 'z'), false, greedy(4));  // long prompt
    CHECK(b.ok());
    const Out oa = drain(*a), ob = drain(*b);
    text_a += oa.text;
    CHECK(oa.finish == StreamFinish::kLength && ob.finish == StreamFinish::kLength);
    CHECK(text_a == alone);
    const uint64_t a_id = (*a)->id();
    int burst_steps = 0, mixed_steps = 0;
    for (const StepTrace& st : (*e)->take_step_trace()) {
      bool a_row = false, b_rows = false;
      for (const StepTraceRow& r : st.rows) {
        if (r.request_id == a_id && r.decode) a_row = true;
        if (r.request_id != a_id && !r.decode) b_rows = true;
      }
      if (b_rows && !a_row && st.decode_rows == 0) ++burst_steps;
      if (b_rows && a_row) ++mixed_steps;
    }
    if (bound > 1) {
      CHECK(burst_steps > 0 && mixed_steps == 0);  // B's prompt never shared a step with A's decode rows
      CHECK((*e)->stats().scheduler.steps_prefill_burst > 0);
    } else {
      CHECK(mixed_steps > 0);  // the bound expired at once: A kept decoding next to B's prompt
    }
  }
}

// Speculative decoding in the batch (SchedulerConfig::spec_k): the
// same greedy text as plain decoding, alone and with several streams in one
// batch; drafts were scored and some accepted (the tiny model loops, so
// prompt lookup finds continuations); the KV pool is not leaked.
// `draft`: a draft model file (BatchDrafter), empty = prompt lookup.
void test_speculative_batch(DeviceKind dev, bool exact, const std::string& draft = "") {
  auto make = [&](int32_t k) {
    EngineOptions o;
    o.model_path = g_model;
    o.backend = dev;
    o.threads = 2;
    o.kv_tokens = 2048;
    o.int8_decode_rows = 0;
    o.scheduler.spec_k = k;
    if (k > 0) o.draft_model_path = draft;
    auto e = Engine::create(o);
    if (!e.ok()) std::fprintf(stderr, "engine: %s\n", e.status().to_string().c_str());
    CHECK(e.ok());
    return std::move(*e);
  };
  auto plain = make(0), spec = make(4);
  const std::vector<std::string> prompts = {kPrompts[0], kPrompts[2], kPrompts[3], "abc abc abc abc abc abc"};
  std::vector<Out> want;
  for (const auto& p : prompts) want.push_back(gen(*plain, p, 48));
  std::vector<std::shared_ptr<RequestStream>> streams;
  for (const auto& p : prompts) {
    auto st = spec->generate_text(p, false, greedy(48));
    CHECK(st.ok());
    streams.push_back(*st);
  }
  for (size_t i = 0; i < prompts.size(); ++i) {
    const Out o = drain(streams[i]);
    CHECK(o.finish == StreamFinish::kLength && o.tokens == 48);
    if (exact) CHECK(o.text == want[i].text);
  }
  const Out alone = gen(*spec, prompts[1], 48);
  CHECK(alone.tokens == 48);
  if (exact) CHECK(alone.text == want[1].text);
  const SchedulerStats ss = spec->stats().scheduler;
  CHECK(ss.spec_drafted > 0 && ss.spec_accepted > 0 && ss.spec_accepted <= ss.spec_drafted);
  // A stream's final event is pushed inside the scheduler step, before the
  // engine thread publishes that step's stats; wait for the published idle
  // snapshot so the finished requests' blocks are not still counted.
  CHECK(spec->wait_idle(std::chrono::seconds(30)) && plain->wait_idle(std::chrono::seconds(30)));
  const auto blocks_used = [](Engine& e) { return e.stats().kv_blocks_used; };
  if (blocks_used(*spec) != blocks_used(*plain)) {
    std::fprintf(stderr, "kv blocks used: spec %lld (prefix cache %lld), plain %lld (prefix cache %lld)\n",
                 (long long)blocks_used(*spec), (long long)spec->stats().prefix.cached_blocks,
                 (long long)blocks_used(*plain), (long long)plain->stats().prefix.cached_blocks);
  }
  CHECK(blocks_used(*spec) == blocks_used(*plain));  // rejected drafts' blocks returned
  // When idle, the KV blocks in use are the prefix cache's. A stream that
  // finishes in a step whose accepted drafts completed a KV block must still
  // hand that block to the prefix cache, as plain decoding does; which step
  // that is depends on how drafts were batched (timing), so check every
  // length in a range, one fresh pair of engines each (both runs alone).
  for (int32_t n = 20; n <= 60; ++n) {
    auto p0 = make(0), s4 = make(4);
    const Out x = gen(*p0, prompts[3], n), y = gen(*s4, prompts[3], n);
    if (exact) CHECK(x.text == y.text);
    CHECK(p0->wait_idle(std::chrono::seconds(30)) && s4->wait_idle(std::chrono::seconds(30)));
    if (blocks_used(*s4) != blocks_used(*p0)) {
      std::fprintf(stderr, "max_tokens %d: kv blocks used: spec %lld, plain %lld\n", n, (long long)blocks_used(*s4),
                   (long long)blocks_used(*p0));
    }
    CHECK(blocks_used(*s4) == blocks_used(*p0));
  }
}

// Device selection policy (runtime/device_select.h): pure, so every GPU
// combination is checked on any machine.
void test_device_plan() {
  ModelConfig dense;
  dense.architecture = "qwen2";
  ModelConfig moe = dense;
  moe.moe.num_experts = 8;
  using K = DeviceKind;
  const std::vector<K> metal = {K::kCpu, K::kMetal}, vulkan = {K::kCpu, K::kVulkan}, none = {K::kCpu};
  const std::vector<K> several = {K::kCpu, K::kCuda, K::kMetal, K::kVulkan};
  DeviceRequest autoc;
  autoc.backend_auto = autoc.cpu_ggml = true;
  // auto: the GPUs that run the model, in build order, then the CPU path.
  DevicePlan p = plan_devices(dense, autoc, several, true);
  CHECK(p.error.ok() && (p.candidates == std::vector<K>{K::kCuda, K::kMetal, K::kVulkan, K::kGgmlCpu}) && p.native_cpu_last);
  p = plan_devices(dense, autoc, metal, true);
  CHECK((p.candidates == std::vector<K>{K::kMetal, K::kGgmlCpu}) && p.native_cpu_last && p.note.empty());
  // MoE: Metal, Vulkan and ggml-cpu; not CUDA (yet): a CUDA build runs it on the ggml CPU kernels.
  p = plan_devices(moe, autoc, vulkan, true);
  CHECK((p.candidates == std::vector<K>{K::kVulkan, K::kGgmlCpu}));
  p = plan_devices(moe, autoc, std::vector<K>{K::kCpu, K::kCuda}, true);
  CHECK((p.candidates == std::vector<K>{K::kGgmlCpu}) && p.native_cpu_last && p.note.find("not verified") != std::string::npos);
  p = plan_devices(moe, autoc, metal, true);
  CHECK((p.candidates == std::vector<K>{K::kMetal, K::kGgmlCpu}));
  // No GPU built in: the CPU path, with the reason.
  p = plan_devices(dense, autoc, none, true);
  CHECK((p.candidates == std::vector<K>{K::kGgmlCpu}) && p.note.find("no GPU support") != std::string::npos);
  // --gpu: never the CPU; an error when no GPU can run the model.
  DeviceRequest gpu = autoc;
  gpu.require_gpu = true;
  p = plan_devices(dense, gpu, metal, true);
  CHECK((p.candidates == std::vector<K>{K::kMetal}) && !p.native_cpu_last);
  CHECK(plan_devices(dense, gpu, none, true).error.code() == StatusCode::kUnsupported);
  CHECK(plan_devices(moe, gpu, std::vector<K>{K::kCpu, K::kCuda}, true).error.code() == StatusCode::kUnsupported);
  // cpu: ggml kernels when built and able; exact (cpu_ggml off): native only; a named device: exactly it.
  DeviceRequest cpu;
  cpu.cpu_ggml = true;
  CHECK((plan_devices(dense, cpu, metal, true).candidates == std::vector<K>{K::kGgmlCpu}));
  p = plan_devices(dense, cpu, none, false);
  CHECK(p.candidates.empty() && p.native_cpu_last && p.note.find("ENABLE_GGML_CPU") != std::string::npos);
  ModelConfig yarn = dense;  // YaRN runs on ggml's rope_yarn too
  yarn.rope.scaling = RopeScaling::kYarn;
  CHECK((plan_devices(yarn, cpu, metal, true).candidates == std::vector<K>{K::kGgmlCpu}));
  ModelConfig llama3_rope = dense;  // Llama 3 RoPE scaling: DynaLM's kernels only
  llama3_rope.rope.scaling = RopeScaling::kLlama3;
  p = plan_devices(llama3_rope, cpu, metal, true);
  CHECK(p.candidates.empty() && p.native_cpu_last);
  DeviceRequest native;
  p = plan_devices(dense, native, metal, true);
  CHECK(p.candidates.empty() && p.native_cpu_last && p.note.empty());
  DeviceRequest named;
  named.backend = K::kVulkan;
  p = plan_devices(moe, named, metal, true);
  CHECK((p.candidates == std::vector<K>{K::kVulkan}) && !p.native_cpu_last);
}

// DD-079 predictive mode: rows = (target - 1) x decode time / row cost,
// clamped; no row cost: the maximum; no decode time yet: the minimum.
void test_predictive_mixed_budget() {
  CHECK(predict_mixed_prefill_budget(12.0, 0.5, 4.0, 64, 256) == 72);   // 3 x 12 / 0.5
  CHECK(predict_mixed_prefill_budget(12.0, 0.01, 4.0, 64, 256) == 256);  // cheap rows: the maximum
  CHECK(predict_mixed_prefill_budget(12.0, 5.0, 4.0, 64, 256) == 64);    // costly rows: the minimum
  CHECK(predict_mixed_prefill_budget(12.0, 0.0, 4.0, 64, 256) == 256);   // no cost sample yet
  CHECK(predict_mixed_prefill_budget(0.0, 0.5, 4.0, 64, 256) == 64);     // no decode-only step yet: protect
  CHECK(predict_mixed_prefill_budget(12.0, 0.5, 1.0, 64, 256) == 64);    // target 1x: nothing spare
  CHECK(predict_mixed_prefill_budget(12.0, 0.5, 4.0, 512, 256) == 256);  // min above max: max wins
  CHECK(predict_mixed_prefill_budget(12.0, 1e-300, 4.0, 1, 256) == 256); // overflow-safe
}

// Scheduler profile per device (Engine::create_on): the GPU's mixed-step
// profile (kGpuMixedPrefillBudget etc.) only on a GPU; the CPU kinds,
// ggml-cpu included, keep the balanced CPU budgets. The solo-prefill chunk
// follows the execution model: on for graph devices (GPU and ggml-cpu); on
// DynaCore's CPU kernels kCpuSmeSoloPrefillChunk where the SME panel gemm runs
// prefill, else off. Explicit budgets replace the device profile.
void test_scheduler_profile(bool gpu_usable, DeviceKind gpu_kind) {
  const SchedulerConfig def;
  auto cpu_budgets = [&](const SchedulerConfig& s) {
    return s.prefill_token_budget == def.prefill_token_budget && s.max_prefill_chunk == def.max_prefill_chunk &&
           s.decode_latency_target == def.decode_latency_target && s.protected_prefill_min == def.protected_prefill_min &&
           s.decode_protect_predictive == def.decode_protect_predictive;
  };
  CHECK(cpu_budgets(make_engine(DeviceKind::kCpu)->scheduler_config()));
  const bool sme = dynacore::qmm::sme_gemm() != nullptr && KernelPlan::defaults().qmm && KernelPlan::defaults().sme_min_rows > 0;
  CHECK(make_engine(DeviceKind::kCpu)->scheduler_config().solo_prefill_chunk == (sme ? kCpuSmeSoloPrefillChunk : 0));
  if (ggml_cpu_usable()) {
    const SchedulerConfig s = make_engine(DeviceKind::kGgmlCpu)->scheduler_config();
    CHECK(cpu_budgets(s));
    CHECK(s.solo_prefill_chunk == kGpuSoloPrefillChunk);
  }
  if (gpu_usable) {
    const SchedulerConfig s = make_engine(gpu_kind)->scheduler_config();
    CHECK(s.prefill_token_budget == kGpuMixedPrefillBudget && s.max_prefill_chunk == kGpuMaxPrefillChunk);
    CHECK(s.decode_latency_target == kGpuDecodeLatencyTarget && s.protected_prefill_min == kGpuProtectedPrefillMin);
    CHECK(s.decode_protect_predictive == kGpuDecodePredictive && s.solo_prefill_chunk == kGpuSoloPrefillChunk);
    EngineOptions o;
    o.model_path = g_model;
    o.backend = gpu_kind;
    o.kv_tokens = 2048;
    o.device_scheduler_defaults = false;  // the caller's budgets win
    auto e = Engine::create(o);
    CHECK(e.ok() && cpu_budgets((*e)->scheduler_config()));
  }
}

// Sampling (sampling/sampler.h, DD-043), on hand-made logits rows: greedy and
// its ties; top-k, top-p and min-p never return a token they cut, and keep the
// ones they should; temperature sharpens / flattens the distribution as
// exp(dl / T) (frequencies of seeded draws, within statistical tolerance);
// penalties; a fixed seed repeats the same tokens; invalid parameters are refused.
void test_sampling() {
  constexpr int32_t kVocab = 64;
  // Log-probabilities of p = 0.5, 0.3, 0.15, 0.05 for ids 0..3; the rest are far below.
  auto row = [&] {
    std::vector<float> l(kVocab, -40.0f);
    const float p[4] = {0.5f, 0.3f, 0.15f, 0.05f};
    for (int i = 0; i < 4; ++i) l[static_cast<size_t>(i)] = std::log(p[i]);
    return l;
  };
  const std::vector<TokenId> ctx = {7, 8, 9};
  // Counts of `n` draws per token id.
  auto draws = [&](SamplingParams p, int n, std::vector<float> base) {
    p.has_seed = true;
    Sampler s(p);
    std::vector<int> c(kVocab, 0);
    for (int i = 0; i < n; ++i) {
      std::vector<float> l = base;
      const TokenId t = s.sample(l, ctx);
      CHECK(t >= 0 && t < kVocab);
      ++c[static_cast<size_t>(t)];
    }
    return c;
  };
  auto only = [&](const std::vector<int>& c, int n_kept) {
    for (int i = n_kept; i < kVocab; ++i) {
      if (c[static_cast<size_t>(i)] != 0) return false;
    }
    for (int i = 0; i < n_kept; ++i) {
      if (c[static_cast<size_t>(i)] == 0) return false;
    }
    return true;
  };
  constexpr int kN = 20000;

  // Greedy: temperature 0, or top_k 1 at any temperature; ties to the lowest id.
  {
    std::vector<float> l = row();
    CHECK(sample_greedy(l) == 0);
    l[5] = l[0];
    CHECK(sample_greedy(l) == 0);
    SamplingParams p;
    p.temperature = 1.5f;
    p.top_k = 1;
    CHECK(p.greedy());
    const auto c = draws(p, 200, row());
    CHECK(c[0] == 200);
  }
  // Temperature 1, no cut: the frequencies follow p (0.5 / 0.3 / 0.15 / 0.05).
  {
    SamplingParams p;
    p.temperature = 1.0f;
    const auto c = draws(p, kN, row());
    CHECK(only(c, 4));
    const double want[4] = {0.5, 0.3, 0.15, 0.05};
    for (int i = 0; i < 4; ++i) {
      const double f = static_cast<double>(c[static_cast<size_t>(i)]) / kN;
      CHECK(std::abs(f - want[i]) < 0.015);  // > 4 standard deviations at n = 20000
    }
  }
  // Temperature scales log-odds: p0 / p1 = (5/3)^(1/T).
  for (const float t : {0.5f, 2.0f}) {
    SamplingParams p;
    p.temperature = t;
    const auto c = draws(p, kN, row());
    const double ratio = static_cast<double>(c[0]) / std::max(1, c[1]);
    const double want = std::pow(0.5 / 0.3, 1.0 / t);
    CHECK(std::abs(ratio / want - 1.0) < 0.08);
  }
  // top-k: only the k largest.
  {
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_k = 2;
    const auto c = draws(p, kN, row());
    CHECK(only(c, 2));
    const double ratio = static_cast<double>(c[0]) / c[1];
    CHECK(std::abs(ratio / (0.5 / 0.3) - 1.0) < 0.08);  // renormalized among the kept
  }
  // top-p: the smallest prefix with mass >= top_p (0.5, 0.8, 0.95, 1.0).
  for (const auto& [top_p, kept] : std::vector<std::pair<float, int>>{{0.45f, 1}, {0.7f, 2}, {0.9f, 3}, {0.99f, 4}}) {
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_p = top_p;
    CHECK(only(draws(p, 4000, row()), kept));
  }
  // Near-equal logits (one histogram bin of the pre-cut in distribution()): the exact top-k and
  // nucleus steps decide, not the coarse cut. p is about 0.25 for each of ids 0..3.
  {
    std::vector<float> flat(kVocab, -40.0f);
    for (int i = 0; i < 4; ++i) flat[static_cast<size_t>(i)] = -0.001f * static_cast<float>(i);
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_k = 2;
    CHECK(only(draws(p, 4000, flat), 2));
    p.top_k = 3;
    CHECK(only(draws(p, 4000, flat), 3));
    SamplingParams q;
    q.temperature = 1.0f;
    q.top_p = 0.4f;  // 0.25 + 0.25 >= 0.4
    CHECK(only(draws(q, 4000, flat), 2));
    q.top_p = 0.6f;  // three are needed
    CHECK(only(draws(q, 4000, flat), 3));
  }
  // top-k then top-p (p applies to the k kept): k = 3 keeps 0.95 of the mass; top-p 0.8 of that
  // (0.76) is reached by ids 0 and 1 (0.8 of 0.95).
  {
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_k = 3;
    p.top_p = 0.8f;
    CHECK(only(draws(p, 4000, row()), 2));
  }
  // min-p: drop p < min_p x p_max (0.2 x 0.5 = 0.1: id 3 at 0.05 goes).
  {
    SamplingParams p;
    p.temperature = 1.0f;
    p.min_p = 0.2f;
    CHECK(only(draws(p, 4000, row()), 3));
  }
  // Penalties (step 1, before selection): repetition divides positive and multiplies negative
  // logits of seen tokens; frequency and presence subtract.
  {
    SamplingParams p;
    p.repetition_penalty = 2.0f;
    Sampler s(p);
    std::vector<float> l(kVocab, 0.0f);
    l[7] = 4.0f;
    l[8] = -4.0f;
    l[1] = 4.0f;  // not in the context
    s.apply_penalties(l, ctx);
    CHECK(l[7] == 2.0f && l[8] == -8.0f && l[1] == 4.0f);
    SamplingParams q;
    q.frequency_penalty = 0.5f;
    q.presence_penalty = 1.0f;
    Sampler s2(q);
    std::vector<float> m(kVocab, 0.0f);
    const std::vector<TokenId> twice = {7, 7, 9};
    s2.apply_penalties(m, twice);
    CHECK(std::abs(m[7] - (-2.0f)) < 1e-6f && std::abs(m[9] - (-1.5f)) < 1e-6f && m[8] == 0.0f);
  }
  // A fixed seed repeats; another seed gives another sequence (64 draws at p = 0.5 / 0.3 / ...).
  {
    auto seq = [&](uint64_t seed) {
      SamplingParams p;
      p.temperature = 1.0f;
      p.seed = seed;
      p.has_seed = true;
      Sampler s(p);
      std::vector<TokenId> out;
      for (int i = 0; i < 64; ++i) {
        std::vector<float> l = row();
        out.push_back(s.sample(l, ctx));
      }
      return out;
    };
    CHECK(seq(42) == seq(42));
    CHECK(seq(42) != seq(43));
  }
  // Invalid parameters are refused (the server answers 400 for these).
  auto invalid = [](auto set) {
    SamplingParams p;
    set(p);
    return !p.validate().ok();
  };
  CHECK(SamplingParams().validate().ok());
  CHECK(invalid([](SamplingParams& p) { p.temperature = -0.1f; }));
  CHECK(invalid([](SamplingParams& p) { p.temperature = 101.0f; }));
  CHECK(invalid([](SamplingParams& p) { p.top_k = -1; }));
  CHECK(invalid([](SamplingParams& p) { p.top_p = 0.0f; }));
  CHECK(invalid([](SamplingParams& p) { p.top_p = 1.01f; }));
  CHECK(invalid([](SamplingParams& p) { p.min_p = 1.5f; }));
  CHECK(invalid([](SamplingParams& p) { p.repetition_penalty = 0.0f; }));
  CHECK(invalid([](SamplingParams& p) { p.frequency_penalty = 2.5f; }));
}

// Memory admission: weights + KV within 90% of RAM (95% of free GPU memory);
// the error names the largest --ctx that fits.
void test_memory_admission() {
  constexpr int64_t G = int64_t{1} << 30;
  CHECK(check_memory_fit(8 * G, 8 * G, 128 << 10, 24 * G, -1).ok());               // 16 of 21.6 GiB
  const Status s = check_memory_fit(8 * G, 16 * G, 128 << 10, 24 * G, -1);       // 24 > 21.6 GiB
  CHECK(s.code() == StatusCode::kResourceExhausted);
  CHECK(s.message().find("--ctx 111408") != std::string::npos);                  // (24 GiB x 0.9 - 8 GiB) / 128 KiB, multiple of 16
  CHECK(s.message().find("--kv q8_0") != std::string::npos);
  CHECK(check_memory_fit(8 * G, 1 * G, 128 << 10, 24 * G, 6 * G).code() == StatusCode::kResourceExhausted);  // GPU
  CHECK(check_memory_fit(4 * G, 1 * G, 128 << 10, 24 * G, 6 * G).ok());
  CHECK(check_memory_fit(30 * G, 1 * G, 128 << 10, 24 * G, -1).message().find("does not fit") != std::string::npos);
  CHECK(check_memory_fit(8 * G, 64 * G, 128 << 10, 0, -1).ok());                   // unknown RAM: not checked

  // Working-set cap (Metal): budget = cap - 10% - allocated - weights - workspace reserve.
  constexpr int64_t M = int64_t{1} << 20;
  CHECK(device_kv_budget(-1, 0, 4 * G, G) == -1);  // no cap known: no device limit
  CHECK(device_kv_budget(0, 0, 4 * G, G) == -1);
  CHECK(device_kv_budget(16 * G, 0, 4 * G, G) == 16 * G / 100 * 90 - 4 * G - G);
  CHECK(device_kv_budget(16 * G, 2 * G, 4 * G, G) == 16 * G / 100 * 90 - 2 * G - 4 * G - G);  // already allocated
  CHECK(device_kv_budget(16 * G, 0, 4 * G, 0) == 16 * G / 100 * 90 - 4 * G - kDefaultWorkspaceReserve);  // unknown reserve
  CHECK(device_kv_budget(8 * G, 0, 7 * G, G) == 0);  // weights alone exceed it: never negative
  // Llama-2-7B (e2e-20261019-0022, logs/10-bench-auto.log.c1): 3.8 GiB of weights and auto KV
  // from free RAM to 20,275 MiB in all; Metal's working set on a 24 GB M4 Pro is ~16 GiB.
  const int64_t budget = device_kv_budget(16 * G, 0, 3891 * M, G);
  const int64_t per_token = 512 << 10;  // MHA: 32 layers x 4096 x (K + V) x f16
  const Status oom = check_memory_fit(3891 * M, 20275 * M - 3891 * M, per_token, 24 * G, -1, budget);
  CHECK(oom.code() == StatusCode::kResourceExhausted);
  CHECK(oom.message().find("GPU working set") != std::string::npos);
  CHECK(oom.message().find("--ctx " + std::to_string(budget / per_token / 16 * 16)) != std::string::npos);
  CHECK(check_memory_fit(3891 * M, budget, per_token, 24 * G, -1, budget).ok());       // exactly at the budget
  CHECK(!check_memory_fit(3891 * M, budget + 1, per_token, 24 * G, -1, budget).ok());  // one byte over
  CHECK(check_memory_fit(3891 * M, 64 * G, per_token, 0, -1, -1).ok());                // no cap, unknown RAM
  CHECK(device_kv_budget(16 * G, 0, 4 * G, G, 512 * M) == 16 * G / 100 * 90 - 4 * G - G - 512 * M);  // scratch, once
  // Automatic sizing uses the pool's own arithmetic, so admission never refuses it: for every KV
  // dtype and a few shapes, kv_tokens_within(budget) fits and one more 16-token block does not.
  for (const auto& [layers, heads, hd] : {std::tuple{32, 32, 128}, std::tuple{28, 2, 128}, std::tuple{26, 1, 256},
                                          std::tuple{24, 8, 96}}) {
    ModelConfig mc;
    mc.num_layers = layers;
    mc.num_kv_heads = heads;
    mc.head_dim = mc.head_dim_v = hd;
    for (DType dt : {DType::kF16, DType::kF32, DType::kQ8_0}) {
      for (int64_t b : {11 * G + 123457, 3 * G, 777 * M + 5}) {
        const int64_t t = kv_tokens_within(mc, dt, b);
        const int64_t bytes = static_cast<int64_t>(kv_geometry_for(mc, dt, 16, t).total_bytes());
        const int64_t more = static_cast<int64_t>(kv_geometry_for(mc, dt, 16, t + 16).total_bytes());
        CHECK(t % 16 == 0 && bytes <= b && more > b);
        CHECK(check_memory_fit(4 * G, bytes, mc.kv_bytes_per_token(dt), 64 * G, -1, b).ok());
      }
    }
    CHECK(kv_tokens_within(mc, DType::kF16, 0) == 0 && kv_tokens_within(mc, DType::kF16, -1) == 0);
  }
  // Nothing left for even one 16-token block: says so instead of a --ctx.
  CHECK(check_memory_fit(7 * G, G, per_token, 24 * G, -1, 0).message().find("does not fit on the GPU") != std::string::npos);
}

void test_memory_bounded(Engine& e) {
  for (int i = 0; i < 5; ++i) (void)gen(e, kPrompts[static_cast<size_t>(i) % kPrompts.size()], 32);
  const int64_t before = dynacore::process_rss_bytes();
  for (int i = 0; i < 60; ++i) (void)gen(e, kPrompts[static_cast<size_t>(i) % kPrompts.size()] + std::to_string(i), 32);
  const int64_t after = dynacore::process_rss_bytes();
  std::printf("    RSS over 60 requests: %+.1f MiB\n", static_cast<double>(after - before) / 1048576.0);
  // Under AddressSanitizer freed memory stays resident in its quarantine, so
  // RSS growth is not a leak signal there; leaks are LeakSanitizer's job (the
  // Linux sanitizer CI job runs with detect_leaks=1).
#if defined(__SANITIZE_ADDRESS__)
  constexpr bool kAsan = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
  constexpr bool kAsan = true;
#else
  constexpr bool kAsan = false;
#endif
#else
  constexpr bool kAsan = false;
#endif
  if (kAsan) {
    std::printf("    (RSS bound not checked under AddressSanitizer)\n");
  } else {
    CHECK(after - before < (int64_t{64} << 20));
  }
}

}  // namespace

// Gemma 1-3 ask ggml-cpu to scale Q in its own op (llama.cpp's operation
// order, for bit-parity); no other architecture does.
void test_attn_prescale_q() {
  int configured = 0;
  for (std::string_view id : supported_architecture_ids()) {
    ModelConfig c;
    c.architecture = std::string(id);
    c.num_layers = 2;
    c.hidden_size = 128;
    c.num_heads = 4;
    c.num_kv_heads = 2;
    c.head_dim = 32;
    TensorRegistry w(c.num_layers);
    const ModelArchitecture* a = find_architecture(id);
    CHECK(a != nullptr);
    if (!a->configure(c, w).ok()) continue;  // needs tensors to configure
    ++configured;
    const bool gemma = id == "gemma" || id == "gemma2" || id == "gemma3" || id == "gemma-embedding";
    if (c.attn_prescale_q != gemma) std::fprintf(stderr, "attn_prescale_q wrong for %.*s\n", static_cast<int>(id.size()), id.data());
    CHECK(c.attn_prescale_q == gemma);
  }
  for (std::string_view id : {"gemma3", "llama", "qwen3"}) {
    ModelConfig c;
    c.architecture = std::string(id);
    c.num_layers = 2;
    c.hidden_size = 128;
    c.num_heads = 4;
    c.num_kv_heads = 2;
    c.head_dim = 32;
    TensorRegistry w(c.num_layers);
    CHECK(find_architecture(id)->configure(c, w).ok());
  }
  std::printf("  attn_prescale_q: Gemma only (%d architectures configured)\n", configured);
}

// `auto` picks the GPU only for a model it runs, and the CPU otherwise;
// an explicit GPU request for an unsupported model fails at startup.
void test_device_selection(const std::string& dir, bool gpu_usable, DeviceKind gpu_kind) {
  auto loaded = load_model(g_model);
  CHECK(loaded.ok());
  const ModelConfig base = (*loaded)->config;
  CHECK(gpu_model_support(base, DType::kF16, DeviceKind::kMetal).ok());
  CHECK(gpu_model_support(base, DType::kQ8_0, DeviceKind::kMetal).ok());
  CHECK(!gpu_model_support(base, DType::kQ4_K, DeviceKind::kMetal).ok());
  ModelConfig c = base;
  c.moe.num_experts = 8;  // routed MoE: Metal, Vulkan and ggml-cpu (verified), not yet CUDA
  CHECK(gpu_model_support(c, DType::kF16, DeviceKind::kMetal).ok());
  CHECK(gpu_model_support(c, DType::kF16, DeviceKind::kGgmlCpu).ok());
  CHECK(gpu_model_support(c, DType::kF16, DeviceKind::kVulkan).ok());
  CHECK(!gpu_model_support(c, DType::kF16, DeviceKind::kCuda).ok());
  c.moe.shared_intermediate_size = 64;  // a shared expert (Qwen2-MoE): in the same device op
  CHECK(gpu_model_support(c, DType::kF16, DeviceKind::kMetal).ok());
  c = base;
  c.attn_qk_norm = true;  // per-head Q/K norm: verified on the GPU for Qwen3 and Gemma 3
  c.architecture = "qwen3";
  CHECK(gpu_model_support(c, DType::kF16, DeviceKind::kMetal).ok());
  c.architecture = "gemma3";
  CHECK(gpu_model_support(c, DType::kF16, DeviceKind::kMetal).ok());
  c.architecture = "qwen3moe";  // Q/K norm with routed experts (Qwen3-30B-A3B)
  c.moe.num_experts = 8;
  CHECK(gpu_model_support(c, DType::kF16, DeviceKind::kMetal).ok());
  c.moe.num_experts = 0;
  c.architecture = "olmo2";  // not verified on the GPU
  CHECK(!gpu_model_support(c, DType::kF16, DeviceKind::kMetal).ok());
  c = base;
  c.rope.scaling = RopeScaling::kLinear;
  CHECK(gpu_model_support(c, DType::kF16, DeviceKind::kMetal).ok());
  c.rope.scaling = RopeScaling::kYarn;  // ggml's rope_yarn
  CHECK(gpu_model_support(c, DType::kF16, DeviceKind::kMetal).ok());
  c.rope.scaling = RopeScaling::kLlama3;
  CHECK(!gpu_model_support(c, DType::kF16, DeviceKind::kMetal).ok());
  c = base;
  c.has_rope_local = true;
  c.rope_local.scaling = RopeScaling::kLlama3;
  CHECK(!gpu_model_support(c, DType::kF16, DeviceKind::kMetal).ok());

  const std::string qwen3 = dir + "/tiny-qwen3.gguf";
  test::TinyModelSpec spec;
  spec.qwen3 = true;
  CHECK(test::write_file(qwen3, test::tiny_model_gguf(spec)));
  auto on = [&](const std::string& path, bool automatic, DeviceKind kind) {
    EngineOptions o;
    o.model_path = path;
    o.threads = 2;
    o.kv_tokens = 512;
    o.backend = kind;
    o.backend_auto = automatic;
    return Engine::create(o);
  };
  // By device kind: on the CPU the name can be "compiled/CPU" (--execution auto).
  auto is_gpu = [](const Engine& e) { return e.device_kind() != DeviceKind::kCpu && e.device_kind() != DeviceKind::kGgmlCpu; };
  {
    auto e = on(g_model, true, DeviceKind::kCpu);  // `backend` is ignored by auto
    CHECK(e.ok());
    CHECK(is_gpu(**e) == gpu_usable);
    const Out o = gen(**e, kPrompts[0], 8);
    CHECK(o.finish == StreamFinish::kLength && o.tokens == 8);
  }
  {
    // Qwen3 (per-head Q/K norm): the GPU when one is usable; deterministic.
    auto e = on(qwen3, true, gpu_kind);
    CHECK(e.ok());
    CHECK(is_gpu(**e) == gpu_usable);
    const Out o = gen(**e, kPrompts[0], 8), o2 = gen(**e, kPrompts[0], 8);
    CHECK(o.finish == StreamFinish::kLength && o.tokens == 8 && o.text == o2.text);
  }
  {
    // Qwen3-MoE (Q/K norm and routed experts): the GPU too, deterministic.
    const std::string moe = dir + "/tiny-qwen3moe.gguf";
    test::TinyModelSpec m;
    m.experts = 4;
    CHECK(test::write_file(moe, test::tiny_model_gguf(m)));
    auto e = on(moe, true, gpu_kind);
    CHECK(e.ok());
    CHECK(is_gpu(**e) == gpu_usable);
    const Out o = gen(**e, kPrompts[0], 8), o2 = gen(**e, kPrompts[0], 8);
    CHECK(o.finish == StreamFinish::kLength && o.tokens == 8 && o.text == o2.text);
  }
  // --gpu / --cpu / --backend choices (apply_backend_choice).
  {
    EngineOptions o;
    CHECK(apply_backend_choice("gpu", o).ok() && o.backend_auto && o.backend_require_gpu);
    CHECK(apply_backend_choice("cpu", o).ok() && !o.backend_auto && o.backend == DeviceKind::kCpu);
    CHECK(apply_backend_choice("auto", o).ok() && o.backend_auto && !o.backend_require_gpu);
    CHECK(apply_backend_choice("metal", o).ok() && !o.backend_auto && o.backend == DeviceKind::kMetal);
    CHECK(!apply_backend_choice("tpu", o).ok());
    // cpu: ggml's CPU kernels when built in, DynaCore's where native_cpu_default(). native-cpu
    // is not a public backend in this release: a clear error (the same for a config file's
    // runtime.device), never a redirect.
    CHECK(apply_backend_choice("cpu", o).ok() && o.cpu_ggml == !native_cpu_default() && o.backend == DeviceKind::kCpu);
    {
      EngineOptions before = o;
      const Status st = apply_backend_choice("native-cpu", o);
      CHECK(!st.ok() && st.message().find("not included in this release") != std::string::npos &&
            st.message().find("--mode exact") != std::string::npos);
      CHECK(o.backend == before.backend && o.backend_auto == before.backend_auto && o.cpu_ggml == before.cpu_ggml);
    }
    CHECK(apply_backend_choice("auto", o).ok() && o.cpu_ggml == !native_cpu_default());
    CHECK(apply_backend_choice("ggml-cpu", o).ok() && o.backend == DeviceKind::kGgmlCpu);
    // cpu, and cpu with --mode exact (DynaCore's kernels, DD-053).
    for (const bool exact : {false, true}) {
      EngineOptions c;
      c.model_path = qwen3;
      c.threads = 2;
      c.kv_tokens = 512;
      CHECK(apply_backend_choice("cpu", c).ok());
      CHECK(apply_tune_mode(exact ? TuneMode::kExact : TuneMode::kAuto, c).ok());
      auto e = Engine::create(c);
      CHECK(e.ok());
      const bool ggml = (*e)->backend_name().find("ggml-CPU") != std::string::npos;
      CHECK(ggml == (!exact && ggml_cpu_usable() && !native_cpu_default()));
      const Out a = gen(**e, kPrompts[0], 8), b = gen(**e, kPrompts[0], 8);
      CHECK(a.finish == StreamFinish::kLength && a.tokens == 8 && a.text == b.text);
    }
    // --gpu never falls back to the CPU: without a usable GPU it is an error
    // naming the reason. (Models the GPU cannot run are covered by the
    // gpu_model_support checks above; the tiny generator makes none of them.)
    o = EngineOptions();
    o.model_path = qwen3;
    o.threads = 2;
    o.kv_tokens = 512;
    CHECK(apply_backend_choice("gpu", o).ok());
    auto e = Engine::create(o);
    if (gpu_usable) {
      CHECK(e.ok() && is_gpu(**e));
    } else {
      CHECK(!e.ok() && e.status().code() == StatusCode::kUnsupported);
    }
  }
}

bool write_text(const std::string& path, const std::string& text) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f << text;
  return static_cast<bool>(f);
}

void set_env(const char* name, const std::string& value) {
#if defined(_WIN32)
  _putenv_s(name, value.c_str());
#else
  if (value.empty()) unsetenv(name);
  else setenv(name, value.c_str(), 1);
#endif
}

// AutoTune (runtime/autotune.h): modes, the versioned cache and its
// invalidation, and the Engine using a tuned thread count.
void test_autotune(const std::filesystem::path& dir) {
  for (TuneMode m : {TuneMode::kAuto, TuneMode::kPerformance, TuneMode::kExact, TuneMode::kSafe}) {
    auto r = parse_tune_mode(tune_mode_name(m));
    CHECK(r.ok() && *r == m);
  }
  CHECK(!parse_tune_mode("fastest").ok());
  {
    EngineOptions o;
    CHECK(apply_backend_choice("auto", o).ok());
    CHECK(apply_tune_mode(TuneMode::kAuto, o).ok() && o.backend_auto && o.cpu_ggml == !native_cpu_default());
    CHECK(apply_tune_mode(TuneMode::kExact, o).ok() && o.backend_auto && !o.cpu_ggml);  // GPUs stay, ggml-cpu goes
    CHECK(apply_tune_mode(TuneMode::kSafe, o).ok());
    CHECK(!o.backend_auto && o.backend == DeviceKind::kCpu && !o.cpu_ggml && o.int8_decode_rows == 0);
    EngineOptions g;
    CHECK(apply_backend_choice("ggml-cpu", g).ok());
    CHECK(!apply_tune_mode(TuneMode::kExact, g).ok());  // below DD-053: refused, not silently replaced
    CHECK(!apply_tune_mode(TuneMode::kSafe, g).ok());
    EngineOptions gpu;
    CHECK(apply_backend_choice("gpu", gpu).ok());
    CHECK(!apply_tune_mode(TuneMode::kSafe, gpu).ok());  // --gpu is never silently replaced by the CPU
    CHECK(apply_tune_mode(TuneMode::kExact, gpu).ok() && gpu.backend_require_gpu);
    EngineOptions n;  // exact on the CPU: DynaCore's kernels, never ggml's
    CHECK(apply_backend_choice("cpu", n).ok());
    CHECK(apply_tune_mode(TuneMode::kExact, n).ok() && n.backend == DeviceKind::kCpu && !n.cpu_ggml);
  }

  const std::string path = (dir / "autotune.json").string();
  std::string why;
  CHECK(load_tune_cache(path, &why).entries.empty() && why.find("no tuning cache") != std::string::npos);
  auto loaded = load_model(g_model);
  CHECK(loaded.ok());
  const ModelConfig& cfg = (*loaded)->config;
  const std::string model_key = tune_model_key(cfg, (*loaded)->quantization);
  TuneCache c;
  c.put({"cpu", model_key, 5, 10.0, 8.0, "AC, load 0.2", ""});
  c.put({"ggml-cpu", model_key, 4, 20.0, 19.0, "AC", ""});
  c.put({"cpu", model_key, 3, 11.0, 8.0, "AC", ""});  // replaces the first
  CHECK(c.entries.size() == 2 && c.find("cpu", model_key)->threads == 3);
  CHECK(save_tune_cache(c, path).ok());
  TuneCache r = load_tune_cache(path, &why);
  CHECK(r.entries.size() == 2 && r.machine == tune_machine_key());
  CHECK(r.find("cpu", model_key)->threads == 3 && r.find("cpu", model_key)->tok_s == 11.0);
  CHECK(!r.find("cpu", model_key)->measured_at.empty());
  CHECK(r.find("metal", model_key) == nullptr && r.find("cpu", "llama/4096x32/Q4_K_M") == nullptr);

  // The Engine takes the tuned count only when threads are on auto, and never
  // with DYNALM_AUTOTUNE=0.
  set_env("DYNALM_AUTOTUNE_CACHE", path);
  CHECK(tuned_threads(DeviceKind::kCpu, cfg, (*loaded)->quantization) == 3);
  EngineOptions o;
  o.model_path = g_model;
  o.backend = DeviceKind::kCpu;
  o.kv_tokens = 256;
  {
    auto e = Engine::create(o);
    CHECK(e.ok() && (*e)->threads() == 3);
  }
  o.threads = 2;
  {
    auto e = Engine::create(o);
    CHECK(e.ok() && (*e)->threads() == 2);
  }
  set_env("DYNALM_AUTOTUNE", "0");
  CHECK(tuned_threads(DeviceKind::kCpu, cfg, (*loaded)->quantization) == 0);
  set_env("DYNALM_AUTOTUNE", "");

  // Any other machine, build or format version invalidates the whole file.
  auto rewrite = [&](const std::string& from, const std::string& to) {
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    const size_t at = text.find(from);
    CHECK(at != std::string::npos);
    text.replace(at, from.size(), to);
    CHECK(write_text(path, text));
  };
  rewrite("\"version\":1", "\"version\":2");
  CHECK(load_tune_cache(path, &why).entries.empty() && why.find("version") != std::string::npos);
  rewrite("\"version\":2", "\"version\":1");
  CHECK(load_tune_cache(path).entries.size() == 2);
  rewrite(tune_machine_key(), "Some Other CPU | avx2 | 8c/8p | Linux x86_64");
  CHECK(load_tune_cache(path, &why).entries.empty() && why.find("another machine") != std::string::npos);
  CHECK(write_text(path, "{not json"));
  CHECK(load_tune_cache(path, &why).entries.empty() && why.find("unreadable") != std::string::npos);
  set_env("DYNALM_AUTOTUNE_CACHE", (dir / "none.json").string());
  CHECK(tuned_threads(DeviceKind::kCpu, cfg, (*loaded)->quantization) == 0);
  CHECK(autotune_report().find("Execution modes") != std::string::npos);
  // Conditions: a problem, nothing readable before the run, all fine.
  CHECK(!judge_tune_conditions({"AC"}, {"on battery"}, true).quiet);
  CHECK(judge_tune_conditions({"AC"}, {"on battery"}, true).text == "on battery");
  CHECK(!judge_tune_conditions({}, {}, true).quiet);  // unverified: not stored without --force
  CHECK(judge_tune_conditions({}, {}, false).quiet);  // after the run: no new problem
  CHECK(judge_tune_conditions({"AC", "load 0.4"}, {}, true).quiet);
  CHECK(judge_tune_conditions({"AC", "load 0.4"}, {}, true).text == "AC, load 0.4");
}

// Chat formats this engine renders natively: DeepSeek-Coder detection and the
// fallback by model name for files without a template.
void test_chat_templates() {
  const std::string dsc =
      "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}"
      "{%- if not ns.found -%}{{'You are an AI programming assistant, utilizing the Deepseek Coder model, developed "
      "by Deepseek Company, and you only answer questions related to computer science. For politically sensitive "
      "questions, security and privacy issues, and other non-computer science questions, you will refuse to "
      "answer\\n'}}{%- endif %}{%- for message in messages %}{%- if message['role'] == 'system' %}{{ message['content'] }}"
      "{%- else %}{%- if message['role'] == 'user' %}{{'### Instruction:\\n' + message['content'] + '\\n'}}"
      "{%- else %}{{'### Response:\\n' + message['content'] + '\\n<|EOT|>\\n'}}{%- endif %}{%- endif %}{%- endfor %}"
      "{% if add_generation_prompt %}{{'### Response:'}}{% endif %}";
  auto t = ChatTemplate::from_jinja(dsc);
  CHECK(t.ok() && t->format() == ChatFormat::kDeepSeekCoder);
  const std::vector<ChatMessage> msgs = {{"user", "hi"}, {"assistant", "hello"}, {"user", "sum"}};
  auto out = t->apply(msgs, true);
  CHECK(out.ok());
  CHECK(out->starts_with("You are an AI programming assistant") &&
        out->find("refuse to answer\n### Instruction:\nhi\n### Response:\nhello\n<|EOT|>\n### Instruction:\nsum\n"
                  "### Response:") != std::string::npos);
  const std::vector<ChatMessage> with_sys = {{"system", "Be brief."}, {"user", "x"}};
  CHECK(*t->apply(with_sys, true) == "Be brief.### Instruction:\nx\n### Response:");

  // DeepSeek-V2 (Lite) Chat: plain "User:" / "Assistant:" turns.
  auto dsv2 = ChatTemplate::from_jinja(
      "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{{ bos_token }}"
      "{% for message in messages %}{% if message['role'] == 'user' %}{{ 'User: ' + message['content'] + '\\n\\n' }}"
      "{% elif message['role'] == 'assistant' %}{{ 'Assistant: ' + message['content'] + eos_token }}"
      "{% elif message['role'] == 'system' %}{{ message['content'] + '\\n\\n' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}");
  CHECK(dsv2.ok() && dsv2->format() == ChatFormat::kDeepSeekChat);
  CHECK(*dsv2->apply(msgs, true) == "User: hi\n\nAssistant: hello<｜end▁of▁sentence｜>User: sum\n\nAssistant:");
  CHECK(*dsv2->apply(with_sys, false) == "Be brief.\n\nUser: x\n\n");

  // Qwen4: the template's own system turn, then ChatML; history as empty think blocks.
  auto q4 = ChatTemplate::from_jinja("{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}");
  CHECK(q4.ok() && q4->format() == ChatFormat::kQwen4);
  CHECK(*q4->apply(with_sys, true) ==
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n"
        "<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n<think>");
  CHECK(*q4->apply(msgs, false) ==
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>hello<|im_end|>\n<|im_start|>user\nsum<|im_end|>\n");

  // mistral_common v15 (NemoChonk): the strings llama.cpp b13759 renders (/apply-template) for the
  // model's own template; BOS is the tokenizer's. Same-role messages share one turn.
  auto v15 = ChatTemplate::from_jinja("{{- '[SYSTEM_PROMPT]' -}}{{- '[MODEL_SETTINGS]' -}}{{- '[THINK]' -}}[INST]");
  CHECK(v15.ok() && v15->format() == ChatFormat::kMistralV15);
  const std::vector<ChatMessage> v15_a = {{"system", "Answer in French."},
                                          {"user", "Hello!"},
                                          {"assistant", "Bonjour ! Comment puis-je vous aider ?  "},
                                          {"user", "Count to 12345 by thousands.\nThen stop."}};
  CHECK(*v15->apply(v15_a, true) ==
        "[SYSTEM_PROMPT]Answer in French.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}"
        "[/MODEL_SETTINGS][INST]Hello![/INST]Bonjour ! Comment puis-je vous aider ?</s>"
        "[INST]Count to 12345 by thousands.\nThen stop.[/INST]");
  const std::vector<ChatMessage> v15_b = {{"user", "First line."},
                                          {"user", "Second message, same turn."},
                                          {"assistant", "Got both."},
                                          {"system", "New rule: reply in one word."},
                                          {"user", "Ok?"}};
  CHECK(*v15->apply(v15_b, true) ==
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]First line.\n\n"
        "Second message, same turn.[/INST]Got both.</s>[SYSTEM_PROMPT]New rule: reply in one word."
        "[/SYSTEM_PROMPT][INST]Ok?[/INST]");

  // Granite Code instruct (granite-3b-code-instruct-2k), as transformers renders it.
  auto gcode = ChatTemplate::from_jinja(
      "{% for message in messages %}\n{% if message['role'] == 'user' %}\n{{ 'Question:\n' + message['content'] + '\n\n' }}"
      "{% elif message['role'] == 'system' %}\n{{ 'System:\n' + message['content'] + '\n\n' }}"
      "{% elif message['role'] == 'assistant' %}{{ 'Answer:\n'  + message['content'] + '\n\n' }}{% endif %}\n"
      "{% if loop.last and add_generation_prompt %}\n{{ 'Answer:\n' }}{% endif %}{% endfor %}");
  CHECK(gcode.ok() && gcode->format() == ChatFormat::kGraniteCode);
  CHECK(*gcode->apply(with_sys, true) == "System:\nBe brief.\n\nQuestion:\nx\n\nAnswer:\n");
  CHECK(*gcode->apply(msgs, false) == "Question:\nhi\n\nAnswer:\nhello\n\nQuestion:\nsum\n\n");

  // Phi-4-mini: the tag is built from the role, no newlines.
  auto phi4 = ChatTemplate::from_jinja(
      "{% for message in messages %}{% if message['role'] == 'system' and 'tools' in message %}"
      "{{ '<|' + message['role'] + '|>' + message['content'] + '<|tool|>' + message['tools'] + '<|/tool|>' + '<|end|>' }}"
      "{% else %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}{% endif %}{% endfor %}"
      "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% else %}{{ eos_token }}{% endif %}");
  CHECK(phi4.ok() && phi4->format() == ChatFormat::kPhi4);
  CHECK(*phi4->apply(with_sys, true) == "<|system|>Be brief.<|end|><|user|>x<|end|><|assistant|>");
  auto by_name = [](std::string_view a, std::string_view b) {
    const std::string_view n[] = {a, b};
    return ChatTemplate::from_model_name(n);
  };
  CHECK(by_name("LLaMA v2", "llama-2-7b-chat.Q4_K_M.gguf")->format() == ChatFormat::kLlama2);
  CHECK(by_name("deepseek-ai_deepseek-coder-1.3b-instruct", "x.gguf")->format() == ChatFormat::kDeepSeekCoder);
  CHECK(by_name("", "Mistral-7B-Instruct-v0.2.Q4_K_M.gguf")->format() == ChatFormat::kMistral);
  CHECK(!by_name("LLaMA v2", "llama-2-7b.Q4_K_M.gguf").ok());  // a base model: no chat format
  CHECK(!by_name("", "some-model-chat.gguf").ok());
}

// Reasoning replies: the thinking and the answer are told apart. Qwen4's prompt opens "<think>"
// itself and its think tags are control tokens: the engine renders them and puts the opening tag
// back in front of the reply, so it splits like a Qwen3 reply (run, chat, the API).
ReasoningSplitter::Delta split_all(std::string_view text, size_t piece) {
  ReasoningSplitter sp;
  ReasoningSplitter::Delta all;
  for (size_t i = 0; i < text.size(); i += piece) {
    ReasoningSplitter::Delta d = sp.feed(text.substr(i, piece));
    all.reasoning += d.reasoning;
    all.content += d.content;
  }
  ReasoningSplitter::Delta d = sp.finish();
  all.reasoning += d.reasoning;
  all.content += d.content;
  return all;
}

std::string display_all(std::string_view text, size_t piece) {
  ThinkDisplay td;
  std::string out;
  for (size_t i = 0; i < text.size(); i += piece) out += td.feed(text.substr(i, piece));
  return out + td.finish();
}

void test_reasoning(const std::filesystem::path& dir) {
  CHECK(reply_opening("<|im_start|>assistant\n<think>") == "<think>");
  CHECK(reply_opening("<｜Assistant｜><think>\n") == "<think>\n");
  CHECK(reply_opening("<|im_start|>assistant\n<think></think>").empty());  // reasoning off
  CHECK(reply_opening("<|im_start|>assistant\n").empty());

  struct Case {
    const char* text;
    const char* reasoning;
    const char* content;
  };
  const Case cases[] = {
      {"<think>The user asks 5+46. Answer briefly.</think>51", "The user asks 5+46. Answer briefly.", "51"},
      {"<think>\nstep one\n\nstep two\n</think>\n\nThe answer.", "step one\n\nstep two", "The answer."},
      {"<think>\n\n</think>\n\nDirect answer.", "", "Direct answer."},  // Qwen3 /no_think
      {"No thinking here.", "", "No thinking here."},
      {"  <thin", "", "  <thin"},                          // not a think block after all
      {"<think>cut off by max_tokens  </th", "cut off by max_tokens  </th", ""},
      {"<think>a < b and </thinker> too</think>ok", "a < b and </thinker> too", "ok"},
      {"<think>x</think>y <think>z</think>", "x", "y <think>z</think>"},  // only a leading block
      {"[THINK]Compute 5+46.[/THINK]51", "Compute 5+46.", "51"},       // NemoChonk (mistral-v15)
      {"[THINK]x <think> y[/THINK]\n\nz", "x <think> y", "z"},
      {"[THIN", "", "[THIN"},
  };
  for (const Case& c : cases) {
    for (size_t piece : {size_t{1}, size_t{2}, size_t{3}, size_t{7}, size_t{1000}}) {
      const ReasoningSplitter::Delta d = split_all(c.text, piece);
      if (d.reasoning != c.reasoning || d.content != c.content) {
        std::fprintf(stderr, "split '%s' (pieces of %zu): reasoning '%s' content '%s'\n", c.text, piece,
                     d.reasoning.c_str(), d.content.c_str());
      }
      CHECK(d.reasoning == c.reasoning && d.content == c.content);
    }
  }
  for (size_t piece : {size_t{1}, size_t{5}, size_t{1000}}) {
    CHECK(display_all("<think>The user asks 5+46. Answer briefly.</think>51", piece) ==
          "<think>\nThe user asks 5+46. Answer briefly.\n</think>\n\n51");
    CHECK(display_all("<think>\n\n</think>\n\nDirect answer.", piece) == "Direct answer.");
    CHECK(display_all("<think>still thinking", piece) == "<think>\nstill thinking\n</think>");
    CHECK(display_all("Plain reply.", piece) == "Plain reply.");
  }

  // The API: reasoning_content beside the content; reasoning_format.
  const std::string full = api::chat_completion_json("id", "m", 1, "51", StreamFinish::kStop, {}, "thought");
  CHECK(full.find("\"reasoning_content\":\"thought\"") != std::string::npos && full.find("\"content\":\"51\"") != std::string::npos);
  CHECK(api::chat_completion_json("id", "m", 1, "51", StreamFinish::kStop, {}).find("reasoning_content") == std::string::npos);
  const std::string chunk = api::chat_chunk_json("id", "m", 1, "", false, StreamFinish::kNone, "th");
  CHECK(chunk.find("\"reasoning_content\":\"th\"") != std::string::npos && chunk.find("\"content\"") == std::string::npos);
  auto req = [](const char* body) { return api::parse_chat_request(*json::parse(body), 16); };
  CHECK(req(R"({"messages":[{"role":"user","content":"x"}]})")->split_reasoning);
  CHECK(!req(R"({"messages":[{"role":"user","content":"x"}],"reasoning_format":"none"})")->split_reasoning);
  CHECK(req(R"({"messages":[{"role":"user","content":"x"}],"reasoning_format":"deepseek"})")->split_reasoning);
  CHECK(!req(R"({"messages":[{"role":"user","content":"x"}],"reasoning_format":"raw"})").ok());

  // A tiny model with Qwen4's chat format and think control tokens.
  test::TinyModelSpec spec;
  spec.think_tokens = true;
  spec.chat_template = "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}";
  const std::string path = (dir / "tiny-qwen4-chat.gguf").string();
  CHECK(test::write_file(path, test::tiny_model_gguf(spec)));
  EngineOptions o;
  o.model_path = path;
  o.threads = 2;
  o.kv_tokens = 1024;
  auto e = Engine::create(o);
  CHECK(e.ok());
  const Tokenizer& tok = *(*e)->model().tokenizer;
  const TokenId close = tok.find_token("</think>");
  CHECK(close != kNoToken && tok.token_type(close) == TokenType::kControl);
  const TokenId ids[] = {close, tok.find_token("<|im_end|>")};
  CHECK(tok.decode(ids) == "</think>");  // the reasoning marker renders, <|im_end|> does not
  const ChatMessage msgs[] = {{"user", "hi"}};
  auto s = (*e)->generate_chat(msgs, greedy(6));
  CHECK(s.ok());
  const Out reply = drain(*s);
  CHECK(reply.text.starts_with("<think>") && reply.tokens == 6);
  // Structured output never opens a think block.
  GenerateParams pj = greedy(8);
  auto any = JsonGrammar::compile(nullptr);  // any JSON object
  CHECK(any.ok());
  pj.json = *any;
  s = (*e)->generate_chat(msgs, pj);
  CHECK(s.ok());
  CHECK(!drain(*s).text.starts_with("<think>"));
}

// A fused Q|K|V weight (Phi-3) gives the same text as separate Q, K, V
// weights holding the same values, on the CPU and on graph devices (ggml-cpu,
// the GPU), where rope writes Q inside the fused value and then reads K.
void test_fused_qkv(const std::filesystem::path& dir, DeviceKind dev) {
  test::TinyModelSpec spec;
  spec.fused_qkv = true;
  const std::string fused = (dir / "tiny-fused.gguf").string();
  CHECK(test::write_file(fused, test::tiny_model_gguf(spec)));
  auto open = [&](const std::string& path) {
    EngineOptions o;
    o.model_path = path;
    o.backend = dev;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    auto e = Engine::create(o);
    if (!e.ok()) std::fprintf(stderr, "fused qkv on %s: %s\n", std::string(device_kind_name(dev)).c_str(),
                              e.status().to_string().c_str());
    CHECK(e.ok());
    return std::move(*e);
  };
  auto a = open(g_model), b = open(fused);
  for (const char* p : {"alpha beta", "the quick brown fox jumps over"}) {
    const Out x = gen(*a, p, 16), y = gen(*b, p, 16);
    CHECK(y.finish == StreamFinish::kLength && x.text == y.text);
  }
}

// A head size other than hidden / heads (Mistral-Nemo: 5120 wide, 32 heads of
// 128). Early conversions omit attention.key_length and write
// rope.dimension_count = hidden / heads; the loader then takes the head size
// from attn_q and caps RoPE at one head, giving the same text as a file with
// the keys.
void test_head_dim_without_key_length(const std::filesystem::path& dir) {
  test::TinyModelSpec spec;
  spec.head_dim = 16;  // hidden 128 / 4 heads would be 32
  const std::string with_keys = (dir / "tiny-headdim-keys.gguf").string();
  CHECK(test::write_file(with_keys, test::tiny_model_gguf(spec)));
  spec.key_length = 0;
  const std::string without = (dir / "tiny-headdim-nokeys.gguf").string();
  CHECK(test::write_file(without, test::tiny_model_gguf(spec)));
  auto open = [&](const std::string& path) {
    EngineOptions o;
    o.model_path = path;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = 512;
    auto e = Engine::create(o);
    if (!e.ok()) std::fprintf(stderr, "head_dim %s: %s\n", path.c_str(), e.status().to_string().c_str());
    CHECK(e.ok());
    return std::move(*e);
  };
  auto a = open(with_keys), b = open(without);
  for (const char* p : {"alpha beta", "the quick brown fox jumps over"}) {
    const Out x = gen(*a, p, 16), y = gen(*b, p, 16);
    CHECK(y.finish == StreamFinish::kLength && x.text == y.text);
  }
}

// M-RoPE (ggml_rope_multi, Qwen-VL): the CPU kernel against the formula, for
// the interleaved (Qwen3-VL) and plain sector rules; each pair turns by the
// position of its stream at the pair's frequency.
void test_mrope_kernel() {
  ThreadPool pool(2);
  auto dev = create_device(DeviceKind::kCpu, pool);
  CHECK(dev.ok());
  constexpr int32_t kHeads = 3, kHd = 32, kRows = 5;
  for (const bool inter : {true, false}) {
    RopeConfig rc;
    rc.style = RopeStyle::kHalfSplit;
    rc.dim = kHd;
    rc.freq_base = 10000.0f;
    const int32_t sec[4] = {6, 4, 4, 0};  // 14 sectors for 16 pairs: pairs 14, 15 wrap to sectors 0, 1
    for (int i = 0; i < 4; ++i) rc.mrope_sections[i] = sec[i];
    rc.mrope_interleaved = inter;
    std::vector<int32_t> pos(4 * kRows);
    for (int32_t r = 0; r < kRows; ++r) {
      pos[static_cast<size_t>(r)] = 3 + r;                  // t
      pos[static_cast<size_t>(kRows + r)] = 7 + 2 * r;      // h
      pos[static_cast<size_t>(2 * kRows + r)] = 1 + 5 * r;  // w
      pos[static_cast<size_t>(3 * kRows + r)] = r % 2;      // e
    }
    auto x = Tensor::empty(DType::kF32, TensorShape{kRows, kHeads * kHd});
    CHECK(x.ok());
    std::vector<float> ref(static_cast<size_t>(kRows * kHeads * kHd));
    for (size_t i = 0; i < ref.size(); ++i) ref[i] = x->data_as<float>()[i] = std::sin(0.37f * static_cast<float>(i)) + 0.1f;
    (*dev)->rope(x->view(), kHeads, kHd, pos, rc, nullptr);
    double worst = 0;
    bool used_e = false;
    for (int32_t r = 0; r < kRows; ++r) {
      for (int32_t h = 0; h < kHeads; ++h) {
        for (int32_t i = 0; i < kHd / 2; ++i) {
          const int32_t s = i % 14;
          int32_t stream;
          if (inter) {
            stream = (s % 3 == 1 && s < 12) ? 1 : (s % 3 == 2 && s < 12) ? 2 : (s % 3 == 0 && s < 18) ? 0 : 3;
          } else {
            stream = s < 6 ? 0 : s < 10 ? 1 : s < 14 ? 2 : 3;
          }
          used_e |= stream == 3;
          const double p = pos[static_cast<size_t>(stream * kRows + r)];
          const double th = p * std::pow(10000.0, -2.0 * i / kHd);
          const size_t o = static_cast<size_t>((r * kHeads + h) * kHd);
          const double x0 = ref[o + static_cast<size_t>(i)], x1 = ref[o + static_cast<size_t>(i + kHd / 2)];
          const double y0 = x0 * std::cos(th) - x1 * std::sin(th), y1 = x0 * std::sin(th) + x1 * std::cos(th);
          worst = std::max({worst, std::abs(y0 - x->data_as<float>()[o + static_cast<size_t>(i)]),
                            std::abs(y1 - x->data_as<float>()[o + static_cast<size_t>(i + kHd / 2)])});
        }
      }
    }
    CHECK(worst < 2e-5);
    CHECK(used_e == inter);  // the interleaved rule leaves sector 13 to e
  }
}

// MediaInput: image rows take (t, h, w) = (q, q + row, q + col) and the text
// after an image continues at q + max(grid_w, grid_h).
void test_media_positions() {
  MediaInput m;
  m.width = 4;
  MediaSegment a;  // 3 x 2 at prompt positions 2..7
  a.start = 2;
  a.grid_w = 3;
  a.grid_h = 2;
  a.embd.assign(6 * 4, 1.0f);
  MediaSegment b;  // 1 x 4 at 9..12
  b.start = 9;
  b.grid_w = 1;
  b.grid_h = 4;
  b.embd.assign(4 * 4, 2.0f);
  m.segments = {a, b};
  auto at = [&](int32_t p) {
    int32_t o[4];
    m.rope_position(p, o);
    return std::array<int32_t, 4>{o[0], o[1], o[2], o[3]};
  };
  CHECK((at(1) == std::array<int32_t, 4>{1, 1, 1, 0}));
  CHECK((at(2) == std::array<int32_t, 4>{2, 2, 2, 0}));
  CHECK((at(4) == std::array<int32_t, 4>{2, 2, 4, 0}));
  CHECK((at(5) == std::array<int32_t, 4>{2, 3, 2, 0}));
  CHECK((at(7) == std::array<int32_t, 4>{2, 3, 4, 0}));
  CHECK((at(8) == std::array<int32_t, 4>{5, 5, 5, 0}));  // 2 + max(3, 2); 6 rows took 3 positions
  CHECK((at(9) == std::array<int32_t, 4>{6, 6, 6, 0}));
  CHECK((at(12) == std::array<int32_t, 4>{6, 9, 6, 0}));
  CHECK((at(13) == std::array<int32_t, 4>{10, 10, 10, 0}));
  CHECK(m.row(1) == nullptr && m.row(8) == nullptr && m.row(13) == nullptr);
  CHECK(m.row(3) == m.segments[0].embd.data() + 4 && m.row(12) == m.segments[1].embd.data() + 12);
}

// qwen3vl text model (interleaved M-RoPE, deepstack 1): an image row that is
// a token's embedding (deepstack zeros) at a 1 x 1 grid (the same RoPE
// position as a text token) gives bit-identical logits to the token itself;
// a prompt with image rows prefilled in chunks (split inside an image) ==
// one pass (to rounding); the deepstack slice changes the logits.
void test_qwen3vl_image_rows(const std::filesystem::path& dir) {
  test::TinyModelSpec spec;
  spec.qwen3vl = true;
  spec.rope_sections = {6, 4, 4, 0};
  const std::string path = (dir / "tiny-qwen3vl.gguf").string();
  CHECK(test::write_file(path, test::tiny_model_gguf(spec)));
  auto mdl = load_model(path);
  CHECK(mdl.ok());
  const ModelConfig& mc = (*mdl)->config;
  CHECK(mc.architecture == "qwen3vl" && mc.rope.mrope() && mc.rope.mrope_interleaved && mc.deepstack_layers == 1);
  CHECK(mc.input_embedding_width() == 2 * mc.hidden_size);
  ThreadPool pool(2);
  auto dev = create_device(DeviceKind::kCpu, pool);
  CHECK(dev.ok());
  auto t = Transformer::create(mc, (*mdl)->weights, **dev, 64, 512);
  CHECK(t.ok());
  KernelPlan base = KernelPlan::defaults();
  base.int8_decode_max_rows = 0;
  (*t)->set_kernel_base(base);
  auto kv = KvBlockPool::create(kv_geometry_for(mc, DType::kF16, 16, 64), **dev);
  CHECK(kv.ok());
  const int64_t H = mc.hidden_size, V = mc.vocab_size;
  std::vector<TokenId> prompt = (*mdl)->tokenizer->encode("alpha beta gamma delta epsilon zeta eta", false, false);
  CHECK(prompt.size() > 20);
  const TokenId pad = (*mdl)->tokenizer->find_token("<|image_pad|>");
  CHECK(pad != kNoToken);
  auto forward = [&](const std::vector<TokenId>& toks, const MediaInput* media, size_t chunk) {
    KvBlockTable table(**kv);
    CHECK(table.reserve(static_cast<int64_t>(toks.size())).ok());
    std::vector<float> logits(static_cast<size_t>(V));
    for (size_t b = 0; b < toks.size(); b += chunk) {
      const size_t n = std::min(chunk, toks.size() - b);
      SeqBatch sb{std::span(toks).subspan(b, n), static_cast<int32_t>(b), table.block_table(), true, 1};
      sb.media = media;
      CHECK((*t)->forward_batch({&sb, 1}, **kv, logits).ok());
    }
    return logits;
  };
  // Token embedding rows, dequantized as the device's embedding op does.
  const TensorView& te = (*t)->token_embedding();
  auto embed_row = [&](TokenId id, float* out) {
    CHECK(dequantize_row(te.dtype(), static_cast<const std::byte*>(te.data()) + id * dtype_row_bytes(te.dtype(), H),
                         out, H));
  };
  // 1 x 1 image rows at positions 4 and 9.
  MediaInput same;
  same.width = mc.input_embedding_width();
  std::vector<TokenId> with_pad = prompt;
  for (int32_t p : {4, 9}) {
    MediaSegment s;
    s.start = p;
    s.grid_w = s.grid_h = 1;
    s.embd.assign(static_cast<size_t>(same.width), 0.0f);
    embed_row(prompt[static_cast<size_t>(p)], s.embd.data());
    same.segments.push_back(std::move(s));
    with_pad[static_cast<size_t>(p)] = pad;
  }
  const std::vector<float> text = forward(prompt, nullptr, prompt.size());
  CHECK(forward(with_pad, &same, with_pad.size()) == text);
  // A 3 x 2 image (rows 6..11) with deepstack values, chunked across it.
  MediaInput img;
  img.width = mc.input_embedding_width();
  MediaSegment s;
  s.start = 6;
  s.grid_w = 3;
  s.grid_h = 2;
  s.embd.resize(static_cast<size_t>(6 * img.width));
  for (size_t i = 0; i < s.embd.size(); ++i) s.embd[i] = 0.5f * std::sin(0.11f * static_cast<float>(i));
  img.segments.push_back(s);
  std::vector<TokenId> toks = prompt;
  for (int32_t p = 6; p < 12; ++p) toks[static_cast<size_t>(p)] = pad;
  // Chunks run other matmul kernels (row counts), so the low bits differ:
  // the same logits within 1e-4 of their range (wrong image positions or rows
  // move them by far more).
  const std::vector<float> one = forward(toks, &img, toks.size());
  const auto [lo, hi] = std::minmax_element(one.begin(), one.end());
  for (size_t chunk : {size_t{4}, size_t{7}, size_t{1}}) {
    const std::vector<float> c = forward(toks, &img, chunk);
    float worst = 0;
    for (size_t i = 0; i < c.size(); ++i) worst = std::max(worst, std::abs(c[i] - one[i]));
    CHECK(worst <= 1e-4f * (*hi - *lo));
  }
  MediaInput no_ds = img;
  for (int64_t r = 0; r < 6; ++r) {
    std::fill_n(no_ds.segments[0].embd.data() + r * img.width + H, H, 0.0f);
  }
  const std::vector<float> flat = forward(toks, &no_ds, toks.size());
  CHECK(flat != one);
  for (float v : one) CHECK(std::isfinite(v));
}

// qwen4exp with image rows (interleaved M-RoPE, hyper-connections, PLE): 1 x 1
// rows equal to the token embeddings give bit-identical logits to the text
// (same token ids, so the PLE hashes agree); a 3 x 2 image prefilled in chunks
// == one pass (to rounding); and the image positions matter (a 6 x 1 grid of
// the same rows gives other logits).
void test_qwen4exp_image_rows(const std::filesystem::path& dir) {
  test::TinyQwen4ExpSpec spec;
  spec.ple = true;
  const std::string path = (dir / "tiny-q4x-img.gguf").string();
  CHECK(test::write_file(path, test::tiny_qwen4exp_gguf(spec)));
  auto mdl = load_model(path);
  CHECK(mdl.ok());
  const ModelConfig& mc = (*mdl)->config;
  CHECK(mc.rope.mrope() && mc.rope.mrope_interleaved && mc.input_embedding_width() == mc.hidden_size);
  ThreadPool pool(2);
  auto dev = create_device(DeviceKind::kCpu, pool);
  CHECK(dev.ok());
  auto t = Transformer::create(mc, (*mdl)->weights, **dev, 64, 512);
  CHECK(t.ok());
  KernelPlan base = KernelPlan::defaults();
  base.int8_decode_max_rows = 0;
  (*t)->set_kernel_base(base);
  auto kv = KvBlockPool::create(kv_geometry_for(mc, DType::kF16, 16, 64), **dev);
  CHECK(kv.ok());
  const int64_t H = mc.hidden_size, V = mc.vocab_size;
  std::vector<TokenId> prompt;
  for (int i = 0; i < 24; ++i) prompt.push_back(static_cast<TokenId>(3 + (i * 7) % 40));
  uint64_t seq = 100;
  auto forward = [&](const MediaInput* media, size_t chunk) {
    KvBlockTable table(**kv);
    CHECK(table.reserve(static_cast<int64_t>(prompt.size())).ok());
    std::vector<float> logits(static_cast<size_t>(V));
    ++seq;
    for (size_t b = 0; b < prompt.size(); b += chunk) {
      const size_t n = std::min(chunk, prompt.size() - b);
      SeqBatch sb{std::span(prompt).subspan(b, n), static_cast<int32_t>(b), table.block_table(), true, 1};
      sb.media = media;
      sb.seq_id = seq;
      CHECK((*t)->forward_batch({&sb, 1}, **kv, logits).ok());
    }
    (*t)->release_recurrent(seq);
    return logits;
  };
  const TensorView& te = (*t)->token_embedding();
  auto embed_row = [&](TokenId id, float* out) {
    CHECK(dequantize_row(te.dtype(), static_cast<const std::byte*>(te.data()) + id * dtype_row_bytes(te.dtype(), H),
                         out, H));
  };
  const std::vector<float> text = forward(nullptr, prompt.size());
  MediaInput same;
  same.width = H;
  for (int32_t p : {3, 11}) {
    MediaSegment s;
    s.start = p;
    s.grid_w = s.grid_h = 1;
    s.embd.resize(static_cast<size_t>(H));
    embed_row(prompt[static_cast<size_t>(p)], s.embd.data());
    same.segments.push_back(std::move(s));
  }
  CHECK(forward(&same, prompt.size()) == text);
  MediaInput img;
  img.width = H;
  MediaSegment s;
  s.start = 5;
  s.grid_w = 3;
  s.grid_h = 2;
  s.embd.resize(static_cast<size_t>(6 * H));
  for (size_t i = 0; i < s.embd.size(); ++i) s.embd[i] = 0.4f * std::cos(0.07f * static_cast<float>(i));
  img.segments.push_back(s);
  const std::vector<float> one = forward(&img, prompt.size());
  const auto [lo, hi] = std::minmax_element(one.begin(), one.end());
  for (size_t chunk : {size_t{4}, size_t{7}}) {
    const std::vector<float> c = forward(&img, chunk);
    float worst = 0;
    for (size_t i = 0; i < c.size(); ++i) worst = std::max(worst, std::abs(c[i] - one[i]));
    CHECK(worst <= 1e-4f * (*hi - *lo));
  }
  MediaInput flat = img;
  flat.segments[0].grid_w = 6;
  flat.segments[0].grid_h = 1;
  CHECK(forward(&flat, prompt.size()) != one);
}

// Image input end to end: a tiny qwen3vl model with a tiny qwen3vl_merger
// mmproj. The vision rows match tools/ref_qwen3vl.py (an fp64 NumPy port of
// llama.cpp's qwen3vl mtmd graph) on fixed pixels; a chat request with a BMP
// image runs, counts the image's tokens and repeats; errors are clear.
void test_vision_engine(const std::filesystem::path& dir) {
  test::TinyModelSpec spec;
  spec.qwen3vl = true;
  spec.rope_sections = {6, 4, 4, 0};
  const std::string model = (dir / "tiny-qwen3vl-e.gguf").string();
  const std::string mmproj = (dir / "tiny-qwen3vl-mmproj.gguf").string();
  const std::string wrong = (dir / "tiny-qwen3vl-mmproj-64.gguf").string();
  CHECK(test::write_file(model, test::tiny_model_gguf(spec)));
  CHECK(test::write_file(mmproj, test::tiny_qwen3vl_mmproj_gguf()));
  CHECK(test::write_file(wrong, test::tiny_qwen3vl_mmproj_gguf(64)));

  // The encoder on fixed pixels (24 x 16: a 6 x 4 patch grid, interpolated
  // position embeddings) against the NumPy reference.
  {
    auto vm = vision::VisionModel::load(mmproj, 2);
    if (!vm.ok()) std::fprintf(stderr, "mmproj: %s\n", vm.status().to_string().c_str());
    CHECK(vm.ok());
    const int32_t w = 24, h = 16;
    std::vector<float> px(static_cast<size_t>(3 * w * h));
    for (size_t i = 0; i < px.size(); ++i) px[i] = std::sin(0.05f * static_cast<float>(i)) * 0.9f;
    auto seg = (*vm)->encode_pixels(px, w, h);
    CHECK(seg.ok());
    CHECK(seg->grid_w == 3 && seg->grid_h == 2 && seg->embd.size() == 6 * 256);
    // tools/ref_qwen3vl.py --tiny: rows 0 and 5, values 0..3 of the merger
    // and of the deepstack slice (offset 128), and the sum over all values.
    const std::pair<size_t, float> kRef[] = {{0, 0.071576f}, {1, -0.136279f}, {2, -0.121499f}, {3, -0.060147f},
                                              {128, 0.156761f}, {129, 0.125421f}, {130, -0.162850f},
                                              {131, -0.222039f}, {1280, 0.443748f}, {1281, -0.482814f},
                                              {1282, -0.292767f}, {1283, 0.240800f}, {1408, -0.077169f},
                                              {1409, 0.434765f}, {1410, -0.487029f}, {1411, 0.018912f}};
    const double kRefSum = 27.540189;
    double sum = 0;
    for (float v : seg->embd) sum += v;
    for (const auto& [idx, want] : kRef) CHECK(std::abs(seg->embd[idx] - want) < 2e-4f * std::max(1.0f, std::abs(want)));
    CHECK(std::abs(sum - kRefSum) < 1e-3 * std::max(1.0, std::abs(kRefSum)));
  }

  auto open = [&](const std::string& mm) {
    EngineOptions o;
    o.model_path = model;
    o.mmproj_path = mm;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    return Engine::create(o);
  };
  auto bad = open(wrong);
  CHECK(!bad.ok() && bad.status().code() == StatusCode::kInvalidArgument);
  auto e = open(mmproj);
  if (!e.ok()) std::fprintf(stderr, "vision engine: %s\n", e.status().to_string().c_str());
  CHECK(e.ok() && (*e)->has_vision());
  std::vector<uint8_t> rgb(64 * 48 * 3);
  for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 37) % 251);
  const std::vector<uint8_t> bmp = test::bmp_bytes(64, 48, rgb);
  const std::string image(bmp.begin(), bmp.end());
  ChatMessage m{"user", std::string(kMediaMarker) + "what is this?", {image}, {}};
  auto n = (*e)->image_tokens(std::span(&image, 1));
  CHECK(n.ok() && *n == 8 * 6 + 2);  // 64 x 48 at 8-pixel alignment: 8 x 6 rows
  const Out a = drain(*(*e)->generate_chat({&m, 1}, greedy(6)));
  const Out b = drain(*(*e)->generate_chat({&m, 1}, greedy(6)));
  CHECK(a.error.ok() && a.finish == StreamFinish::kLength && a.text == b.text);
  // The same images through a reference engine (no compiled execution).
  {
    EngineOptions o;
    o.model_path = model;
    o.mmproj_path = mmproj;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    o.execution = ExecutionMode::kReference;
    auto r = Engine::create(o);
    CHECK(r.ok());
    const Out c = drain(*(*r)->generate_chat({&m, 1}, greedy(6)));
    CHECK(c.error.ok() && c.finish == StreamFinish::kLength);
  }
  // Marker and image counts must agree; text-only engines refuse images.
  ChatMessage two{"user", std::string(kMediaMarker) + std::string(kMediaMarker) + "x", {image}, {}};
  auto mismatch = (*e)->generate_chat({&two, 1}, greedy(4));
  CHECK(!mismatch.ok() && mismatch.status().code() == StatusCode::kInvalidArgument);
  ChatMessage junk{"user", std::string(kMediaMarker) + "x", {std::string("not an image")}, {}};
  auto undecodable = (*e)->generate_chat({&junk, 1}, greedy(4));
  CHECK(!undecodable.ok() && undecodable.status().code() == StatusCode::kInvalidArgument);
  EngineOptions plain;
  plain.model_path = model;
  plain.backend = DeviceKind::kCpu;
  plain.threads = 2;
  plain.kv_tokens = 512;
  auto text_only = Engine::create(plain);
  CHECK(text_only.ok() && !(*text_only)->has_vision());
  auto refused = (*text_only)->generate_chat({&m, 1}, greedy(4));
  CHECK(!refused.ok() && refused.status().code() == StatusCode::kUnsupported);

  // The OpenAI API: image_url data URLs become images and markers; other URLs are refused.
  const char* b64 = "Qk1GAAAAAAAAADYAAAAoAAAAAgAAAAIAAAABABgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/wAA////AAAAAP8A/wAAAA==";  // a 2 x 2 BMP
  auto body = json::parse(std::string(R"({"messages":[{"role":"user","content":[{"type":"text","text":"see "},)") +
                          R"({"type":"image_url","image_url":{"url":"data:image/bmp;base64,)" + b64 + R"("}}]}]})");
  CHECK(body.ok());
  auto req = api::parse_chat_request(*body, 16);
  CHECK(req.ok() && req->messages.size() == 1 && req->messages[0].images.size() == 1);
  CHECK(req->messages[0].content == "see " + std::string(kMediaMarker));
  auto img = vision::decode_image(std::span<const uint8_t>(
      reinterpret_cast<const uint8_t*>(req->messages[0].images[0].data()), req->messages[0].images[0].size()));
  CHECK(img.ok() && img->width == 2 && img->height == 2);
  auto remote = json::parse(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://example.com/a.png"}}]}]})");
  CHECK(remote.ok() && !api::parse_chat_request(*remote, 16).ok());
}

// Image sizing and resampling: llama.cpp's Qwen-VL sizes (640 x 488 ->
// 640 x 480 at 32-pixel alignment), the pixel limits, and Pillow's resize
// keeping a constant image constant.
void test_image_preprocessing() {
  using vision::ImageSize;
  const auto eq = [](ImageSize a, int32_t w, int32_t h) { return a.width == w && a.height == h; };
  const int64_t area = 32 * 32;
  CHECK(eq(vision::smart_resize_size({640, 488}, 32, 8 * area, 2116 * area), 640, 480));
  CHECK(eq(vision::smart_resize_size({4000, 3000}, 32, 8 * area, 2116 * area), 1696, 1248));
  CHECK(eq(vision::smart_resize_size({20, 20}, 32, 8 * area, 2116 * area), 96, 96));
  vision::RgbImage flat;
  flat.width = 37;
  flat.height = 23;
  flat.rgb.assign(37 * 23 * 3, 0);
  for (size_t i = 0; i < flat.rgb.size(); ++i) flat.rgb[i] = static_cast<uint8_t>(i % 3 == 0 ? 200 : i % 3 == 1 ? 7 : 99);
  for (const auto f : {vision::ResizeFilter::kBicubic, vision::ResizeFilter::kBilinear}) {
    for (const auto [w, h] : {std::pair{64, 32}, std::pair{16, 9}, std::pair{37, 50}}) {
      const vision::RgbImage r = vision::resize_pillow(flat, w, h, f);
      CHECK(r.width == w && r.height == h && r.rgb.size() == static_cast<size_t>(w * h * 3));
      for (size_t i = 0; i < r.rgb.size(); ++i) CHECK(r.rgb[i] == flat.rgb[i % 3]);
    }
  }
}

// Gemma 4 (tiny model): the gemma4 tokenizer (U+2581 spaces, character
// merges, newline runs whole, <0xXX> byte fallback, BOS always), the config
// (per-layer head sizes, FFN widths, KV sharing), the KV pool's per-layer head
// sizes, the chat format; generation runs, repeats, and chunked prefill ==
// one pass; concurrent requests == alone.
void test_gemma4(const std::filesystem::path& dir) {
  const std::string path = (dir / "tiny-gemma4.gguf").string();
  CHECK(test::write_file(path, test::tiny_gemma4_gguf()));
  auto mdl = load_model(path);
  if (!mdl.ok()) std::fprintf(stderr, "gemma4: %s\n", mdl.status().to_string().c_str());
  CHECK(mdl.ok());
  const ModelConfig& c = (*mdl)->config;
  CHECK(c.architecture == "gemma4" && c.head_dim == 32 && c.head_dim_local == 16);
  CHECK(c.layer_head_dim(0) == 16 && c.layer_head_dim(1) == 32 && c.layer_intermediate(1) == 96);
  CHECK(c.kv_source(2) == 0 && c.kv_source(3) == 1 && c.kv_source(1) == 1 && c.kv_layers() == 2);
  CHECK(c.per_layer_input_dim == 8 && c.v_norm && c.rope_freqs_global_only && c.attn_scale == 1.0f);
  CHECK(c.rope_local.dim == 16 && c.rope_local.freq_base == 10000.0f && c.rope.dim == 32);
  CHECK(c.kv_bytes_per_token(DType::kF32) == 4 * 2 * (16 + 32));

  const Tokenizer& tok = *(*mdl)->tokenizer;
  const TokenId bos = 2, ab = tok.find_token("ab"), sab = tok.find_token("\xE2\x96\x81" "ab");
  const TokenId nn = tok.find_token("\n\n"), n1 = tok.find_token("\n"), cc = tok.find_token("c");
  CHECK((tok.encode("ab ab\n\nc", true, false) == std::vector<TokenId>{bos, ab, sab, nn, cc}));
  CHECK((tok.encode("\n\n\n", false, false) == std::vector<TokenId>{n1, n1, n1}));
  CHECK((tok.encode("q", false, false) == std::vector<TokenId>{tok.find_token("<0x71>")}));
  CHECK(tok.decode(tok.encode("ab ab\n\nc q", false, false)) == "ab ab\n\nc q");
  CHECK(tok.is_eog(tok.find_token("<turn|>")) && tok.is_eog(1));  // Gemma 4 ends a reply with <turn|>

  ThreadPool pool(1);
  auto dev = create_device(DeviceKind::kCpu, pool);
  CHECK(dev.ok());
  auto kv = KvBlockPool::create(kv_geometry_for(c, DType::kF16, 16, 64), **dev, kv_layer_shapes(c));
  CHECK(kv.ok() && (*kv)->layer_geom(0).head_dim == 16 && (*kv)->layer_geom(1).head_dim == 32);

  auto ct = ChatTemplate::from_jinja("{{ '<|turn>' }}x{{ '<turn|>' }}");
  CHECK(ct.ok() && ct->format() == ChatFormat::kGemma4);
  const std::vector<ChatMessage> msgs = {{"system", " be brief "}, {"user", "hi\n"}, {"assistant", "yo"}, {"user", "ok"}};
  auto text = ct->apply(msgs, true);
  CHECK(text.ok() && *text == "<|turn>system\nbe brief<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\nyo<turn|>\n"
                              "<|turn>user\nok<turn|>\n<|turn>model\n");

  auto open = [&](int32_t batch) {
    EngineOptions o;
    o.model_path = path;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    o.max_batch_tokens = batch;
    return Engine::create(o);
  };
  auto a = open(0), small = open(4);
  if (!a.ok()) std::fprintf(stderr, "gemma4 engine: %s\n", a.status().to_string().c_str());
  CHECK(a.ok() && small.ok());
  for (const char* p : {"ab ab c", "abc abc abc abc ab ab ab xyz zyx ab c ab"}) {
    const Out x = gen(**a, p, 12), y = gen(**small, p, 12), again = gen(**a, p, 12);
    CHECK(x.finish == StreamFinish::kLength || x.finish == StreamFinish::kStop);
    CHECK(x.text == y.text && x.text == again.text);
  }
  test_basic_and_isolation(**a, "gemma4");
}

// Gemma 4 MoE (26B-A4B layout, tiny model with f32 experts): the dense FFN
// and the routed experts side by side, the merged expert gate|up split at
// load, the router input scale and the per-expert output scales. The logits
// after a 13-token prompt (longer than the sliding window of 8) and 8 greedy
// tokens match llama.cpp b13759 on the same file; chunked prefill == one
// pass; through the engine the text is deterministic and chunked == one pass.
void test_gemma4_moe(const std::filesystem::path& dir) {
  const std::string path = (dir / "tiny-gemma4-moe.gguf").string();
  CHECK(test::write_file(path, test::tiny_gemma4_gguf(31, false, false, /*moe=*/true)));
  auto mdl = load_model(path);
  if (!mdl.ok()) std::fprintf(stderr, "gemma4 moe: %s\n", mdl.status().to_string().c_str());
  CHECK(mdl.ok());
  const ModelConfig& c = (*mdl)->config;
  CHECK(c.moe.num_experts == 8 && c.moe.experts_per_token == 2 && c.moe.expert_intermediate_size == 32);
  CHECK(c.moe.dual_ffn && c.moe.normalize_topk && !c.moe.sigmoid_gating && c.layer_intermediate(1) == 96);
  CHECK((*mdl)->unmapped_tensors.empty());

  // Golden values from llama.cpp b13759 (CPU, f16 KV, one batch per step,
  // full recompute) on this file with the prompt below: the logits after the
  // prompt (top 16, sum, sum of squares) and 8 greedy tokens. The tolerance
  // is that of the dense tiny Gemma 4 against llama.cpp (the same prompt:
  // max |diff| 0.022, mean 0.0079 over the vocabulary; here 0.021 / 0.0076).
  const std::vector<TokenId> prompt = {2, 266, 267, 270, 268, 273, 274, 275, 269, 272, 270, 266, 267};
  const std::vector<TokenId> want_greedy = {47, 47, 66, 66, 66, 97, 205, 137};
  const std::vector<std::pair<TokenId, float>> want_top = {{47, 7.570081f}, {186, 6.168101f}, {199, 5.789718f}, {267, 5.696825f}, {66, 5.335709f}, {248, 5.330418f}, {27, 5.091257f}, {170, 5.032879f}, {161, 4.723597f}, {184, 4.715928f}, {177, 4.710750f}, {51, 4.554739f}, {28, 4.461844f}, {275, 4.338312f}, {254, 3.857384f}, {2, 3.805429f}};
  const double want_sum = -9.188780, want_sumsq = 1566.701741;

  ThreadPool pool(2);
  auto dev = create_device(DeviceKind::kCpu, pool);
  CHECK(dev.ok());
  auto run = [&](size_t chunk, std::vector<float>& first, std::vector<TokenId>& out) {
    auto t = Transformer::create(c, (*mdl)->weights, **dev, 64, 512);
    if (!t.ok()) std::fprintf(stderr, "gemma4 moe: %s\n", t.status().to_string().c_str());
    CHECK(t.ok());
    auto kv = KvBlockPool::create(kv_geometry_for(c, DType::kF16, 16, 64), **dev, kv_layer_shapes(c));
    CHECK(kv.ok());
    std::vector<int32_t> blocks;  // 21 positions: 2 blocks of 16
    for (int i = 0; i < 2; ++i) {
      auto blk = (*kv)->allocate();
      CHECK(blk.ok());
      blocks.push_back(*blk);
    }
    std::vector<float> logits(static_cast<size_t>(c.vocab_size));
    std::vector<int32_t> pos(prompt.size());
    for (size_t i = 0; i < pos.size(); ++i) pos[i] = static_cast<int32_t>(i);
    for (size_t b = 0; b < prompt.size(); b += chunk) {
      const size_t n = std::min(chunk, prompt.size() - b);
      CHECK((*t)->forward(std::span(prompt).subspan(b, n), std::span(pos).subspan(b, n), **kv, blocks, logits).ok());
    }
    first = logits;
    out.clear();
    for (int32_t p = static_cast<int32_t>(prompt.size()); p < static_cast<int32_t>(prompt.size()) + 8; ++p) {
      const auto next = static_cast<TokenId>(std::max_element(logits.begin(), logits.end()) - logits.begin());
      out.push_back(next);
      const TokenId tk[1] = {next};
      const int32_t ps[1] = {p};
      CHECK((*t)->forward(tk, ps, **kv, blocks, logits).ok());
    }
  };
  std::vector<float> one, chunked;
  std::vector<TokenId> greedy_one, greedy_chunked;
  run(prompt.size(), one, greedy_one);
  run(3, chunked, greedy_chunked);
  double sum = 0, sumsq = 0, worst = 0, worst_chunk = 0;
  for (size_t i = 0; i < one.size(); ++i) {
    sum += one[i];
    sumsq += static_cast<double>(one[i]) * one[i];
    worst_chunk = std::max(worst_chunk, static_cast<double>(std::fabs(one[i] - chunked[i])));
  }
  for (const auto& [id, val] : want_top) {
    worst = std::max(worst, static_cast<double>(std::fabs(one[static_cast<size_t>(id)] - val)));
  }
  // The sum over 276 logits adds up their rounding: macOS x86_64 (Rosetta) gave
  // -8.925 here, the top values within 0.027.
  if (worst >= 0.05 || std::fabs(sum - want_sum) >= 1.0 || std::fabs(sumsq - want_sumsq) >= 5e-3 * want_sumsq ||
      greedy_one != want_greedy) {
    std::fprintf(stderr, "gemma4 moe logits: worst top diff %g, sum %f (want %f), sumsq %f (want %f), greedy", worst,
                 sum, want_sum, sumsq, want_sumsq);
    for (TokenId g : greedy_one) std::fprintf(stderr, " %d", g);
    std::fprintf(stderr, "\n");
  }
  CHECK(worst < 0.05);
  CHECK(std::fabs(sum - want_sum) < 1.0);
  CHECK(std::fabs(sumsq - want_sumsq) < 5e-3 * want_sumsq);
  CHECK(greedy_one == want_greedy);
  CHECK(greedy_chunked == greedy_one && worst_chunk < 1e-4);

  // Through the engine: deterministic, chunked prefill == one pass.
  auto open = [&](int32_t batch) {
    EngineOptions o;
    o.model_path = path;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    o.max_batch_tokens = batch;
    return Engine::create(o);
  };
  auto a = open(0), small = open(4);
  if (!a.ok()) std::fprintf(stderr, "gemma4 moe engine: %s\n", a.status().to_string().c_str());
  CHECK(a.ok() && small.ok());
  for (const char* p : {"ab ab c", "abc abc abc abc ab ab ab xyz zyx ab c ab"}) {
    const Out x = gen(**a, p, 12), y = gen(**small, p, 12), again = gen(**a, p, 12);
    CHECK(x.finish == StreamFinish::kLength || x.finish == StreamFinish::kStop);
    CHECK(x.text == y.text && x.text == again.text);
  }
  test_basic_and_isolation(**a, "gemma4-moe");
}

// Gemma 4 image input: the tiny gemma4v encoder against tools/ref_gemma4v.py
// (fp64 NumPy port of llama.cpp's graph, clamps included) on fixed pixels;
// the Gemma 4 sizing rule (std::round, 48-pixel alignment for patch 16 and
// 3 x 3 pooling); a chat request with an image on the tiny Gemma 4 runs and
// repeats, with <|image> rows <image|> in the prompt.
void test_gemma4_vision(const std::filesystem::path& dir) {
  const std::string model = (dir / "tiny-gemma4-v.gguf").string();
  const std::string mmproj = (dir / "tiny-gemma4v-mmproj.gguf").string();
  CHECK(test::write_file(model, test::tiny_gemma4_gguf()));
  CHECK(test::write_file(mmproj, test::tiny_gemma4v_mmproj_gguf()));
  {
    auto vm = vision::VisionModel::load(mmproj, 2);
    if (!vm.ok()) std::fprintf(stderr, "gemma4v: %s\n", vm.status().to_string().c_str());
    CHECK(vm.ok());
    CHECK((*vm)->config().image_begin == "<|image>" && (*vm)->config().merge == 3);
    std::vector<float> px(3 * 24 * 24);
    for (size_t i = 0; i < px.size(); ++i) px[i] = (std::sin(0.05f * static_cast<float>(i)) + 1.0f) * 0.5f;
    auto seg = (*vm)->encode_pixels(px, 24, 24);
    CHECK(seg.ok() && seg->grid_w == 2 && seg->grid_h == 2 && seg->embd.size() == 4 * 64);
    const std::pair<size_t, float> kRef[] = {{0, -0.300000f}, {1, 0.092635f},  {2, -0.300000f}, {3, 0.300000f},
                                             {64, -0.300000f}, {100, 0.300000f}, {200, 0.227450f}, {255, 0.300000f}};
    const double kRefSum = 13.755842;
    double sum = 0;
    for (float v : seg->embd) sum += v;
    for (const auto& [i, want] : kRef) CHECK(std::abs(seg->embd[i] - want) < 2e-4f);
    CHECK(std::abs(sum - kRefSum) < 1e-3);
  }
  {
    // The 26B-A4B mmproj's pooled-row standardization (v.std_bias / v.std_scale).
    // Golden values from: python tools/ref_gemma4v.py <tiny_gemma4v_mmproj_gguf(37, false, true)> --tiny
    const std::string std_path = (dir / "tiny-gemma4v-std-mmproj.gguf").string();
    CHECK(test::write_file(std_path, test::tiny_gemma4v_mmproj_gguf(37, false, /*with_std=*/true)));
    auto vm = vision::VisionModel::load(std_path, 2);
    if (!vm.ok()) std::fprintf(stderr, "gemma4v std: %s\n", vm.status().to_string().c_str());
    CHECK(vm.ok());
    std::vector<float> px(3 * 24 * 24);
    for (size_t i = 0; i < px.size(); ++i) px[i] = (std::sin(0.05f * static_cast<float>(i)) + 1.0f) * 0.5f;
    auto seg = (*vm)->encode_pixels(px, 24, 24);
    CHECK(seg.ok() && seg->embd.size() == 4 * 64);
    const std::pair<size_t, float> kRef[] = {{0, -0.300000f}, {1, 0.254325f}, {2, -0.300000f}, {3, 0.300000f},
                                             {64, -0.300000f}, {100, 0.272629f}, {200, 0.300000f}, {255, 0.300000f}};
    const double kRefSum = 14.897297;
    double sum = 0;
    for (float v : seg->embd) sum += v;
    for (const auto& [i, want] : kRef) CHECK(std::abs(seg->embd[i] - want) < 2e-4f);
    CHECK(std::abs(sum - kRefSum) < 1e-3);
  }
  // llama.cpp's sizes for gemma-4 (patch 16, 3 x 3 pooling: 48-pixel steps, 70..280 tokens).
  const int64_t area = 48 * 48;
  CHECK(vision::smart_resize_size({640, 488}, 48, 70 * area, 280 * area, false).width == 624);
  CHECK(vision::smart_resize_size({640, 488}, 48, 70 * area, 280 * area, false).height == 480);

  EngineOptions o;
  o.model_path = model;
  o.mmproj_path = mmproj;
  o.backend = DeviceKind::kCpu;
  o.threads = 2;
  o.kv_tokens = 512;
  o.int8_decode_rows = 0;
  auto e = Engine::create(o);
  if (!e.ok()) std::fprintf(stderr, "gemma4 vision engine: %s\n", e.status().to_string().c_str());
  CHECK(e.ok() && (*e)->has_vision());
  std::vector<uint8_t> rgb(48 * 48 * 3);
  for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 29) % 253);
  const std::vector<uint8_t> bmp = test::bmp_bytes(48, 48, rgb);
  const std::string image(bmp.begin(), bmp.end());
  ChatMessage msg{"user", std::string(kMediaMarker) + "ab c", {image}, {}};
  auto n = (*e)->image_tokens(std::span(&image, 1));
  CHECK(n.ok() && *n == 9 * 9 + 2);  // 48 x 48 raised to the 70-token minimum: 108 x 108, 9 x 9 pooled rows
  auto sa = (*e)->generate_chat({&msg, 1}, greedy(6));
  auto sb = (*e)->generate_chat({&msg, 1}, greedy(6));
  if (!sa.ok()) std::fprintf(stderr, "gemma4 image chat: %s\n", sa.status().to_string().c_str());
  CHECK(sa.ok() && sb.ok());
  const Out a = drain(*sa), b = drain(*sb);
  CHECK(a.error.ok() && a.text == b.text);
}

// Gemma 4 larger than E4B: image rows that attend to each other.
// MediaInput::fit_chunk keeps such a segment in one chunk; on the tiny Gemma 4
// an image row's logits move with a LATER image row only when the segment is
// bidirectional, and the text after the image sees it either way; a pass that
// splits a bidirectional segment is an error. The tiny gemma4uv embedder
// against tools/ref_gemma4uv.py on fixed pixels; a chat request with an image
// runs and repeats, and the scheduler's 32-row chunks give the same text as
// one large chunk.
void test_gemma4_bidirectional_images(const std::filesystem::path& dir) {
  {
    MediaInput m;
    MediaSegment a, b;
    a.start = 3;
    a.grid_w = 2;
    a.grid_h = 2;  // rows 3..6
    a.bidirectional = true;
    b.start = 10;
    b.grid_w = 3;
    b.grid_h = 1;  // rows 10..12, causal
    m.segments = {a, b};
    CHECK(m.fit_chunk(0, 2) == 2);   // before the image
    CHECK(m.fit_chunk(0, 5) == 3);   // stops before it
    CHECK(m.fit_chunk(3, 2) == 4);   // runs to its end
    CHECK(m.fit_chunk(3, 8) == 8);   // holds it whole
    CHECK(m.fit_chunk(7, 4) == 4);   // past it; the causal one splits freely
    CHECK(m.fit_chunk(0, 7) == 7);
  }
  const std::string model = (dir / "tiny-gemma4-bi.gguf").string();
  CHECK(test::write_file(model, test::tiny_gemma4_gguf()));
  {
    auto mdl = load_model(model);
    CHECK(mdl.ok());
    const ModelConfig& mc = (*mdl)->config;
    ThreadPool pool(2);
    auto dev = create_device(DeviceKind::kCpu, pool);
    CHECK(dev.ok());
    auto t = Transformer::create(mc, (*mdl)->weights, **dev, 64, 512);
    CHECK(t.ok());
    KernelPlan base = KernelPlan::defaults();
    base.int8_decode_max_rows = 0;
    (*t)->set_kernel_base(base);
    auto kv = KvBlockPool::create(kv_geometry_for(mc, DType::kF16, 16, 64), **dev, kv_layer_shapes(mc));
    CHECK(kv.ok());
    const int64_t V = mc.vocab_size;
    const TokenId pad = (*mdl)->tokenizer->find_token("<|image|>");
    CHECK(pad != kNoToken);
    // BOS, 6 image rows (positions 1..6), 3 text tokens.
    std::vector<TokenId> toks = {2, pad, pad, pad, pad, pad, pad, 10, 11, 12};
    const auto n = static_cast<int32_t>(toks.size());
    auto image = [&](bool bidi, float last_row_scale) {
      auto m = std::make_shared<MediaInput>();
      m->width = mc.input_embedding_width();
      MediaSegment s;
      s.start = 1;
      s.grid_w = 3;
      s.grid_h = 2;
      s.bidirectional = bidi;
      s.embd.resize(static_cast<size_t>(6 * m->width));
      for (size_t i = 0; i < s.embd.size(); ++i) s.embd[i] = 0.5f * std::sin(0.13f * static_cast<float>(i));
      for (int64_t i = 5 * m->width; i < 6 * m->width; ++i) s.embd[static_cast<size_t>(i)] *= last_row_scale;
      m->segments.push_back(std::move(s));
      return m;
    };
    // Logits of every row, in one pass.
    auto forward = [&](const MediaInput& m) {
      KvBlockTable table(**kv);
      CHECK(table.reserve(n).ok());
      std::vector<float> logits(static_cast<size_t>(n * V));
      SeqBatch sb{toks, 0, table.block_table(), true, n};
      sb.media = &m;
      CHECK((*t)->forward_batch({&sb, 1}, **kv, logits).ok());
      return logits;
    };
    auto diff = [&](const std::vector<float>& a, const std::vector<float>& b, int32_t row) {
      float d = 0;
      for (int64_t v = 0; v < V; ++v) d = std::max(d, std::abs(a[static_cast<size_t>(row * V + v)] - b[static_cast<size_t>(row * V + v)]));
      return d;
    };
    const auto causal = forward(*image(false, 1.0f)), causal2 = forward(*image(false, -2.0f));
    const auto bidi = forward(*image(true, 1.0f)), bidi2 = forward(*image(true, -2.0f));
    CHECK(diff(causal, causal2, 1) == 0.0f && diff(causal, causal2, 5) == 0.0f);  // rows before the changed one
    CHECK(diff(bidi, bidi2, 1) > 1e-3f && diff(bidi, bidi2, 5) > 1e-3f);          // they see it
    CHECK(diff(causal, causal2, 9) > 1e-3f && diff(bidi, bidi2, 9) > 1e-3f);      // the text after sees it
    CHECK(diff(causal, bidi, 0) == 0.0f && diff(causal, bidi, 1) > 1e-3f);        // BOS: unchanged
    // Logits after the image: one pass == the image whole, then the text.
    {
      const auto m = image(true, 1.0f);
      KvBlockTable table(**kv);
      CHECK(table.reserve(n).ok());
      std::vector<float> last(static_cast<size_t>(V));
      SeqBatch a{std::span(toks).subspan(0, 7), 0, table.block_table(), false, 1};
      a.media = m.get();
      CHECK((*t)->forward_batch({&a, 1}, **kv, {}).ok());
      SeqBatch b{std::span(toks).subspan(7), 7, table.block_table(), true, 1};
      b.media = m.get();
      CHECK((*t)->forward_batch({&b, 1}, **kv, last).ok());
      float d = 0;
      for (int64_t v = 0; v < V; ++v) d = std::max(d, std::abs(last[static_cast<size_t>(v)] - bidi[static_cast<size_t>((n - 1) * V + v)]));
      CHECK(d < 1e-3f);
      // A pass that ends inside the bidirectional image is refused.
      KvBlockTable t2(**kv);
      CHECK(t2.reserve(n).ok());
      SeqBatch split{std::span(toks).subspan(0, 4), 0, t2.block_table(), false, 1};
      split.media = m.get();
      const Status st = (*t)->forward_batch({&split, 1}, **kv, {});
      CHECK(!st.ok() && st.code() == StatusCode::kInvalidArgument);
    }
  }
  const std::string mmproj = (dir / "tiny-gemma4uv-mmproj.gguf").string();
  CHECK(test::write_file(mmproj, test::tiny_gemma4uv_mmproj_gguf()));
  {
    auto vm = vision::VisionModel::load(mmproj, 2);
    if (!vm.ok()) std::fprintf(stderr, "gemma4uv: %s\n", vm.status().to_string().c_str());
    CHECK(vm.ok());
    const vision::VisionConfig& vc = (*vm)->config();
    CHECK(vc.projector == "gemma4uv" && vc.patch_size == 12 && vc.merge == 1 && vc.bidirectional);
    CHECK(vc.image_begin == "<|image>" && vc.output_width() == 64);
    std::vector<float> px(3 * 24 * 24);
    for (size_t i = 0; i < px.size(); ++i) px[i] = (std::sin(0.05f * static_cast<float>(i)) + 1.0f) * 0.5f;
    auto seg = (*vm)->encode_pixels(px, 24, 24);
    CHECK(seg.ok() && seg->grid_w == 2 && seg->grid_h == 2 && seg->embd.size() == 4 * 64 && seg->bidirectional);
    const std::pair<size_t, float> kRef[] = {{0, 1.126479f},  {1, 0.229825f},   {2, 0.797209f},    {3, 0.585352f},
                                             {64, 0.918696f}, {100, 1.020474f}, {200, -0.882630f}, {255, -0.223853f}};
    const double kRefSum = 20.098165;
    double sum = 0;
    for (float v : seg->embd) sum += v;
    for (const auto& [i, want] : kRef) {
      if (std::abs(seg->embd[i] - want) >= 2e-4f) std::fprintf(stderr, "gemma4uv row value %zu: %f, want %f\n", i, seg->embd[i], want);
      CHECK(std::abs(seg->embd[i] - want) < 2e-4f);
    }
    CHECK(std::abs(sum - kRefSum) < 1e-3);
  }
  EngineOptions o;
  o.model_path = model;
  o.mmproj_path = mmproj;
  o.backend = DeviceKind::kCpu;
  o.threads = 2;
  o.kv_tokens = 512;
  o.int8_decode_rows = 0;
  auto e = Engine::create(o);
  if (!e.ok()) std::fprintf(stderr, "gemma4uv engine: %s\n", e.status().to_string().c_str());
  CHECK(e.ok() && (*e)->has_vision() && !(*e)->has_audio());
  std::vector<uint8_t> rgb(48 * 48 * 3);
  for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 31) % 251);
  const std::vector<uint8_t> bmp = test::bmp_bytes(48, 48, rgb);
  const std::string img(bmp.begin(), bmp.end());
  ChatMessage msg{"user", std::string(kMediaMarker) + "ab c", {img}, {}};
  auto nt = (*e)->image_tokens(std::span(&img, 1));
  CHECK(nt.ok() && *nt == 9 * 9 + 2);  // 48 x 48 raised to the 70-token minimum: 108 x 108, 9 x 9 rows
  auto sa = (*e)->generate_chat({&msg, 1}, greedy(6));
  auto sb = (*e)->generate_chat({&msg, 1}, greedy(6));
  if (!sa.ok()) std::fprintf(stderr, "gemma4uv image chat: %s\n", sa.status().to_string().c_str());
  CHECK(sa.ok() && sb.ok());
  const Out a = drain(*sa), b = drain(*sb);
  if (!a.error.ok()) std::fprintf(stderr, "gemma4uv image chat: %s\n", a.error.to_string().c_str());
  CHECK(a.error.ok() && a.text == b.text);
  // One chunk for the whole prompt: the same text.
  EngineOptions big = o;
  big.scheduler.max_prefill_chunk = 256;
  big.scheduler.prefill_token_budget = 256;
  auto e2 = Engine::create(big);
  CHECK(e2.ok());
  auto sc = (*e2)->generate_chat({&msg, 1}, greedy(6));
  CHECK(sc.ok());
  const Out c = drain(*sc);
  CHECK(c.error.ok() && c.text == a.text);
}

// Gemma 4 audio input: the tiny gemma4a encoder against tools/ref_gemma4a.py
// (fp64 NumPy port of llama.cpp's graph, clamps included) on fixed samples;
// a chat request with audio on the tiny Gemma 4 runs and repeats, with
// <|audio> rows <audio|> in the prompt; bad marker counts and audio on an
// mmproj without an audio encoder are errors; input_audio content parts.
std::string wav16(const std::vector<float>& s) {
  auto u32 = [](std::string& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(static_cast<char>(v >> (8 * i))); };
  auto u16 = [](std::string& b, uint16_t v) { b.push_back(static_cast<char>(v)); b.push_back(static_cast<char>(v >> 8)); };
  std::string b = "RIFF";
  u32(b, static_cast<uint32_t>(36 + 2 * s.size()));
  b += "WAVEfmt ";
  u32(b, 16);
  u16(b, 1);
  u16(b, 1);
  u32(b, 16000);
  u32(b, 32000);
  u16(b, 2);
  u16(b, 16);
  b += "data";
  u32(b, static_cast<uint32_t>(2 * s.size()));
  for (float v : s) u16(b, static_cast<uint16_t>(static_cast<int16_t>(std::lround(std::clamp(v, -1.0f, 1.0f) * 32767.0f))));
  return b;
}

void test_gemma4_audio(const std::filesystem::path& dir) {
  const std::string model = (dir / "tiny-gemma4-a.gguf").string();
  const std::string mmproj = (dir / "tiny-gemma4av-mmproj.gguf").string();
  CHECK(test::write_file(model, test::tiny_gemma4_gguf(31, false, true)));
  CHECK(test::write_file(mmproj, test::tiny_gemma4v_mmproj_gguf(37, true)));
  std::vector<float> s(4800);
  for (size_t i = 0; i < s.size(); ++i) {
    s[i] = 0.3f * std::sin(0.07f * static_cast<float>(i)) + 0.1f * std::sin(0.011f * static_cast<float>(i * i % 977));
  }
  {
    auto am = audio::Gemma4AudioEncoder::load(mmproj, 2);
    if (!am.ok()) std::fprintf(stderr, "gemma4a: %s\n", am.status().to_string().c_str());
    CHECK(am.ok() && *am != nullptr);
    CHECK((*am)->config().audio_begin == "<|audio>" && (*am)->config().proj_dim == 64);
    CHECK((*am)->rows_for(4800) == 8);  // 29 frames -> 15 -> 8
    auto seg = (*am)->encode(s);
    CHECK(seg.ok() && seg->rows() == 8 && seg->grid_h == 1 && seg->embd.size() == 8 * 64);
    const std::pair<size_t, float> kRef[] = {{0, -0.138006f},  {1, 1.127753f},  {7, -0.876322f},  {64, 0.326037f},
                                             {100, -0.040121f}, {200, 0.650551f}, {300, -0.694971f}, {511, 0.267740f}};
    const double kRefSum = -73.690873;
    double sum = 0;
    for (float v : seg->embd) sum += v;
    for (const auto& [i, want] : kRef) CHECK(std::abs(seg->embd[i] - want) < 2e-4f);
    CHECK(std::abs(sum - kRefSum) < 2e-3);
    // An mmproj without an audio encoder gives none (not an error).
    const std::string vonly = (dir / "tiny-gemma4v-only.gguf").string();
    CHECK(test::write_file(vonly, test::tiny_gemma4v_mmproj_gguf()));
    auto none = audio::Gemma4AudioEncoder::load(vonly, 2);
    CHECK(none.ok() && *none == nullptr);
  }
  EngineOptions o;
  o.model_path = model;
  o.mmproj_path = mmproj;
  o.backend = DeviceKind::kCpu;
  o.threads = 2;
  o.kv_tokens = 512;
  o.int8_decode_rows = 0;
  auto e = Engine::create(o);
  if (!e.ok()) std::fprintf(stderr, "gemma4 audio engine: %s\n", e.status().to_string().c_str());
  CHECK(e.ok() && (*e)->has_audio() && (*e)->has_vision());
  const std::string clip = wav16(s);
  auto n = (*e)->audio_tokens(std::span(&clip, 1));
  CHECK(n.ok() && *n == 8 + 2);
  ChatMessage msg{"user", std::string(kAudioMarker) + "ab c", {}, {clip}};
  auto sa = (*e)->generate_chat({&msg, 1}, greedy(6));
  auto sb = (*e)->generate_chat({&msg, 1}, greedy(6));
  if (!sa.ok()) std::fprintf(stderr, "gemma4 audio chat: %s\n", sa.status().to_string().c_str());
  CHECK(sa.ok() && sb.ok());
  const Out a = drain(*sa), b = drain(*sb);
  CHECK(a.error.ok() && a.text == b.text);
  auto tm = (*e)->tokenize_with_media(std::string(kAudioMarker) + "x", {}, std::span(&clip, 1));
  CHECK(tm.ok() && tm->second->segments.size() == 1 && tm->second->segments[0].rows() == 8);
  ChatMessage two{"user", std::string(kAudioMarker) + std::string(kAudioMarker) + "x", {}, {clip}};
  auto mismatch = (*e)->generate_chat({&two, 1}, greedy(4));
  CHECK(!mismatch.ok() && mismatch.status().code() == StatusCode::kInvalidArgument);
  ChatMessage junk{"user", std::string(kAudioMarker) + "x", {}, {std::string("not a wav file")}};
  CHECK(!(*e)->generate_chat({&junk, 1}, greedy(4)).ok());
  {
    // The vision-only mmproj takes images but no audio.
    EngineOptions ov = o;
    ov.mmproj_path = (dir / "tiny-gemma4v-only.gguf").string();
    auto ev = Engine::create(ov);
    CHECK(ev.ok() && (*ev)->has_vision() && !(*ev)->has_audio());
    auto refused = (*ev)->generate_chat({&msg, 1}, greedy(4));
    CHECK(!refused.ok() && refused.status().code() == StatusCode::kUnsupported);
  }
  // OpenAI input_audio parts become kAudioMarker plus the decoded bytes.
  auto body = json::parse(R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}},{"type":"text","text":"hi"}]}]})");
  CHECK(body.ok());
  auto req = api::parse_chat_request(*body, 16);
  CHECK(req.ok() && req->messages.size() == 1 && req->messages[0].audio.size() == 1 &&
        req->messages[0].audio[0] == "RIFF" && req->messages[0].content == std::string(kAudioMarker) + "hi");
  auto mp3 = json::parse(R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"mp3"}}]}]})");
  CHECK(mp3.ok() && !api::parse_chat_request(*mp3, 16).ok());
}

// EmbeddingGemma-2 (tiny gemma-embedding2): per-layer KV head counts (2 on
// the sliding layers, 1 on the global ones) in the config and the KV pool,
// `output` as the projection head (48 values), unit-norm embeddings that
// repeat and differ between texts.
void test_embedding_gemma2(const std::filesystem::path& dir) {
  const std::string path = (dir / "tiny-embgemma2.gguf").string();
  CHECK(test::write_file(path, test::tiny_gemma4_gguf(31, true)));
  auto mdl = load_model(path);
  if (!mdl.ok()) std::fprintf(stderr, "gemma-embedding2: %s\n", mdl.status().to_string().c_str());
  CHECK(mdl.ok());
  const ModelConfig& c = (*mdl)->config;
  CHECK(c.is_embedding() && !c.causal_attention && c.embedding_dim() == 48 && c.per_layer_input_no_table);
  CHECK(c.layer_num_kv_heads(0) == 2 && c.layer_num_kv_heads(1) == 1 && c.num_kv_heads == 2 && c.kv_shared_from == 0);
  CHECK(c.sliding_window == 8 / 2 + 1);
  const std::vector<KvLayerShape> shapes = kv_layer_shapes(c);
  CHECK(shapes.size() == 4 && shapes[0].kv_heads == 2 && shapes[0].head_dim == 16 && shapes[1].kv_heads == 1 &&
        shapes[1].head_dim == 32);
  auto open = [&](int32_t batch) {
    EngineOptions o;
    o.model_path = path;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    o.max_batch_tokens = batch;
    return Engine::create(o);
  };
  auto e = open(0);
  if (!e.ok()) std::fprintf(stderr, "gemma-embedding2 engine: %s\n", e.status().to_string().c_str());
  CHECK(e.ok());
  const std::vector<std::string> in = {"ab ab c", "xyz zyx abc abc abc ab c x y z"};
  auto r = (*e)->embed(in);
  auto again = (*e)->embed(in);
  CHECK(r.ok() && again.ok() && r->embeddings.size() == 2 && r->embeddings[0].size() == 48);
  double n0 = 0, dot = 0;
  for (size_t i = 0; i < 48; ++i) {
    n0 += r->embeddings[0][i] * r->embeddings[0][i];
    dot += r->embeddings[0][i] * r->embeddings[1][i];
  }
  CHECK(std::abs(n0 - 1.0) < 1e-4 && std::abs(dot) < 0.999);
  CHECK(r->embeddings == again->embeddings);
}

// DeepSeek-V2/V3 (multi-head latent attention, dense lead layers, shared
// experts; V3: sigmoid routing with a selection bias): the tiny model runs on
// the CPU, the legacy attn_kv_b layout gives the same text as attn_k_b /
// attn_v_b holding the same values, and graph devices refuse it (MLA runs on
// DynaLM's CPU kernels only).
void test_deepseek(const std::filesystem::path& dir) {
  auto write = [&](const char* name, bool sigmoid, bool split) {
    test::TinyDeepSeekSpec spec;
    spec.sigmoid = sigmoid;
    spec.split_kv_b = split;
    const std::string path = (dir / name).string();
    CHECK(test::write_file(path, test::tiny_deepseek_gguf(spec)));
    return path;
  };
  const std::string v3 = write("tiny-ds-v3.gguf", true, false), v3_split = write("tiny-ds-v3-split.gguf", true, true),
                    v2 = write("tiny-ds-v2.gguf", false, false);
  auto open = [&](const std::string& path, DeviceKind dev) {
    EngineOptions o;
    o.model_path = path;
    o.backend = dev;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    return Engine::create(o);
  };
  auto a = open(v3, DeviceKind::kCpu), b = open(v3_split, DeviceKind::kCpu), c = open(v2, DeviceKind::kCpu);
  for (auto* e : {&a, &b, &c}) {
    if (!e->ok()) std::fprintf(stderr, "deepseek: %s\n", e->status().to_string().c_str());
    CHECK(e->ok());
  }
  for (const char* p : {"alpha beta", "the quick brown fox jumps over"}) {
    const Out x = gen(**a, p, 16), y = gen(**b, p, 16), z = gen(**c, p, 16);
    CHECK(x.finish == StreamFinish::kLength && x.text == y.text);
    CHECK(z.finish == StreamFinish::kLength && z.text != x.text);  // softmax routing: another model
  }
  if (ggml_cpu_usable()) {
    auto g = open(v3, DeviceKind::kGgmlCpu);
    CHECK(!g.ok() && g.status().code() == StatusCode::kUnsupported);
  }
}

// Recurrent (DeltaNet) models reuse a cached prefix through checkpoints of
// their state: a second chat turn (the first turn's prompt and reply, then
// more) reuses the first turn's tokens and gives the same text as an engine
// without the prefix cache; so do a prompt that shares only the first one's
// prompt (the checkpoint taken inside its prompt pass), the same with prompts
// prefilled in chunks of 16, and a prompt repeated while another runs.
void test_recurrent_prefix_reuse(const std::string& path, const char* name) {
  auto open = [&](bool cache, int32_t batch = 0) {
    EngineOptions o;
    o.model_path = path;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    o.max_batch_tokens = batch;
    o.scheduler.enable_prefix_cache = cache;
    return Engine::create(o);
  };
  auto cached = open(true), fresh = open(false);
  CHECK(cached.ok() && fresh.ok());
  if (!cached.ok() || !fresh.ok()) return;
  const std::string turn1 = kPrompts[3] + " " + kPrompts[0];
  const Out a1 = gen(**cached, turn1, 24), b1 = gen(**fresh, turn1, 24);
  CHECK(a1.text == b1.text);
  const std::string turn2 = turn1 + a1.text + " " + kPrompts[1];
  const Out a2 = gen(**cached, turn2, 16), b2 = gen(**fresh, turn2, 16);
  const uint64_t hit = (*cached)->stats().prefix.hit_tokens;
  if (a2.text != b2.text || hit == 0) {
    std::fprintf(stderr, "%s prefix reuse: %llu tokens reused, text %s\n", name, static_cast<unsigned long long>(hit),
                 a2.text == b2.text ? "same" : "differs");
  }
  CHECK(hit > 0);
  CHECK(a2.text == b2.text && a2.finish == StreamFinish::kLength);
  CHECK((*fresh)->stats().prefix.hit_tokens == 0);
  // The same prompt twice at once, and once more after: all equal.
  auto s1 = (*cached)->generate_text(turn2, false, greedy(16));
  auto s2 = (*cached)->generate_text(turn2, false, greedy(16));
  CHECK(s1.ok() && s2.ok());
  if (s1.ok() && s2.ok()) {
    const Out x = drain(*s1), y = drain(*s2);
    CHECK(x.text == b2.text && y.text == b2.text);
  }
  CHECK(gen(**cached, turn2, 16).text == b2.text);
  for (int32_t batch : {0, 16}) {
    auto c = open(true, batch);
    CHECK(c.ok());
    if (!c.ok()) continue;
    const std::string other = turn1 + " " + kPrompts[2];
    CHECK(gen(**c, turn1, 8).text == gen(**fresh, turn1, 8).text);
    const uint64_t before = (*c)->stats().prefix.hit_tokens;
    CHECK(gen(**c, other, 16).text == gen(**fresh, other, 16).text);
    CHECK((*c)->stats().prefix.hit_tokens > before);
  }
}

// Qwen3-Next (Gated DeltaNet + gated attention + MoE): the tiny model runs on
// the CPU; ssm_in and attn_qkv + attn_gate holding the same values give the
// same text; a prompt prefilled in small chunks (the recurrent state carried
// across steps) gives the same text as one pass; a second request on the same
// engine (state started again) repeats the first; graph devices refuse it.
void test_qwen3next(const std::filesystem::path& dir) {
  auto write = [&](const char* name, bool split) {
    test::TinyQwen3NextSpec spec;
    spec.split_qkv = split;
    const std::string path = (dir / name).string();
    CHECK(test::write_file(path, test::tiny_qwen3next_gguf(spec)));
    return path;
  };
  const std::string legacy = write("tiny-q3n.gguf", false), split = write("tiny-q3n-split.gguf", true);
  auto open = [&](const std::string& path, DeviceKind dev, int32_t batch) {
    EngineOptions o;
    o.model_path = path;
    o.backend = dev;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    o.max_batch_tokens = batch;
    return Engine::create(o);
  };
  auto a = open(legacy, DeviceKind::kCpu, 0), b = open(split, DeviceKind::kCpu, 0);
  auto small = open(legacy, DeviceKind::kCpu, 16);
  for (auto* e : {&a, &b, &small}) {
    if (!e->ok()) std::fprintf(stderr, "qwen3next: %s\n", e->status().to_string().c_str());
    CHECK(e->ok());
  }
  const std::string long_prompt = kPrompts[3] + " " + kPrompts[0];
  for (const std::string& p : {std::string("alpha beta"), long_prompt}) {
    const Out x = gen(**a, p, 16), y = gen(**b, p, 16), z = gen(**small, p, 16), again = gen(**a, p, 16);
    CHECK(x.finish == StreamFinish::kLength && x.text == y.text);
    CHECK(z.text == x.text);
    CHECK(again.text == x.text);
  }
  // Concurrent requests (each with its own recurrent state) == alone, and more
  // requests than recurrent states (the rest wait for a free one).
  test_basic_and_isolation(**a, "qwen3next");
  test_recurrent_prefix_reuse(legacy, "qwen3next");
  std::vector<std::shared_ptr<RequestStream>> streams;
  for (int i = 0; i < 11; ++i) {
    auto st = (*a)->generate_text("request " + std::to_string(i % 3), false, greedy(8));
    CHECK(st.ok());
    streams.push_back(*st);
  }
  std::vector<std::string> texts;
  for (auto& st : streams) {
    const Out o = drain(st);
    CHECK(o.finish == StreamFinish::kLength);
    texts.push_back(o.text);
  }
  for (size_t i = 3; i < texts.size(); ++i) CHECK(texts[i] == texts[i % 3]);
  if (ggml_cpu_usable()) {
    auto g = open(legacy, DeviceKind::kGgmlCpu, 0);
    CHECK(!g.ok() && g.status().code() == StatusCode::kUnsupported);
  }
}

// qwen4exp (hyper-connections + the qwen4exp DeltaNet + gated attention +
// MoE), stage 1 (no PLE, dense attention): the loader reads the metadata,
// skips the multi-token prediction layer and caps the context; the logits of
// the tiny model (f32 weights) match tools/ref_qwen4exp.py, an independent
// NumPy port of llama.cpp's qwen4exp graph, and so do 8 greedy tokens;
// chunked prefill == one pass; the separate projections == the merged ones;
// through the engine (Q8_0): the text is
// deterministic, chunked == one pass, merged == split; graph devices refuse it.
void test_qwen4exp(const std::filesystem::path& dir) {
  auto write = [&](const char* name, bool split, bool f32, bool ple) {
    test::TinyQwen4ExpSpec spec;
    spec.split = split;
    spec.f32_weights = f32;
    spec.ple = ple;
    const std::string path = (dir / name).string();
    CHECK(test::write_file(path, test::tiny_qwen4exp_gguf(spec)));
    return path;
  };
  const std::string f32 = write("tiny-q4x-f32.gguf", false, true, false),
                    f32_split = write("tiny-q4x-f32-split.gguf", true, true, false),
                    q8 = write("tiny-q4x.gguf", false, false, false), q8_split = write("tiny-q4x-split.gguf", true, false, false);

  auto model = load_model(f32);
  if (!model.ok()) std::fprintf(stderr, "qwen4exp: %s\n", model.status().to_string().c_str());
  CHECK(model.ok());
  const ModelConfig& c = (*model)->config;
  CHECK(c.num_layers == 4 && c.nextn_layers == 1 && c.hyper.streams == 4 && c.hyper.low_rank == 32);
  CHECK(c.delta_net.tiled_heads && c.delta_net.ba_concat && c.delta_net.gate_sigmoid);
  CHECK(c.delta_net.recurrent == std::vector<bool>({true, true, true, false}) && c.kv_layers() == 1);
  CHECK(c.context_length == 4096 && !c.ple.enabled() && c.rope.dim == 8 && c.rope.style == RopeStyle::kHalfSplit);
  CHECK(c.qsa.kpool == 4 && c.qsa.top_k == 8 && c.qsa.heads == 2 && c.qsa.head_dim == 32 && c.qsa.top_blocks() == 2);
  CHECK(c.qsa.on(3) && !c.qsa.on(0) && !c.qsa.on(4));
  const auto& unmapped = (*model)->unmapped_tensors;
  auto has = [&](const char* n) { return std::find(unmapped.begin(), unmapped.end(), n) != unmapped.end(); };
  CHECK(has("blk.4.attn_q.weight") && has("blk.4.nextn.eh_proj.weight") && !has("blk.3.indexer.q_proj.weight"));

  // Golden values from: python tools/ref_qwen4exp.py tiny-q4x-f32.gguf
  //   --tokens 72 101 108 108 111 32 119 111 114 108 100 --steps 8
  const std::vector<TokenId> prompt = {72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100};
  const std::vector<TokenId> want_greedy = {130, 192, 16, 200, 239, 143, 156, 142};
  const std::vector<std::pair<TokenId, float>> want_top = {
      {130, 1.545880f}, {110, 1.025684f}, {58, 1.006834f},  {96, 0.997902f},  {101, 0.988961f}, {183, 0.929310f},
      {32, 0.887202f},  {57, 0.864877f},  {65, 0.843946f},  {222, 0.833154f}, {219, 0.746288f}, {15, 0.730674f},
      {188, 0.724004f}, {106, 0.723763f}, {119, 0.715624f}, {5, 0.708679f},   {177, 0.674125f}, {74, 0.671465f},
      {3, 0.669309f},   {200, 0.667868f}, {226, 0.660409f}, {27, 0.656199f},  {46, 0.649491f},  {252, 0.644509f},
      {208, 0.639905f}, {72, 0.622544f},  {185, 0.620195f}, {103, 0.608295f}, {156, 0.604657f}, {14, 0.573545f},
      {34, 0.546687f},  {187, 0.511543f}};
  const double want_sum = 1.712908, want_sumsq = 55.683421;

  ThreadPool pool(2);
  auto dev = create_device(DeviceKind::kCpu, pool);
  CHECK(dev.ok());
  // Prefill in chunks of `chunk` tokens, then 8 greedy steps; the logits after the prompt.
  auto run = [&](const std::string& path, size_t chunk, std::vector<float>& first, std::vector<TokenId>& out) {
    auto mdl = load_model(path);
    CHECK(mdl.ok());
    const ModelConfig& mc = (*mdl)->config;
    auto t = Transformer::create(mc, (*mdl)->weights, **dev, 64, 512);
    CHECK(t.ok());
    auto kv = KvBlockPool::create(kv_geometry_for(mc, DType::kF16, 16, 64), **dev);
    CHECK(kv.ok());
    std::vector<int32_t> blocks;  // 19 positions: 2 blocks of 16
    for (int i = 0; i < 2; ++i) {
      auto blk = (*kv)->allocate();
      CHECK(blk.ok());
      blocks.push_back(*blk);
    }
    std::vector<float> logits(static_cast<size_t>(mc.vocab_size));
    std::vector<int32_t> pos(prompt.size());
    for (size_t i = 0; i < pos.size(); ++i) pos[i] = static_cast<int32_t>(i);
    for (size_t b = 0; b < prompt.size(); b += chunk) {
      const size_t n = std::min(chunk, prompt.size() - b);
      CHECK((*t)->forward(std::span(prompt).subspan(b, n), std::span(pos).subspan(b, n), **kv, blocks, logits).ok());
    }
    first = logits;
    out.clear();
    for (int32_t p = static_cast<int32_t>(prompt.size()); p < static_cast<int32_t>(prompt.size()) + 8; ++p) {
      const auto next = static_cast<TokenId>(std::max_element(logits.begin(), logits.end()) - logits.begin());
      out.push_back(next);
      const TokenId tk[1] = {next};
      const int32_t ps[1] = {p};
      CHECK((*t)->forward(tk, ps, **kv, blocks, logits).ok());
    }
  };
  std::vector<float> one, chunked, split_logits;
  std::vector<TokenId> greedy_one, greedy_chunked, greedy_split;
  run(f32, prompt.size(), one, greedy_one);
  run(f32, 3, chunked, greedy_chunked);
  run(f32_split, prompt.size(), split_logits, greedy_split);
  double sum = 0, sumsq = 0, worst = 0;
  for (float v : one) {
    sum += v;
    sumsq += static_cast<double>(v) * v;
  }
  for (const auto& [id, val] : want_top) {
    worst = std::max(worst, static_cast<double>(std::fabs(one[static_cast<size_t>(id)] - val)));
  }
  if (worst > 1e-3 || std::fabs(sum - want_sum) > 5e-3 || std::fabs(sumsq - want_sumsq) > 5e-3 * want_sumsq) {
    std::fprintf(stderr, "qwen4exp vs reference: worst top-32 diff %g, sum %f (want %f), sumsq %f (want %f)\n", worst,
                 sum, want_sum, sumsq, want_sumsq);
  }
  CHECK(worst <= 1e-3);
  CHECK(std::fabs(sum - want_sum) <= 5e-3 && std::fabs(sumsq - want_sumsq) <= 5e-3 * want_sumsq);
  CHECK(greedy_one == want_greedy && greedy_chunked == want_greedy && greedy_split == want_greedy);
  for (size_t i = 0; i < one.size(); ++i) {
    CHECK(std::fabs(one[i] - chunked[i]) <= 1e-4f && std::fabs(one[i] - split_logits[i]) <= 1e-4f);
  }

  {
    auto t = Transformer::create(c, (*model)->weights, **dev, 16, 512);
    CHECK(t.ok());
    const Status cap = (*t)->set_capture_layers({1});
    CHECK(cap.code() == StatusCode::kUnsupported);  // EAGLE-3 reads one residual stream
  }

  auto open = [&](const std::string& path, DeviceKind d, int32_t batch) {
    EngineOptions o;
    o.model_path = path;
    o.backend = d;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    o.max_batch_tokens = batch;
    return Engine::create(o);
  };
  auto a = open(q8, DeviceKind::kCpu, 0), b = open(q8_split, DeviceKind::kCpu, 0), small = open(q8, DeviceKind::kCpu, 16);
  for (auto* e : {&a, &b, &small}) {
    if (!e->ok()) std::fprintf(stderr, "qwen4exp: %s\n", e->status().to_string().c_str());
    CHECK(e->ok());
  }
  const std::string long_prompt = kPrompts[3] + " " + kPrompts[0];
  for (const std::string& p : {std::string("alpha beta"), long_prompt}) {
    const Out x = gen(**a, p, 16), y = gen(**b, p, 16), z = gen(**small, p, 16), again = gen(**a, p, 16);
    CHECK(x.finish == StreamFinish::kLength && x.text == y.text);
    CHECK(z.text == x.text);
    CHECK(again.text == x.text);
  }
  test_basic_and_isolation(**a, "qwen4exp");
  test_recurrent_prefix_reuse(q8, "qwen4exp");
  if (ggml_cpu_usable()) {
    auto g = open(q8, DeviceKind::kGgmlCpu, 0);
    CHECK(!g.ok() && g.status().code() == StatusCode::kUnsupported);
  }
}

// LFM3 (short convolutions + gated, partly sliding-window attention): the
// tiny model's logits after a 65-token prompt (past the window of 8 and the
// convolution's 4 taps) and 8 greedy tokens (decoded one by one: the kept
// convolution inputs carried across steps; f32 KV) match tools/ref_lfm3.py (fp64); a
// chunked prefill equals one pass; through the engine (Q8_0): deterministic,
// chunked == one pass, concurrent == alone, prefix reuse through state
// checkpoints; graph devices refuse it.
void test_lfm3(const std::filesystem::path& dir) {
  const std::string path = (dir / "tiny-lfm3.gguf").string();
  CHECK(test::write_file(path, test::tiny_lfm3_gguf(11, /*f32_weights=*/true)));
  // Golden values from: python tools/ref_lfm3.py tiny-lfm3.gguf --steps 8
  //   --tokens (the bytes of the text below)
  const std::string text = "Short convolutions carry state; a sliding window of eight tokens.";
  const std::vector<TokenId> prompt(text.begin(), text.end());
  const std::vector<TokenId> want_greedy = {46, 46, 175, 175, 133, 44, 231, 224};
  const std::pair<TokenId, float> want_top[] = {
      {46, 27.764938f}, {109, 21.704510f}, {91, 19.427254f}, {2, 14.948374f}, {51, 14.532809f}, {16, 14.397667f},
      {119, 14.340623f}, {158, 13.193670f}, {20, 12.373066f}, {137, 12.029943f}, {41, 11.896234f}, {125, 11.833606f},
      {199, 11.003856f}, {80, 10.855869f}, {156, 10.585480f}, {251, 10.468306f}, {50, 10.362693f}, {116, 10.205091f},
      {211, 9.844095f}, {25, 9.250371f}, {180, 9.187497f}, {216, 8.682760f}, {36, 8.607900f}, {252, 8.553132f},
      {138, 8.464026f}, {134, 8.237284f}, {257, 8.077929f}, {117, 7.763212f}, {113, 7.666531f}, {219, 7.579204f},
      {212, 7.489488f}, {231, 7.471932f}};
  const double want_sum = 41.135446, want_sumsq = 11329.850713;
  CHECK(prompt.size() == 65);

  ThreadPool pool(2);
  auto dev = create_device(DeviceKind::kCpu, pool);
  CHECK(dev.ok());
  auto mdl = load_model(path);
  CHECK(mdl.ok());
  if (!mdl.ok()) {
    std::fprintf(stderr, "lfm3: %s\n", mdl.status().to_string().c_str());
    return;
  }
  const ModelConfig& mc = (*mdl)->config;
  auto run = [&](size_t chunk, std::vector<float>& first, std::vector<TokenId>& out) {
    auto t = Transformer::create(mc, (*mdl)->weights, **dev, 128, 512);
    CHECK(t.ok());
    auto kv = KvBlockPool::create(kv_geometry_for(mc, DType::kF32, 16, 128), **dev);
    CHECK(kv.ok());
    std::vector<int32_t> blocks;  // 73 positions: 5 blocks of 16
    for (int i = 0; i < 5; ++i) {
      auto blk = (*kv)->allocate();
      CHECK(blk.ok());
      blocks.push_back(*blk);
    }
    std::vector<float> logits(static_cast<size_t>(mc.vocab_size));
    std::vector<int32_t> pos(prompt.size());
    std::iota(pos.begin(), pos.end(), 0);
    for (size_t b = 0; b < prompt.size(); b += chunk) {
      const size_t n = std::min(chunk, prompt.size() - b);
      CHECK((*t)->forward(std::span(prompt).subspan(b, n), std::span(pos).subspan(b, n), **kv, blocks, logits).ok());
    }
    first = logits;
    out.clear();
    for (int32_t p = static_cast<int32_t>(prompt.size()); p < static_cast<int32_t>(prompt.size()) + 8; ++p) {
      const auto next = static_cast<TokenId>(std::max_element(logits.begin(), logits.end()) - logits.begin());
      out.push_back(next);
      const TokenId tk[1] = {next};
      const int32_t ps[1] = {p};
      CHECK((*t)->forward(tk, ps, **kv, blocks, logits).ok());
    }
  };
  std::vector<float> one, chunked;
  std::vector<TokenId> greedy_one, greedy_chunked;
  run(prompt.size(), one, greedy_one);
  run(3, chunked, greedy_chunked);
  double sum = 0, sumsq = 0, worst = 0;
  for (float v : one) {
    sum += v;
    sumsq += static_cast<double>(v) * v;
  }
  for (const auto& [id, val] : want_top) {
    worst = std::max(worst, static_cast<double>(std::fabs(one[static_cast<size_t>(id)] - val)));
  }
  if (worst > 2e-3 || std::fabs(sum - want_sum) > 1e-2 || greedy_one != want_greedy) {
    std::fprintf(stderr, "lfm3 vs reference: worst top-32 diff %g, sum %f (want %f), sumsq %f (want %f), greedy",
                 worst, sum, want_sum, sumsq, want_sumsq);
    for (TokenId g : greedy_one) std::fprintf(stderr, " %d", g);
    std::fprintf(stderr, "\n");
  }
  CHECK(worst <= 2e-3);
  CHECK(std::fabs(sum - want_sum) <= 1e-2 && std::fabs(sumsq - want_sumsq) <= 1e-4 * want_sumsq);
  CHECK(greedy_one == want_greedy && greedy_chunked == want_greedy);
  for (size_t i = 0; i < one.size(); ++i) CHECK(std::fabs(one[i] - chunked[i]) <= 1e-3f);

  // Through the engine, Q8_0 weights.
  const std::string q8 = (dir / "tiny-lfm3-q8.gguf").string();
  CHECK(test::write_file(q8, test::tiny_lfm3_gguf(11, /*f32_weights=*/false)));
  auto open = [&](DeviceKind dev_kind, int32_t batch) {
    EngineOptions o;
    o.model_path = q8;
    o.backend = dev_kind;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    o.max_batch_tokens = batch;
    return Engine::create(o);
  };
  auto a = open(DeviceKind::kCpu, 0), small = open(DeviceKind::kCpu, 16);
  CHECK(a.ok() && small.ok());
  if (!a.ok() || !small.ok()) return;
  const std::string long_prompt = kPrompts[3] + " " + kPrompts[0];
  for (const std::string& p : {std::string("alpha beta"), long_prompt}) {
    const Out x = gen(**a, p, 16), z = gen(**small, p, 16), again = gen(**a, p, 16);
    CHECK(x.finish == StreamFinish::kLength);
    CHECK(z.text == x.text && again.text == x.text);
  }
  test_basic_and_isolation(**a, "lfm3");
  test_recurrent_prefix_reuse(q8, "lfm3");
  if (ggml_cpu_usable()) {
    auto g = open(DeviceKind::kGgmlCpu, 0);
    CHECK(!g.ok() && g.status().code() == StatusCode::kUnsupported);
  }
}

// LFM3-Audio input: the tiny lfm3a encoder's rows for a test tone match
// tools/ref_lfm3a.py (fp64); through the engine (tiny LFM3 + the mmproj) the
// rows go in bare (no markers), the same audio gives the same text, chunked
// prefill == one pass, marker / clip mismatches and bad WAV data are refused,
// an engine without the mmproj refuses audio, and OpenAI input_audio parts
// become kAudioMarker plus the decoded bytes.
void test_lfm3_audio(const std::filesystem::path& dir) {
  const std::string model = (dir / "tiny-lfm3-a.gguf").string();
  const std::string mmproj = (dir / "tiny-lfm3a-mmproj.gguf").string();
  CHECK(test::write_file(model, test::tiny_lfm3_gguf(11, /*f32_weights=*/false, /*with_audio=*/true)));
  CHECK(test::write_file(mmproj, test::tiny_lfm3a_mmproj_gguf()));
  // The tone of: python tools/ref_lfm3a.py tiny-lfm3a-mmproj.gguf --sine 4800
  std::vector<float> s(4800);
  for (size_t i = 0; i < s.size(); ++i) {
    const double t = static_cast<double>(i);
    s[i] = static_cast<float>(0.4 * std::sin(2 * 3.14159265358979323846 * 440 * t / 16000) +
                              0.2 * std::sin(2 * 3.14159265358979323846 * 1250 * t / 16000 + 0.3));
  }
  {
    auto am = audio::Lfm3AudioEncoder::load(mmproj, 2);
    if (!am.ok()) std::fprintf(stderr, "lfm3a: %s\n", am.status().to_string().c_str());
    CHECK(am.ok() && *am != nullptr);
    if (!am.ok() || *am == nullptr) return;
    CHECK((*am)->info().begin.empty() && (*am)->info().end.empty() && (*am)->info().out_width == 128);
    CHECK((*am)->rows_for(4800) == 4);  // 29 frames -> 15 -> 8 -> 4
    auto seg = (*am)->encode(s);
    CHECK(seg.ok() && seg->rows() == 4 && seg->grid_h == 1 && seg->embd.size() == 4 * 128);
    const std::pair<size_t, float> kRef[] = {{0, 0.063329f},   {1, 0.202181f},   {100, 0.047666f},
                                             {255, 0.913884f}, {300, -0.099443f}, {511, 1.041121f}};
    const double kRefSum = -12.156163, kRefSumSq = 41.690863;
    double sum = 0, sumsq = 0;
    for (float v : seg->embd) {
      sum += v;
      sumsq += static_cast<double>(v) * v;
    }
    float worst = 0;
    for (const auto& [i, want] : kRef) worst = std::max(worst, std::abs(seg->embd[i] - want));
    if (worst >= 2e-4f || std::abs(sum - kRefSum) >= 2e-3) {
      std::fprintf(stderr, "lfm3a vs reference: worst %g, sum %f (want %f), sumsq %f (want %f)\n", worst, sum, kRefSum,
                   sumsq, kRefSumSq);
    }
    CHECK(worst < 2e-4f);
    CHECK(std::abs(sum - kRefSum) < 2e-3 && std::abs(sumsq - kRefSumSq) < 2e-3);
    // An mmproj of another projector gives no lfm3a encoder (not an error).
    auto other = audio::load_audio_encoder((dir / "tiny-lfm3.gguf").string(), 2);
    CHECK(other.ok() && *other == nullptr);
  }
  auto open = [&](int32_t batch, bool with_mmproj) {
    EngineOptions o;
    o.model_path = model;
    if (with_mmproj) o.mmproj_path = mmproj;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    o.max_batch_tokens = batch;
    return Engine::create(o);
  };
  auto e = open(0, true), small = open(3, true);
  if (!e.ok()) std::fprintf(stderr, "lfm3 audio engine: %s\n", e.status().to_string().c_str());
  CHECK(e.ok() && small.ok());
  if (!e.ok() || !small.ok()) return;
  CHECK((*e)->has_audio() && !(*e)->has_vision());
  const std::string clip = wav16(s);
  auto n = (*e)->audio_tokens(std::span(&clip, 1));
  CHECK(n.ok() && *n == 4);
  auto tm = (*e)->tokenize_with_media(std::string("ab") + std::string(kAudioMarker) + "c", {}, std::span(&clip, 1));
  CHECK(tm.ok() && tm->first.size() == 2 + 4 + 1 && tm->second->segments.size() == 1 &&
        tm->second->segments[0].start == 2 && tm->second->segments[0].rows() == 4);
  ChatMessage msg{"user", std::string(kAudioMarker) + "ab c", {}, {clip}};
  auto sa = (*e)->generate_chat({&msg, 1}, greedy(8));
  auto sb = (*e)->generate_chat({&msg, 1}, greedy(8));
  auto sc = (*small)->generate_chat({&msg, 1}, greedy(8));
  if (!sa.ok()) std::fprintf(stderr, "lfm3 audio chat: %s\n", sa.status().to_string().c_str());
  CHECK(sa.ok() && sb.ok() && sc.ok());
  if (sa.ok() && sb.ok() && sc.ok()) {
    const Out a = drain(*sa), b = drain(*sb), c = drain(*sc);
    CHECK(a.error.ok() && a.text == b.text && c.text == a.text);
    // The audio changes the reply (the rows are used).
    ChatMessage text_only{"user", "ab c", {}, {}};
    auto st = (*e)->generate_chat({&text_only, 1}, greedy(8));
    CHECK(st.ok() && drain(*st).text != a.text);
  }
  ChatMessage two{"user", std::string(kAudioMarker) + std::string(kAudioMarker) + "x", {}, {clip}};
  auto mismatch = (*e)->generate_chat({&two, 1}, greedy(4));
  CHECK(!mismatch.ok() && mismatch.status().code() == StatusCode::kInvalidArgument);
  ChatMessage junk{"user", std::string(kAudioMarker) + "x", {}, {std::string("not a wav file")}};
  CHECK(!(*e)->generate_chat({&junk, 1}, greedy(4)).ok());
  {
    auto plain = open(0, false);
    CHECK(plain.ok() && !(*plain)->has_audio());
    auto refused = (*plain)->generate_chat({&msg, 1}, greedy(4));
    CHECK(!refused.ok() && refused.status().code() == StatusCode::kUnsupported);
  }
  // OpenAI input_audio parts become kAudioMarker plus the decoded bytes.
  auto body = json::parse(R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}},{"type":"text","text":"hi"}]}]})");
  CHECK(body.ok());
  auto req = api::parse_chat_request(*body, 16);
  CHECK(req.ok() && req->messages.size() == 1 && req->messages[0].audio.size() == 1 &&
        req->messages[0].audio[0] == "RIFF" && req->messages[0].content == std::string(kAudioMarker) + "hi");
  auto mp3 = json::parse(R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"mp3"}}]}]})");
  CHECK(mp3.ok() && !api::parse_chat_request(*mp3, 16).ok());
}

// qwen4exp sparse attention (QSA) past the indexer's dense range: the tiny
// model keeps 2 blocks of 4 tokens (top_k 8), so from position 11 on a token
// attends to a subset of the earlier ones. Logits after a 54-token prompt (they
// differ from dense attention by 0.04 in the reference) and 8 greedy tokens
// (decoded one by one: the block keys carried across steps) match
// tools/ref_qwen4exp.py; a chunked prefill equals one pass.
void test_qwen4exp_qsa(const std::filesystem::path& dir) {
  test::TinyQwen4ExpSpec spec;
  spec.f32_weights = true;
  const std::string path = (dir / "tiny-q4x-qsa.gguf").string();
  CHECK(test::write_file(path, test::tiny_qwen4exp_gguf(spec)));
  // Golden values from: python tools/ref_qwen4exp.py tiny-q4x-f32.gguf --steps 8
  //   --tokens (the bytes of "Sparse attention keeps the best blocks of four tokens.")
  const std::string text = "Sparse attention keeps the best blocks of four tokens.";
  const std::vector<TokenId> prompt(text.begin(), text.end());
  const std::vector<TokenId> want_greedy = {139, 108, 251, 183, 143, 230, 155, 202};
  const std::vector<std::pair<TokenId, float>> want_top = {
      {139, 1.253030f}, {207, 1.171863f}, {210, 1.109997f}, {163, 1.085822f}, {156, 1.035867f}, {118, 1.032581f},
      {58, 0.897768f},  {112, 0.894696f}, {176, 0.887381f}, {166, 0.849816f}, {214, 0.782689f}, {92, 0.775550f},
      {188, 0.737424f}, {88, 0.715315f},  {9, 0.706634f},   {12, 0.698893f},  {10, 0.680938f},  {102, 0.637819f},
      {182, 0.624753f}, {81, 0.585831f},  {144, 0.582935f}, {55, 0.580226f},  {227, 0.568888f}, {20, 0.567381f},
      {68, 0.559045f},  {239, 0.544116f}, {115, 0.494413f}, {128, 0.493481f}, {95, 0.467114f},  {35, 0.455625f},
      {161, 0.454162f}, {195, 0.444168f}};
  const double want_sum = -22.994118, want_sumsq = 62.755922;
  CHECK(prompt.size() == 54);

  ThreadPool pool(2);
  auto dev = create_device(DeviceKind::kCpu, pool);
  CHECK(dev.ok());
  auto mdl = load_model(path);
  CHECK(mdl.ok());
  const ModelConfig& mc = (*mdl)->config;
  auto run = [&](size_t chunk, std::vector<float>& first, std::vector<TokenId>& out) {
    auto t = Transformer::create(mc, (*mdl)->weights, **dev, 64, 512);
    CHECK(t.ok());
    auto kv = KvBlockPool::create(kv_geometry_for(mc, DType::kF16, 16, 64), **dev);
    CHECK(kv.ok());
    std::vector<int32_t> blocks;  // 62 positions: 4 blocks of 16
    for (int i = 0; i < 4; ++i) {
      auto blk = (*kv)->allocate();
      CHECK(blk.ok());
      blocks.push_back(*blk);
    }
    std::vector<float> logits(static_cast<size_t>(mc.vocab_size));
    std::vector<int32_t> pos(prompt.size());
    std::iota(pos.begin(), pos.end(), 0);
    for (size_t b = 0; b < prompt.size(); b += chunk) {
      const size_t n = std::min(chunk, prompt.size() - b);
      CHECK((*t)->forward(std::span(prompt).subspan(b, n), std::span(pos).subspan(b, n), **kv, blocks, logits).ok());
    }
    first = logits;
    out.clear();
    for (int32_t p = static_cast<int32_t>(prompt.size()); p < static_cast<int32_t>(prompt.size()) + 8; ++p) {
      const auto next = static_cast<TokenId>(std::max_element(logits.begin(), logits.end()) - logits.begin());
      out.push_back(next);
      const TokenId tk[1] = {next};
      const int32_t ps[1] = {p};
      CHECK((*t)->forward(tk, ps, **kv, blocks, logits).ok());
    }
  };
  std::vector<float> one, chunked;
  std::vector<TokenId> greedy_one, greedy_chunked;
  run(prompt.size(), one, greedy_one);
  run(5, chunked, greedy_chunked);
  double sum = 0, sumsq = 0, worst = 0;
  for (float v : one) {
    sum += v;
    sumsq += static_cast<double>(v) * v;
  }
  for (const auto& [id, val] : want_top) {
    worst = std::max(worst, static_cast<double>(std::fabs(one[static_cast<size_t>(id)] - val)));
  }
  if (worst > 1e-3 || std::fabs(sum - want_sum) > 5e-3 || greedy_one != want_greedy) {
    std::fprintf(stderr, "qwen4exp QSA vs reference: worst top-32 diff %g, sum %f (want %f), sumsq %f (want %f), greedy",
                 worst, sum, want_sum, sumsq, want_sumsq);
    for (TokenId g : greedy_one) std::fprintf(stderr, " %d", g);
    std::fprintf(stderr, "\n");
  }
  CHECK(worst <= 1e-3);
  CHECK(std::fabs(sum - want_sum) <= 5e-3 && std::fabs(sumsq - want_sumsq) <= 5e-3 * want_sumsq);
  CHECK(greedy_one == want_greedy && greedy_chunked == want_greedy);
  for (size_t i = 0; i < one.size(); ++i) CHECK(std::fabs(one[i] - chunked[i]) <= 1e-4f);
}

// qwen4exp with PLE (engram) n-gram embeddings: the tiny model's logits and
// greedy tokens (f32 weights, a prompt with EOS tokens that cut the n-grams)
// match tools/ref_qwen4exp.py; chunked prefill (the token history and the
// conv history carried across steps) == one pass; two sequences in one batch
// == each alone; the table in a separate file (--engram, or the one engram
// file beside the model) == the table in the model, and is not counted as
// resident weights; a missing or ambiguous table is an error naming
// --engram; through the engine (Q8_0): deterministic, chunked == one pass,
// concurrent == alone.
void test_qwen4exp_ple(const std::filesystem::path& dir) {
  namespace fs = std::filesystem;
  auto write = [&](const fs::path& path, bool f32, bool sidecar) {
    test::TinyQwen4ExpSpec spec;
    spec.f32_weights = f32;
    spec.ple = true;
    spec.ple_sidecar = sidecar;
    CHECK(test::write_file(path.string(), test::tiny_qwen4exp_gguf(spec)));
    return path.string();
  };
  const fs::path side = dir / "q4x-side", two = dir / "q4x-two";
  fs::create_directories(side);
  fs::create_directories(two);
  const std::string in_file = write(dir / "tiny-q4x-ple-f32.gguf", true, false);
  const std::string q8 = write(dir / "tiny-q4x-ple.gguf", false, false);
  const std::string beside = write(side / "tiny-q4x-ple-f32.gguf", true, true);
  const std::string ambiguous = write(two / "tiny-q4x-ple-f32.gguf", true, true);
  const std::string engram = (side / "tiny-q4x-engram-f32.gguf_file").string();
  CHECK(test::write_file(engram, test::tiny_qwen4exp_engram_gguf()));
  CHECK(test::write_file((two / "a-engram.gguf_file").string(), test::tiny_qwen4exp_engram_gguf()));
  CHECK(test::write_file((two / "b-engram.gguf_file").string(), test::tiny_qwen4exp_engram_gguf()));

  auto model = load_model(in_file);
  if (!model.ok()) std::fprintf(stderr, "qwen4exp PLE: %s\n", model.status().to_string().c_str());
  CHECK(model.ok());
  const ModelConfig& c = (*model)->config;
  CHECK(c.ple.layers == std::vector<int32_t>({1}) && c.ple.num_heads() == 4 && c.ple.conv_history() == 9);
  CHECK(c.ple.layer_multipliers[0] == 35184372088891ll && c.ple.eos_token == 258);
  auto side_model = load_model(beside);  // the engram file found beside it
  CHECK(side_model.ok());
  CHECK((*side_model)->weight_bytes == (*model)->weight_bytes);  // the table is not resident weight
  auto amb = load_model(ambiguous);
  CHECK(!amb.ok() && amb.status().message().find("--engram") != std::string::npos);
  auto explicit_engram = load_model(ambiguous, engram);
  CHECK(explicit_engram.ok());
  const fs::path lone = dir / "q4x-lone";
  fs::create_directories(lone);
  auto missing = load_model(write(lone / "m.gguf", true, true));
  CHECK(!missing.ok() && missing.status().code() == StatusCode::kNotFound);

  // Golden values from: python tools/ref_qwen4exp.py tiny-q4x-ple-f32.gguf
  //   --tokens 72 101 258 108 111 32 258 258 114 108 100 --steps 8
  // (the same with the table from tiny_qwen4exp_engram_gguf via --engram).
  const std::vector<TokenId> prompt = {72, 101, 258, 108, 111, 32, 258, 258, 114, 108, 100};
  const std::vector<TokenId> want_greedy = {199, 5, 208, 238, 187, 85, 30, 219};
  const std::vector<std::pair<TokenId, float>> want_top = {
      {199, 1.227933f}, {183, 1.021334f}, {3, 1.002221f},   {204, 0.976477f}, {18, 0.926331f},  {111, 0.809613f},
      {241, 0.808966f}, {4, 0.794284f},   {101, 0.785539f}, {244, 0.760331f}, {74, 0.748148f},  {192, 0.726082f},
      {169, 0.720937f}, {122, 0.712266f}, {143, 0.696716f}, {173, 0.656038f}, {34, 0.633560f},  {239, 0.627043f},
      {108, 0.617693f}, {119, 0.612513f}, {145, 0.593704f}, {221, 0.541293f}, {40, 0.529160f},  {201, 0.511689f},
      {110, 0.510109f}, {56, 0.504657f},  {120, 0.498437f}, {216, 0.492165f}, {49, 0.489608f},  {177, 0.476598f},
      {206, 0.464589f}, {72, 0.430408f}};
  const double want_sum = -6.718460, want_sumsq = 43.673162;

  ThreadPool pool(2);
  auto dev = create_device(DeviceKind::kCpu, pool);
  CHECK(dev.ok());
  struct Run {
    std::vector<float> first;
    std::vector<TokenId> greedy;
  };
  // `other`: a second sequence in the same batches (its own blocks and state).
  auto run = [&](const LoadedModel& mdl, size_t chunk, bool other) {
    const ModelConfig& mc = mdl.config;
    auto t = Transformer::create(mc, mdl.weights, **dev, 64, 512);
    CHECK(t.ok());
    auto kv = KvBlockPool::create(kv_geometry_for(mc, DType::kF32, 16, 128), **dev);
    CHECK(kv.ok());
    std::vector<int32_t> blocks[2];
    for (auto& b : blocks) {
      for (int i = 0; i < 2; ++i) {
        auto blk = (*kv)->allocate();
        CHECK(blk.ok());
        b.push_back(*blk);
      }
    }
    const std::vector<TokenId> p2 = {65, 258, 66, 67, 258, 68, 69, 70, 71, 72, 73};
    std::vector<float> logits(static_cast<size_t>(mc.vocab_size) * (other ? 2 : 1));
    Run out;
    for (size_t b = 0; b < prompt.size(); b += chunk) {
      const size_t n = std::min(chunk, prompt.size() - b);
      std::vector<SeqBatch> seqs = {{std::span(prompt).subspan(b, n), static_cast<int32_t>(b), blocks[0], true, 1}};
      if (other) seqs.push_back({std::span(p2).subspan(b, n), static_cast<int32_t>(b), blocks[1], true, 1});
      CHECK((*t)->forward_batch(seqs, **kv, logits).ok());
    }
    out.first.assign(logits.begin(), logits.begin() + mc.vocab_size);
    std::vector<TokenId> toks[2];
    for (int32_t p = static_cast<int32_t>(prompt.size()); p < static_cast<int32_t>(prompt.size()) + 8; ++p) {
      for (int s = 0; s < (other ? 2 : 1); ++s) {
        const auto* lg = logits.data() + s * mc.vocab_size;
        toks[s].push_back(static_cast<TokenId>(std::max_element(lg, lg + mc.vocab_size) - lg));
      }
      std::vector<SeqBatch> seqs = {{std::span(toks[0]).last(1), p, blocks[0], true, 1}};
      if (other) seqs.push_back({std::span(toks[1]).last(1), p, blocks[1], true, 1});
      CHECK((*t)->forward_batch(seqs, **kv, logits).ok());
    }
    out.greedy = toks[0];
    return out;
  };
  const Run one = run(**model, prompt.size(), false), chunked = run(**model, 3, false), single = run(**model, 1, false),
            batched = run(**model, 4, true), sidecar = run(**side_model, prompt.size(), false),
            exp_engram = run(**explicit_engram, 5, false);
  double sum = 0, sumsq = 0, worst = 0;
  for (float v : one.first) {
    sum += v;
    sumsq += static_cast<double>(v) * v;
  }
  for (const auto& [id, val] : want_top) {
    worst = std::max(worst, static_cast<double>(std::fabs(one.first[static_cast<size_t>(id)] - val)));
  }
  if (worst > 1e-3 || std::fabs(sum - want_sum) > 5e-3 || std::fabs(sumsq - want_sumsq) > 5e-3 * want_sumsq) {
    std::fprintf(stderr, "qwen4exp PLE vs reference: worst top-32 diff %g, sum %f (want %f), sumsq %f (want %f)\n", worst,
                 sum, want_sum, sumsq, want_sumsq);
  }
  CHECK(worst <= 1e-3);
  CHECK(std::fabs(sum - want_sum) <= 5e-3 && std::fabs(sumsq - want_sumsq) <= 5e-3 * want_sumsq);
  for (const Run* r : {&one, &chunked, &single, &batched, &sidecar, &exp_engram}) {
    CHECK(r->greedy == want_greedy);
    for (size_t i = 0; i < one.first.size(); ++i) CHECK(std::fabs(one.first[i] - r->first[i]) <= 1e-4f);
  }

  auto open = [&](int32_t batch) {
    EngineOptions o;
    o.model_path = q8;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    o.max_batch_tokens = batch;
    return Engine::create(o);
  };
  auto a = open(0), small = open(16);
  for (auto* e : {&a, &small}) {
    if (!e->ok()) std::fprintf(stderr, "qwen4exp PLE: %s\n", e->status().to_string().c_str());
    CHECK(e->ok());
  }
  const std::string long_prompt = kPrompts[3] + " " + kPrompts[0];
  for (const std::string& p : {std::string("alpha beta"), long_prompt}) {
    const Out x = gen(**a, p, 16), z = gen(**small, p, 16), again = gen(**a, p, 16);
    CHECK(x.finish == StreamFinish::kLength && z.text == x.text && again.text == x.text);
  }
  test_basic_and_isolation(**a, "qwen4exp-ple");
  test_recurrent_prefix_reuse(q8, "qwen4exp-ple");
}

// NemoChonk (static hyper-connections + gated delta product + NoPE MQA with
// the lightning indexer + relu2 FFN + latent MoE): the tiny model (f32
// weights, top_k 8, so the 31-token prompt runs the indexer's selection)
// matches llama.cpp b13759 (log-probabilities from llama-perplexity
// --kl-divergence-base on the same tokens); chunked prefill == one pass and
// == batched; through the engine the text is deterministic; graph devices
// refuse it.
void test_nemochonk(const std::filesystem::path& dir) {
  const std::string path = (dir / "tiny-nemochonk-f32.gguf").string();
  CHECK(test::write_file(path, test::tiny_nemochonk_gguf()));
  auto model = load_model(path);
  if (!model.ok()) std::fprintf(stderr, "nemochonk: %s\n", model.status().to_string().c_str());
  CHECK(model.ok());
  const ModelConfig& c = (*model)->config;
  const NemoChonkConfig& n = c.nemochonk;
  CHECK(c.num_layers == 4 && n.streams == 3 && n.latent == 16 && n.idx_top_k == 8 && n.idx_heads == 2);
  CHECK(c.delta_net.recurrent == std::vector<bool>({true, true, false, true}) && c.kv_layers() == 1);
  CHECK(c.delta_net.householder == 3 && c.delta_net.value_head_dim == 64 && c.delta_net.conv_channels() == 1408);
  CHECK(n.ffn == std::vector<int64_t>({96, 0, 0, 0}) && n.ffn_exp == std::vector<int64_t>({0, 0, 32, 32}));
  CHECK(c.rope.style == RopeStyle::kNone && c.num_kv_heads == 1 && (*model)->unmapped_tensors.empty());

  // Golden values: llama.cpp b13759 on this file, CPU, with
  //   llama-perplexity -f <wiki.test.raw, first 4000 bytes> -c 32 --kl-divergence-base base.bin
  // chunk 0: its tokens up to the last scored position, and the top-32
  // log-probabilities there (from base.bin; its encoding resolves 1e-4). Worst
  // difference seen: 8.6e-4 (on this file llama-perplexity --kl-divergence gives
  // KL 0.00000 and the same top token for all 60 scored positions).
  const std::vector<TokenId> prompt = {
      257, 32, 10, 32, 61, 32, 82, 111, 98, 101, 114, 116, 32, 66, 111, 117,
      108, 116, 101, 114, 32, 61, 32, 10, 32, 10, 32, 82, 111, 98, 101};
  const std::vector<std::pair<TokenId, float>> want_top = {
      {139, -2.861778f}, {71, -3.017665f}, {37, -3.078032f}, {157, -3.304227f}, {78, -3.428035f}, {80, -3.542106f},
      {108, -3.766251f}, {5, -3.802635f}, {22, -3.887087f}, {159, -4.128758f}, {56, -4.157967f}, {24, -4.176621f},
      {201, -4.252258f}, {121, -4.279930f}, {238, -4.289974f}, {149, -4.301863f}, {124, -4.320311f}, {148, -4.354236f},
      {224, -4.480401f}, {114, -4.583198f}, {228, -4.595087f}, {126, -4.648176f}, {170, -4.671134f}, {252, -4.671134f},
      {226, -4.687430f}, {44, -4.709158f}, {186, -4.833068f}, {94, -4.854489f}, {219, -4.856538f}, {100, -4.876524f},
      {211, -4.878471f}, {155, -4.923874f}};

  ThreadPool pool(2);
  auto dev = create_device(DeviceKind::kCpu, pool);
  CHECK(dev.ok());
  auto t = Transformer::create(c, (*model)->weights, **dev, 64, 512);
  CHECK(t.ok());
  // Prefill in chunks of `chunk` tokens, then 8 greedy steps; the logits after the prompt.
  auto run = [&](size_t chunk, std::vector<float>& first, std::vector<TokenId>& out) {
    auto kv = KvBlockPool::create(kv_geometry_for(c, DType::kF16, 16, 64), **dev);
    CHECK(kv.ok());
    std::vector<int32_t> blocks;
    for (int i = 0; i < 3; ++i) {
      auto blk = (*kv)->allocate();
      CHECK(blk.ok());
      blocks.push_back(*blk);
    }
    std::vector<float> logits(static_cast<size_t>(c.vocab_size));
    std::vector<int32_t> pos(prompt.size());
    for (size_t i = 0; i < pos.size(); ++i) pos[i] = static_cast<int32_t>(i);
    for (size_t b = 0; b < prompt.size(); b += chunk) {
      const size_t k = std::min(chunk, prompt.size() - b);
      CHECK((*t)->forward(std::span(prompt).subspan(b, k), std::span(pos).subspan(b, k), **kv, blocks, logits).ok());
    }
    first = logits;
    out.clear();
    for (int32_t p = static_cast<int32_t>(prompt.size()); p < static_cast<int32_t>(prompt.size()) + 8; ++p) {
      const auto next = static_cast<TokenId>(std::max_element(logits.begin(), logits.end()) - logits.begin());
      out.push_back(next);
      const TokenId tk[1] = {next};
      const int32_t ps[1] = {p};
      CHECK((*t)->forward(tk, ps, **kv, blocks, logits).ok());
    }
  };
  std::vector<float> one, chunked;
  std::vector<TokenId> greedy_one, greedy_chunked;
  run(prompt.size(), one, greedy_one);
  run(5, chunked, greedy_chunked);
  float mx = one[0];
  for (float v : one) mx = std::max(mx, v);
  double se = 0;
  for (float v : one) se += std::exp(static_cast<double>(v - mx));
  const double lse = mx + std::log(se);
  double worst = 0;
  for (const auto& [id, lp] : want_top) {
    worst = std::max(worst, std::fabs(one[static_cast<size_t>(id)] - lse - lp));
  }
  if (worst > 2e-3) std::fprintf(stderr, "nemochonk vs llama.cpp: worst top-32 log-prob diff %g\n", worst);
  CHECK(worst <= 2e-3);
  CHECK(greedy_one == greedy_chunked);
  for (size_t i = 0; i < one.size(); ++i) CHECK(std::fabs(one[i] - chunked[i]) <= 1e-4f);

  auto open = [&](DeviceKind d, int32_t batch) {
    EngineOptions o;
    o.model_path = path;
    o.backend = d;
    o.threads = 2;
    o.kv_tokens = 512;
    o.int8_decode_rows = 0;
    o.max_batch_tokens = batch;
    return Engine::create(o);
  };
  auto a = open(DeviceKind::kCpu, 0), small = open(DeviceKind::kCpu, 16);
  for (auto* e : {&a, &small}) {
    if (!e->ok()) std::fprintf(stderr, "nemochonk: %s\n", e->status().to_string().c_str());
    CHECK(e->ok());
  }
  const std::string long_prompt = kPrompts[3] + " " + kPrompts[0];
  for (const std::string& p : {std::string("alpha beta 12345"), long_prompt}) {
    const Out x = gen(**a, p, 16), z = gen(**small, p, 16), again = gen(**a, p, 16);
    CHECK(x.finish == StreamFinish::kLength);
    CHECK(z.text == x.text && again.text == x.text);
  }
  test_basic_and_isolation(**a, "nemochonk");
  test_recurrent_prefix_reuse(path, "nemochonk");
  if (ggml_cpu_usable()) {
    auto g = open(DeviceKind::kGgmlCpu, 0);
    CHECK(!g.ok() && g.status().code() == StatusCode::kUnsupported);
  }
}

// GPT-4o (o200k) pre-tokenizer: cases worked out from the HF regex by hand.
void test_gpt4o_pretokenizer() {
  auto split = [](std::string_view text) {
    std::vector<std::string_view> w;
    pretokenize(PreTokenizer::kGpt4o, text, w);
    return std::vector<std::string>(w.begin(), w.end());
  };
  using V = std::vector<std::string>;
  CHECK(pretokenizer_from_name("gpt-4o").ok() && *pretokenizer_from_name("gpt-4o") == PreTokenizer::kGpt4o);
  CHECK(split("Hello world") == (V{"Hello", " world"}));
  CHECK(split("HTTPServer ABC") == (V{"HTTPServer", " ABC"}));  // U*W+ backs off; U+W* for all caps
  CHECK(split("don't I'M") == (V{"don't", " I'M"}));             // contractions, any case
  CHECK(split("12345") == (V{"123", "45"}));
  CHECK(split("a/b") == (V{"a", "/b"}));
  CHECK(split("x.\n\ny") == (V{"x", ".\n\n", "y"}));
  CHECK(split("  hi") == (V{" ", " hi"}));
  CHECK(split("e\xCC\x81t\xC3\xA9") == (V{"e\xCC\x81t\xC3\xA9"}));      // combining mark stays in the word
  CHECK(split("\xCE\x91\xCE\x92\xCE\xB3 x") == (V{"\xCE\x91\xCE\x92\xCE\xB3", " x"}));  // Greek AB + gamma
  CHECK(split("a  \n b") == (V{"a", "  \n", " b"}));
}

// DeepSeek pre-tokenizers (llama.cpp's regex sequences); cases worked out
// from the regexes. On real vocabularies they match llama-tokenize on all of
// wikitext-2 test (V2-Lite and V3).
void test_deepseek_pretokenizers() {
  auto split = [](PreTokenizer k, std::string_view text) {
    std::vector<std::string_view> w;
    pretokenize(k, text, w);
    return std::vector<std::string>(w.begin(), w.end());
  };
  using V = std::vector<std::string>;
  const auto v3 = PreTokenizer::kDeepSeek3, llm = PreTokenizer::kDeepSeekLlm;
  CHECK(pretokenizer_from_name("deepseek-v3").ok() && *pretokenizer_from_name("deepseek-v3") == v3);
  CHECK(pretokenizer_from_name("deepseek-llm").ok() && *pretokenizer_from_name("deepseek-llm") == llm);
  CHECK(split(v3, "Hello world") == (V{"Hello", " world"}));
  CHECK(split(v3, "12345") == (V{"123", "45"}));                    // \p{N}{1,3} first
  CHECK(split(v3, "x.\n\ny") == (V{"x", ".\n\n", "y"}));
  CHECK(split(v3, "\xE4\xB8\xAD\xE6\x96\x87\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88 abc") ==
        (V{"\xE4\xB8\xAD\xE6\x96\x87\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88", " abc"}));  // kanji + katakana run
  CHECK(split(v3, "a/b") == (V{"a", "/b"}));
  CHECK(split(v3, "  hi") == (V{" ", " hi"}));
  CHECK(split(llm, "Hello world") == (V{"Hello", " world"}));
  CHECK(split(llm, "12345") == (V{"12345"}));                       // \p{N}+
  CHECK(split(llm, "a\nb") == (V{"a", "\n", "b"}));
  CHECK(split(llm, "x, y") == (V{"x", ",", " y"}));
  CHECK(split(llm, "end  ") == (V{"end", "  "}));                   // \s+$
  // deepseek-coder, seed-coder, tekken (token IDs also checked against llama-tokenize
  // on a 168 KB mixed text with the real vocabularies); granite-docling, minicpm5 mapped.
  const auto coder = PreTokenizer::kDeepSeekCoder, seed = PreTokenizer::kSeedCoder, tek = PreTokenizer::kTekken;
  CHECK(*pretokenizer_from_name("deepseek-coder") == coder && *pretokenizer_from_name("seed-coder") == seed &&
        *pretokenizer_from_name("tekken") == tek);
  CHECK(*pretokenizer_from_name("granite-docling") == PreTokenizer::kGpt2);
  CHECK(*pretokenizer_from_name("minicpm5") == PreTokenizer::kLlama3);
  CHECK(split(coder, "Hello world") == (V{"Hello", " world"}));
  CHECK(split(coder, "x123") == (V{"x", "1", "2", "3"}));             // \p{N} single digits
  CHECK(split(coder, "a, b\nc") == (V{"a", ",", " b", "\n", "c"}));
  CHECK(split(seed, "x.\n\ny") == (V{"x", ".", "\n\n", "y"}));      // no [\r\n]* after punctuation
  CHECK(split(seed, "12") == (V{"1", "2"}));
  CHECK(split(tek, "I'm XMLHttp") == (V{"I", "'m", " XMLHttp"}));    // no contraction suffix
  CHECK(split(tek, "a123") == (V{"a", "1", "2", "3"}));
  // tekken-num3: numbers in right-aligned groups of three digits.
  const auto tek3 = PreTokenizer::kTekkenNum3;
  CHECK(*pretokenizer_from_name("tekken-num3") == tek3);
  CHECK(split(tek3, "a1234567 89 100") == (V{"a", "1", "234", "567", " ", "89", " ", "100"}));
  CHECK(split(tek3, "I'm 12") == (V{"I", "'m", " ", "12"}));
  // qwen35 / qwen4 (llama.cpp's QWEN35 regex): as qwen2, with marks joining letters.
  const auto q35 = PreTokenizer::kQwen35;
  CHECK(*pretokenizer_from_name("qwen35") == q35 && *pretokenizer_from_name("qwen4") == q35);
  CHECK(split(q35, "Hello world") == (V{"Hello", " world"}));
  CHECK(split(q35, "x123") == (V{"x", "1", "2", "3"}));
  CHECK(split(q35, "I'm here") == (V{"I", "'m", " here"}));
  CHECK(split(q35, "x.\n\ny") == (V{"x", ".\n\n", "y"}));
  CHECK(split(q35, "cafe\xCC\x81 ok") == (V{"cafe\xCC\x81", " ok"}));                  // e + U+0301 stays one word
  CHECK(split(PreTokenizer::kQwen2, "cafe\xCC\x81 ok") == (V{"cafe", "\xCC\x81", " ok"}));
  CHECK(split(q35, " \xCC\x81x") == (V{" \xCC\x81x"}));                                // prefix, then a mark
  CHECK(split(q35, "(\xCC\x81") == (V{"(\xCC\x81"}));
  CHECK(split(q35, "\xE0\xA4\xA8\xE0\xA4\xAE\xE0\xA4\xB8\xE0\xA5\x8D\xE0\xA4\xA4\xE0\xA5\x87 a") ==
        (V{"\xE0\xA4\xA8\xE0\xA4\xAE\xE0\xA4\xB8\xE0\xA5\x8D\xE0\xA4\xA4\xE0\xA5\x87", " a"}));  // Devanagari with vowel signs
  CHECK(split(q35, "a  \n b") == (V{"a", "  \n", " b"}));
  // qwen4's BPE (llama.cpp ignore_merges): a word that is a token whole is that
  // token, even when the merges would not build it; qwen35 merges as usual.
  for (const char* pre : {"qwen35", "qwen4"}) {
    TokenizerData d;
    d.pre = pre;
    d.tokens = test::byte_tokens();
    d.tokens.push_back("ab");
    d.tokens.push_back("abc");
    d.merges = {"a b"};
    auto tk = Tokenizer::create(std::move(d));
    CHECK(tk.ok());
    const std::vector<TokenId> ids = (*tk)->encode("abc", false, false);
    if (std::string_view(pre) == "qwen4") {
      CHECK(ids == std::vector<TokenId>({257}));
    } else {
      CHECK(ids == std::vector<TokenId>({256, 'c'}));
    }
  }
}

// BERT WordPiece normalizer, as llama.cpp's llm_tokenizer_wpm_session::preprocess: strip
// accents (a code point's first NFD code point, then marks dropped), skip control
// characters, and split on punctuation and ASCII symbols only ('€' stays in the word).
void test_wpm_normalizer() {
  const std::string P = "\xE2\x96\x81";
  auto make = [&](bool lowercase) {
    TokenizerData d;
    d.model = TokenizerData::Model::kWpm;
    d.tokens = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", P + "uber", P + "cafe", P + "a\xE2\x82\xAC" "b", P + "!",
                P + "\xE3\x81\xA6", "\xE3\x81\x99"};
    d.types = {TokenType::kControl, TokenType::kControl, TokenType::kControl, TokenType::kControl,
               TokenType::kNormal, TokenType::kNormal, TokenType::kNormal, TokenType::kNormal,
               TokenType::kNormal, TokenType::kNormal};
    d.unk = 1;
    d.lowercase = lowercase;
    d.strip_accents = lowercase;
    auto tk = Tokenizer::create(std::move(d));
    CHECK(tk.ok());
    return std::move(*tk);
  };
  auto tk = make(true);
  using V = std::vector<TokenId>;
  CHECK(tk->encode("\xC3\x9C" "ber", false, false) == V({4}));             // Über
  CHECK(tk->encode("CAF\xC3\x89!", false, false) == V({5, 7}));            // CAFÉ!
  CHECK(tk->encode("ca\x07" "fe", false, false) == V({5}));                // BEL is dropped
  CHECK(tk->encode("a\xE2\x82\xAC" "b", false, false) == V({6}));          // a€b is one word
  CHECK(tk->encode("\xE3\x81\xA7\xE3\x81\x99", false, false) == V({8, 9}));  // です: で -> て
  auto cased = make(false);
  CHECK(cased->encode("\xC3\xBC" "ber", false, false) == V({1}));          // über, accents kept: [UNK]
}

// SentencePiece unigram (llama.cpp UGM): the best-scoring segmentation, a space prefix,
// merged extra whitespace, one [UNK] per unknown run, user-defined tokens whole.
void test_ugm_tokenizer() {
  const std::string P = "\xE2\x96\x81";
  TokenizerData d;
  d.model = TokenizerData::Model::kUgm;
  d.tokens = {"<pad>", "</s>", "<unk>", P, P + "ab", "a", "b", P + "a", "c", "<sep2>"};
  d.scores = {0, 0, 0, -2, -1, -3, -3, -1.5f, -2, 0};
  d.types = {TokenType::kControl, TokenType::kControl, TokenType::kUnknown, TokenType::kNormal,
             TokenType::kNormal, TokenType::kNormal, TokenType::kNormal, TokenType::kNormal,
             TokenType::kNormal, TokenType::kUserDefined};
  d.unk = 2;
  d.eos = 1;
  d.add_eos = true;
  d.add_space_prefix = true;
  d.remove_extra_whitespaces = true;
  auto tk = Tokenizer::create(std::move(d));
  CHECK(tk.ok());
  using V = std::vector<TokenId>;
  CHECK((*tk)->encode("ab", false, false) == V({4}));           // ▁ab (-1) beats ▁a b (-4.5)
  CHECK((*tk)->encode("  ab   c ", false, false) == V({4, 3, 8}));
  CHECK((*tk)->encode("abxx", false, false) == V({4, 2}));      // one [UNK] for "xx"
  CHECK((*tk)->encode("ab<sep2>c", true, false) == V({4, 9, 3, 8, 1}));
  CHECK((*tk)->decode(V({4, 3, 8})) == " ab c");
}

// BOS when the GGUF has no add_bos_token key: as llama.cpp, the Llama 3
// pre-tokenizers add it (many Llama 3 files omit the key); Qwen2 does not.
void test_bos_default(const std::filesystem::path& dir) {
  for (const auto& [pre, expect] : {std::pair{"llama-bpe", true}, std::pair{"qwen2", false}}) {
    test::TinyModelSpec spec;
    spec.pre = pre;
    spec.add_bos = -1;
    const std::string path = (dir / ("tiny-bos-" + std::string(pre) + ".gguf")).string();
    CHECK(test::write_file(path, test::tiny_model_gguf(spec)));
    auto m = load_model(path);
    CHECK(m.ok());
    const std::vector<TokenId> t = (*m)->tokenizer->encode("hello", true, false);
    CHECK(!t.empty() && (t.front() == (*m)->tokenizer->bos()) == expect);
  }
}

// `dynalm doctor`: no model, no benchmark; reports the backends, the default
// device and the AutoTune state, in text and JSON.
void test_doctor(const std::filesystem::path& dir) {
  // GPU display name formatting avoids duplicating a vendor prefix.
  CHECK(format_gpu_name("NVIDIA", "NVIDIA GeForce RTX 3060 Laptop GPU") ==
        "NVIDIA GeForce RTX 3060 Laptop GPU");
  CHECK(format_gpu_name("NVIDIA", "nvidia geforce rtx 3060") == "nvidia geforce rtx 3060");
  CHECK(format_gpu_name("NVIDIA", "GeForce RTX 3060") == "NVIDIA GeForce RTX 3060");
  CHECK(format_gpu_name("Intel", "Intel(R) Iris(R) Xe Graphics") == "Intel(R) Iris(R) Xe Graphics");
  CHECK(format_gpu_name("NVIDIA", "NVIDIA") == "NVIDIA");
  CHECK(format_gpu_name("AMD", "AMDX 9000") == "AMD AMDX 9000");
  CHECK(format_gpu_name("", "GeForce RTX 3060") == "GeForce RTX 3060");
  CHECK(format_gpu_name("NVIDIA", "") == "NVIDIA");
  CHECK(format_gpu_name("", "") == "");
  set_env("DYNALM_AUTOTUNE_CACHE", (dir / "doctor-none.json").string());
  const DoctorReport r = collect_doctor_report();
  CHECK(r.dynacore_ok && !r.kernel.empty() && r.threads > 0 && r.ggml_threads > 0);
  CHECK(!r.device.empty() && r.autotune_entries == 0 && r.autotune_enabled);
  CHECK(r.autotune_status.find("no tuning cache") != std::string::npos);
  CHECK(r.ggml_cpu == dynacore::ggml_gpu_compiled(dynacore::DeviceType::kCpu));
  CHECK(r.ggml_cpu_usable == ggml_cpu_usable());
  // A GPU backend with a device is what --backend auto names first.
  for (const DoctorReport::GpuBackend& g : r.gpu_backends) {
    if (!g.devices.empty()) CHECK(r.device.find(g.provider + " GPU") == 0);
  }
  const std::string text = format_doctor_text(r);
  for (const char* label : {"Backends:", "Default:", "Threads:", "AutoTune:", "CPU features:", "Status:"}) {
    CHECK(text.find(label) != std::string::npos);
  }
  CHECK(text.find("this release runs on the CPU only") == std::string::npos);  // stale since GPU support
  auto j = json::parse(format_doctor_json(r));
  CHECK(j.ok() && j->is_object());
  const json::Value* at = j->find("autotune");
  CHECK(at != nullptr && at->is_object() && at->find("cache") != nullptr && at->find("enabled") != nullptr);
  CHECK(j->find("gpu_backends") != nullptr && j->find("gpu_backends")->is_array());
  CHECK(j->find("ggml_threads") != nullptr && j->find("device") != nullptr);
  set_env("DYNALM_AUTOTUNE", "0");
  CHECK(!collect_doctor_report().autotune_enabled);
  set_env("DYNALM_AUTOTUNE", "");
}

// Tokenizer-aware support (e2e-20261019-0022: DeepSeek-Coder safetensors was
// reported supported from its architecture, then failed at its tokenizer):
// the checks use the loader's own code and say which part fails.
void test_tokenizer_support(const std::filesystem::path& dir) {
  // The shared GGUF rule (load and `pull --check`).
  CHECK(gguf::check_tokenizer_kind("gpt2", "qwen2").ok());
  CHECK(gguf::check_tokenizer_kind("gpt2", "").ok());  // no pre key: the GPT-2 split
  CHECK(gguf::check_tokenizer_kind("llama", "").ok());
  CHECK(gguf::check_tokenizer_kind("gpt2", "deepseek-coder").ok());
  CHECK(!gguf::check_tokenizer_kind("gpt2", "jais").ok());
  CHECK(!gguf::check_tokenizer_kind("rwkv", "").ok());

  // GGUF header peek: architecture and tokenizer keys, and what a short read misses.
  const std::vector<uint8_t> tiny = test::tiny_model_gguf();
  auto pk = peek_gguf_header(std::as_bytes(std::span(tiny)));
  CHECK(pk.ok() && pk->architecture == "qwen2" && pk->tokenizer_model == "gpt2" && pk->tokenizer_pre == "qwen2");
  auto short_pk = peek_gguf_header(std::as_bytes(std::span(tiny).first(64)));
  CHECK(short_pk.ok() && !short_pk->has_tokenizer_model);
  CHECK(peek_gguf_architecture(std::as_bytes(std::span(tiny))).value() == "qwen2");

  // A GGUF with an unknown pre-tokenizer: supported architecture, unsupported tokenizer.
  test::TinyModelSpec bad;
  bad.pre = "jais";
  const std::string bad_path = (dir / "tiny-badpre.gguf").string();
  CHECK(test::write_file(bad_path, test::tiny_model_gguf(bad)));
  auto bf = gguf::GgufFile::open(bad_path);
  CHECK(bf.ok());
  CHECK(gguf_support_status(**bf).find("unsupported tokenizer") == 0);
  CHECK(!gguf_tokenizer_support(**bf).ok());
  CHECK(!load_model(bad_path).ok());  // the load agrees with the check
  auto good = gguf::GgufFile::open(g_model);
  CHECK(good.ok() && gguf_support_status(**good) == "ok");
  CHECK(gguf_tokenizer_support(**good).value() == "byte-level BPE, pre-tokenizer qwen2");

  // Hugging Face tokenizer.json variants (config.json + tokenizer.json, no weights).
  json::Object vocab;
  const std::vector<std::string> toks = test::byte_tokens();
  for (size_t i = 0; i < toks.size(); ++i) vocab[toks[i]] = static_cast<double>(i);
  auto split = [](const std::string& re) {
    return json::Value(json::Object{{"type", "Split"}, {"pattern", json::Object{{"Regex", re}}}, {"behavior", "Isolated"},
                                    {"invert", false}});
  };
  const json::Value byte_level(json::Object{{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}});
  auto hf_dir = [&](const std::string& name, const json::Value* pre, const std::string& model_type,
                    const char* raw = nullptr) {
    const std::filesystem::path d = dir / name;
    std::filesystem::create_directories(d);
    CHECK(write_text((d / "config.json").string(), "{\"model_type\": \"llama\"}"));
    if (raw != nullptr) {
      CHECK(write_text((d / "tokenizer.json").string(), raw));
    } else {
      json::Object tj{{"model", json::Object{{"type", model_type}, {"vocab", vocab}, {"merges", json::Array{}}}}};
      if (pre != nullptr) tj["pre_tokenizer"] = *pre;
      CHECK(write_text((d / "tokenizer.json").string(), json::dump(json::Value(std::move(tj)))));
    }
    return d.string();
  };
  const std::string qwen2_re =
      R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
  const json::Value qwen2(json::Object{{"type", "Sequence"}, {"pretokenizers", json::Array{split(qwen2_re), byte_level}}});
  auto ok = hf_tokenizer_support(hf_dir("hf-qwen2", &qwen2, "BPE"));
  CHECK(ok.ok() && ok->find("pre-tokenizer qwen2") != std::string::npos);
  // DeepSeek-Coder-1.3B's exact pre-tokenizer (huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct).
  const json::Value deepseek(json::Object{
      {"type", "Sequence"},
      {"pretokenizers", json::Array{split("[\r\n]"), split(R"(\s?\p{L}+)"), split(R"(\s?\p{P}+)"),
                                    split("[一-龥ࠀ-一가-퟿]+"),
                                    json::Value(json::Object{{"type", "Digits"}, {"individual_digits", true}}),
                                    byte_level}}});
  auto ds = hf_tokenizer_support(hf_dir("hf-deepseek", &deepseek, "BPE"));
  CHECK(!ds.ok() && ds.status().message().find("Split+Split+Split+Split+Digits+ByteLevel") != std::string::npos);
  CHECK(!hf_tokenizer_support(hf_dir("hf-malformed", nullptr, "BPE", "{not json")).ok());
  auto wp = hf_tokenizer_support(hf_dir("hf-wordpiece", &qwen2, "WordPiece"));
  CHECK(!wp.ok() && wp.status().message().find("BPE only") != std::string::npos);
  const std::filesystem::path none = dir / "hf-no-tokenizer";
  std::filesystem::create_directories(none);
  CHECK(write_text((none / "config.json").string(), "{}"));
  CHECK(!hf_tokenizer_support(none.string()).ok());

  // The overall verdict: YES only with all three checked and supported.
  CHECK(support_verdict(true, true, WeightsCheck::kSupported) == "YES");
  CHECK(support_verdict(true, false, WeightsCheck::kAbsent) == "NO (tokenizer)");
  CHECK(support_verdict(false, false, WeightsCheck::kUnsupported) == "NO (architecture, tokenizer, weights)");
  CHECK(support_verdict(true, true, WeightsCheck::kAbsent).find("PARTIAL") == 0);
}

// Mixed prompt/decode steps (DD-079), cost-model (DYNALM_DECODE_PREDICTIVE=1)
// and halving controller (=0), on the scheduler trace (no timing): a decoding
// stream gets its row in every step until it ends, while two long prompts
// arrive; mixed steps stay within the step budget and per-sequence chunk, and
// their prompt share within [protected minimum, prefill budget]; every prompt
// is computed exactly once, in order (contiguous positions), and finishes; a
// lone request afterwards has no mixed steps.
void test_mixed_step_protection(DeviceKind dev) {
  // The mixed-step controller itself: prefill bursts (on by default where the
  // CPU runs prefill on SME) would keep the prompts out of A's steps.
  set_env("DYNALM_PREFILL_BURST_MS", "0");
  for (const char* predictive : {"1", "0"}) {
    set_env("DYNALM_DECODE_PREDICTIVE", predictive);
    auto e = make_engine(dev, /*prefix_cache=*/false, /*solo=*/-1, /*trace=*/true);
    const SchedulerConfig cfg = e->scheduler_config();
    CHECK(cfg.decode_protect_predictive == (predictive[0] == '1'));
    auto a = e->generate_text(kPrompts[0], false, greedy(160));
    CHECK(a.ok());
    StreamEvent ev;
    CHECK((*a)->next(ev, std::chrono::milliseconds(60000)));  // A is decoding
    auto b = e->generate_text(std::string(900, 'z'), false, greedy(4));
    auto c = e->generate_text(std::string(600, 'q'), false, greedy(4));
    CHECK(b.ok() && c.ok());
    const Out oa = drain(*a), ob = drain(*b), oc = drain(*c);
    CHECK(oa.finish == StreamFinish::kLength && ob.finish == StreamFinish::kLength && oc.finish == StreamFinish::kLength);
    CHECK(ob.tokens == 4 && oc.tokens == 4);
    const uint64_t a_id = (*a)->id();
    std::map<uint64_t, int32_t> next_pos;  // per prompt: the first position not yet computed
    bool a_started = false, a_done = false;
    int mixed = 0;
    for (const StepTrace& st : e->take_step_trace()) {
      bool has_a = false;
      for (const StepTraceRow& r : st.rows) {
        if (r.request_id == a_id && r.decode) has_a = true;
        if (r.decode) continue;
        if (!st.solo) CHECK(r.rows <= std::max(cfg.max_prefill_chunk, 1));
        auto [it, fresh] = next_pos.try_emplace(r.request_id, 0);
        if (r.request_id != a_id) CHECK(r.start_pos == it->second);  // in order, nothing skipped or repeated
        it->second = r.start_pos + r.rows;
      }
      if (has_a) a_started = true;
      if (a_started && !a_done && !has_a) a_done = true;  // A has finished
      if (a_done) CHECK(!has_a);                          // never a step without A mid-stream
      if (st.decode_rows > 0 && st.prefill_rows > 0) {
        ++mixed;
        CHECK(!st.solo);
        CHECK(st.prefill_rows <= st.prefill_budget && st.prefill_budget <= cfg.prefill_token_budget);
        CHECK(st.prefill_budget >= cfg.protected_prefill_min);
      }
    }
    CHECK(mixed > 0);  // the prompts were prefilled while A decoded
    const uint64_t b_id = (*b)->id(), c_id = (*c)->id();
    CHECK(next_pos.count(b_id) && next_pos.count(c_id) && next_pos[b_id] > next_pos[c_id]);  // 900 > 600 chars
    const Out alone = gen(*e, kPrompts[3], 8);
    CHECK(alone.finish == StreamFinish::kLength);
    for (const StepTrace& st : e->take_step_trace()) CHECK(!(st.decode_rows > 0 && st.prefill_rows > 0));
  }
  set_env("DYNALM_DECODE_PREDICTIVE", "");
  set_env("DYNALM_PREFILL_BURST_MS", "");
}

// JSON numbers: 15 digits when they read back as the same double, else 17.
void test_json_numbers() {
  CHECK(json::dump(json::Value(0.1)) == "0.1");
  CHECK(json::dump(json::Value(-0.56)) == "-0.56");
  CHECK(json::dump(json::Value(1e-7)) == "1e-07");
  CHECK(json::dump(json::Value(3.0)) == "3");
  // Values that need more than 15 digits, and the ends of the range, lose nothing.
  for (double d : {0.1 + 0.2, 1.0 / 3.0, 2.0 / 3.0, 5e-324, 2.2250738585072014e-308,
                   1.7976931348623157e308, static_cast<double>(0.1f)}) {
    for (double v : {d, -d}) {
      auto back = json::parse(json::dump(json::Value(v)));
      CHECK(back.ok() && back->is_number() && back->as_number() == v);
    }
  }
}

// Structured output (sampling/json_constraint): the matcher on whole
// documents, schema compilation errors, and the vocabulary mask, which must
// agree with the per-token check on every token at every step.
void test_json_constraint() {
  auto grammar = [](const char* schema) {
    if (schema == nullptr) return JsonGrammar::compile(nullptr);
    auto v = json::parse(schema);
    CHECK(v.ok());
    return JsonGrammar::compile(&*v);
  };
  auto vocab = VocabBytes::from_bytes({"", "x"});
  // 1: every byte accepted and the document complete; 0: a byte rejected; 2: valid prefix only.
  auto match = [&](const char* schema, std::string_view text) {
    auto g = grammar(schema);
    CHECK(g.ok());
    JsonConstraint c(*g, vocab, {0});
    JsonConstraint::State s = c.state();
    for (char ch : text) {
      if (!c.feed(s, static_cast<uint8_t>(ch))) return 0;
    }
    return c.can_finish(s) ? 1 : 2;
  };
  // json_object: any object.
  CHECK(match(nullptr, R"({"a": [1, -2.5e3, true, false, null, {"b": "x\né \"q\""}], "c": {}})") == 1);
  CHECK(match(nullptr, "{}") == 1);
  CHECK(match(nullptr, "{ \n\t}") == 1);
  CHECK(match(nullptr, "[1]") == 0);          // the root is an object
  CHECK(match(nullptr, R"({"a" 1})") == 0);
  CHECK(match(nullptr, R"({"a":1,})") == 0);
  CHECK(match(nullptr, R"({"a":01})") == 0);
  CHECK(match(nullptr, R"({"a":tru})") == 0);
  CHECK(match(nullptr, "{} ") == 0);          // nothing after the document
  CHECK(match(nullptr, R"({"a":"x)") == 2);
  CHECK(match(nullptr, "{\"a\":\"\x01\"}") == 0);  // control character in a string
  CHECK(match(nullptr, R"({"a":"\q"})") == 0);
  CHECK(match(nullptr, ("{" + std::string(32, ' ') + "}").c_str()) == 1);
  CHECK(match(nullptr, ("{" + std::string(33, ' ') + "}").c_str()) == 0);  // whitespace run limit
  CHECK(match(nullptr, " {}") == 0);                                       // nothing before the document
  std::string deep = "{\"a\":";
  for (int i = 0; i < 40; ++i) deep += "[";
  CHECK(match(nullptr, deep) == 0);  // depth limit
  // A schema: required keys in any order, no unknown or repeated keys, integer.
  const char* person = R"({"type":"object","additionalProperties":false,"required":["name","age"],
      "properties":{"name":{"type":"string","description":"full name"},"age":{"type":"integer"},
                    "tags":{"type":"array","items":{"type":"string"}},"ok":{"type":"boolean"}}})";
  CHECK(match(person, R"({"name": "Bo", "age": 30})") == 1);
  CHECK(match(person, R"({"age":30,"tags":["a","b"],"name":"Bo","ok":true})") == 1);
  CHECK(match(person, R"({"name":"Bo"})") == 0);           // "age" is required
  CHECK(match(person, R"({"name":"Bo","nick":"B"})") == 0);  // unknown key
  CHECK(match(person, R"({"name":"Bo","name":"B"})") == 0);  // repeated key
  CHECK(match(person, R"({"name":"Bo","age":1.5})") == 0);   // integer
  CHECK(match(person, R"({"name":"Bo","age":30,"tags":[1]})") == 0);
  // enum / const, type lists, anyOf.
  const char* color = R"({"enum":["red","green",1,12]})";
  CHECK(match(color, "\"red\"") == 1);
  CHECK(match(color, "1") == 1);
  CHECK(match(color, "12") == 1);
  CHECK(match(color, "\"blue\"") == 0);
  CHECK(match(color, "2") == 0);
  CHECK(match(R"({"const":"x"})", "\"x\"") == 1);
  // Fractions in their usual form: 0.1, not 0.10000000000000001.
  CHECK(match(R"({"enum":[0.1,0.25,2]})", "0.1") == 1);
  CHECK(match(R"({"enum":[0.1,0.25,2]})", "0.25") == 1);
  CHECK(match(R"({"const":-2.7})", "-2.7") == 1);
  CHECK(match(R"({"type":["string","null"]})", "null") == 1);
  CHECK(match(R"({"type":["string","null"]})", "\"n\"") == 1);
  CHECK(match(R"({"type":["string","null"]})", "1") == 0);
  CHECK(match(R"({"anyOf":[{"type":"object","properties":{"a":{"type":"number"}}},{"type":"array"}]})",
              R"({"a":-0.5e-3})") == 1);
  CHECK(match(R"({"type":"number"})", "-") == 2);
  CHECK(match(R"({"type":"number"})", "-0.5") == 1);
  CHECK(match(R"({"type":"object","properties":{"a\"b":{"type":"null"}}})", R"({"a\"b":null})") == 1);
  // Refused, not ignored.
  CHECK(!grammar(R"({"type":"string","pattern":"^a"})").ok());
  CHECK(!grammar(R"({"anyOf":[{"type":"string"},{"enum":["a"]}]})").ok());  // both start with '"'
  CHECK(!grammar(R"({"type":"object","properties":{"a":{}},"required":["b"]})").ok());
  CHECK(!grammar(R"({"type":"object","properties":{"a":{}},"additionalProperties":true})").ok());
  CHECK(!grammar(R"({"type":"tuple"})").ok());
  CHECK(!grammar(R"({"enum":[]})").ok());

  // The mask agrees with allows() for every token, at every step of random
  // walks over a vocabulary of JSON fragments (shared prefixes on purpose).
  std::vector<std::string> pieces = {"", "{", "}", "[", "]", "\"", ":", ",", " ", "\n", "a", "b", "1", "0", ".",
                                     "e", "-", "true", "false", "null", "\\", "u", "\":", "\",", "{\"", "\"}"};
  Rng rng(7);
  std::vector<std::string> bytes = {"" /* end of generation */, "<|ctl|>"};
  bytes[1].clear();  // a control token: no bytes
  while (bytes.size() < 3000) {
    std::string tok;
    const int len = 1 + static_cast<int>(rng.next() % 4);
    for (int i = 0; i < len; ++i) tok += pieces[1 + rng.next() % (pieces.size() - 1)];
    bytes.push_back(tok);
  }
  auto big = VocabBytes::from_bytes(bytes);
  int finished = 0, longest = 0;
  for (const char* schema : {static_cast<const char*>(nullptr), person}) {
    auto g = grammar(schema);
    CHECK(g.ok());
    for (int walk = 0; walk < 20; ++walk) {
      JsonConstraint c(*g, big, {0});
      for (int step = 0; step < 40; ++step) {
        std::vector<float> logits(bytes.size(), 0.0f);
        const bool any = c.mask(logits);
        std::vector<TokenId> allowed;
        for (TokenId id = 0; id < static_cast<TokenId>(bytes.size()); ++id) {
          const bool masked_in = logits[static_cast<size_t>(id)] == 0.0f;
          CHECK(masked_in == c.allows(id));
          if (masked_in) allowed.push_back(id);
        }
        CHECK(any == !allowed.empty());
        if (allowed.empty()) break;
        // Prefer ending when allowed, so walks finish documents too.
        const bool end = c.allows(0) && rng.next() % 2 == 0;
        const TokenId pick = end ? 0 : allowed[rng.next() % allowed.size()];
        c.accept(pick);
        longest = std::max(longest, step + 1);
        if (pick == 0) {  // end of generation: only once complete
          ++finished;
          break;
        }
      }
    }
  }
  std::printf("  json mask walks: %d documents completed, longest walk %d tokens\n", finished, longest);
  CHECK(finished > 0 && longest >= 20);
  // Once complete, only end-of-generation is allowed.
  auto g = grammar(nullptr);
  JsonConstraint done(*g, VocabBytes::from_bytes({"", "{", "}", "{}"}), {0});
  CHECK(!done.allows(0) && done.allows(1) && !done.allows(2) && done.allows(3));
  done.accept(3);
  CHECK(done.complete() && done.allows(0) && !done.allows(1) && !done.allows(3));
}

// SHA-256 against the FIPS 180-4 / NIST test vectors, split updates, a file,
// and the Hugging Face X-Linked-ETag header parse used by `dynalm pull`.
void test_sha256(const std::filesystem::path& dir) {
  auto hex = [](std::string_view s) {
    Sha256 h;
    h.update(s);
    return h.hex_digest();
  };
  CHECK(hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  const std::string million(1000000, 'a');
  CHECK(hex(million) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
  // Every length 0..200 hashed whole equals the same bytes fed in odd-sized pieces.
  std::string msg;
  for (int i = 0; i < 200; ++i) msg.push_back(static_cast<char>(i * 7 + 3));
  for (size_t len = 0; len <= msg.size(); ++len) {
    Sha256 split;
    for (size_t p = 0; p < len;) {
      const size_t step = std::min<size_t>(len - p, 1 + (p * 13) % 71);
      split.update(std::string_view(msg).substr(p, step));
      p += step;
    }
    CHECK(split.hex_digest() == hex(std::string_view(msg).substr(0, len)));
  }
  const auto file = (dir / "sha.bin").string();
  CHECK(test::write_file(file, std::vector<uint8_t>(million.begin(), million.end())));
  auto fh = sha256_file(file);
  CHECK(fh.ok() && *fh == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
  CHECK(!sha256_file((dir / "missing.bin").string()).ok());
  // The header as curl -I -L writes it: a redirect response, then the CDN's.
  const std::string headers =
      "HTTP/2 302 \r\nlocation: https://cdn.example/x\r\nX-Linked-Size: 491400032\r\n"
      "x-linked-etag: \"74A4DA8C9FDBCD15BD1F6D01D621410D31C6FC00986F5EB687824E7B93D7A9DB\"\r\n\r\n"
      "HTTP/2 200 \r\netag: \"abc\"\r\n\r\n";
  CHECK(linked_etag_sha256(headers) == "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db");
  CHECK(linked_etag_sha256("HTTP/2 200\r\netag: \"abc\"\r\n").empty());  // no linked ETag (not an LFS file)
  CHECK(linked_etag_sha256("x-linked-etag: \"0123456789abcdef0123456789abcdef01234567\"\r\n").empty());  // git SHA-1
  CHECK(linked_etag_sha256("x-linked-etag: W/\"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db\"\r\n").empty());
  CHECK(linked_etag_sha256("x-linked-etag: \"zz a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db\"\r\n").empty());
}

// ChildProcess: extra environment reaches the child, output goes to the log,
// a finished child reports its exit code, and stop() ends a running one.
void test_child_process(const std::filesystem::path& dir) {
  const std::string log = (dir / "child.log").string();
#if defined(_WIN32)
  const char* comspec = std::getenv("COMSPEC");
  const std::string sh = comspec != nullptr ? comspec : "C:\\Windows\\System32\\cmd.exe";
  const std::vector<std::string> echo = {sh, "/c", "echo %DYNALM_CHILD_TEST%"};
  const std::vector<std::string> sleeper = {sh, "/c", "ping -n 30 127.0.0.1 >NUL"};
#else
  const std::vector<std::string> echo = {"/bin/sh", "-c", "echo \"$DYNALM_CHILD_TEST\"; exit 3"};
  const std::vector<std::string> sleeper = {"/bin/sh", "-c", "sleep 30"};
#endif
  auto c = ChildProcess::start(echo, {{"DYNALM_CHILD_TEST", "hello child"}}, log);
  CHECK(c.ok());
  for (int i = 0; i < 200 && (*c)->running(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  CHECK(!(*c)->running());
#if !defined(_WIN32)
  CHECK((*c)->stop() == 3);
#endif
  std::ifstream in(log);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  CHECK(text.find("hello child") != std::string::npos);
  auto s = ChildProcess::start(sleeper, {}, "");
  CHECK(s.ok() && (*s)->running());
  const auto t0 = std::chrono::steady_clock::now();
  (*s)->stop(2000);
  CHECK(!(*s)->running());
  CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
  CHECK(!ChildProcess::start({(dir / "no-such-program").string()}, {}, "").ok());
}

// dynalm cpu-report: the measurement plan per CPU, model choice, the pinned
// llama.cpp asset, the agreement verdict and the report.
// The expert cache (--experts-from-disk) changes where expert weights are
// read from, never what is computed: logits are bit-identical to the mapped
// weights, with a cache so small that every step evicts, through prefill
// chunks and decode steps; text through the engine at 1 and 4 concurrent
// requests is identical too; a cache below one layer's experts is refused.
void test_expert_cache(const std::filesystem::path& dir) {
  test::TinyModelSpec spec;
  spec.experts = 16;
  spec.experts_used = 4;
  spec.layers = 3;
  const std::string path = (dir / "tiny-moe.gguf").string();
  CHECK(test::write_file(path, test::tiny_model_gguf(spec)));

  // Transformer level: the same tokens through two instances, one with the cache.
  auto model = load_model(path);
  CHECK(model.ok());
  const ModelConfig& c = (*model)->config;
  CHECK(c.moe.num_experts == 16 && c.moe.experts_per_token == 4);
  ThreadPool pool(2);
  auto dev = create_device(DeviceKind::kCpu, pool);
  CHECK(dev.ok());
  auto plain = Transformer::create(c, (*model)->weights, **dev, 64, 512);
  auto cached = Transformer::create(c, (*model)->weights, **dev, 64, 512);
  CHECK(plain.ok() && cached.ok());
  ExpertCache::Options eo;
  eo.budget_bytes = 1;  // too small: refused with the minimum
  Status small = (*cached)->enable_expert_cache(eo);
  CHECK(!small.ok() && small.message().find("--expert-cache is too small") != std::string::npos);
  // One layer's experts plus 2 slots: almost every acquire evicts.
  eo.budget_bytes = int64_t{1} << 40;
  CHECK((*cached)->enable_expert_cache(eo).ok());
  const int64_t slot = (*cached)->expert_cache()->slot_bytes();
  eo.budget_bytes = slot * (16 + 2);
  eo.chunk_bytes = 1 << 16;  // several chunks per expert part
  CHECK((*cached)->enable_expert_cache(eo).ok());
  CHECK((*cached)->expert_cache()->slots() == 18);
  CHECK((*cached)->expert_cache()->expert_bytes() > 0);

  auto run = [&](Transformer& t, std::vector<std::vector<float>>& all) {
    auto kv = KvBlockPool::create(kv_geometry_for(c, DType::kF16, 16, 256), **dev);
    CHECK(kv.ok());
    std::vector<int32_t> blocks;
    for (int i = 0; i < 16; ++i) {
      auto b = (*kv)->allocate();
      CHECK(b.ok());
      blocks.push_back(*b);
    }
    std::vector<float> logits(static_cast<size_t>(c.vocab_size));
    // A 40-token prompt in chunks of 17 / 23, then 12 decode steps.
    std::vector<TokenId> toks;
    for (int i = 0; i < 40; ++i) toks.push_back(static_cast<TokenId>((i * 37 + 11) % 256));
    std::vector<int32_t> pos(40);
    for (int i = 0; i < 40; ++i) pos[static_cast<size_t>(i)] = i;
    CHECK(t.forward(std::span(toks).first(17), std::span(pos).first(17), **kv, blocks, logits).ok());
    all.push_back(logits);
    CHECK(t.forward(std::span(toks).subspan(17), std::span(pos).subspan(17), **kv, blocks, logits).ok());
    all.push_back(logits);
    for (int32_t p = 40; p < 52; ++p) {
      const auto next = static_cast<TokenId>(std::max_element(logits.begin(), logits.end()) - logits.begin());
      const TokenId tk[1] = {next};
      const int32_t ps[1] = {p};
      CHECK(t.forward(tk, ps, **kv, blocks, logits).ok());
      all.push_back(logits);
    }
  };
  std::vector<std::vector<float>> a, b;
  run(**plain, a);
  run(**cached, b);
  CHECK(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    CHECK(std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) == 0);
  }
  const ExpertCache::Stats st = (*cached)->expert_cache()->stats();
  CHECK(st.misses > 0 && st.evictions > 0 && st.bytes_read > 0 && st.hits > 0);
  CHECK(st.prefetched > 0);  // next-layer prediction ran (DYNALM_EXPERT_PREFETCH unset)

  // Shared reads across users (#6): one step of 4 sequences reads each
  // expert of each layer at most once, whatever number of rows use it.
  {
    auto t = Transformer::create(c, (*model)->weights, **dev, 64, 512);
    CHECK(t.ok());
    ExpertCache::Options big;
    big.budget_bytes = slot * 16 * c.num_layers;  // every expert fits: no eviction
    CHECK((*t)->enable_expert_cache(big).ok());
    auto kv = KvBlockPool::create(kv_geometry_for(c, DType::kF16, 16, 256), **dev);
    CHECK(kv.ok());
    std::vector<std::vector<int32_t>> tables(4);
    std::vector<std::vector<TokenId>> toks(4);
    std::vector<SeqBatch> seqs;
    for (int s = 0; s < 4; ++s) {
      auto blk = (*kv)->allocate();
      CHECK(blk.ok());
      tables[static_cast<size_t>(s)] = {*blk};
      for (int i = 0; i < 6; ++i) toks[static_cast<size_t>(s)].push_back(static_cast<TokenId>((s * 61 + i * 7) % 256));
    }
    for (int s = 0; s < 4; ++s) seqs.push_back({toks[static_cast<size_t>(s)], 0, tables[static_cast<size_t>(s)], true, 1});
    std::vector<float> logits(static_cast<size_t>(4 * c.vocab_size));
    CHECK((*t)->forward_batch(seqs, **kv, logits).ok());
    const ExpertCache::Stats one = (*t)->expert_cache()->stats();
    const int64_t reads = one.misses + one.prefetched;  // every expert read is one of these
    CHECK(reads > 0 && reads <= 16 * c.num_layers);
    CHECK(one.bytes_read <= 16 * c.num_layers * slot);
  }

  // Engine level: same text with and without the cache, alone and 4 at once.
  auto open = [&](int64_t cache, int32_t spec_k = 0) {
    EngineOptions o;
    o.model_path = path;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = 1024;
    o.expert_cache_bytes = cache;
    o.scheduler.spec_k = spec_k;
    auto e = Engine::create(o);
    if (!e.ok()) std::fprintf(stderr, "expert cache engine: %s\n", e.status().to_string().c_str());
    CHECK(e.ok());
    return std::move(*e);
  };
  auto ref = open(0), ec = open(slot * 17);
  for (const std::string& p : kPrompts) CHECK(gen(*ref, p, 12).text == gen(*ec, p, 12).text);
  {
    // Prompt-lookup drafts sized by cost (spec_cost_aware, on with the cache): same text.
    auto spec = open(slot * 17, 4);
    const std::string rep_prompt = "one two three four one two three four one two three";
    CHECK(gen(*ref, rep_prompt, 24).text == gen(*spec, rep_prompt, 24).text);
    for (const std::string& p : kPrompts) CHECK(gen(*ref, p, 12).text == gen(*spec, p, 12).text);
  }
  std::vector<std::shared_ptr<RequestStream>> rs, es;
  for (const std::string& p : kPrompts) {
    auto x = ref->generate_text(p, false, greedy(10));
    auto y = ec->generate_text(p, false, greedy(10));
    CHECK(x.ok() && y.ok());
    rs.push_back(*x);
    es.push_back(*y);
  }
  for (size_t i = 0; i < rs.size(); ++i) CHECK(drain(rs[i]).text == drain(es[i]).text);
  // Not a MoE model: refused.
  const std::string dense_path = (dir / "tiny-dense-for-experts.gguf").string();
  CHECK(test::write_file(dense_path, test::tiny_model_gguf()));
  EngineOptions dense;
  dense.model_path = dense_path;
  dense.expert_cache_bytes = int64_t{1} << 30;
  auto d = Engine::create(dense);
  CHECK(!d.ok() && d.status().message().find("not a mixture-of-experts model") != std::string::npos);
}

// Prompt cache on disk (--prompt-cache): a second engine (a restart) loads
// the prompt's KV blocks from files and writes the same text as an engine
// without any cache; files from another model are never used.
void test_prompt_cache_disk(const std::filesystem::path& dir) {
  const std::filesystem::path pc = dir / "prompt-cache";
  std::filesystem::remove_all(pc);
  const std::string path = (dir / "tiny-pc.gguf").string();
  CHECK(test::write_file(path, test::tiny_model_gguf()));
  auto open = [&](bool cache) {
    EngineOptions o;
    o.model_path = path;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = 2048;
    o.int8_decode_rows = 0;  // outputs independent of how rows are batched (DD-031)
    if (cache) o.scheduler.prompt_cache_dir = pc.string();
    auto e = Engine::create(o);
    CHECK(e.ok());
    return std::move(*e);
  };
  const std::string prompt = kPrompts[3] + " " + kShared + kPrompts[0];  // several full blocks
  auto ref = open(false);
  const std::string want = gen(*ref, prompt, 16).text;
  {
    auto first = open(true);
    CHECK(gen(*first, prompt, 16).text == want);
    CHECK(first->stats().prefix.disk_loaded_blocks == 0);
  }  // destroying the engine writes every queued block
  size_t files = 0;
  for (const auto& d : std::filesystem::recursive_directory_iterator(pc)) files += d.path().extension() == ".kvb";
  CHECK(files >= 8);
  auto second = open(true);
  CHECK(gen(*second, prompt, 16).text == want);
  CHECK(second->stats().prefix.disk_loaded_blocks >= 8);
  // Another model: its own directory, nothing loaded.
  test::TinyModelSpec other;
  other.seed = 99;
  const std::string other_path = (dir / "tiny-pc-other.gguf").string();
  CHECK(test::write_file(other_path, test::tiny_model_gguf(other)));
  EngineOptions o;
  o.model_path = other_path;
  o.backend = DeviceKind::kCpu;
  o.threads = 2;
  o.kv_tokens = 2048;
  o.scheduler.prompt_cache_dir = pc.string();
  auto third = Engine::create(o);
  CHECK(third.ok());
  (void)gen(**third, prompt, 4);
  CHECK((*third)->stats().prefix.disk_loaded_blocks == 0);
}

void test_radix_insert_full(KvBlockPool& pool);

// KV spilled to disk (#13): with a KV pool too small for 4 concurrent
// requests, the scheduler preempts; a preempted request's full blocks (prompt
// and generated) were saved by the prompt cache, so on resuming they come
// back from disk instead of being recomputed. Text equals a roomy engine's.
void test_kv_spill_disk(const std::filesystem::path& dir) {
  const std::filesystem::path pc = dir / "kv-spill";
  std::filesystem::remove_all(pc);
  const std::string path = (dir / "tiny-spill.gguf").string();
  CHECK(test::write_file(path, test::tiny_model_gguf()));
  auto open = [&](int64_t kv_tokens, bool cache) {
    EngineOptions o;
    o.model_path = path;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = kv_tokens;
    o.int8_decode_rows = 0;  // outputs independent of batching (DD-031)
    if (cache) o.scheduler.prompt_cache_dir = pc.string();
    auto e = Engine::create(o);
    CHECK(e.ok());
    return std::move(*e);
  };
  auto roomy = open(4096, false), tight = open(320, true);
  std::vector<std::string> prompts;
  for (int i = 0; i < 4; ++i) prompts.push_back(kPrompts[static_cast<size_t>(i)] + " " + kShared.substr(0, 40 + 10 * i));
  auto run = [&](Engine& e) {
    std::vector<std::shared_ptr<RequestStream>> ss;
    for (const std::string& p : prompts) {
      auto s = e.generate_text(p, false, greedy(48));
      CHECK(s.ok());
      ss.push_back(*s);
    }
    std::vector<std::string> out;
    for (auto& s : ss) out.push_back(drain(s).text);
    return out;
  };
  CHECK(run(*roomy) == run(*tight));
  const EngineStats st = tight->stats();
  CHECK(st.scheduler.preemptions > 0);
  // Whether the preempted request had full blocks to save depends on timing
  // (it may be preempted during its prompt); the spill itself is checked
  // deterministically below.
  // Loads happen once per resume, not on every admission retry (a request
  // holds at most 320 / 16 = 20 blocks).
  CHECK(st.prefix.disk_loaded_blocks <= st.scheduler.preemptions * 20);

  // Spill itself, deterministically: blocks written at preemption come back
  // byte-identical from disk after the memory copies are gone and the pool
  // has been overwritten.
  auto model = load_model(path);
  CHECK(model.ok());
  ThreadPool tp(1);
  auto dev = create_device(DeviceKind::kCpu, tp);
  CHECK(dev.ok());
  auto kv = KvBlockPool::create(kv_geometry_for((*model)->config, DType::kF16, 16, 8 * 16), **dev);
  CHECK(kv.ok());
  KvBlockPool& pool = **kv;
  const std::filesystem::path sd = dir / "spill-unit";
  std::filesystem::remove_all(sd);
  auto cache = make_disk_prefix_cache(make_radix_prefix_cache(pool), pool, sd.string(), 0);
  std::vector<TokenId> toks;
  for (int i = 0; i < 49; ++i) toks.push_back(static_cast<TokenId>((i * 13 + 5) % 256));
  std::vector<int32_t> blocks;
  std::vector<std::vector<std::byte>> want;
  for (int b = 0; b < 3; ++b) {
    auto blk = pool.allocate();
    CHECK(blk.ok());
    blocks.push_back(*blk);
    std::vector<std::byte> data(static_cast<size_t>(pool.block_bytes()));
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::byte>((i * 7 + static_cast<size_t>(b) * 31) & 0xff);
    pool.write_block(*blk, data.data());
    want.push_back(std::move(data));
  }
  cache->insert(toks, blocks, 0, 3);
  cache->spill(toks, blocks, 3);
  for (int32_t b : blocks) pool.release(b);
  CHECK(cache->evict(100) == 3);  // memory copies gone: the pool is all free
  CHECK(pool.free_blocks() == pool.num_blocks());
  {
    std::vector<int32_t> all;
    std::vector<std::byte> zero(static_cast<size_t>(pool.block_bytes()));
    for (int i = 0; i < pool.num_blocks(); ++i) {
      auto b = pool.allocate();
      CHECK(b.ok());
      pool.write_block(*b, zero.data());
      all.push_back(*b);
    }
    for (int32_t b : all) pool.release(b);
  }
  const PrefixCache::Match m = cache->lookup(toks, 48);
  CHECK(m.tokens == 48 && m.blocks.size() == 3);
  std::vector<std::byte> got(static_cast<size_t>(pool.block_bytes()));
  for (size_t b = 0; b < m.blocks.size(); ++b) {
    pool.read_block(m.blocks[b], got.data());
    CHECK(got == want[b]);
  }
  CHECK(cache->stats().disk_loaded_blocks == 3);
  for (int32_t b : m.blocks) pool.release(b);
  cache.reset();
  test_radix_insert_full(pool);
}

// A full radix cache never evicts the node a new block hangs under: here
// another sequence cached the first two blocks and released them, so the
// second one is an unreferenced leaf when a longer copy of the same tokens
// adds a third block below it.
void test_radix_insert_full(KvBlockPool& pool) {
  auto cache = make_radix_prefix_cache(pool, 2);
  std::vector<TokenId> toks;
  for (int i = 0; i < 48; ++i) toks.push_back(static_cast<TokenId>((i * 7 + 3) % 256));
  auto take = [&](int n) {
    std::vector<int32_t> v;
    for (int i = 0; i < n; ++i) {
      auto blk = pool.allocate();
      CHECK(blk.ok());
      v.push_back(*blk);
    }
    return v;
  };
  const std::vector<int32_t> a = take(2);
  cache->insert(toks, a, 0, 2);
  for (int32_t blk : a) pool.release(blk);
  const std::vector<int32_t> b = take(3);
  cache->insert(toks, b, 0, 3);
  CHECK(cache->stats().cached_blocks == 2);
  const PrefixCache::Match m = cache->lookup(toks, 47);
  CHECK(m.tokens == 32 && m.blocks == a);
  for (int32_t blk : m.blocks) pool.release(blk);
  for (int32_t blk : b) pool.release(blk);
  CHECK(cache->evict(100) == 2);
  CHECK(pool.free_blocks() == pool.num_blocks());
}

// A tiny EAGLE-3 head in safetensors (F32 weights, I64 d2t) for the tiny
// model of `layers` layers: random weights, so its drafts are mostly wrong,
// which is the point: the output must still equal plain decoding.
void write_eagle_head(const std::filesystem::path& dir, int64_t H, int64_t vocab, uint32_t seed) {
  std::filesystem::create_directories(dir);
  const int64_t heads = 4, kvh = 2, hd = 32, ff = 256, dv = 64;
  struct T {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
  };
  std::vector<T> ts;
  uint32_t x = seed;
  auto rnd = [&]() {
    x = x * 1664525u + 1013904223u;
    return (static_cast<float>(x >> 8) / 16777216.0f - 0.5f) * 0.2f;
  };
  auto f32 = [&](const std::string& n, std::vector<int64_t> shape, bool ones = false) {
    int64_t cnt = 1;
    for (int64_t d : shape) cnt *= d;
    std::vector<uint8_t> data(static_cast<size_t>(cnt) * 4);
    for (int64_t i = 0; i < cnt; ++i) {
      const float v = ones ? 1.0f + rnd() : rnd();
      std::memcpy(data.data() + i * 4, &v, 4);
    }
    ts.push_back({n, "F32", std::move(shape), std::move(data)});
  };
  f32("fc.weight", {H, 3 * H});
  f32("midlayer.self_attn.q_proj.weight", {heads * hd, 2 * H});
  f32("midlayer.self_attn.k_proj.weight", {kvh * hd, 2 * H});
  f32("midlayer.self_attn.v_proj.weight", {kvh * hd, 2 * H});
  f32("midlayer.self_attn.o_proj.weight", {H, heads * hd});
  f32("midlayer.mlp.gate_proj.weight", {ff, H});
  f32("midlayer.mlp.up_proj.weight", {ff, H});
  f32("midlayer.mlp.down_proj.weight", {H, ff});
  f32("lm_head.weight", {dv, H});
  f32("midlayer.hidden_norm.weight", {H}, true);
  f32("midlayer.input_layernorm.weight", {H}, true);
  f32("midlayer.post_attention_layernorm.weight", {H}, true);
  f32("norm.weight", {H}, true);
  std::vector<uint8_t> d2t(static_cast<size_t>(dv) * 8);
  for (int64_t i = 0; i < dv; ++i) {
    const int64_t off = (i * 4) % vocab - i;  // draft id i -> target id (4 i) mod vocab
    std::memcpy(d2t.data() + i * 8, &off, 8);
  }
  ts.push_back({"d2t", "I64", {dv}, std::move(d2t)});
  std::string header = "{";
  uint64_t at = 0;
  for (size_t i = 0; i < ts.size(); ++i) {
    std::string shape;
    for (int64_t d : ts[i].shape) shape += (shape.empty() ? "" : ",") + std::to_string(d);
    header += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[" + shape +
              "],\"data_offsets\":[" + std::to_string(at) + "," + std::to_string(at + ts[i].data.size()) + "]}";
    at += ts[i].data.size();
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';
  std::vector<uint8_t> file(8);
  const uint64_t hl = header.size();
  std::memcpy(file.data(), &hl, 8);
  file.insert(file.end(), header.begin(), header.end());
  for (const T& t : ts) file.insert(file.end(), t.data.begin(), t.data.end());
  CHECK(test::write_file((dir / "model.safetensors").string(), file));
  const std::string cfg = "{\"hidden_size\": " + std::to_string(H) + ", \"num_attention_heads\": 4, \"num_key_value_heads\": 2, "
                          "\"head_dim\": 32, \"intermediate_size\": 256, \"num_hidden_layers\": 1, \"rms_norm_eps\": 1e-6, "
                          "\"rope_theta\": 10000, \"vocab_size\": " + std::to_string(vocab) + ", \"draft_vocab_size\": 64}";
  CHECK(test::write_file((dir / "config.json").string(), std::vector<uint8_t>(cfg.begin(), cfg.end())));
}

// EAGLE-3 drafting (--spec-eagle): greedy text equals plain decoding, alone
// and with 4 concurrent streams and a prefix-cache hit; drafts are scored;
// a head for another hidden size is refused.
void test_eagle3(const std::filesystem::path& dir) {
  test::TinyModelSpec spec;
  spec.layers = 6;
  spec.qwen3 = true;
  const std::string path = (dir / "tiny-eagle-target.gguf").string();
  CHECK(test::write_file(path, test::tiny_model_gguf(spec)));
  auto model = load_model(path);
  CHECK(model.ok());
  const int64_t vocab = (*model)->config.vocab_size;
  write_eagle_head(dir / "eagle-head", 128, vocab, 11);
  auto open = [&](bool eagle) {
    EngineOptions o;
    o.model_path = path;
    o.backend = DeviceKind::kCpu;
    o.threads = 2;
    o.kv_tokens = 2048;
    o.int8_decode_rows = 0;  // outputs independent of how rows are batched (DD-031)
    if (eagle) {
      o.eagle_path = (dir / "eagle-head").string();
      o.scheduler.spec_k = 4;
    }
    auto e = Engine::create(o);
    if (!e.ok()) std::fprintf(stderr, "eagle3 engine: %s\n", e.status().to_string().c_str());
    CHECK(e.ok());
    return std::move(*e);
  };
  auto ref = open(false), eg = open(true);
  for (const std::string& p : kPrompts) CHECK(gen(*ref, p, 24).text == gen(*eg, p, 24).text);
  std::vector<std::shared_ptr<RequestStream>> rs, es;
  for (const std::string& p : kPrompts) {
    auto x = ref->generate_text(kShared + p, false, greedy(20));
    auto y = eg->generate_text(kShared + p, false, greedy(20));
    CHECK(x.ok() && y.ok());
    rs.push_back(*x);
    es.push_back(*y);
  }
  for (size_t i = 0; i < rs.size(); ++i) CHECK(drain(rs[i]).text == drain(es[i]).text);
  CHECK(eg->stats().scheduler.spec_drafted > 0);
  // A head for another model: refused at load.
  write_eagle_head(dir / "eagle-head-other", 64, vocab, 12);
  EngineOptions o;
  o.model_path = path;
  o.eagle_path = (dir / "eagle-head-other").string();
  auto bad = Engine::create(o);
  CHECK(!bad.ok() && bad.status().message().find("hidden size") != std::string::npos);
}

// Split models (llama.cpp's gguf-split, NAME-0000k-of-0000N.gguf): the parts
// load as one model with the same text as the single file, the expert cache
// reads experts from whichever part holds them, and a missing part or a
// later part given first is a clear error.
void test_split_gguf(const std::filesystem::path& dir) {
  test::TinyModelSpec spec;
  spec.experts = 8;
  spec.experts_used = 2;
  spec.layers = 3;
  const std::string whole = (dir / "tiny-split-whole.gguf").string();
  CHECK(test::write_file(whole, test::tiny_model_gguf(spec)));
  const auto parts = test::tiny_model_writer(spec).split(3);
  CHECK(parts.size() == 3);
  std::vector<std::string> paths;
  for (int i = 0; i < 3; ++i) {
    char name[64];
    std::snprintf(name, sizeof(name), "tiny-split-%05d-of-%05d.gguf", i + 1, 3);
    paths.push_back((dir / name).string());
    CHECK(test::write_file(paths.back(), parts[static_cast<size_t>(i)]));
  }
  {
    auto a = load_model(whole);
    auto b = load_model(paths[0]);
    CHECK(a.ok() && b.ok());
    CHECK((*a)->weight_bytes == (*b)->weight_bytes);
    auto open = [&](const std::string& p, int64_t cache) {
      EngineOptions o;
      o.model_path = p;
      o.backend = DeviceKind::kCpu;
      o.threads = 2;
      o.kv_tokens = 1024;
      o.expert_cache_bytes = cache;
      auto e = Engine::create(o);
      if (!e.ok()) std::fprintf(stderr, "split gguf: %s\n", e.status().to_string().c_str());
      CHECK(e.ok());
      return std::move(*e);
    };
    auto one = open(whole, 0), split = open(paths[0], 0), split_disk = open(paths[0], int64_t{1} << 30);
    for (const std::string& p : kPrompts) {
      const std::string want = gen(*one, p, 12).text;
      CHECK(gen(*split, p, 12).text == want);
      CHECK(gen(*split_disk, p, 12).text == want);
    }
  }  // the models and engines unmap the parts here: Windows cannot delete a mapped file
  auto later = load_model(paths[1]);
  CHECK(!later.ok() && later.status().message().find("open the first part") != std::string::npos);
  std::error_code ec;
  std::filesystem::remove(paths[2], ec);
  CHECK(!ec);
  auto missing = load_model(paths[0]);
  CHECK(!missing.ok() && missing.status().message().find("part 3") != std::string::npos);
}

// Cost-aware draft length (SchedulerConfig::spec_cost_aware).
void test_choose_draft_length() {
  std::vector<double> none(9, 0.0);
  CHECK(choose_draft_length(0.8, 6, none, 0) == 6);  // nothing measured: k_max
  std::vector<double> flat = {0, 50, 50, 50};
  CHECK(choose_draft_length(0.8, 6, flat, 0) == 6);  // extra rows free: draft all
  std::vector<double> steep = {0, 10, 20, 30};
  CHECK(choose_draft_length(0.5, 6, steep, 0) == 0);  // each row costs a full step: no drafts
  std::vector<double> mild = {0, 100, 110};  // +10 ms per row, extrapolated
  CHECK(choose_draft_length(0.7, 8, mild, 0) == 4);  // 2.773 tokens / 140 ms is the best rate
  CHECK(choose_draft_length(0.0, 8, mild, 0) == 0);  // nothing accepted: drafts only cost
  CHECK(choose_draft_length(0.7, 2, mild, 0) == 2);  // capped by k_max
  CHECK(choose_draft_length(0.7, 0, mild, 0) == 0);
  // A draft model's passes count too: free extra rows but a 20 ms draft pass.
  CHECK(choose_draft_length(0.3, 6, flat, 0, 20.0) == 0);  // 1.3 tokens / 70 ms < 1 / 50 ms
  CHECK(choose_draft_length(0.9, 6, flat, 0, 20.0) == 4);  // 4.095 tokens / 130 ms is the best rate
}

void test_cpu_report() {
  namespace cr = cpu_report;
  auto ids = [](const std::vector<cr::Path>& p) {
    std::string s;
    for (const cr::Path& x : p) s += (s.empty() ? "" : ",") + x.id;
    return s;
  };
  dynacore::CpuFeatures m4;  // Apple M4: SME, DynaCore already the default
  m4.neon = m4.arm_dotprod = m4.arm_i8mm = m4.arm_sme = true;
  auto p = cr::plan_paths(m4, true, 8);
  CHECK(ids(p) == "default,ggml-cpu,qmm-neon_dot,sme-off,llama.cpp");
  CHECK(p[0].score_device == "native" && p[1].score_device == "ggml-cpu" && p.back().llama && p.back().score_device.empty());
  CHECK(p[3].env.size() == 1 && p[3].env[0].first == "DYNACORE_SME" && p[3].env[0].second == "0");
  dynacore::CpuFeatures m3 = m4;  // Apple M3: no SME, ggml the default
  m3.arm_sme = false;
  p = cr::plan_paths(m3, false, 4);
  CHECK(ids(p) == "default,dynacore,qmm-neon_dot,llama.cpp");
  CHECK(p[0].score_device == "ggml-cpu" && p[1].score_device == "native");
  CHECK(p[1].serve_args == std::vector<std::string>({"--backend", "cpu", "--mode", "exact", "-t", "4"}));
  CHECK(p[2].serve_args == p[1].serve_args && p[2].env[0].second == "neon_dot");
  dynacore::CpuFeatures i7;  // Intel Core i7-1255U: AVX2 + AVX-VNNI
  i7.sse42 = i7.avx = i7.avx2 = i7.fma = i7.f16c = i7.avx_vnni = true;
  p = cr::plan_paths(i7, false, 10);
  CHECK(ids(p) == "default,dynacore,vnni,llama.cpp");
  CHECK(p.back().serve_args == std::vector<std::string>({"-ngl", "0", "-t", "10"}));
  CHECK(cr::feature_list(i7) == "sse4.2 avx2 fma f16c avx_vnni" && cr::feature_list(m4) == "neon dotprod i8mm sme");
  CHECK(cr::cpu_family(m4) == "ARM64 NEON + dotprod + i8mm + SME" && cr::cpu_family(m3) == "ARM64 NEON + dotprod + i8mm");
  CHECK(cr::cpu_family(i7) == "x86-64 AVX2 + AVX-VNNI");
  dynacore::CpuFeatures xeon = i7;  // Sapphire Rapids class
  xeon.avx512f = xeon.avx512_vnni = true;
  CHECK(cr::cpu_family(xeon) == "x86-64 AVX-512 + VNNI");
  xeon.amx_int8 = true;
  CHECK(cr::cpu_family(xeon) == "x86-64 AMX" && cr::cpu_family(dynacore::CpuFeatures{}) == "other (no AVX2 or NEON)");

  auto c = cr::choose_models("", false, int64_t{16} << 30);
  CHECK(c.run.size() == 3 && c.skipped.empty() && c.error.empty());
  c = cr::choose_models("", true, int64_t{16} << 30);
  CHECK(c.run.size() == 1 && c.run[0].id == "1.5b");
  c = cr::choose_models("", false, int64_t{8} << 30);  // 8 GB: no 8B
  CHECK(c.run.size() == 2 && c.skipped.size() == 1 && c.skipped[0].starts_with("8b: needs 12 GB"));
  c = cr::choose_models("4b,3b", false, 0);
  CHECK(!c.error.empty());

  CHECK(cr::llama_asset("macos", "arm64").url.ends_with("llama-b11695-bin-macos-arm64.tar.gz"));
  CHECK(cr::llama_asset("windows", "x86_64").zip && cr::llama_asset("windows", "x86_64").sha256.size() == 64);
  CHECK(!cr::llama_asset("linux", "x86_64").zip);
  CHECK(cr::llama_asset("freebsd", "x86_64").url.empty());

  CHECK(cr::accuracy_pass(97.6, 17.66, 17.73));   // the M4 0.5B numbers
  CHECK(!cr::accuracy_pass(93.9, 17.66, 17.73));  // top-1 below llama.cpp's self-agreement floor
  CHECK(!cr::accuracy_pass(97.6, 17.95, 17.73));  // perplexity +1.2 %
  CHECK(!cr::accuracy_pass(97.6, 17.66, 0));       // no llama.cpp perplexity: no pass

  cr::Report r;
  r.dynalm_version = "0.4.0";
  r.cpu_name = "Test CPU";
  r.os = "testos";
  r.features = cr::feature_list(i7);
  r.threads = 10;
  r.llama_source = "b11695";
  r.paths = cr::plan_paths(i7, false, 10);
  r.models = {"1.5b"};
  r.workload.users = {1};
  for (int round = 0; round < 2; ++round) {
    r.points.push_back({"default", "1.5b", 1, round, 50.0 + round, 300, 15, 20, 4, 0});
    r.points.push_back({"llama.cpp", "1.5b", 1, round, 40.0 + round, 400, 16, 18, 4, 0});
  }
  r.accuracy.push_back({"dynacore", "1.5b", true, "", 97.5, 0.0016, 10.1, 10.0, 2550, true});
  r.accuracy.push_back({"vnni", "1.5b", false, "server failed", 0, 0, 0, 0, 0, false});
  const std::string md = cr::to_markdown(r);
  CHECK(md.find("| DynaLM default (ggml kernels) | 1 | 50.5 | 1.25× | 300 ms | 15.0 / 20.0 ms |") != std::string::npos);
  CHECK(md.find("| llama.cpp (llama-server, CPU) | 1 | 40.5 | – |") != std::string::npos);
  CHECK(md.find("97.50 %") != std::string::npos && md.find("not run: server failed") != std::string::npos);
  auto j = json::parse(cr::to_json(r));
  CHECK(j.ok() && j->find("points")->as_array().size() == 4 && j->find("controlled")->as_bool());
  CHECK(j->find("agreement_with_llama_cpp")->as_array()[0].find("pass")->as_bool());
}

int main() {
  const auto dir = std::filesystem::temp_directory_path() / ("dynalm-test-" + test::unique_suffix());
  std::filesystem::create_directories(dir);
  g_model = (dir / "tiny.gguf").string();
  CHECK(test::write_file(g_model, test::tiny_model_gguf()));
  int rc = 0;
  test_json_numbers();
  test_json_constraint();
  test_cpu_report();
  test_expert_cache(dir);
  test_choose_draft_length();
  test_prompt_cache_disk(dir);
  test_kv_spill_disk(dir);
  test_eagle3(dir);
  test_split_gguf(dir);
  std::printf("split GGUF models: same text as one file, expert cache across parts, missing / wrong part errors\n");
  std::printf("EAGLE-3: same text as plain decoding (alone, 4 streams, shared prefix); wrong-size heads refused\n");
  std::printf("KV spilled to disk: preempted requests resume from saved blocks, same text\n");
  std::printf("prompt cache on disk: restart loads the KV blocks, same text; per-model directories\n");
  std::printf("expert cache: bit-identical logits with evictions, same text at 1 and 4 requests, size checks; "
              "cost-aware draft length\n");
  test_child_process(dir);
  std::printf("child processes: environment, log, exit code, stop\n");
  std::printf("cpu-report: plans for M4 / M3 / i7-class CPUs, models, llama.cpp assets, verdict, JSON and Markdown\n");
  std::printf("structured output: JSON matcher, schema subset and refusals, vocabulary mask == per-token check\n");
  test_sha256(dir);
  std::printf("sha256: NIST vectors, split updates, file, Hugging Face X-Linked-ETag\n");
  test_device_plan();
  std::printf("device plan: auto / --gpu / cpu / exact / named, per model and build\n");
  test_predictive_mixed_budget();
  test_sampling();
  std::printf("sampling: greedy and ties, temperature, top-k, top-p, min-p, penalties, seeds, invalid parameters\n");
  test_memory_admission();
  // Isolated from the user's tuning cache (~/.dynalm/autotune.json).
  set_env("DYNALM_AUTOTUNE_CACHE", (dir / "none.json").string());
  test_autotune(dir);
  test_chat_templates();
  test_reasoning(dir);
  std::printf("reasoning replies: <think> split (any piece size), terminal display, reasoning_content, "
              "Qwen4 think control tokens and reply prefix\n");
  test_gpt4o_pretokenizer();
  test_deepseek_pretokenizers();
  test_wpm_normalizer();
  test_ugm_tokenizer();
  test_bos_default(dir);
  test_doctor(dir);
  test_tokenizer_support(dir);
  std::printf("tokenizer support: shared GGUF rule, header peek, GGUF and HF checks by the load path, verdict\n");
  std::printf("doctor: backends, default device, AutoTune state; text and JSON, no model loaded\n");
  std::printf("BOS default without add_bos_token: Llama 3 pre-tokenizers add it, Qwen2 does not\n");
  std::printf("GPT-4o pre-tokenizer (Phi-4-mini, Llama 4): regex cases\n");
  std::printf("chat templates: DeepSeek-Coder, and by model name when the file has none\n");
  std::printf("autotune: modes, versioned cache, invalidation, tuned threads and the opt-out\n");
  std::printf("memory admission: refuses a KV cache that cannot fit, names a --ctx that does\n");
  std::printf("DD-079 predictive mixed-step budget: target, clamps, missing samples\n");
  {
    std::printf("CPU:\n");
    auto e = make_engine(DeviceKind::kCpu);
    test_basic_and_isolation(*e, "cpu");
    std::printf("  determinism, concurrent == alone (shared prefixes included)\n");
    test_prefix_cache_equivalence();
    std::printf("  prefix cache hits == no prefix cache\n");
    test_cancel_deadline_errors(*e);
    std::printf("  cancellation, deadline, invalid requests; later requests unaffected\n");
    test_solo_prefill_never_stalls_decode(DeviceKind::kCpu);
    test_prefill_burst(DeviceKind::kCpu);
    std::printf("  solo prefill never stalls a decoding stream (scheduler trace)\n");
    test_mixed_step_protection(DeviceKind::kCpu);
    if (ggml_cpu_usable()) test_mixed_step_protection(DeviceKind::kGgmlCpu);
    std::printf("  mixed steps (cost model and halving): decode never skipped, budgets and chunks held, prompts in order%s\n",
                ggml_cpu_usable() ? ", native and ggml-cpu" : " (ggml-cpu: SKIP, not usable here)");
    test_memory_bounded(*e);
    std::printf("  memory bounded over repeated requests\n");
    test_structured_output(*e);
    test_speculative_batch(DeviceKind::kCpu, /*exact=*/true);
    std::printf("  speculative decoding in the batch: same text as plain decoding, drafts accepted\n");
    // A draft model: the target itself (drafts mostly accepted) and an unrelated
    // model of the same vocabulary (drafts mostly rejected): the text never changes.
    test_speculative_batch(DeviceKind::kCpu, /*exact=*/true, g_model);
    test::TinyModelSpec other;
    other.seed = 99;
    const std::string other_path = (dir / "tiny-other.gguf").string();
    CHECK(test::write_file(other_path, test::tiny_model_gguf(other)));
    test_speculative_batch(DeviceKind::kCpu, /*exact=*/true, other_path);
    std::printf("  speculative decoding with a draft model (BatchDrafter): same text, matching and unrelated drafts\n");
    test_deepseek(dir);
    std::printf("  DeepSeek MLA + V2/V3 routing: runs on the CPU, attn_kv_b == attn_k_b/attn_v_b, graph devices refuse\n");
    test_qwen3next(dir);
    std::printf("  Qwen3-Next DeltaNet: runs on the CPU, ssm_in == attn_qkv+attn_gate, chunked prefill == one pass\n");
    test_lfm3(dir);
    std::printf("  LFM3: logits == NumPy reference, chunked == one pass, short-conv state across steps and requests\n");
    test_lfm3_audio(dir);
    std::printf("  LFM3-Audio: encoder rows == NumPy reference, bare rows in the prompt, chunked == one pass\n");
    test_qwen4exp(dir);
    std::printf("  qwen4exp: logits == NumPy reference, MTP layer skipped, merged == split weights, "
                "chunked == one pass\n");
    test_qwen4exp_qsa(dir);
    std::printf("  qwen4exp sparse attention past the indexer range: logits == NumPy reference, chunked == one pass\n");
    test_qwen4exp_ple(dir);
    std::printf("  qwen4exp PLE: logits == NumPy reference, chunked / batched == one pass, table in the model, "
                "--engram or beside it\n");
    test_nemochonk(dir);
    std::printf("  NemoChonk: logits == llama.cpp b13759, indexer selection past top_k, chunked == one pass\n");
    test_mrope_kernel();
    test_media_positions();
    test_image_preprocessing();
    test_qwen3vl_image_rows(dir);
    test_vision_engine(dir);
    test_qwen4exp_image_rows(dir);
    std::printf("  image input (Qwen3-VL): M-RoPE kernel == formula, image positions, sizing and resize, image rows "
                "== token rows, chunked == one pass, encoder == NumPy reference, chat with an image, API data URLs; qwen4exp image rows\n");
    test_gemma4(dir);
    test_gemma4_moe(dir);
    test_gemma4_vision(dir);
    test_gemma4_bidirectional_images(dir);
    test_gemma4_audio(dir);
    test_embedding_gemma2(dir);
    std::printf("  Gemma 4: tokenizer, per-layer head sizes / FFN widths, KV sharing, per-layer KV pool, chat format, "
                "chunked == one pass, isolation; gemma4v encoder == NumPy reference, chat with an image; "
                "bidirectional image rows (whole-image chunks, later rows seen, split pass refused), gemma4uv "
                "encoder == NumPy reference, chat with an image; "
                "gemma4a encoder == NumPy reference, chat with audio, input_audio parts; EmbeddingGemma-2\n");
    test_head_dim_without_key_length(dir);
    std::printf("  head size from attn_q when attention.key_length is missing (early Mistral-Nemo files)\n");
    test_fused_qkv(dir, DeviceKind::kCpu);
    if (ggml_cpu_usable()) {
      test_fused_qkv(dir, DeviceKind::kGgmlCpu);
      std::printf("  fused Q|K|V weights (Phi-3) == separate ones, native and ggml-cpu\n");
    } else {
      std::printf("  fused Q|K|V weights (Phi-3) == separate ones, native (ggml-cpu: SKIP, not usable here)\n");
    }
  }
  bool gpu_usable = false;
  // The GPU under test: the first one built in, or DYNACORE_TEST_GPU.
  DeviceKind gpu_kind = DeviceKind::kCpu;
  for (DeviceKind k : compiled_devices()) {
    if (k != DeviceKind::kCpu && gpu_kind == DeviceKind::kCpu) gpu_kind = k;
  }
  if (const char* t = std::getenv("DYNACORE_TEST_GPU"); t != nullptr && *t != '\0') {
    auto k = parse_device_kind(t);
    CHECK(k.ok());
    gpu_kind = *k;
  }
  if (dynacore::ggml_gpu_compiled()) {
    EngineOptions probe;
    probe.model_path = g_model;
    probe.backend = gpu_kind;
    if (auto e = Engine::create(probe); !e.ok()) {
      std::printf("GPU: SKIP (no usable %s device: %s)\n", std::string(device_kind_name(gpu_kind)).c_str(),
                  e.status().to_string().c_str());
    } else {
      e->reset();
      gpu_usable = true;
      std::printf("GPU (%s):\n", std::string(device_kind_name(gpu_kind)).c_str());
      auto g = make_engine(gpu_kind);
      const Out a = gen(*g, kPrompts[0], 24), b = gen(*g, kPrompts[0], 24);
      CHECK(a.finish == StreamFinish::kLength && a.text == b.text);
      std::printf("  generation completes, deterministic\n");
      // Concurrency, shared prefixes and cancellation on the GPU: complete and
      // correct lengths; text equality with solo runs is not promised on the
      // GPU (no batch invariance), so lengths and finish reasons are checked.
      std::vector<std::shared_ptr<RequestStream>> streams;
      for (const auto& p : {kPrompts[0], kPrompts[3], kShared + "one", kShared + "two"}) {
        auto s = g->generate_text(p, false, greedy(24));
        CHECK(s.ok());
        streams.push_back(*s);
      }
      for (auto& s : streams) {
        const Out o = drain(s);
        CHECK(o.finish == StreamFinish::kLength && o.tokens == 24);
      }
      test_cancel_deadline_errors(*g);
      test_solo_prefill_never_stalls_decode(gpu_kind);
      test_mixed_step_protection(gpu_kind);
      std::printf("  concurrent + shared prefixes, cancellation, deadline, solo prefill and mixed-step traces\n");
      test_memory_bounded(*g);
      std::printf("  memory bounded over repeated requests\n");
      test_structured_output(*g);
      // GPU: no batch invariance, so lengths and acceptance, not text equality.
      test_speculative_batch(gpu_kind, /*exact=*/false);
      std::printf("  speculative decoding in the batch: completes, drafts accepted\n");
      test_fused_qkv(dir, gpu_kind);
      std::printf("  fused Q|K|V weights (Phi-3) == separate ones\n");
    }
  } else {
    std::printf("GPU: NOT BUILT (ENABLE_METAL/VULKAN/CUDA=OFF)\n");
  }
  test_scheduler_profile(gpu_usable, gpu_kind);
  std::printf("scheduler profile: GPU mixed-step budgets on %s only; cpu and ggml-cpu keep the CPU budgets%s\n",
              gpu_usable ? std::string(device_kind_name(gpu_kind)).c_str() : "the GPU (not tested here)",
              ggml_cpu_usable() ? "" : " (ggml-cpu: SKIP, not usable here)");
  test_attn_prescale_q();
  test_device_selection(dir.string(), gpu_usable, gpu_kind);
  std::printf("device selection: auto -> %s for Qwen2 and Qwen3 (per-head Q/K norm); cpu -> ggml kernels when built; "
              "--gpu/--cpu/--backend\n",
              gpu_usable ? "GPU" : "CPU");
  std::filesystem::remove_all(dir);
  std::printf("all engine tests passed (%d checks)\n", g_checks);
  return rc;
}
