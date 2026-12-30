#include "runtime/engine.h"

#include "audio/wav.h"

#include "dynacore/cpu/qmm.h"

#include "dynacore/ir/passes.h"
#include "dynacore/ir/recording_device.h"
#include "dynacore/gpu/ggml_device.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "dynacore/base/timer.h"
#include "logging/log.h"
#include "dynacore/hardware/cpu_info.h"
#include "dynacore/hardware/thread_qos.h"
#include "runtime/autotune.h"
#include "runtime/sequence.h"
#include "runtime/text_stream.h"
#include "common/core.h"

namespace dynalm {

std::string_view stream_finish_name(StreamFinish f) {
  switch (f) {
    case StreamFinish::kNone: return "none";
    case StreamFinish::kStop: return "stop";
    case StreamFinish::kLength: return "length";
    case StreamFinish::kCancelled: return "cancelled";
    case StreamFinish::kError: return "error";
  }
  return "?";
}

// ---------------------------------------------------------------------------
// RequestStream

void RequestStream::push(StreamEvent ev) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (final_pushed_) return;  // nothing after the final event
    final_pushed_ = ev.done;
    events_.push_back(std::move(ev));
  }
  cv_.notify_one();
}

bool RequestStream::next(StreamEvent& out, std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> lock(mu_);
  if (final_popped_) return false;
  if (!cv_.wait_for(lock, timeout, [&] { return !events_.empty(); })) return false;
  out = std::move(events_.front());
  events_.pop_front();
  if (out.done) final_popped_ = true;
  return true;
}

bool RequestStream::finished() const {
  std::lock_guard<std::mutex> lock(mu_);
  return final_pushed_;
}

void RequestStream::cancel() {
  if (cancel_fn_) cancel_fn_();
}

// ---------------------------------------------------------------------------
// Engine

namespace {

// Per-request streaming state, owned by the scheduler callback.
struct RequestState {
  std::shared_ptr<RequestStream> stream;
  TextStreamer streamer;
  int32_t prompt_tokens = 0;
  int32_t completion_tokens = 0;
  bool ended = false;  // final event already pushed (e.g. a stop string matched)
  std::string prefix;  // GenerateParams::reply_prefix, until the first text goes out

  RequestState(const Tokenizer& tok, std::vector<std::string> stops) : streamer(tok, std::move(stops)) {}

  // `text` with the reply prefix in front of the first text of the reply.
  std::string with_prefix(std::string text) {
    if (prefix.empty()) return text;
    std::string out = std::move(prefix);
    prefix.clear();
    return out + text;
  }
};

StreamFinish map_finish(const RequestEvent& ev) {
  switch (ev.status) {
    case SequenceStatus::kFinished: return ev.reason == FinishReason::kLength ? StreamFinish::kLength : StreamFinish::kStop;
    case SequenceStatus::kCancelled: return StreamFinish::kCancelled;
    default: return StreamFinish::kError;
  }
}

}  // namespace

int64_t auto_kv_tokens(const ModelConfig& c, DType kv_dtype, int64_t weight_bytes, int64_t available_ram) {
  constexpr int64_t kBlock = 16, kMax = 65536;
  if (available_ram <= 0) return std::min<int64_t>(c.context_length, 16384);
  const int64_t per_token = std::max<int64_t>(1, c.kv_bytes_per_token(kv_dtype));
  const int64_t budget = std::max<int64_t>(0, available_ram - weight_bytes) / 2;
  const int64_t floor = std::min<int64_t>(c.context_length, 2048);
  const int64_t tokens = std::clamp<int64_t>(budget / per_token, floor, std::max(floor, kMax));
  return std::max(kBlock, tokens / kBlock * kBlock);
}

int64_t device_kv_budget(int64_t working_set, int64_t allocated, int64_t weight_bytes, int64_t workspace_reserve,
                         int64_t scratch_bytes) {
  if (working_set <= 0) return -1;
  const int64_t usable = working_set / 100 * (100 - kWorkingSetMarginPct);
  const int64_t reserve = workspace_reserve > 0 ? workspace_reserve : kDefaultWorkspaceReserve;
  return std::max<int64_t>(0, usable - std::max<int64_t>(0, allocated) - std::max<int64_t>(0, weight_bytes) - reserve -
                                  std::max<int64_t>(0, scratch_bytes));
}

int64_t kv_tokens_within(const ModelConfig& c, DType kv_dtype, int64_t budget) {
  const int64_t block = kv_geometry_for(c, kv_dtype, 16, 16).total_bytes();
  return block > 0 && budget > 0 ? budget / block * 16 : 0;
}

Status check_memory_fit(int64_t weight_bytes, int64_t kv_bytes, int64_t kv_per_token, int64_t total_ram,
                        int64_t device_free, int64_t kv_budget) {
  auto gb = [](int64_t b) { return std::to_string(b / (1 << 20) / 1024) + "." + std::to_string(b / (1 << 20) % 1024 * 10 / 1024) + " GiB"; };
  if (kv_budget >= 0 && kv_bytes > kv_budget) {
    // A capped device (Metal working set): the error must come here, at load,
    // not as a GPU out-of-memory failure in the first large step.
    const int64_t fit = kv_per_token > 0 ? kv_budget / kv_per_token / 16 * 16 : 0;
    std::string m = "not enough GPU working set: the KV cache needs " + gb(kv_bytes) + " and " + gb(kv_budget) +
                    " is left for it after the model (" + gb(weight_bytes) + "), the graph workspace and a " +
                    std::to_string(kWorkingSetMarginPct) + "% margin";
    m += fit >= 16 ? "; use --ctx " + std::to_string(fit) + " or less, or --kv q8_0 (half the KV memory)"
                   : "; this model does not fit on the GPU, use --cpu or a smaller or more quantized model";
    return ResourceExhausted(m);
  }
  auto check = [&](int64_t limit, const char* where) -> Status {
    if (limit <= 0 || weight_bytes + kv_bytes <= limit) return Status::Ok();
    const int64_t fit = kv_per_token > 0 ? std::max<int64_t>(0, limit - weight_bytes) / kv_per_token / 16 * 16 : 0;
    std::string m = std::string("not enough ") + where + ": the model needs " + gb(weight_bytes) + " and the KV cache " +
                    gb(kv_bytes) + ", " + gb(weight_bytes + kv_bytes) + " in all; the limit is " + gb(limit);
    m += fit >= 16 ? "; use --ctx " + std::to_string(fit) + " or less, or --kv q8_0 (half the KV memory)"
                   : "; this model does not fit, use a smaller or more quantized model";
    return ResourceExhausted(m);
  };
  if (device_free >= 0) ENGINE_RETURN_IF_ERROR(check(device_free / 100 * 95, "GPU memory"));
  return check(total_ram / 10 * 9, "memory");
}

namespace {

// Maps every weight page into the process before the first request. Weights
// are memory-mapped, so otherwise the first forward pass takes one page fault
// per 4 KiB page (~600k for a 2.4 GB model), serially inside the kernels, even
// when the file is already in the OS cache; a cold file is also read page by
// page. Touching the pages from all workers at load turns that into parallel,
// one-time work. Skipped when the weights do not fit in available memory
// (touching would only evict other pages) or with DYNALM_PREFAULT=0.
void prefault_weights(const TensorRegistry& weights, int64_t weight_bytes, ThreadPool& pool) {
  if (const char* v = std::getenv("DYNALM_PREFAULT"); v && std::strcmp(v, "0") == 0) return;
  if (weight_bytes > memory_info().available_bytes) return;
  struct Range {
    const volatile unsigned char* p;
    size_t n;
  };
  constexpr size_t kChunk = size_t{2} << 20;
  std::vector<Range> chunks;
  // The PLE (engram) table is read a few rows per token: never touched whole.
  const Tensor* table = weights.find(TensorRole::kPerLayerTokenEmbd);
  weights.for_each([&](const Tensor& t) {
    if (table != nullptr && t.data() == table->data()) return;
    const auto* p = static_cast<const volatile unsigned char*>(t.data());
    const auto n = static_cast<size_t>(t.view().span_bytes());
    for (size_t off = 0; off < n; off += kChunk) chunks.push_back({p + off, std::min(kChunk, n - off)});
  });
  pool.parallel_for(chunks.size(), 1, [&](size_t begin, size_t end) {
    unsigned sink = 0;
    for (size_t i = begin; i < end; ++i) {
      for (size_t off = 0; off < chunks[i].n; off += 4096) sink += chunks[i].p[off];
      sink += chunks[i].p[chunks[i].n - 1];
    }
    static_cast<void>(sink);
  });
}

}  // namespace

std::string_view execution_mode_name(ExecutionMode m) {
  switch (m) {
    case ExecutionMode::kCompiled: return "compiled";
    case ExecutionMode::kAuto: return "auto";
    case ExecutionMode::kReference: break;
  }
  return "reference";
}

Result<ExecutionMode> parse_execution_mode(std::string_view s) {
  if (s == "reference") return ExecutionMode::kReference;
  if (s == "auto") return ExecutionMode::kAuto;
  if (s == "compiled") return ExecutionMode::kCompiled;
  return InvalidArgument("unknown execution mode '" + std::string(s) + "' (auto, reference, compiled)");
}

bool native_cpu_default() {
  return dynacore::qmm::accelerated() && dynacore::qmm::sme_gemm() != nullptr && KernelPlan::defaults().qmm &&
         KernelPlan::defaults().sme_min_rows > 0;
}

Status apply_backend_choice(std::string_view choice, EngineOptions& o) {
  if (choice == "native-cpu") return InvalidArgument(std::string(kNativeCpuRetired));  // `o` unchanged
  o.backend_auto = choice == "auto" || choice == "gpu";
  o.backend_require_gpu = choice == "gpu";
  o.cpu_ggml = (choice == "auto" || choice == "cpu") && !native_cpu_default();
  if (o.backend_auto) {
    o.backend = DeviceKind::kCpu;
    return Status::Ok();
  }
  auto k = parse_device_kind(choice);
  if (!k.ok()) {
    return InvalidArgument("unknown backend '" + std::string(choice) + "' (auto, gpu, cpu, ggml-cpu, metal, vulkan, cuda)");
  }
  o.backend = *k;
  return Status::Ok();
}

Result<std::unique_ptr<Engine>> Engine::create(EngineOptions opts) {
  if (opts.expert_cache_bytes != 0) {
    // The expert cache needs host-side routing: DynaCore's CPU device only.
    if (opts.backend_require_gpu || (!opts.backend_auto && opts.backend != DeviceKind::kCpu)) {
      return InvalidArgument("--experts-from-disk runs on the CPU (DynaCore's kernels); drop --gpu / --backend " +
                             std::string(device_kind_name(opts.backend)));
    }
    opts.backend_auto = opts.backend_require_gpu = opts.cpu_ggml = false;
    opts.backend = DeviceKind::kCpu;
    return create_on(std::move(opts));
  }
  const bool choose = opts.backend_auto || (opts.backend == DeviceKind::kCpu && opts.cpu_ggml);
  if (!choose) return create_on(std::move(opts));
  // Pick devices (runtime/device_select.h), then open them in order.
  ENGINE_ASSIGN_OR_RETURN(auto probe, load_model(opts.model_path, opts.engram_path));
  const DeviceRequest req{opts.backend, opts.backend_auto, opts.backend_require_gpu, opts.cpu_ggml, opts.kv_dtype};
  const std::vector<DeviceKind> compiled = compiled_devices();
  const DevicePlan plan =
      plan_devices(probe->config, req, compiled, dynacore::ggml_gpu_compiled(dynacore::DeviceType::kCpu));
  probe.reset();
  if (!plan.error.ok()) return plan.error;
  if (!plan.note.empty()) LOG_INFO("Device: {}", plan.note);
  opts.backend_auto = opts.backend_require_gpu = opts.cpu_ggml = false;
  Status last = Status::Ok();
  for (DeviceKind k : plan.candidates) {
    EngineOptions o = opts;
    o.backend = k;
    auto r = create_on(std::move(o));
    if (r.ok()) return r;
    last = r.status();
    LOG_WARN("Device: {} failed to start ({})", device_kind_name(k), r.status().message());
  }
  if (!plan.native_cpu_last) return Unsupported("--gpu: no GPU could start (" + last.message() + "); use --cpu");
  opts.backend = DeviceKind::kCpu;
  return create_on(std::move(opts));
}

// Running sequences of a recurrent (DeltaNet) model: each keeps its own state.
constexpr int32_t kRecurrentMaxRunning = 8;
// Recurrent-state checkpoints kept for prefix reuse (each one state's size).
constexpr int32_t kRecurrentCheckpoints = 8;

Result<std::unique_ptr<Engine>> Engine::create_on(EngineOptions opts) {
  request_full_speed_process();  // DD-052
  std::unique_ptr<Engine> e(new Engine());
  ENGINE_ASSIGN_OR_RETURN(e->model_, load_model(opts.model_path, opts.engram_path));
  const ModelConfig& c = e->model_->config;
  if (!opts.mmproj_path.empty()) {
    if (opts.backend != DeviceKind::kCpu) {
      return Unsupported("image input (--mmproj) runs on DynaLM's CPU device only; use --cpu");
    }
    // An mmproj may hold a vision encoder (Qwen3-VL, Gemma 4), an audio encoder
    // (Gemma 4 E2B / E4B: gemma4a; LFM3-Audio: lfm3a), or both.
    ENGINE_ASSIGN_OR_RETURN(e->audio_, audio::load_audio_encoder(opts.mmproj_path, opts.vision_threads));
    if (e->audio_ == nullptr || vision::VisionModel::has_vision(opts.mmproj_path)) {
      ENGINE_ASSIGN_OR_RETURN(e->vision_, vision::VisionModel::load(opts.mmproj_path, opts.vision_threads));
      const vision::VisionConfig& vc = e->vision_->config();
      const bool qwen_vl = vc.projector == "qwen3vl_merger";
      if (qwen_vl ? !c.rope.mrope() : c.architecture != "gemma4") {
        return Unsupported("--mmproj: the " + c.architecture + " text model does not take " + vc.projector +
                           " image rows");
      }
      // Gemma 4 larger than E4B: an image's rows attend to each other
      // (VisionConfig::bidirectional), as llama.cpp decodes them.
      if (vc.output_width() != c.input_embedding_width()) {
        return InvalidArgument("--mmproj: the vision encoder gives rows of " + std::to_string(vc.output_width()) +
                               " values, the text model takes " + std::to_string(c.input_embedding_width()) +
                               " (an mmproj file of another model?)");
      }
      LOG_INFO("Vision: {} ({} layers, {} values per image token)", vc.projector, vc.layers, vc.output_width());
    }
    if (e->audio_ != nullptr) {
      const audio::AudioEncoderInfo& ai = e->audio_->info();
      if (ai.projector == "gemma4a" && c.architecture != "gemma4") {
        return Unsupported("--mmproj: the " + c.architecture + " text model does not take gemma4a audio rows");
      }
      if (ai.out_width != c.input_embedding_width()) {
        return InvalidArgument("--mmproj: the audio encoder gives rows of " + std::to_string(ai.out_width) +
                               " values, the text model takes " + std::to_string(c.input_embedding_width()) +
                               " (an mmproj file of another model?)");
      }
      LOG_INFO("Audio: {} ({} layers, {} values per audio token)", ai.projector, ai.layers, ai.out_width);
    }
  }
  if (opts.backend != DeviceKind::kCpu) ENGINE_RETURN_IF_ERROR(gpu_model_support(c, opts.kv_dtype, opts.backend));
  // Default threads: every physical core, except for ggml's CPU kernels on a
  // hybrid CPU: they split work evenly and meet at barriers, so efficiency cores
  // hold back the step (M4 Pro, 1.5B decode: 12 threads 81 tok/s, 8 P-cores 138).
  // The same for DynaCore's qmm kernels: decode matmuls give every thread an
  // equal share (KernelPlan::gemv_min_chunk_bytes), and CPU suite v1 was
  // measured on the performance cores. DynaCore's other kernels hand out
  // chunks dynamically and keep all cores.
  int threads = opts.threads > 0 ? opts.threads : cpu_info().physical_cores;
  const bool qmm_cpu = opts.backend == DeviceKind::kCpu && dynacore::qmm::accelerated() && KernelPlan::defaults().qmm;
  if (opts.threads <= 0 && (opts.backend == DeviceKind::kGgmlCpu || qmm_cpu) && cpu_info().performance_cores > 0) {
    threads = cpu_info().performance_cores;
  }
  // A thread count measured by `dynalm autotune --run` on this machine and
  // build, when the caller left threads on auto (runtime/autotune.h).
  if (opts.threads <= 0) {
    if (const int32_t t = tuned_threads(opts.backend, c, e->model_->quantization); t > 0) {
      LOG_INFO("Threads: {} (tuned, {})", t, tune_cache_path());
      threads = t;
    }
  }
  e->pool_ = std::make_unique<ThreadPool>(threads);
  e->kind_ = opts.backend;
  // With the expert cache, the weights that stay in RAM: all but the routed
  // experts, plus the cache. Nothing may touch the experts' mapped pages
  // (no prefault): they are read into the cache instead.
  int64_t resident_bytes = e->model_->weight_bytes;
  if (opts.expert_cache_bytes != 0) {
    int64_t expert_bytes = 0, layer_max = 0;
    for (int l = 0; l < c.num_layers; ++l) {
      int64_t layer = 0;
      for (TensorRole r : {TensorRole::kFfnGateExperts, TensorRole::kFfnUpExperts, TensorRole::kFfnDownExperts}) {
        if (const Tensor* t = e->model_->weights.find(r, l)) layer += t->view().span_bytes();
      }
      expert_bytes += layer;
      layer_max = std::max(layer_max, layer);
    }
    if (expert_bytes == 0) return InvalidArgument("--experts-from-disk: this is not a mixture-of-experts model");
    const int64_t other = e->model_->weight_bytes - expert_bytes;
    if (opts.expert_cache_bytes < 0) {
      // Auto: a third of RAM minus the other weights, at least two layers'
      // experts (ExpertCache::create needs one). Fixed by RAM, not by what is
      // free at load, so the size does not change from run to run. Larger
      // caches push the rest of the system into swap: on a 24 GB M4 Pro,
      // Qwen3-Next-80B ran 9.0-9.9 tok/s with 4 GB and 7.7-8.8 with 8 GB, and
      // 5.8-8.3 with the earlier default (three quarters of RAM, 14.5 GB);
      // Qwen3-30B-A3B ran faster with 8 GB than with 4 GB.
      opts.expert_cache_bytes = std::max(memory_info().total_bytes / 3 - other, 2 * layer_max);
      LOG_INFO("Expert cache: {} MiB (auto: a third of RAM minus the other weights; --expert-cache sets it)",
               opts.expert_cache_bytes >> 20);
    }
    opts.expert_cache_bytes = std::min(opts.expert_cache_bytes, expert_bytes);
    // More draft rows mean more distinct experts to read: size drafts by
    // their measured cost (SchedulerConfig::spec_cost_aware).
    opts.scheduler.spec_cost_aware = true;
    resident_bytes = other + opts.expert_cache_bytes;
  } else {
    prefault_weights(e->model_->weights, e->model_->weight_bytes, *e->pool_);
  }
  ENGINE_ASSIGN_OR_RETURN(e->backend_, create_device(opts.backend, *e->pool_));
  Device* device = e->backend_.get();
  // A device that runs whole recorded steps (the GPU, docs/gpu-backend.md)
  // is never driven op by op: its steps always go through the recorder.
  const bool segment_device = e->backend_->segment_executor() != nullptr;
  if (segment_device && opts.execution != ExecutionMode::kCompiled) {
    if (opts.execution == ExecutionMode::kReference) LOG_INFO("Execution: compiled (required by the {} device)", e->backend_->name());
    opts.execution = ExecutionMode::kCompiled;
  }
  if (opts.execution == ExecutionMode::kAuto) {
    // The CPU with qmm kernels: compiled (fused regions); otherwise reference.
    opts.execution = opts.backend == DeviceKind::kCpu && dynacore::qmm::accelerated() && KernelPlan::defaults().qmm
                         ? ExecutionMode::kCompiled
                         : ExecutionMode::kReference;
  }
  // DeepSeek-V2/V3 attention and V3 routing read their inputs on the host
  // between ops, which the recorder has no form for: they run op by op.
  if (!segment_device && opts.execution == ExecutionMode::kCompiled &&
      (c.mla.enabled() || c.moe.sigmoid_gating || c.has_recurrent() || c.attn_output_gate || c.attn_head_gate)) {
    LOG_INFO("Execution: reference (MLA, DeepSeek-V3 routing and recurrent layers run op by op)");
    opts.execution = ExecutionMode::kReference;
  }
  // Device defaults (explicit settings always win). Solo-prefill steps carry
  // no decode rows, so a larger GPU chunk cannot stall running streams; mixed
  // steps keep the DD-079 decode protection. ggml-cpu also runs whole graphs
  // (segment device) and keeps the solo chunk, but not the GPU's mixed-step
  // profile: on the CPU every prompt row adds its full cost to the step, so
  // its 64-row mixed steps took 11x a decode step (ITL p99 193 ms at 4 users,
  // test/results/perf-diag-20261020).
  const bool gpu_device = segment_device && e->backend_->device().type != dynacore::DeviceType::kCpu;
  const bool cpu_sme = !segment_device && opts.backend == DeviceKind::kCpu && dynacore::qmm::sme_gemm() != nullptr &&
                       KernelPlan::defaults().qmm && KernelPlan::defaults().sme_min_rows > 0;
  const bool solo_default = opts.scheduler.solo_prefill_chunk < 0;
  if (solo_default) {
    opts.scheduler.solo_prefill_chunk = segment_device ? kGpuSoloPrefillChunk : cpu_sme ? kCpuSmeSoloPrefillChunk : 0;
  }
  // Prefill bursts with the device's own solo chunk only (an explicit
  // --solo-prefill-chunk keeps the plain solo semantics).
  if (cpu_sme && solo_default && opts.device_scheduler_defaults && opts.scheduler.policy == SchedulerPolicy::kBalanced &&
      opts.scheduler.prefill_burst_max_stall_ms == 0) {
    opts.scheduler.prefill_burst_max_stall_ms = kCpuSmePrefillBurstStallMs;
    opts.scheduler.solo_prefill_split = true;
  }
  if (gpu_device && opts.device_scheduler_defaults && opts.scheduler.policy == SchedulerPolicy::kBalanced) {
    opts.scheduler.prefill_token_budget = kGpuMixedPrefillBudget;
    opts.scheduler.max_prefill_chunk = kGpuMaxPrefillChunk;
    opts.scheduler.decode_protect = kGpuDecodeProtect;
    opts.scheduler.decode_latency_target = kGpuDecodeLatencyTarget;
    opts.scheduler.decode_protect_predictive = kGpuDecodePredictive;
    opts.scheduler.protected_prefill_min = kGpuProtectedPrefillMin;
  }
  if (opts.max_batch_tokens <= 0) {
    opts.max_batch_tokens = std::max({256, opts.scheduler.prefill_token_budget + opts.scheduler.decode_token_budget + 1,
                                      opts.scheduler.solo_prefill_chunk});
  }
  if (e->vision_ != nullptr && e->vision_->config().bidirectional) {
    // An image whose rows attend to each other is one prefill chunk
    // (MediaInput::fit_chunk), next to a step's decode rows.
    const vision::VisionConfig& vc = e->vision_->config();
    const int64_t align = static_cast<int64_t>(vc.patch_size) * vc.merge;
    const auto need = static_cast<int32_t>(vc.max_pixels / (align * align) + opts.scheduler.decode_token_budget + 1);
    if (opts.max_batch_tokens < need) {
      LOG_INFO("Batch: {} rows (was {}), for a whole image in one step", need, opts.max_batch_tokens);
      opts.max_batch_tokens = need;
    }
  }
  // int8 activation rows (DD-053) on DynaCore's CPU kernels. ARM64: up to
  // kNeonInt8Rows, where the SDOT row kernels beat the fp32 expand GEMM at
  // prefill sizes too (M4 Pro, Qwen2.5-1.5B, 401-token prompt: 2394 -> 1835 ms;
  // the per-row arithmetic is decode's, prefill chunks of 32/64: perplexity
  // +0.04%, mean KL 0.0012). x86: the plan default (4), the measured AVX2 crossover.
  int32_t int8_rows = opts.int8_decode_rows;
#if defined(__aarch64__) || defined(_M_ARM64)
  if (int8_rows < 0 && opts.backend == DeviceKind::kCpu) {
    int8_rows = dynacore::qmm::accelerated() && KernelPlan::defaults().qmm ? kQmmInt8Rows : kNeonInt8Rows;
  }
#endif
  if (opts.execution == ExecutionMode::kCompiled) {
    auto rec = std::make_unique<dynacore::ir::RecordingDevice>(*e->backend_, dynacore::ir::RecordingDevice::Mode::kDeferred);
    if (!segment_device) {  // the CPU compiler pipeline; a segment device plans its own graphs
      KernelPlan base = KernelPlan::defaults();
      if (int8_rows >= 0) base.int8_decode_max_rows = int8_rows;
      dynacore::ir::CompileOptions co;
      co.cost = dynacore::ir::CostModel::from(base, threads);
      rec->set_planner(dynacore::ir::make_planner(co));
    }
    device = rec.get();
    e->compiled_ = std::move(rec);
  }
  // Auto KV capacity from free host memory, and from free device memory on a
  // GPU with its own memory (weights are copied there too).
  int64_t available = memory_info().available_bytes;
  const Device::MemoryStats dev_mem = device->memory_stats();
  if (const int64_t dev_free = dev_mem.free_bytes; dev_free >= 0) {
    available = available > 0 ? std::min(available, dev_free) : dev_free;
  }
  // A device with a working-set cap (Metal): host free RAM says nothing about
  // it, so the KV cache also gets at most what the cap leaves.
  const int64_t scratch = estimate_memory(c, 0, 0, opts.kv_dtype, opts.max_batch_tokens).activation_bytes;
  const int64_t kv_budget = device_kv_budget(dev_mem.working_set_bytes, dev_mem.allocated_bytes,
                                             resident_bytes, dev_mem.workspace_limit_bytes, scratch);
  int64_t kv_tokens = opts.kv_tokens > 0 ? opts.kv_tokens
                                         : auto_kv_tokens(c, opts.kv_dtype, resident_bytes, available);
  if (opts.kv_tokens <= 0 && kv_budget >= 0) {
    const int64_t fit = kv_tokens_within(c, opts.kv_dtype, kv_budget);
    if (fit >= std::min<int64_t>(kMinAutoKvTokens, c.context_length) && fit < kv_tokens) {
      LOG_INFO("KV cache: {} tokens (the GPU working set leaves {} MiB for it; the free RAM would allow {})", fit,
               kv_budget >> 20, kv_tokens);
      kv_tokens = fit;
    }
  }
  KvGeometry kv_geom = kv_geometry_for(c, opts.kv_dtype, 16, kv_tokens);
  // The device's KV layout (paged_kv.h): head-major on the CPU, slot-major on
  // the GPU (attention reads the paged pool in place). DYNALM_KV_LAYOUT=head
  // selects the GPU's gather path instead, for A/B measurement only.
  kv_geom.layout = device->preferred_kv_layout();
  if (const char* kl = std::getenv("DYNALM_KV_LAYOUT"); kl != nullptr && *kl != '\0') {
    const std::string_view v(kl);
    if (v == "head" || v == "slot") {
      kv_geom.layout = v == "head" ? KvLayout::kHeadMajor : KvLayout::kSlotMajor;
    } else {
      LOG_WARN("ignoring DYNALM_KV_LAYOUT={} (head | slot)", v);
    }
  }
  {
    // Memory admission: refuse a KV cache that cannot fit instead of failing
    // (or swapping) mid-run. Within physical RAM but above what is available
    // now (other apps, file cache): a warning; macOS frees file cache on demand.
    const int64_t kv_need = kv_layer_shapes(c).empty()
                                ? static_cast<int64_t>(kv_geom.total_bytes())
                                : c.kv_bytes_per_token(opts.kv_dtype) * kv_geom.num_blocks * kv_geom.block_size;
    const int64_t dev_free = device->memory_stats().free_bytes;
    ENGINE_RETURN_IF_ERROR(check_memory_fit(resident_bytes, kv_need, c.kv_bytes_per_token(opts.kv_dtype),
                                            memory_info().total_bytes, dev_free, kv_budget));
    if (const int64_t avail = memory_info().available_bytes; avail > 0 && resident_bytes + kv_need > avail) {
      LOG_WARN("Memory: the model and KV cache need {} MiB; {} MiB is available now (other apps may be swapped out)",
               (resident_bytes + kv_need) >> 20, avail >> 20);
    }
  }
  ENGINE_ASSIGN_OR_RETURN(e->kv_, KvBlockPool::create(kv_geom, *device, kv_layer_shapes(c)));
  ENGINE_ASSIGN_OR_RETURN(e->transformer_, Transformer::create(c, e->model_->weights, *device, opts.max_batch_tokens,
                                                                  std::min<int64_t>(kv_tokens, c.context_length)));
  ENGINE_RETURN_IF_ERROR(device->take_error());
  if (opts.expert_cache_bytes > 0) {
    ExpertCache::Options eo;
    eo.budget_bytes = opts.expert_cache_bytes;
    eo.io_threads = opts.expert_io_threads;
    ENGINE_RETURN_IF_ERROR(e->transformer_->enable_expert_cache(eo));
    const ExpertCache& ec = *e->transformer_->expert_cache();
    LOG_INFO("Experts from disk: {} MiB of experts, a {} MiB cache ({} slots of {} KiB); in RAM: {} MiB",
             ec.expert_bytes() >> 20, (ec.slots() * ec.slot_bytes()) >> 20, ec.slots(), ec.slot_bytes() >> 10,
             resident_bytes >> 20);
  }
  if (int8_rows >= 0) {
    KernelPlan base = KernelPlan::defaults();
    base.int8_decode_max_rows = int8_rows;
    e->transformer_->set_kernel_base(base);
  }
  // Gated DeltaNet models keep a recurrent state per sequence that cannot be
  // shared between sequences, rolled back, or rebuilt from cached KV blocks:
  // no speculative decoding, a bounded number of running sequences (each
  // state: recurrent layers x v_heads x head_dim^2 floats), and a cached
  // prefix is reused only up to a checkpoint of that state (the end of a
  // prompt, the last block boundary of a finished reply).
  if (c.has_recurrent()) {
    if (!opts.draft_model_path.empty() || !opts.eagle_path.empty()) {
      return Unsupported("speculative decoding with a recurrent (DeltaNet, short convolution) model is not supported yet");
    }
    if (!opts.scheduler.prompt_cache_dir.empty()) {
      return Unsupported("the prompt cache with a recurrent (DeltaNet, short convolution) model is not supported yet");
    }
    if (opts.scheduler.spec_k > 0) LOG_INFO("Speculative decoding: off (recurrent layers cannot roll back)");
    opts.scheduler.spec_k = 0;
    opts.scheduler.max_running = std::min(opts.scheduler.max_running, kRecurrentMaxRunning);
    e->transformer_->set_recurrent_slots(opts.scheduler.max_running);
    if (opts.scheduler.enable_prefix_cache) e->transformer_->set_recurrent_checkpoints(kRecurrentCheckpoints);
    const DeltaNetConfig& d = c.delta_net;
    const int64_t state_bytes =
        c.shortconv.enabled()
            ? static_cast<int64_t>(std::count(c.shortconv.layers.begin(), c.shortconv.layers.end(), true)) *
                  (c.shortconv.l_cache - 1) * c.hidden_size * 4
            : static_cast<int64_t>(std::count(d.recurrent.begin(), d.recurrent.end(), true)) * d.v_heads * d.head_dim *
                  d.head_dim * 4;
    if (e->transformer_->recurrent_checkpoints()) {
      LOG_INFO("Recurrent layers: up to {} sequences, {} KiB of state each; prefix reuse through up to {} state "
               "checkpoints",
               opts.scheduler.max_running, state_bytes >> 10, kRecurrentCheckpoints);
    } else {
      LOG_INFO("Recurrent layers: up to {} sequences, {} KiB of state each; no prefix cache", opts.scheduler.max_running,
               state_bytes >> 10);
    }
  }
  if (!opts.draft_model_path.empty()) {
    // The draft: same device, same KV dtype, its own KV pool sized like the target's.
    ENGINE_ASSIGN_OR_RETURN(e->draft_model_, load_model(opts.draft_model_path));
    const ModelConfig& dc = e->draft_model_->config;
    if (opts.backend != DeviceKind::kCpu) ENGINE_RETURN_IF_ERROR(gpu_model_support(dc, opts.kv_dtype, opts.backend));
    KvGeometry dg = kv_geometry_for(dc, opts.kv_dtype, 16, kv_tokens);
    dg.layout = device->preferred_kv_layout();
    // Both models and both KV caches against the working set as measured
    // before the target's KV pool existed (dev_mem): nothing counted twice.
    ENGINE_RETURN_IF_ERROR(check_memory_fit(
        e->model_->weight_bytes + e->draft_model_->weight_bytes,
        static_cast<int64_t>(kv_geom.total_bytes() + dg.total_bytes()),
        c.kv_bytes_per_token(opts.kv_dtype) + dc.kv_bytes_per_token(opts.kv_dtype), memory_info().total_bytes,
        device->memory_stats().free_bytes,
        device_kv_budget(dev_mem.working_set_bytes, dev_mem.allocated_bytes,
                         e->model_->weight_bytes + e->draft_model_->weight_bytes, dev_mem.workspace_limit_bytes,
                         scratch + estimate_memory(dc, 0, 0, opts.kv_dtype, opts.max_batch_tokens).activation_bytes)));
    ENGINE_ASSIGN_OR_RETURN(e->draft_kv_, KvBlockPool::create(dg, *device));
    ENGINE_ASSIGN_OR_RETURN(e->draft_transformer_,
                            Transformer::create(dc, e->draft_model_->weights, *device, opts.max_batch_tokens));
    ENGINE_RETURN_IF_ERROR(device->take_error());
    ENGINE_ASSIGN_OR_RETURN(e->drafter_, BatchDrafter::create(*e->draft_transformer_, *e->draft_kv_,
                                                              *e->draft_model_->tokenizer, *e->model_->tokenizer));
    if (opts.scheduler.spec_k <= 0) opts.scheduler.spec_k = 4;
    // Draft length from measured costs, the draft model's passes included: with a
    // fixed k a low-acceptance stream paid k draft passes per step for nothing.
    opts.scheduler.spec_cost_aware = true;
    LOG_INFO("Speculative decoding: draft model {} ({}), up to {} drafts per stream",
             dc.name.empty() ? dc.architecture : dc.name, e->draft_model_->quantization, opts.scheduler.spec_k);
  }
  if (!gpu_device && !segment_device && opts.scheduler.prefix_cache_max_blocks == 0) {
    opts.scheduler.prefix_cache_max_blocks = std::max<int32_t>(1, e->kv_->num_blocks() / kCpuPrefixCacheShare);
  }
  if (!opts.eagle_path.empty()) {
    if (!opts.draft_model_path.empty()) return InvalidArgument("--spec-eagle and a draft model: choose one");
    if (opts.scheduler.spec_k <= 0) opts.scheduler.spec_k = 4;
    // Draft length from measured step costs: on a compute-bound CPU every
    // verified row costs, and the acceptance-pause rule alone left a
    // 69%-acceptance head (Qwen3-8B) drafting in few steps (-15% time per
    // token with it on a 4-core Zen 2; Qwen3-4B unchanged).
    opts.scheduler.spec_cost_aware = true;
    // The head runs on the device itself (not through the recorder): between
    // target steps, when nothing recorded is pending.
    ENGINE_ASSIGN_OR_RETURN(e->eagle_, Eagle3Drafter::create(opts.eagle_path, *e->transformer_, *e->backend_,
                                                             std::min<int64_t>(kv_tokens, c.context_length) + 64,
                                                             opts.max_batch_tokens));
    ENGINE_RETURN_IF_ERROR(e->transformer_->set_capture_layers(e->eagle_->capture_layers()));
    LOG_INFO("Speculative decoding: EAGLE-3 head {} (up to {} drafts per step)", opts.eagle_path, opts.scheduler.spec_k);
  }
  if (!opts.scheduler.prompt_cache_dir.empty()) {
    // One directory per model file and KV format: blocks saved for another
    // model or KV layout are never looked at.
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path mp(opts.model_path);
    uint64_t h = 1469598103934665603ull;
    auto add = [&](const void* p, size_t n) {
      for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ull;
    };
    const std::string name = mp.filename().string();
    add(name.data(), name.size());
    const auto size = static_cast<uint64_t>(fs::file_size(mp, ec));
    add(&size, sizeof(size));
    {
      std::ifstream in(mp, std::ios::binary);  // the header and metadata start
      std::vector<char> head(1 << 16);
      in.read(head.data(), static_cast<std::streamsize>(head.size()));
      add(head.data(), static_cast<size_t>(in.gcount()));
    }
    const int64_t geo[] = {kv_geom.num_layers, kv_geom.block_size, kv_geom.k_block_bytes(), kv_geom.v_block_bytes(),
                           static_cast<int64_t>(kv_geom.layout), static_cast<int64_t>(opts.kv_dtype)};
    add(geo, sizeof(geo));
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(h));
    opts.scheduler.prompt_cache_dir = (fs::path(opts.scheduler.prompt_cache_dir) / (mp.stem().string() + "-" + hex)).string();
    LOG_INFO("Prompt cache on disk: {}", opts.scheduler.prompt_cache_dir);
  }
  e->scheduler_ = std::make_unique<Scheduler>(*e->transformer_, *e->kv_, *e->model_->tokenizer, opts.scheduler);
  if (e->drafter_) e->scheduler_->set_draft_model(e->drafter_.get());
  if (e->eagle_) e->scheduler_->set_eagle(e->eagle_.get());
  e->core_ = std::make_shared<Core>();
  e->core_->sched = e->scheduler_.get();
  e->thread_ = std::thread([eng = e.get()] { eng->loop(); });
  return e;
}

Engine::~Engine() {
  {
    std::lock_guard<std::mutex> lock(wake_mu_);
    stop_ = true;
  }
  wake_cv_.notify_all();
  if (thread_.joinable()) thread_.join();
  // Compiled execution: run recorded work while the buffers it references
  // (transformer scratch, KV) still exist, after the scheduler thread (the
  // device's only other user) has stopped.
  if (compiled_) (void)static_cast<dynacore::ir::RecordingDevice&>(*compiled_).flush();
  if (core_) {  // null when create() failed part-way (e.g. a corrupt model file)
    std::lock_guard<std::mutex> lock(core_->mu);
    core_->sched = nullptr;  // streams' cancel() becomes a no-op
  }
  // Requests still in flight end as cancelled; the scheduler's destructor
  // releases their KV.
  for (auto& weak : live_) {
    if (auto st = weak.lock()) {
      StreamEvent ev;
      ev.done = true;
      ev.finish = StreamFinish::kCancelled;
      st->push(std::move(ev));
    }
  }
}

void Engine::loop() {
  request_full_speed_thread();  // the scheduler thread also runs kernel chunks (DD-052)
  pool_->pin_caller();
  // Throughput window: restarts whenever the engine wakes from idle.
  int64_t window_start = 0;
  uint64_t window_gen = 0, window_prefill = 0, prefill_total = 0;
  double gen_rate = 0, prefill_rate = 0;
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(wake_mu_);
      wake_cv_.wait(lock, [&] { return stop_ || !scheduler_->idle(); });
      if (stop_) return;
    }
    if (const bool want = want_profiling_.load(std::memory_order_relaxed); want != profiling_) {
      profiling_ = want;
      transformer_->set_profiling(want);
      pool_->set_stats_enabled(want);
    }
    const uint64_t gen_before = scheduler_->stats().tokens_generated;
    const int64_t t0 = now_ns();
    if (window_start == 0) window_start = t0;
    scheduler_->step();
    const int64_t t1 = now_ns();
    step_ms_.observe(static_cast<double>(t1 - t0) * 1e-6);

    EngineStats st;
    st.scheduler = scheduler_->stats();
    window_gen += st.scheduler.tokens_generated - gen_before;
    window_prefill += static_cast<uint64_t>(st.scheduler.last_prefill_rows);
    prefill_total += static_cast<uint64_t>(st.scheduler.last_prefill_rows);
    if (const double secs = static_cast<double>(t1 - window_start) * 1e-9; secs >= 1.0) {
      gen_rate = static_cast<double>(window_gen) / secs;
      prefill_rate = static_cast<double>(window_prefill) / secs;
      window_start = t1;
      window_gen = window_prefill = 0;
    }
    if (scheduler_->idle()) {  // going to sleep: rates are no longer current
      gen_rate = prefill_rate = 0;
      window_start = 0;
      window_gen = window_prefill = 0;
    }
    st.generation_tok_s = gen_rate;
    st.prefill_tok_s = prefill_rate;
    st.prefill_tokens = prefill_total;
    if (const PrefixCache* pc = scheduler_->prefix_cache()) st.prefix = pc->stats();
    st.kv_blocks_total = kv_->num_blocks();
    st.kv_blocks_used = kv_->used_blocks();
    st.tokenize_ms = static_cast<double>(tokenize_ns_.load(std::memory_order_relaxed)) * 1e-6;
    st.tokenized_requests = tokenized_.load(std::memory_order_relaxed);
    st.profiling = profiling_;
    if (compiled_) {
      const auto& cs = static_cast<const dynacore::ir::RecordingDevice&>(*compiled_).stats();
      st.compiled = true;
      st.compiled_segments = cs.segments;
      st.compiled_cache_hits = cs.cache_hits;
      st.compiled_cache_misses = cs.cache_misses;
      st.compiled_fallbacks = cs.fallbacks;
      st.compiled_device_calls = cs.planned_steps;
      st.compiled_recorded_calls = cs.ops;
    }
    if (profiling_) {
      st.forward = transformer_->profile();
      st.pool = pool_->stats();
    }
    const bool idle = scheduler_->idle();
    {
      std::lock_guard<std::mutex> lock(stats_mu_);
      stats_ = st;
      stats_idle_ = idle;
    }
    stats_cv_.notify_all();
  }
}

int64_t Engine::kv_capacity_tokens() const {
  return static_cast<int64_t>(kv_->num_blocks()) * kv_->geometry().block_size;
}

EngineStats Engine::stats() const {
  std::lock_guard<std::mutex> lock(stats_mu_);
  return stats_;
}

bool Engine::wait_idle(std::chrono::milliseconds timeout) const {
  std::unique_lock<std::mutex> lock(stats_mu_);
  return stats_cv_.wait_for(lock, timeout, [&] { return stats_idle_; });
}

Result<std::shared_ptr<RequestStream>> Engine::submit(std::vector<TokenId> tokens, const GenerateParams& params,
                                                      std::shared_ptr<const MediaInput> media) {
  if (params.max_tokens <= 0) return InvalidArgument("max_tokens must be > 0");
  auto stream = std::make_shared<RequestStream>();
  auto state = std::make_shared<RequestState>(*model_->tokenizer, params.stop);
  state->stream = stream;
  state->prompt_tokens = static_cast<int32_t>(tokens.size());
  if (!params.json) state->prefix = params.reply_prefix;  // JSON output never opens a think block
  std::weak_ptr<Core> weak_core = core_;

  Request r;
  r.prompt = std::move(tokens);
  r.stop = StopParams{params.max_tokens, params.stop_at_eog || params.json != nullptr};
  r.priority = params.priority;
  r.sampling = params.sampling;
  r.timeout_ms = params.timeout_ms;
  r.media = std::move(media);
  if (params.json) {
    std::shared_ptr<const VocabBytes> vocab;
    {
      std::lock_guard<std::mutex> lock(vocab_bytes_mu_);
      if (!vocab_bytes_) vocab_bytes_ = VocabBytes::build(*model_->tokenizer);
      vocab = vocab_bytes_;
    }
    r.constraint = std::make_shared<JsonConstraint>(params.json, std::move(vocab), model_->tokenizer->eog_tokens());
  }
  // Runs on the scheduler thread.
  r.on_event = [state, weak_core](const RequestEvent& ev) {
    if (state->ended) return;
    if (!ev.finished) {
      ++state->completion_tokens;
      TextStreamer::Delta d = state->streamer.push(ev.token);
      if (!d.text.empty() || d.stopped) {
        StreamEvent out;
        out.text = state->with_prefix(std::move(d.text));
        if (d.stopped) {
          out.done = true;
          out.finish = StreamFinish::kStop;
          out.prompt_tokens = state->prompt_tokens;
          out.completion_tokens = state->completion_tokens;
          state->ended = true;
          if (auto core = weak_core.lock()) {
            std::lock_guard<std::mutex> lock(core->mu);
            if (core->sched) core->sched->cancel(ev.request_id);  // stop generating
          }
        }
        state->stream->push(std::move(out));
      }
      return;
    }
    StreamEvent out;
    out.text = state->streamer.finish();
    if (!out.text.empty() || ev.status == SequenceStatus::kFinished) out.text = state->with_prefix(std::move(out.text));
    out.done = true;
    out.finish = map_finish(ev);
    out.error = ev.error;
    out.prompt_tokens = state->prompt_tokens;
    out.completion_tokens = state->completion_tokens;
    state->ended = true;
    state->stream->push(std::move(out));
  };

  {
    // Until the loop publishes a step that includes this request, stats_
    // must not read as idle (wait_idle() would return too early).
    std::lock_guard<std::mutex> lock(stats_mu_);
    stats_idle_ = false;
  }
  const uint64_t id = scheduler_->submit(std::move(r));
  stream->set_id(id);
  stream->set_cancel_fn([weak_core, id] {
    if (auto core = weak_core.lock()) {
      std::lock_guard<std::mutex> lock(core->mu);
      if (core->sched) core->sched->cancel(id);  // the request is active, so the loop is awake
    }
  });
  {
    std::lock_guard<std::mutex> lock(wake_mu_);
    live_.erase(std::remove_if(live_.begin(), live_.end(), [](const auto& w) { return w.expired(); }), live_.end());
    live_.push_back(stream);
  }
  wake_cv_.notify_one();
  return stream;
}

Result<std::shared_ptr<RequestStream>> Engine::generate_text(std::string_view prompt, bool parse_special,
                                                             const GenerateParams& params) {
  if (model_->config.is_embedding()) {
    return Unsupported("embedding models do not support text generation; use /v1/embeddings");
  }
  std::vector<TokenId> tokens;
  const int64_t t0 = now_ns();
  ENGINE_RETURN_IF_ERROR(model_->tokenizer->encode(prompt, /*add_special=*/true, parse_special, tokens));
  tokenize_ns_.fetch_add(now_ns() - t0, std::memory_order_relaxed);
  tokenized_.fetch_add(1, std::memory_order_relaxed);
  return submit(std::move(tokens), params);
}

Result<std::pair<std::vector<TokenId>, std::shared_ptr<MediaInput>>> Engine::tokenize_with_images(
    std::string_view prompt, std::span<const std::string> images) {
  return tokenize_with_media(prompt, images, {});
}

Result<std::pair<std::vector<TokenId>, std::shared_ptr<MediaInput>>> Engine::tokenize_with_media(
    std::string_view prompt, std::span<const std::string> images, std::span<const std::string> audio) {
  if (!images.empty() && !vision_) {
    return Unsupported("this model was started without a vision encoder (--mmproj); it takes text only");
  }
  if (!audio.empty() && !audio_) {
    return Unsupported(vision_ ? "this model's mmproj has no audio encoder; it does not take audio"
                               : "this model was started without an mmproj with an audio encoder (--mmproj)");
  }
  const Tokenizer& tok = *model_->tokenizer;
  // <begin> rows <end>, as llama.cpp's mtmd lays them out (Qwen-VL:
  // <|vision_start|> <|vision_end|>; Gemma 4: <|image> <image|>, <|audio> <audio|>;
  // LFM3-Audio: the rows alone). `pad` is the token id the rows' positions carry.
  struct Markers {
    TokenId begin = kNoToken, end = kNoToken, pad = kNoToken;
  } im, au;
  if (vision_) {
    const vision::VisionConfig& vc = vision_->config();
    im = {tok.find_token(vc.image_begin), tok.find_token(vc.image_end), tok.find_token(vc.image_pad)};
    if (!images.empty() && (im.begin == kNoToken || im.end == kNoToken || im.pad == kNoToken)) {
      return Unsupported("image input: the vocabulary has no " + vc.image_begin + " / " + vc.image_end + " / " +
                         vc.image_pad + " tokens");
    }
  }
  if (audio_) {
    const audio::AudioEncoderInfo& ai = audio_->info();
    au.begin = ai.begin.empty() ? kNoToken : tok.find_token(ai.begin);
    au.end = ai.end.empty() ? kNoToken : tok.find_token(ai.end);
    au.pad = tok.find_token(ai.pad);
    if (!audio.empty() &&
        ((!ai.begin.empty() && au.begin == kNoToken) || (!ai.end.empty() && au.end == kNoToken) || au.pad == kNoToken)) {
      return Unsupported("audio input: the vocabulary has no " + ai.begin + " / " + ai.end + " / " + ai.pad + " tokens");
    }
  }
  auto media = std::make_shared<MediaInput>();
  media->width = model_->config.input_embedding_width();
  std::vector<TokenId> tokens;
  size_t pos = 0, used_images = 0, used_audio = 0;
  const int64_t t0 = now_ns();
  while (true) {
    const size_t at_image = prompt.find(kMediaMarker, pos), at_audio = prompt.find(kAudioMarker, pos);
    const size_t at = std::min(at_image, at_audio);
    const std::string_view piece = prompt.substr(pos, at == std::string_view::npos ? std::string_view::npos : at - pos);
    // BOS (when the model adds one) before the first piece only.
    if (!piece.empty() || pos == 0) {
      ENGINE_RETURN_IF_ERROR(tok.encode(piece, /*add_special=*/pos == 0, /*parse_special=*/true, tokens));
    }
    if (at == std::string_view::npos) break;
    const bool is_audio = at == at_audio;
    MediaSegment seg;
    if (is_audio) {
      if (used_audio >= audio.size()) return InvalidArgument("the prompt has more audio markers than audio clips");
      ENGINE_ASSIGN_OR_RETURN(std::vector<float> pcm, audio::load_wav_16k(std::span<const uint8_t>(
                                                          reinterpret_cast<const uint8_t*>(audio[used_audio].data()),
                                                          audio[used_audio].size())));
      ENGINE_ASSIGN_OR_RETURN(seg, audio_->encode(pcm));
      ++used_audio;
    } else {
      if (used_images >= images.size()) return InvalidArgument("the prompt has more image markers than images");
      ENGINE_ASSIGN_OR_RETURN(vision::RgbImage img, vision::decode_image(std::span<const uint8_t>(
                                                        reinterpret_cast<const uint8_t*>(images[used_images].data()),
                                                        images[used_images].size())));
      ENGINE_ASSIGN_OR_RETURN(seg, vision_->encode(img));
      ++used_images;
    }
    const Markers& mk = is_audio ? au : im;
    if (mk.begin != kNoToken) tokens.push_back(mk.begin);
    seg.start = static_cast<int32_t>(tokens.size());
    tokens.insert(tokens.end(), static_cast<size_t>(seg.rows()), mk.pad);
    if (mk.end != kNoToken) tokens.push_back(mk.end);
    media->segments.push_back(std::move(seg));
    pos = at + (is_audio ? kAudioMarker.size() : kMediaMarker.size());
  }
  if (used_images != images.size()) return InvalidArgument("the prompt has fewer image markers than images");
  if (used_audio != audio.size()) return InvalidArgument("the prompt has fewer audio markers than audio clips");
  tokenize_ns_.fetch_add(now_ns() - t0, std::memory_order_relaxed);
  tokenized_.fetch_add(1, std::memory_order_relaxed);
  return std::make_pair(std::move(tokens), std::move(media));
}

Result<int32_t> Engine::audio_tokens(std::span<const std::string> audio) const {
  if (!audio_) return Unsupported("this model was started without an mmproj with an audio encoder (--mmproj)");
  const audio::AudioEncoderInfo& ai = audio_->info();
  const int32_t markers = (ai.begin.empty() ? 0 : 1) + (ai.end.empty() ? 0 : 1);
  int32_t n = 0;
  for (const std::string& b : audio) {
    ENGINE_ASSIGN_OR_RETURN(std::vector<float> pcm, audio::load_wav_16k(std::span<const uint8_t>(
                                                        reinterpret_cast<const uint8_t*>(b.data()), b.size())));
    n += audio_->rows_for(static_cast<int64_t>(pcm.size())) + markers;
  }
  return n;
}

Result<int32_t> Engine::image_tokens(std::span<const std::string> images) const {
  if (!vision_) return Unsupported("this model was started without a vision encoder (--mmproj); it takes text only");
  int32_t n = 0;
  const int32_t align = vision_->config().patch_size * vision_->config().merge;
  // Each image row is one merged (Qwen-VL) or pooled (Gemma 4) block of patches.
  for (const std::string& b : images) {
    ENGINE_ASSIGN_OR_RETURN(vision::RgbImage img, vision::decode_image(std::span<const uint8_t>(
                                                      reinterpret_cast<const uint8_t*>(b.data()), b.size())));
    const vision::ImageSize s = vision_->target_size({img.width, img.height});
    n += (s.width / align) * (s.height / align) + 2;
  }
  return n;
}

Result<std::shared_ptr<RequestStream>> Engine::generate_text_with_images(std::string_view prompt,
                                                                         std::span<const std::string> images,
                                                                         const GenerateParams& params) {
  if (model_->config.is_embedding()) {
    return Unsupported("embedding models do not support text generation; use /v1/embeddings");
  }
  return generate_text_with_media(prompt, images, {}, params);
}

Result<std::shared_ptr<RequestStream>> Engine::generate_text_with_media(std::string_view prompt,
                                                                        std::span<const std::string> images,
                                                                        std::span<const std::string> audio,
                                                                        const GenerateParams& params) {
  if (model_->config.is_embedding()) {
    return Unsupported("embedding models do not support text generation; use /v1/embeddings");
  }
  if (images.empty() && audio.empty()) return generate_text(prompt, /*parse_special=*/true, params);
  ENGINE_ASSIGN_OR_RETURN(auto tm, tokenize_with_media(prompt, images, audio));
  return submit(std::move(tm.first), params, std::move(tm.second));
}

Result<std::shared_ptr<RequestStream>> Engine::generate_chat(std::span<const ChatMessage> messages,
                                                             const GenerateParams& params) {
  if (model_->config.is_embedding()) {
    return Unsupported("embedding models do not support chat completions; use /v1/embeddings");
  }
  if (!model_->chat_template) return Unsupported("model has no recognized chat template");
  ENGINE_ASSIGN_OR_RETURN(std::string text, model_->chat_template->apply(messages, /*add_generation_prompt=*/true));
  GenerateParams p = params;
  p.reply_prefix = reply_opening(text);
  std::vector<std::string> images, audio;
  for (const ChatMessage& m : messages) {
    images.insert(images.end(), m.images.begin(), m.images.end());
    audio.insert(audio.end(), m.audio.begin(), m.audio.end());
  }
  if (!images.empty() || !audio.empty()) return generate_text_with_media(text, images, audio, p);
  return generate_text(text, /*parse_special=*/true, p);
}

Result<Engine::EmbeddingResult> Engine::embed(std::span<const std::string> inputs) {
  if (!model_->config.is_embedding()) {
    return Unsupported("this model does not support embeddings (no pooling_type configured)");
  }
  if (model_->config.is_rerank()) {
    return Unsupported("this model is a reranker and gives no embeddings; use /v1/rerank");
  }
  if (inputs.empty()) return InvalidArgument("'input' must not be empty");
  const int64_t dim = model_->config.embedding_dim();
  const int64_t max_toks = std::min<int64_t>(transformer_->max_batch_tokens(), model_->config.context_length);

  EmbeddingResult res;
  res.embeddings.reserve(inputs.size());
  std::lock_guard<std::mutex> lock(embed_mu_);
  for (const std::string& text : inputs) {
    if (text.empty()) return InvalidArgument("'input' strings must not be empty");
    std::vector<TokenId> tokens;
    const int64_t t0 = now_ns();
    ENGINE_RETURN_IF_ERROR(model_->tokenizer->encode(text, /*add_special=*/true, /*parse_special=*/false, tokens));
    tokenize_ns_.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    tokenized_.fetch_add(1, std::memory_order_relaxed);
    if (tokens.empty()) return InvalidArgument("'input' produced no tokens");
    if (static_cast<int64_t>(tokens.size()) > max_toks) {
      return InvalidArgument("embedding input has " + std::to_string(tokens.size()) +
                             " tokens, exceeding limit " + std::to_string(max_toks));
    }
    KvBlockTable table(*kv_);
    ENGINE_RETURN_IF_ERROR(table.reserve(static_cast<int64_t>(tokens.size())));
    std::vector<float> vec(static_cast<size_t>(dim));
    ENGINE_RETURN_IF_ERROR(transformer_->forward_embed(tokens, *kv_, table.block_table(), vec));
    res.prompt_tokens += static_cast<int32_t>(tokens.size());
    res.embeddings.push_back(std::move(vec));
  }
  return res;
}

Result<Engine::RerankResult> Engine::rerank(std::string_view query, std::span<const std::string> documents) {
  if (!model_->config.is_rerank()) {
    return Unsupported("this model is not a reranker (pooling_type rank); use a reranker such as Qwen3-Reranker");
  }
  if (documents.empty()) return InvalidArgument("'documents' must not be empty");
  const int64_t max_toks = std::min<int64_t>(transformer_->max_batch_tokens(), model_->config.context_length);
  const std::string& tmpl = model_->rerank_template;

  RerankResult res;
  res.scores.reserve(documents.size());
  std::lock_guard<std::mutex> lock(embed_mu_);
  for (const std::string& doc : documents) {
    std::vector<TokenId> tokens;
    std::vector<int32_t> types;
    const int64_t t0 = now_ns();
    if (!tmpl.empty()) {
      // llama.cpp format_rerank_template: replace {query} and {document}, then tokenize with
      // special-token text parsed and no BOS/EOS added.
      std::string prompt;
      prompt.reserve(tmpl.size() + query.size() + doc.size());
      for (size_t pos = 0; pos < tmpl.size();) {
        if (tmpl.compare(pos, 7, "{query}") == 0) {
          prompt += query;
          pos += 7;
        } else if (tmpl.compare(pos, 10, "{document}") == 0) {
          prompt += doc;
          pos += 10;
        } else {
          prompt += tmpl[pos++];
        }
      }
      ENGINE_RETURN_IF_ERROR(model_->tokenizer->encode(prompt, /*add_special=*/false, /*parse_special=*/true, tokens));
    } else {
      size_t second = 0;
      tokens = model_->tokenizer->encode_pair(query, doc, &second);
      // BERT cross-encoders were trained with segment id 1 on the document (HF token_type_ids).
      // llama.cpp adds only the segment-0 row to every token, which lowers their scores
      // (ms-marco-MiniLM-L6-v2: 0.52 instead of 7.61 for a matching passage).
      if (transformer_->token_type_count() >= 2) {
        types.assign(tokens.size(), 0);
        std::fill(types.begin() + static_cast<std::ptrdiff_t>(second), types.end(), 1);
      }
    }
    tokenize_ns_.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    tokenized_.fetch_add(1, std::memory_order_relaxed);
    if (tokens.empty()) return InvalidArgument("rerank input produced no tokens");
    if (static_cast<int64_t>(tokens.size()) > max_toks) {
      return InvalidArgument("rerank input has " + std::to_string(tokens.size()) + " tokens, exceeding limit " +
                             std::to_string(max_toks));
    }
    KvBlockTable table(*kv_);
    ENGINE_RETURN_IF_ERROR(table.reserve(static_cast<int64_t>(tokens.size())));
    std::vector<float> out(static_cast<size_t>(model_->config.embedding_dim()));
    ENGINE_RETURN_IF_ERROR(transformer_->forward_embed(tokens, *kv_, table.block_table(), out, types));
    res.prompt_tokens += static_cast<int32_t>(tokens.size());
    res.scores.push_back(out[0]);
  }
  return res;
}

}  // namespace dynalm
