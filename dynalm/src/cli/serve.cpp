// `dynalm serve <model> [options]`: OpenAI-compatible HTTP server.

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>

#include "audio/speech_model.h"
#include "audio/tts_model.h"
#include "dynacore/device/device_registry.h"
#include "cli/commands.h"
#include "registry/hf_quants.h"
#include "cli/size_arg.h"
#include "config/config.h"
#include "registry/model_registry.h"
#include "logging/log.h"
#include "dynacore/hardware/cpu_info.h"
#include "runtime/autotune.h"
#include "runtime/engine.h"
#include "server/server.h"
#include "common/core.h"

namespace dynalm::cli {
namespace {

std::atomic<int> g_signals{0};
std::atomic<bool> g_shutdown_requested{false};
extern "C" void on_signal(int) { g_signals.fetch_add(1); }

constexpr OptionSpec kServeOptions[] = {
    {"model"},        {"host"},        {"port"},           {"model-id"},         {"threads"},
    {"ctx"},          {"batch"},       {"kv"},             {"http-threads"},     {"max-tokens"},
    {"max-active"},   {"request-timeout"}, {"temperature"}, {"backend"}, {"cpu", false}, {"gpu", false}, {"execution"}, {"shutdown-timeout"}, {"disable-admin", false}, {"int8-decode"}, {"policy"},
    {"api-key-file"}, {"api-keys-file"}, {"allow-unauthenticated", false}, {"disable-metrics", false}, {"disable-studio", false},
    {"solo-prefill-chunk"}, {"solo-prefill-split", false}, {"prefill-order"}, {"prefill-aging-ms"},
    {"spec"}, {"spec-k"}, {"mode"}, {"experts-from-disk", false}, {"expert-cache"}, {"prompt-cache"},
    {"prompt-cache-size"}, {"spec-eagle"}, {"engram"}, {"mmproj"},
};

void usage() {
  std::fprintf(stderr,
               "usage: dynalm serve <model> [options]\n"
               "  --config FILE           read options from FILE (key = value lines)\n"
               "  --host ADDR             bind address (default 127.0.0.1)\n"
               "  --port N                port (default 8000)\n"
               "  --model-id NAME         id reported by /v1/models (default: file name)\n"
               "  --quant Q               another quantization of a model name from its Hugging Face repository\n"
               "                          (e.g. --quant q8_0; same as the name qwen3:8b-q8_0); not benchmarked\n"
               "  -t, --threads N|auto    compute threads (auto: physical cores; P-cores on hybrid CPUs)\n"
               "  -c, --ctx N|auto        KV cache capacity in tokens (auto: from free RAM)\n"
               "  --batch N|auto          max tokens per forward pass (auto: 256)\n"
               "  --kv f16|f32|q8_0       KV cache dtype (default f16; q8_0 halves its memory)\n"
               "  --experts-from-disk     MoE models larger than RAM: read the experts from the model file into a\n"
               "                          RAM cache (CPU, DynaCore kernels; same outputs). --expert-cache SIZE sets\n"
               "                          the cache (e.g. 8GB; default: what RAM leaves)\n"
               "  --prompt-cache DIR      keep prompt KV blocks on disk and reuse them across runs (CPU);\n"
               "                          --prompt-cache-size SIZE caps the files (oldest deleted first)\n"
               "  --spec-eagle DIR        speculative decoding with an EAGLE-3 head for this model (config.json +\n"
               "                          model.safetensors; CPU); --spec-k sets the drafts (default 4)\n"
               "  --stt MODEL             also serve speech to text (POST /v1/audio/transcriptions): a Whisper\n"
               "                          ggml-*.bin file, or a Parakeet TDT or Cohere Transcribe folder (--whisper is the same)\n"
               "  --tts MODEL             also serve text to speech (POST /v1/audio/speech): a Kokoro or\n"
               "                          Qwen3-TTS-12Hz CustomVoice folder\n"
               "  --engram FILE           qwen4exp: the PLE (engram) table file (default: the model's own, or\n"
               "                          the one *engram* file beside the model)\n"
               "  --mmproj FILE           the model's vision encoder (mmproj: Qwen3-VL, Qwen4, Gemma 4; CPU): chat\n"
               "                          requests may then send image_url parts with data:image/... URLs\n"
               "  --int8-decode N         native CPU: int8 activations for matmuls of <= N rows (default 4, 64 on ARM; 0 = off;\n"
               "                          off makes outputs independent of batching, DD-053)\n"
               "  --policy P              balanced (default) | latency | throughput: first-token wait vs\n"
               "                          smooth streaming under load (DD-061)\n"
               "  --solo-prefill-chunk N  EXPERIMENTAL: prompt chunk and budget N in scheduler steps\n"
               "                          without decode rows (0 = off, the default)\n"
               "  --solo-prefill-split    with --solo-prefill-chunk: split it across waiting prompts\n"
               "  --prefill-order O       EXPERIMENTAL: fifo (default) | srpt (shortest remaining prompt first)\n"
               "  --prefill-aging-ms N    with srpt: prompts prefilling longer than N ms go first (default 20000)\n"
               "  --spec ngram|DRAFT      speculative decoding for every stream, same output: prompt-lookup\n"
               "                          drafts (ngram), or a small draft model with the same vocabulary\n"
               "                          (a file or name, e.g. qwen2.5:0.5b for a Qwen2.5 target)\n"
               "  --spec-k K              most drafted tokens per stream and step (default 4)\n"
               "  --gpu                   use the GPU (the default when it can run the model)\n"
               "  --cpu                   use the CPU\n"
               "  --backend B             auto (default: GPU first, else CPU) | gpu | cpu | ggml-cpu | metal | vulkan | cuda\n"
               "  --mode M                auto (default) | performance | exact (DD-053 accuracy everywhere)\n"
               "                          | safe (fp32 CPU reference kernels); see dynalm autotune\n"
               "  --execution MODE        auto (default: compiled on GPUs and qmm CPUs) | reference | compiled: DynaCore IR + fusion (DD-072)\n"
               "  --max-active N          concurrent requests before 503 (default 64)\n"
               "  --http-threads N|auto   HTTP workers (auto: max-active + 8)\n"
               "  --max-tokens N          default max_tokens per request (default 1024)\n"
               "  --temperature T         default temperature when a request omits it (default 1.0)\n"
               "  --request-timeout S     per-request timeout in seconds, 0 = none (default 600)\n"
               "  --shutdown-timeout S    drain time for in-flight requests on stop (default 30)\n"
               "  --disable-admin         turn off POST /admin/shutdown (used by `dynalm stop`)\n"
               "  --api-key-file FILE     require \"Authorization: Bearer <key>\" (key: first line of FILE;\n"
               "                          or set DYNALM_API_KEY); required to bind a non-loopback --host\n"
               "  --api-keys-file FILE    accept several keys, one per line ('#' comments); a key can be\n"
               "                          revoked by deleting its line and restarting\n"
               "  --disable-metrics       turn off GET /metrics\n"
               "  --disable-studio        turn off DynaLM Studio (GET /studio, /v1/status, /v1/studio/models)\n"
               "  --allow-unauthenticated bind a non-loopback --host without an API key (trusted networks\n"
               "                          behind an authenticating gateway only; see docs/security.md)\n"
               "Every option can also be set as DYNALM_<OPTION> (e.g. DYNALM_HTTP_THREADS=32)\n"
               "or in the config file; precedence: command line > environment > file.\n");
}

bool parse_int(std::string_view s, int& out) {
  auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
  return ec == std::errc() && p == s.data() + s.size();
}

std::string gib(int64_t bytes) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f GB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
  return buf;
}

}  // namespace

int cmd_serve(std::span<const std::string_view> raw_args) {
  auto merged = merge_config(raw_args, kServeOptions);
  if (!merged.ok()) {
    std::fprintf(stderr, "serve: %s\n", merged.status().to_string().c_str());
    return 1;
  }
  const std::vector<std::string>& args = *merged;

  EngineOptions eo;
  (void)apply_backend_choice("auto", eo);  // --backend auto
  TuneMode mode = TuneMode::kAuto;
  ServerOptions so;
  std::string stt_path, tts_path;
  int threads = 0, ctx = 0, batch = 0, http_threads = 0, max_tokens = 1024, max_active = 64;
  std::string spec;  // --spec: "" / "off" or "ngram"
  int32_t spec_k = 4;
  std::string api_key_file, api_keys_file;
  bool allow_unauthenticated = false;
  int request_timeout_s = 600, shutdown_timeout_s = 30;
  std::string quant;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string_view a = args[i];
    auto value = [&]() -> std::string_view { return i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view(); };
    bool ok = true;
    if (a == "--model") eo.model_path = value();
    else if (a == "--quant") quant = value();
    else if (a == "--host") so.host = value();
    else if (a == "--port") ok = parse_int(value(), so.port);
    else if (a == "--model-id") so.model_id = value();
    else if (a == "-t" || a == "--threads") ok = parse_int_or_auto(value(), threads);
    else if (a == "-c" || a == "--ctx") ok = parse_int_or_auto(value(), ctx);
    else if (a == "--batch") ok = parse_int_or_auto(value(), batch);
    else if (a == "--int8-decode") ok = parse_int(value(), eo.int8_decode_rows) && eo.int8_decode_rows >= 0;
    else if (a == "--experts-from-disk") eo.expert_cache_bytes = eo.expert_cache_bytes > 0 ? eo.expert_cache_bytes : -1;
    else if (a == "--expert-cache") ok = cli::parse_byte_size(value(), eo.expert_cache_bytes);
    else if (a == "--spec-eagle") ok = !(eo.eagle_path = std::string(value())).empty();
    else if (a == "--engram") ok = !(eo.engram_path = std::string(value())).empty();
    else if (a == "--mmproj") ok = !(eo.mmproj_path = std::string(value())).empty();
    else if (a == "--stt" || a == "--whisper") ok = !(stt_path = std::string(value())).empty();
    else if (a == "--tts") ok = !(tts_path = std::string(value())).empty();
    else if (a == "--prompt-cache") ok = !(eo.scheduler.prompt_cache_dir = std::string(value())).empty();
    else if (a == "--prompt-cache-size") ok = cli::parse_byte_size(value(), eo.scheduler.prompt_cache_max_bytes);
    else if (a == "--policy") ok = parse_scheduler_policy(value(), eo.scheduler.policy);
    else if (a == "--solo-prefill-chunk") ok = parse_int(value(), eo.scheduler.solo_prefill_chunk) && eo.scheduler.solo_prefill_chunk >= 0;
    else if (a == "--solo-prefill-split") eo.scheduler.solo_prefill_split = true;
    else if (a == "--spec") spec = value();
    else if (a == "--spec-k") ok = parse_int(value(), spec_k) && spec_k >= 1 && spec_k <= 16;
    else if (a == "--prefill-order") ok = parse_prefill_order(value(), eo.scheduler.prefill_order);
    else if (a == "--prefill-aging-ms") ok = parse_int(value(), eo.scheduler.prefill_aging_ms) && eo.scheduler.prefill_aging_ms >= 0;
    else if (a == "--http-threads") ok = parse_int_or_auto(value(), http_threads);
    else if (a == "--max-tokens") ok = parse_int(value(), max_tokens);
    else if (a == "--max-active") ok = parse_int(value(), max_active);
    else if (a == "--temperature") {
      const std::string v(value());
      char* end = nullptr;
      so.default_temperature = std::strtof(v.c_str(), &end);
      ok = !v.empty() && end == v.c_str() + v.size() && so.default_temperature >= 0.0f && so.default_temperature <= 2.0f;
    }
    else if (a == "--request-timeout") ok = parse_int(value(), request_timeout_s);
    else if (a == "--shutdown-timeout") ok = parse_int(value(), shutdown_timeout_s);
    else if (a == "--disable-admin") so.enable_admin = false;
    else if (a == "--api-key-file") api_key_file = value();
    else if (a == "--api-keys-file") api_keys_file = value();
    else if (a == "--disable-metrics") so.enable_metrics = false;
    else if (a == "--disable-studio") so.enable_studio = false;
    else if (a == "--allow-unauthenticated") allow_unauthenticated = true;
    else if (a == "--backend") {
      if (Status st = apply_backend_choice(value(), eo); !st.ok()) {
        std::fprintf(stderr, "serve: %s\n", st.message().c_str());
        ok = false;
      }
    } else if (a == "--cpu" || a == "--gpu") {
      (void)apply_backend_choice(a.substr(2), eo);  // shorthands for --backend cpu / gpu
    } else if (a == "--mode") {
      auto m = parse_tune_mode(value());
      ok = m.ok();
      if (ok) mode = *m;
      else std::fprintf(stderr, "%s: %s\n", "serve", m.status().message().c_str());
    } else if (a == "--execution") {
      auto x = parse_execution_mode(value());
      ok = x.ok();
      if (ok) eo.execution = *x;
    } else if (a == "--kv") {
      const std::string_view v = value();
      ok = v == "f16" || v == "f32" || v == "q8_0";
      eo.kv_dtype = v == "f32" ? DType::kF32 : v == "q8_0" ? DType::kQ8_0 : DType::kF16;
    } else if (!a.starts_with("-")) eo.model_path = a;  // positional wins over file/env
    else ok = false;
    if (!ok) {
      std::fprintf(stderr, "serve: invalid argument '%.*s'\n", static_cast<int>(a.size()), a.data());
      usage();
      return 1;
    }
  }
  if (Status st = apply_tune_mode(mode, eo); !st.ok()) {
    std::fprintf(stderr, "serve: %s\n", st.message().c_str());
    return 1;
  }
  if (eo.model_path.empty() || max_tokens <= 0 || max_active <= 0 || request_timeout_s < 0 || shutdown_timeout_s < 0 ||
      so.port < 0 || so.port > 65535) {
    usage();
    return 1;
  }
  if (!quant.empty()) {
    auto tag = quant_ref_name(eo.model_path, quant);
    if (!tag.ok()) {
      std::fprintf(stderr, "serve: %s\n", tag.status().message().c_str());
      return 1;
    }
    eo.model_path = *tag;
  }
  // A quantization tag (qwen3:8b-q8_0) is the id too.
  if (is_model_name(eo.model_path) && so.model_id.empty() && parse_quant_ref(eo.model_path)) {
    so.model_id = parse_quant_ref(eo.model_path)->name();
  }
  // A registry name is also the id clients see in /v1/models.
  if (const RegistryEntry* entry = is_model_name(eo.model_path) ? find_registry_entry(eo.model_path) : nullptr;
      entry != nullptr && so.model_id.empty()) {
    so.model_id = entry->name;
  }
  if (auto resolved = ensure_model(eo.model_path, true); resolved.ok()) {
    eo.model_path = *resolved;
  } else {
    std::fprintf(stderr, "serve: %s\n", resolved.status().message().c_str());
    return 1;
  }
  // Authentication (docs/security.md): a non-loopback bind needs a key.
  auto key = load_api_key(api_key_file);
  if (!key.ok()) {
    std::fprintf(stderr, "serve: %s\n", key.status().message().c_str());
    return 1;
  }
  if (!key->empty()) so.api_keys.push_back(std::move(*key));
  if (!api_keys_file.empty()) {
    auto keys = load_api_keys(api_keys_file);
    if (!keys.ok()) {
      std::fprintf(stderr, "serve: %s\n", keys.status().message().c_str());
      return 1;
    }
    so.api_keys.insert(so.api_keys.end(), keys->begin(), keys->end());
  }
  if (!is_loopback_host(so.host) && so.api_keys.empty() && !allow_unauthenticated) {
    std::fprintf(stderr,
                 "serve: --host %s exposes the server beyond this machine; set an API key (--api-key-file, "
                 "--api-keys-file or DYNALM_API_KEY), or pass --allow-unauthenticated behind an authenticating gateway\n",
                 so.host.c_str());
    return 1;
  }
  eo.threads = threads;
  if (spec == "ngram") {
    eo.scheduler.spec_k = spec_k;
  } else if (!spec.empty() && spec != "off") {
    // A draft model: a file or a registry name (downloaded like the target).
    auto draft = ensure_model(spec, true);
    if (!draft.ok()) {
      std::fprintf(stderr, "serve: --spec: %s\n", draft.status().message().c_str());
      return 1;
    }
    eo.draft_model_path = *draft;
    eo.scheduler.spec_k = spec_k;
  }
  if (!eo.eagle_path.empty()) eo.scheduler.spec_k = spec_k;  // --spec-k applies to --spec-eagle too
  eo.kv_tokens = ctx;
  eo.max_batch_tokens = batch;  // 0 = the device default (Engine)
  so.http_threads = http_threads;
  so.max_active = max_active;
  so.default_max_tokens = max_tokens;
  so.request_timeout_ms = static_cast<int64_t>(request_timeout_s) * 1000;
  so.on_shutdown_request = [] { g_shutdown_requested.store(true); };

  auto eng = Engine::create(eo);
  if (!eng.ok()) {
    std::fprintf(stderr, "serve: %s\n", eng.status().to_string().c_str());
    return 1;
  }
  Engine& e = **eng;
  const LoadedModel& lm = e.model();
  const MemoryInfo mem = memory_info();
  LOG_INFO("Model: {} ({})", lm.config.name.empty() ? lm.config.architecture : lm.config.name, lm.architecture->name());
  LOG_INFO("Quantization: {}", lm.quantization);
  LOG_INFO("Device: {}", e.backend_name());
  LOG_INFO("Threads: {}", e.threads());
  LOG_INFO("RAM required: {} (weights {}, KV cache {}); available {}", gib(e.weight_bytes() + e.kv_bytes()),
           gib(e.weight_bytes()), gib(e.kv_bytes()), gib(mem.available_bytes));
  LOG_INFO("KV cache: {} tokens ({}{})", e.kv_capacity_tokens(), dtype_name(eo.kv_dtype),
           ctx == 0 ? ", auto" : "");
  // The scheduler's effective budgets: --policy latency / throughput override the requested ones.
  const SchedulerConfig& sc = e.scheduler_config();
  LOG_INFO("Scheduler: continuous batching, {} policy (prefill budget {}, decode budget {}, max batch {})",
           scheduler_policy_name(sc.policy), sc.prefill_token_budget, sc.decode_token_budget, e.max_batch_tokens());
  if (sc.solo_prefill_chunk > 0) {  // effective (device default or --solo-prefill-chunk), clamped to the batch
    LOG_INFO("Solo prefill: chunk and budget {} in steps without decode rows, {}", sc.solo_prefill_chunk,
             sc.solo_prefill_split ? "split across prompts" : "FIFO");
  }
  LOG_INFO("Prefix cache: {}", eo.scheduler.enable_prefix_cache ? "enabled (radix)" : "disabled");
  // A draft model or an EAGLE-3 head logs itself at load.
  if (sc.spec_k > 0 && eo.draft_model_path.empty() && eo.eagle_path.empty()) {
    LOG_INFO("Speculative decoding: prompt lookup, up to {} drafts per stream", sc.spec_k);
  }

  std::unique_ptr<audio::SpeechModel> stt;
  if (!stt_path.empty()) {
    auto wm = audio::load_speech_model(stt_path, threads);
    if (!wm.ok()) {
      std::fprintf(stderr, "serve: --stt: %s\n", wm.status().message().c_str());
      return 1;
    }
    stt = std::move(*wm);
    so.transcriber = stt.get();
    // Its name in /v1/models: the file stem, or the folder name.
    std::string id = stt_path;
    while (id.size() > 1 && (id.back() == '/' || id.back() == '\\')) id.pop_back();
    so.transcriber_id = std::filesystem::is_directory(id) ? std::filesystem::path(id).filename().string()
                                                          : std::filesystem::path(id).stem().string();
    LOG_INFO("Speech to text: {} ({}, {} weights), POST /v1/audio/transcriptions", so.transcriber_id, stt->family(),
             stt->weight_type());
  }
  std::unique_ptr<audio::TextToSpeech> tts;
  if (!tts_path.empty()) {
    auto tm = audio::load_tts_model(tts_path, threads);
    if (!tm.ok()) {
      std::fprintf(stderr, "serve: --tts: %s\n", tm.status().message().c_str());
      return 1;
    }
    tts = std::move(*tm);
    so.speaker = tts.get();
    std::string id = tts_path;
    while (id.size() > 1 && (id.back() == '/' || id.back() == '\\')) id.pop_back();
    so.speaker_id = std::filesystem::is_directory(id) ? std::filesystem::path(id).filename().string()
                                                      : std::filesystem::path(id).parent_path().filename().string();
    LOG_INFO("Text to speech: {} ({}, {} voices), POST /v1/audio/speech", so.speaker_id, tts->family(), tts->voices().size());
  }
  Server server(e, so);
  if (Status st = server.start(); !st.ok()) {
    std::fprintf(stderr, "serve: %s\n", st.to_string().c_str());
    return 1;
  }
  if (!so.api_keys.empty()) {
    LOG_INFO("Authentication: API key required ({} key{})", so.api_keys.size(), so.api_keys.size() == 1 ? "" : "s");
  } else if (is_loopback_host(so.host)) {
    LOG_INFO("Authentication: off (loopback bind)");
  } else {
    LOG_WARN("Authentication: OFF on non-loopback address {} (--allow-unauthenticated)", so.host);
  }
  LOG_INFO("Listening on http://{}:{} (max {} concurrent requests, timeout {} s)", so.host, server.port(), max_active,
           request_timeout_s);
  if (so.enable_studio) {
    const bool v6 = so.host.find(':') != std::string::npos;
    LOG_INFO("Studio: http://{}:{}/studio", so.host == "0.0.0.0" || so.host == "::" ? "localhost"
                                            : v6                                   ? "[" + so.host + "]"
                                                                                   : so.host,
             server.port());
  }

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  while (g_signals.load() == 0 && !g_shutdown_requested.load()) std::this_thread::sleep_for(std::chrono::milliseconds(100));

  // Graceful drain: refuse new work, let in-flight requests finish, then stop.
  // A second signal skips the wait (remaining requests end as cancelled).
  server.begin_drain();
  const int signals_at_drain = g_signals.load();
  LOG_INFO("Draining {} in-flight request(s) (up to {} s; signal again to stop now)", server.active_requests(),
           shutdown_timeout_s);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(shutdown_timeout_s);
  while (server.active_requests() > 0 && std::chrono::steady_clock::now() < deadline &&
         g_signals.load() == signals_at_drain) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  if (server.active_requests() > 0) LOG_WARN("Stopping with {} request(s) still active", server.active_requests());
  LOG_INFO("Shutting down");
  server.stop();
  return 0;
}

}  // namespace dynalm::cli
