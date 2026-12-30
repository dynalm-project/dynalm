// `dynalm run <model> -p <prompt> [options]`: streamed generation through the
// Engine (the same path the HTTP server uses). Without -p (or as `dynalm chat`)
// it starts an interactive chat (cli/chat.cpp).

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <chrono>
#include <string>
#include <thread>

#include "dynacore/device/device_registry.h"
#include "cli/chat.h"
#include "runtime/reasoning.h"
#include "cli/commands.h"
#include "registry/hf_quants.h"
#include "cli/size_arg.h"
#include "config/config.h"
#include "dynacore/base/timer.h"
#include "logging/log.h"
#include "dynacore/hardware/cpu_info.h"
#include "dynacore/cpu/cpu_device.h"
#include "dynacore/hardware/isa.h"
#include "dynacore/hardware/thread_qos.h"
#include "runtime/autotune.h"
#include "runtime/engine.h"
#include "runtime/speculative.h"
#include "runtime/text_stream.h"
#include "common/core.h"

namespace dynalm::cli {
namespace {

constexpr double kMiB = 1024.0 * 1024.0;

void usage() {
  std::fprintf(stderr,
               "usage: dynalm run <model> -p <prompt> [options]   one answer, then exit\n"
               "       dynalm run <model> [options]               interactive chat (same as dynalm chat)\n"
               "  -p, --prompt TEXT     prompt text\n"
               "  --quant Q             another quantization of a model name from its Hugging Face repository\n"
               "                        (e.g. --quant q8_0; same as the name qwen3:8b-q8_0); not benchmarked\n"
               "  -n, --max-tokens N    tokens to generate (default: until the model stops or the context\n"
               "                        is full; chat: 2048 per reply)\n"
               "  --chat                wrap the prompt in the model's chat template (default)\n"
               "  --raw                 use the prompt as-is (no chat template)\n"
               "  --system TEXT         system message (chat mode)\n"
               "  --stop TEXT           stop string (repeatable; never printed)\n"
               "  -t, --threads N       worker threads (default: physical cores; P-cores on hybrid CPUs)\n"
               "  -c, --ctx N           KV cache capacity in tokens (default 4096)\n"
               "  --batch N             max tokens per forward pass (default 256)\n"
               "  --kv f16|f32|q8_0     KV cache dtype (default f16; q8_0 halves its memory)\n"
               "  --experts-from-disk   MoE models larger than RAM: read the experts from the model file into a\n"
               "                        RAM cache (CPU, DynaCore kernels; same outputs). --expert-cache SIZE sets\n"
               "                        the cache (e.g. 8GB; default: what RAM leaves)\n"
               "  --prompt-cache DIR    keep prompt KV blocks on disk and reuse them across runs (CPU);\n"
               "                        --prompt-cache-size SIZE caps the files (oldest deleted first)\n"
               "  --spec-eagle DIR      speculative decoding with an EAGLE-3 head for this model (config.json +\n"
               "                        model.safetensors; CPU); --spec-k sets the drafts (default 4)\n"
               "  --engram FILE         qwen4exp: the PLE (engram) table file (default: the model's own, or\n"
               "                        the one *engram* file beside the model)\n"
               "  --mmproj FILE         the model's vision and/or audio encoder (an mmproj GGUF: Qwen3-VL, Qwen4,\n"
               "                        Gemma 4, LFM3-Audio); CPU\n"
               "  --image FILE          an image for the prompt (repeatable; PNG, JPEG, BMP, GIF, TGA; needs\n"
               "                        --mmproj). Goes where the prompt has <__media__>, else before it\n"
               "  --audio FILE          an audio clip for the prompt (repeatable; WAV; needs a Gemma 4 E2B / E4B or\n"
               "                        LFM3-Audio --mmproj). Goes where the prompt has <__audio__>, else before it\n"
               "  --int8-decode N       --mode exact on the CPU: int8 activations for matmuls of <= N rows (default 4, 64 on ARM; 0 = off)\n"
               "  --gpu                 use the GPU (the default when it can run the model)\n"
               "  --cpu                 use the CPU\n"
               "  --backend B           auto (default: GPU first, else CPU) | gpu | cpu | ggml-cpu | metal | vulkan | cuda\n"
               "  --mode M              auto (default) | performance | exact (DD-053 accuracy everywhere)\n"
               "                        | safe (fp32 CPU reference kernels); see dynalm autotune\n"
               "  --execution MODE      auto (default: compiled on GPUs and qmm CPUs) | reference | compiled: DynaCore IR + fusion (DD-072)\n"
               "  --no-stream           print only the final text\n"
               "sampling (default: greedy; chat: temp 0.8, top-k 40, top-p 0.9, repeat-penalty 1.1):\n"
               "  --temp T              temperature (0 = greedy; also --temperature)\n"
               "  --top-k K, --top-p P, --min-p P\n"
               "  --repeat-penalty R, --presence-penalty P, --frequency-penalty F, --repeat-last-n N\n"
               "  --seed S              RNG seed (reproducible output)\n"
               "speculative decoding (DD-044):\n"
               "  --spec ngram|DRAFT    prompt-lookup drafter, or a draft model sharing the vocabulary; runs\n"
               "                        on the device that runs the model (GPU first), drafting only as\n"
               "                        much as pays off by measured step and draft costs\n"
               "  --spec-k K            most tokens drafted per step (default 4)\n"
               "  --spec-fixed          CPU path: always draft K; by default k is chosen from {0, 3, K} by\n"
               "                        measured tokens/s, and speculation turns off when it is slower (DD-062)\n");
}

bool parse_int(std::string_view s, int& out) {
  auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
  return ec == std::errc() && p == s.data() + s.size();
}

bool parse_float(std::string_view s, float& out) {
  try {
    size_t used = 0;
    const std::string str(s);
    out = std::stof(str, &used);
    return used == str.size();
  } catch (...) {
    return false;
  }
}

struct SpecModel {
  std::unique_ptr<LoadedModel> model;
  std::unique_ptr<KvBlockPool> kv;
  std::unique_ptr<Transformer> tf;
};

// Prints a reply as it streams (or at the end without streaming). Chat
// replies show the thinking of reasoning models in its own block (ThinkDisplay).
class ReplyPrinter {
 public:
  ReplyPrinter(bool chat, bool stream) : chat_(chat), stream_(stream) {}
  void feed(std::string_view text) { put(chat_ ? think_.feed(text) : std::string(text)); }
  void finish() {
    if (chat_) put(think_.finish());
    std::printf(stream_ ? "\n" : "%s\n", text_.c_str());
  }

 private:
  void put(const std::string& s) {
    if (!stream_) {
      text_ += s;
    } else if (!s.empty()) {
      std::fwrite(s.data(), 1, s.size(), stdout);
      std::fflush(stdout);
    }
  }
  bool chat_, stream_;
  ThinkDisplay think_;
  std::string text_;
};

Status load_spec_model(const std::string& path, CpuDevice& be, DType kv_dtype, int ctx, int batch, SpecModel& out) {
  ENGINE_ASSIGN_OR_RETURN(out.model, load_model(path));
  ENGINE_ASSIGN_OR_RETURN(out.kv, KvBlockPool::create(kv_geometry_for(out.model->config, kv_dtype, 16, ctx), be));
  ENGINE_ASSIGN_OR_RETURN(out.tf, Transformer::create(out.model->config, out.model->weights, be, batch));
  return Status::Ok();
}

// `dynalm run --spec ...`: the single-sequence speculative path (the Engine's
// continuous-batching scheduler does not host drafters yet).
int run_speculative(const std::string& path, const std::string& spec, int k, bool adaptive,
                    const std::string& prompt,
                    const std::string& system, bool chat, bool stream, int threads, int ctx, int batch,
                    const EngineOptions& opts, const GenerateParams& params) {
  request_full_speed_process();  // as the Engine does (DD-052): this thread runs kernel chunks too
  request_full_speed_thread();
  ThreadPool pool(threads > 0 ? threads : cpu_info().physical_cores);
  CpuDevice be(pool, select_best_isa(cpu_info().features));
  SpecModel target, draft;
  if (Status st = load_spec_model(path, be, opts.kv_dtype, ctx, batch, target); !st.ok()) {
    std::fprintf(stderr, "run: %s\n", st.to_string().c_str());
    return 1;
  }
  const Tokenizer& tok = *target.model->tokenizer;
  std::unique_ptr<Drafter> drafter;
  if (spec == "ngram") {
    drafter = std::make_unique<NgramDrafter>();
  } else {
    if (Status st = load_spec_model(spec, be, opts.kv_dtype, ctx, batch, draft); !st.ok()) {
      std::fprintf(stderr, "run: draft: %s\n", st.to_string().c_str());
      return 1;
    }
    auto md = ModelDrafter::create(*draft.tf, *draft.kv, *draft.model->tokenizer, tok);
    if (!md.ok()) {
      std::fprintf(stderr, "run: %s\n", md.status().to_string().c_str());
      return 1;
    }
    drafter = std::move(*md);
  }
  std::vector<TokenId> ids;
  std::string_view reply_prefix;  // the engine's GenerateParams::reply_prefix
  if (chat) {
    if (!target.model->chat_template) {
      std::fprintf(stderr, "run: model has no chat template (use --raw)\n");
      return 1;
    }
    std::vector<ChatMessage> msgs;
    if (!system.empty()) msgs.push_back({"system", system});
    msgs.push_back({"user", prompt});
    auto text = target.model->chat_template->apply(msgs, true);
    if (!text.ok()) return 1;
    ids = tok.encode(*text, true, true);
    reply_prefix = reply_opening(*text);
  } else {
    ids = tok.encode(prompt, true, false);
  }

  SpeculativeGenerator gen(*target.tf, *target.kv, tok, *drafter);
  GenerateOptions go;
  go.max_new_tokens = params.max_tokens;
  go.stop_at_eog = params.stop_at_eog;
  SpeculativeOptions so;
  so.draft_tokens = k;
  so.adaptive = adaptive;
  so.sampling = params.sampling;
  TextStreamer streamer(tok, params.stop);
  ReplyPrinter out(chat, stream);
  out.feed(reply_prefix);
  SpeculativeStats st;
  const Stopwatch timer;
  double first_ms = -1;
  const Status s = gen.generate(ids, go, so, [&](TokenId t) {
    if (first_ms < 0) first_ms = timer.elapsed_ms();
    if (tok.is_eog(t) && go.stop_at_eog) return false;
    const TextStreamer::Delta d = streamer.push(t);
    out.feed(d.text);
    return !d.stopped;
  }, &st);
  if (!streamer.stopped()) out.feed(streamer.finish());
  out.finish();
  if (!s.ok()) {
    std::fprintf(stderr, "run: %s\n", s.to_string().c_str());
    return 1;
  }
  const double decode_s = (timer.elapsed_ms() - std::max(first_ms, 0.0)) / 1e3;
  const std::string adaptive_note =
      adaptive ? "adaptive: best k " + std::to_string(st.final_k) + ", " + std::to_string(st.plain_passes) + "/" +
                     std::to_string(st.target_passes) + " passes without drafts"
               : std::string("fixed k");
  std::fprintf(stderr,
               "\n[stats] prompt %zu tok | TTFT %.1f ms | generated %d tok, %.1f tok/s | drafter %s, k %d | "
               "acceptance %.0f%% | %.2f tokens per target pass | %s\n",
               ids.size(), first_ms, st.generated, decode_s > 0 ? (st.generated - 1) / decode_s : 0.0,
               std::string(drafter->name()).c_str(), k, 100 * st.acceptance(), st.tokens_per_pass(),
               adaptive_note.c_str());
  return 0;
}

}  // namespace

// Options `run` takes from the config file and DYNALM_* (config/config.h).
constexpr OptionSpec kRunConfigOptions[] = {
    {"model"}, {"threads"}, {"ctx"}, {"batch"}, {"kv"}, {"backend"}, {"cpu", false}, {"gpu", false}, {"execution"}, {"int8-decode"}, {"temperature"},
    {"max-tokens"}, {"mode"}, {"experts-from-disk", false}, {"expert-cache"}, {"prompt-cache"}, {"prompt-cache-size"},
    {"spec-eagle"}, {"engram"}, {"mmproj"},
};

int cmd_run(std::span<const std::string_view> raw_args) {
  auto merged = merge_config(raw_args, kRunConfigOptions);
  if (!merged.ok()) {
    std::fprintf(stderr, "run: %s\n", merged.status().message().c_str());
    return 1;
  }
  const std::vector<std::string_view> arg_views(merged->begin(), merged->end());
  const std::span<const std::string_view> args(arg_views);
  bool max_set = false, sampling_set = false;
  std::string path, prompt, system, config_model, quant;
  int max_tokens = 128, threads = 0, ctx = 4096, batch = 0;  // batch 0 = the device default
  bool chat = true, stream = true;
  std::string spec;
  std::vector<std::string> image_paths, audio_paths;
  int spec_k = 4;
  bool spec_fixed = false;
  EngineOptions opts;
  (void)apply_backend_choice("auto", opts);  // --backend auto
  TuneMode mode = TuneMode::kAuto;
  GenerateParams params;

  for (size_t i = 0; i < args.size(); ++i) {
    const std::string_view a = args[i];
    auto value = [&]() -> std::string_view { return i + 1 < args.size() ? args[++i] : std::string_view(); };
    bool ok = true;
    if (a == "-p" || a == "--prompt") prompt = value();
    else if (a == "--quant") quant = value();
    else if (a == "--system") system = value();
    else if (a == "--stop") params.stop.emplace_back(value());
    else if (a == "-n" || a == "--max-tokens") ok = parse_int(value(), max_tokens), max_set = true;
    else if (a == "-t" || a == "--threads") ok = parse_int_or_auto(value(), threads);
    else if (a == "-c" || a == "--ctx") ok = parse_int_or_auto(value(), ctx);
    else if (a == "--batch") ok = parse_int_or_auto(value(), batch);
    else if (a == "--model") config_model = value();
    else if (a == "--int8-decode") ok = parse_int(value(), opts.int8_decode_rows) && opts.int8_decode_rows >= 0;
    else if (a == "--experts-from-disk") opts.expert_cache_bytes = opts.expert_cache_bytes > 0 ? opts.expert_cache_bytes : -1;
    else if (a == "--expert-cache") ok = cli::parse_byte_size(value(), opts.expert_cache_bytes);
    else if (a == "--spec-eagle") ok = !(opts.eagle_path = std::string(value())).empty();
    else if (a == "--engram") ok = !(opts.engram_path = std::string(value())).empty();
    else if (a == "--mmproj") ok = !(opts.mmproj_path = std::string(value())).empty();
    else if (a == "--image") ok = !image_paths.emplace_back(value()).empty();
    else if (a == "--audio") ok = !audio_paths.emplace_back(value()).empty();
    else if (a == "--prompt-cache") ok = !(opts.scheduler.prompt_cache_dir = std::string(value())).empty();
    else if (a == "--prompt-cache-size") ok = cli::parse_byte_size(value(), opts.scheduler.prompt_cache_max_bytes);
    else if (a == "--chat") chat = true;
    else if (a == "--raw") chat = false;
    else if (a == "--no-stream") stream = false;
    else if (a == "--temp" || a == "--temperature") ok = parse_float(value(), params.sampling.temperature);
    else if (a == "--spec") spec = value();
    else if (a == "--spec-k") ok = parse_int(value(), spec_k) && spec_k >= 1;
    else if (a == "--spec-fixed") spec_fixed = true;
    else if (a == "--top-k") ok = parse_int(value(), params.sampling.top_k);
    else if (a == "--top-p") ok = parse_float(value(), params.sampling.top_p);
    else if (a == "--min-p") ok = parse_float(value(), params.sampling.min_p);
    else if (a == "--repeat-penalty") ok = parse_float(value(), params.sampling.repetition_penalty);
    else if (a == "--presence-penalty") ok = parse_float(value(), params.sampling.presence_penalty);
    else if (a == "--frequency-penalty") ok = parse_float(value(), params.sampling.frequency_penalty);
    else if (a == "--repeat-last-n") ok = parse_int(value(), params.sampling.penalty_last_n);
    else if (a == "--seed") {
      int seed = 0;
      ok = parse_int(value(), seed);
      params.sampling.seed = static_cast<uint64_t>(seed);
      params.sampling.has_seed = true;
    }
    else if (a == "--backend") {
      if (Status st = apply_backend_choice(value(), opts); !st.ok()) {
        std::fprintf(stderr, "run: %s\n", st.message().c_str());
        ok = false;
      }
    } else if (a == "--cpu" || a == "--gpu") {
      (void)apply_backend_choice(a.substr(2), opts);  // shorthands for --backend cpu / gpu
    } else if (a == "--mode") {
      auto m = parse_tune_mode(value());
      ok = m.ok();
      if (ok) mode = *m;
      else std::fprintf(stderr, "%s: %s\n", "run", m.status().message().c_str());
    } else if (a == "--execution") {
      auto x = parse_execution_mode(value());
      ok = x.ok();
      if (ok) opts.execution = *x;
    } else if (a == "--kv") {
      const std::string_view v = value();
      ok = v == "f16" || v == "f32" || v == "q8_0";
      opts.kv_dtype = v == "f32" ? DType::kF32 : v == "q8_0" ? DType::kQ8_0 : DType::kF16;
    } else if (path.empty() && !a.starts_with("-")) path = a;
    else ok = false;
    if (a.starts_with("--temp") || a.starts_with("--top-") || a == "--min-p" || a.ends_with("-penalty") ||
        a == "--repeat-last-n" || a == "--seed") {
      sampling_set = true;
    }
    if (!ok) {
      std::fprintf(stderr, "run: invalid argument '%.*s'\n", static_cast<int>(a.size()), a.data());
      usage();
      return 1;
    }
  }
  if (Status st = apply_tune_mode(mode, opts); !st.ok()) {
    std::fprintf(stderr, "run: %s\n", st.message().c_str());
    return 1;
  }
  if (path.empty()) path = config_model;  // model.path from the config file
  if (ctx == 0) ctx = 4096;               // auto
  if (batch == 0) batch = 256;            // auto
  const bool interactive = prompt.empty();
  // Images: read now, so a bad path fails before the model loads.
  std::vector<std::string> images;
  if (!image_paths.empty()) {
    if (opts.mmproj_path.empty()) {
      std::fprintf(stderr, "run: --image needs the model's vision encoder: --mmproj FILE\n");
      return 2;
    }
    if (interactive) {
      std::fprintf(stderr, "run: --image needs a prompt (-p)\n");
      return 2;
    }
    for (const std::string& ip : image_paths) {
      std::ifstream in(ip, std::ios::binary);
      if (!in) {
        std::fprintf(stderr, "run: cannot open image %s\n", ip.c_str());
        return 1;
      }
      images.emplace_back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
  }
  // Audio clips: read now too.
  std::vector<std::string> audio;
  if (!audio_paths.empty()) {
    if (opts.mmproj_path.empty()) {
      std::fprintf(stderr, "run: --audio needs the model's mmproj with an audio encoder: --mmproj FILE\n");
      return 2;
    }
    if (interactive) {
      std::fprintf(stderr, "run: --audio needs a prompt (-p)\n");
      return 2;
    }
    for (const std::string& ap : audio_paths) {
      std::ifstream in(ap, std::ios::binary);
      if (!in) {
        std::fprintf(stderr, "run: cannot open audio %s\n", ap.c_str());
        return 1;
      }
      audio.emplace_back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
  }
  if (interactive && (!chat || !spec.empty())) {
    std::fprintf(stderr, "run: interactive chat needs chat mode (no --raw, no --spec); pass -p for one prompt\n");
    return 1;
  }
  if (interactive) {
    if (!max_set) max_tokens = 2048;
    if (!sampling_set) {  // conversational defaults: greedy decoding tends to loop in long replies
      params.sampling.temperature = 0.8f;
      params.sampling.top_k = 40;
      params.sampling.top_p = 0.9f;
      params.sampling.repetition_penalty = 1.1f;
    }
  }
  if (path.empty() || max_tokens <= 0 || threads < 0 || ctx <= 0 || batch <= 0) {
    usage();
    return 1;
  }
  if (!quant.empty()) {
    auto tag = quant_ref_name(path, quant);
    if (!tag.ok()) {
      std::fprintf(stderr, "run: %s\n", tag.status().message().c_str());
      return 1;
    }
    path = *tag;
  }
  if (auto resolved = ensure_model(path, true); resolved.ok()) {
    path = *resolved;
  } else {
    std::fprintf(stderr, "run: %s\n", resolved.status().message().c_str());
    return 1;
  }
  if (!spec.empty() && spec != "ngram") {
    if (auto draft = ensure_model(spec, true); draft.ok()) {
      spec = *draft;
    } else {
      std::fprintf(stderr, "run: draft model: %s\n", draft.status().message().c_str());
      return 1;
    }
  }
  if (Status st = params.sampling.validate(); !st.ok()) {
    std::fprintf(stderr, "run: %s\n", st.to_string().c_str());
    return 1;
  }

  // The single-sequence speculative path runs on the CPU only. When the GPU may
  // run the model (--backend auto/gpu), speculate in the Engine instead, as
  // `dynalm serve --spec` does: same drafters, on the device that runs the model.
  const bool engine_spec = !spec.empty() && !spec_fixed && (opts.backend_auto || opts.backend != DeviceKind::kCpu);
  if (!spec.empty() && !engine_spec) {
    params.max_tokens = max_tokens;
    return run_speculative(path, spec, spec_k, !spec_fixed, prompt, system, chat, stream, threads, ctx, batch > 0 ? batch : 256,
                           opts, params);
  }
  if (engine_spec) {
    opts.scheduler.spec_k = spec_k;
    if (spec != "ngram") opts.draft_model_path = spec;
  }

  const Stopwatch load_timer;
  opts.model_path = path;
  opts.threads = threads;
  opts.kv_tokens = ctx;
  opts.max_batch_tokens = batch;
  auto eng = Engine::create(opts);
  if (!eng.ok()) {
    std::fprintf(stderr, "run: %s\n", eng.status().to_string().c_str());
    return 1;
  }
  Engine& e = **eng;
  const LoadedModel& lm = e.model();
  const ModelConfig& cfg = lm.config;
  LOG_INFO("Model: {} ({}, {})", cfg.name.empty() ? cfg.architecture : cfg.name, lm.architecture->name(),
           lm.quantization);
  LOG_INFO("Device: {}, threads: {}", e.backend_name(), e.threads());
  LOG_INFO("Weights: {:.1f} MiB mmapped, KV cache: {:.1f} MiB ({} tokens, {})", lm.weight_bytes / kMiB,
           e.kv_geometry().total_bytes() / kMiB, ctx, dtype_name(opts.kv_dtype));
  if (const auto ps = e.prepack_stats(); ps.tensors > 0 || ps.skipped > 0) {
    LOG_INFO("Repacked {} quantized tensors for the CPU kernels: {:.1f} MiB in {:.0f} ms ({} left in file layout by the "
             "memory budget)",
             ps.tensors, static_cast<double>(ps.packed_bytes) / kMiB, ps.ms, ps.skipped);
  }
  LOG_INFO("Load time: {:.1f} ms", load_timer.elapsed_ms());

  params.max_tokens = max_tokens;
  if (interactive) {
    ChatSettings cs;
    cs.system = system;
    cs.params = params;
    cs.context = ctx;
    return run_chat_session(e, std::move(cs));
  }
  // Without -n, the answer may use all the context the prompt leaves: it ends
  // at the model's end-of-turn token, or when the context is full.
  if (!max_set) {
    int32_t prompt_tokens = 0;
    if (chat && lm.chat_template.has_value()) {
      std::vector<ChatMessage> msgs;
      if (!system.empty()) msgs.push_back({"system", system});
      msgs.push_back({"user", prompt});
      if (auto text = lm.chat_template->apply(msgs, true); text.ok()) {
        prompt_tokens = static_cast<int32_t>(lm.tokenizer->encode(*text, true, true).size());
      }
    } else {
      prompt_tokens = static_cast<int32_t>(lm.tokenizer->encode(prompt, true, false).size());
    }
    if (!images.empty()) {
      auto n = e.image_tokens(images);
      if (!n.ok()) {
        std::fprintf(stderr, "run: %s\n", n.status().message().c_str());
        return 1;
      }
      prompt_tokens += *n;
    }
    if (!audio.empty()) {
      auto n = e.audio_tokens(audio);
      if (!n.ok()) {
        std::fprintf(stderr, "run: %s\n", n.status().message().c_str());
        return 1;
      }
      prompt_tokens += *n;
    }
    const auto context = static_cast<int32_t>(std::min<int64_t>(ctx, cfg.context_length));
    if (prompt_tokens >= context) {
      std::fprintf(stderr, "run: the prompt (%d tokens) does not fit the %d-token context (raise it with -c)\n",
                   prompt_tokens, context);
      return 1;
    }
    params.max_tokens = context - prompt_tokens;
  }
  const Stopwatch request_timer;
  Result<std::shared_ptr<RequestStream>> s = InvalidArgument("unreachable");
  if (chat) {
    std::vector<ChatMessage> msgs;
    if (!system.empty()) msgs.push_back({"system", system});
    msgs.push_back({"user", prompt});
    if (!images.empty()) {
      // One marker per image; before the prompt when it has none (as llama.cpp's mtmd-cli).
      std::string& content = msgs.back().content;
      if (content.find(kMediaMarker) == std::string::npos) {
        std::string markers;
        for (size_t k = 0; k < images.size(); ++k) markers += kMediaMarker;
        content = markers + content;
      }
      msgs.back().images = images;
    }
    if (!audio.empty()) {
      // The same for audio clips (llama.cpp's mtmd-cli puts media before the prompt).
      std::string& content = msgs.back().content;
      if (content.find(kAudioMarker) == std::string::npos) {
        std::string markers;
        for (size_t k = 0; k < audio.size(); ++k) markers += kAudioMarker;
        content = markers + content;
      }
      msgs.back().audio = audio;
    }
    s = e.generate_chat(msgs, params);
  } else if (!images.empty() || !audio.empty()) {
    s = e.generate_text_with_media(prompt, images, audio, params);
  } else {
    s = e.generate_text(prompt, /*parse_special=*/false, params);
  }
  if (!s.ok()) {
    std::fprintf(stderr, "run: %s\n", s.status().to_string().c_str());
    return 1;
  }

  std::string text;
  StreamEvent ev;
  double ttft_ms = -1, last_ms = 0;
  std::vector<double> gaps;
  ReplyPrinter out(chat, stream);
  while ((*s)->next(ev)) {
    if (!ev.text.empty()) {
      const double now = request_timer.elapsed_ms();
      if (ttft_ms < 0) {
        ttft_ms = now;
      } else {
        gaps.push_back(now - last_ms);
      }
      last_ms = now;
      out.feed(ev.text);
    }
    if (ev.done) break;
  }
  out.finish();
  if (ev.finish == StreamFinish::kError) {
    std::fprintf(stderr, "run: %s\n", ev.error.to_string().c_str());
    return 1;
  }

  const double total_ms = request_timer.elapsed_ms();
  std::sort(gaps.begin(), gaps.end());
  auto pct = [&](double p) {
    return gaps.empty() ? 0.0 : gaps[std::min(gaps.size() - 1, static_cast<size_t>(p / 100.0 * gaps.size()))];
  };
  const double decode_s = (total_ms - std::max(ttft_ms, 0.0)) / 1e3;
  std::fprintf(stderr,
               "\n[stats] prompt %d tok | TTFT %.1f ms | generated %d tok, %.1f tok/s | finish %s | "
               "inter-delta p50 %.1f p90 %.1f p99 %.1f ms\n",
               ev.prompt_tokens, ttft_ms, ev.completion_tokens,
               decode_s > 0 ? (ev.completion_tokens - 1) / decode_s : 0.0,
               std::string(stream_finish_name(ev.finish)).c_str(), pct(50), pct(90), pct(99));
  // Engine-side view of the same run: mean forward time of a decode step.
  for (int i = 0; i < 100 && e.stats().scheduler.running != 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  if (const SchedulerStats ss = e.stats().scheduler; ss.steps_decode_only > 0) {
    std::fprintf(stderr, "[engine] prefill %.1f ms (forward, %llu steps) | decode step %.1f ms (forward, %llu steps)\n",
                 ss.forward_prefill_only_ms + ss.forward_mixed_ms,
                 static_cast<unsigned long long>(ss.steps_prefill_only + ss.steps_mixed),
                 ss.forward_decode_only_ms / static_cast<double>(ss.steps_decode_only),
                 static_cast<unsigned long long>(ss.steps_decode_only));
  }
  return 0;
}

}  // namespace dynalm::cli
