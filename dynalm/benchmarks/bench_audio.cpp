// Audio-input check against llama.cpp's mtmd (Gemma 4): encodes a WAV file
// with the mmproj's audio encoder, runs a chat prompt with it through the text
// model, and writes what a reference run writes (the audio rows, the logits
// from <audio|> on, greedy ids).
//
//   bench_audio <model.gguf> <mmproj.gguf> <audio.wav> <prompt.txt> <out_prefix> [n_gen] [threads]
//
// prompt.txt holds the rendered prompt with one <__media__> marker. Writes
// <out>.embd (int32 rows, int32 cols, f32 rows: the audio rows), <out>.mel
// (frames x mels of the first 30 s), <out>.logits and <out>.tokens. The text
// model runs fp32 activations (BENCH_AUDIO_INT8=<rows> for the engine's int8).

#include <chrono>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "dynacore/cpu/cpu_device.h"
#include "dynacore/hardware/cpu_info.h"
#include "dynacore/hardware/isa.h"
#include "dynacore/execution/thread_pool.h"
#include "kv_cache/kv_cache.h"
#include "loader/model_loader.h"
#include "model/transformer.h"
#include "runtime/sequence.h"
#include "audio/gemma4_audio.h"
#include "audio/wav.h"

using namespace dynalm;

namespace {

void dump(const std::string& path, const float* d, int32_t rows, int32_t cols) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(&rows), 4);
  f.write(reinterpret_cast<const char*>(&cols), 4);
  f.write(reinterpret_cast<const char*>(d), static_cast<std::streamsize>(sizeof(float) * rows * cols));
}

int fail(const Status& s) {
  std::fprintf(stderr, "error: %s\n", s.to_string().c_str());
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr, "usage: bench_audio model.gguf mmproj.gguf audio.wav prompt.txt out_prefix [n_gen] [threads]\n");
    return 2;
  }
  const std::string out = argv[5];
  const int n_gen = argc > 6 ? std::atoi(argv[6]) : 0;
  const int threads = argc > 7 ? std::atoi(argv[7]) : 0;
  std::ifstream pf(argv[4]);
  std::stringstream ss;
  ss << pf.rdbuf();
  const std::string prompt = ss.str();

  auto lm = load_model(argv[1]);
  if (!lm.ok()) return fail(lm.status());
  const ModelConfig& c = (*lm)->config;
  auto am = audio::Gemma4AudioEncoder::load(argv[2], threads);
  if (!am.ok()) return fail(am.status());
  if (*am == nullptr) return fail(Unsupported("the mmproj has no gemma4a audio encoder"));
  auto pcm = audio::read_wav(argv[3]);
  if (!pcm.ok()) return fail(pcm.status());
  const std::vector<float> wav = audio::resample(pcm->samples, pcm->sample_rate, audio::kSampleRate);
  {
    int64_t frames = 0;
    const std::vector<float> mel = (*am)->log_mel(std::span<const float>(wav).first(std::min<size_t>(wav.size(), 480000)), frames);
    dump(out + ".mel", mel.data(), static_cast<int32_t>(frames), (*am)->config().mels);
  }
  const auto t0 = std::chrono::steady_clock::now();
  auto seg = (*am)->encode(wav);
  if (!seg.ok()) return fail(seg.status());
  std::fprintf(stderr, "encode: %.1f ms, %d rows of %d\n",
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), seg->rows(),
               (*am)->config().proj_dim);
  dump(out + ".embd", seg->embd.data(), seg->rows(), (*am)->config().proj_dim);

  // Tokens: the text around the marker, <|audio> pads <audio|> (as llama.cpp lays them out).
  const Tokenizer& tok = *(*lm)->tokenizer;
  // Without a marker: the text alone (a control run), every token's logits written.
  const size_t at = prompt.find(kMediaMarker);
  std::vector<TokenId> tokens;
  std::shared_ptr<MediaInput> media;
  int32_t tail_start = 0;
  if (at == std::string::npos) {
    if (Status s = tok.encode(prompt, true, true, tokens); !s.ok()) return fail(s);
  } else {
    if (Status s = tok.encode(prompt.substr(0, at), true, true, tokens); !s.ok()) return fail(s);
    tokens.push_back(tok.find_token((*am)->config().audio_begin));
    media = std::make_shared<MediaInput>();
    media->width = c.input_embedding_width();
    seg->start = static_cast<int32_t>(tokens.size());
    tokens.insert(tokens.end(), static_cast<size_t>(seg->rows()), tok.find_token((*am)->config().audio_pad));
    tail_start = static_cast<int32_t>(tokens.size());
    tokens.push_back(tok.find_token((*am)->config().audio_end));
    if (Status s = tok.encode(prompt.substr(at + kMediaMarker.size()), false, true, tokens); !s.ok()) return fail(s);
    media->segments.push_back(std::move(*seg));
  }

  ThreadPool pool(threads > 0 ? threads : static_cast<int>(dynacore::cpu_info().physical_cores));
  dynacore::CpuDevice dev(pool, dynacore::select_best_isa(dynacore::cpu_info().features));
  const auto n = static_cast<int32_t>(tokens.size());
  const int32_t ctx = n + n_gen + 16;
  auto tf = Transformer::create(c, (*lm)->weights, dev, ctx, ctx);
  if (!tf.ok()) return fail(tf.status());
  KernelPlan base = KernelPlan::defaults();
  base.int8_decode_max_rows = std::getenv("BENCH_AUDIO_INT8") ? std::atoi(std::getenv("BENCH_AUDIO_INT8")) : 0;
  (*tf)->set_kernel_base(base);
  // BENCH_AUDIO_EXPERT_CACHE=<MiB>: MoE experts from the file into a RAM cache (--experts-from-disk).
  if (const char* ec = std::getenv("BENCH_AUDIO_EXPERT_CACHE")) {
    ExpertCache::Options eo;
    eo.budget_bytes = static_cast<int64_t>(std::atoll(ec)) << 20;
    if (Status s = (*tf)->enable_expert_cache(eo); !s.ok()) return fail(s);
  }
  KvGeometry geo = kv_geometry_for(c, DType::kF16, 16, ctx);
  auto kv = KvBlockPool::create(geo, dev, kv_layer_head_dims(c));
  if (!kv.ok()) return fail(kv.status());
  KvBlockTable table(**kv);
  if (Status s = table.reserve(ctx); !s.ok()) return fail(s);

  const int64_t V = c.vocab_size;
  const int32_t tail = n - tail_start;
  std::vector<float> logits(static_cast<size_t>(tail) * static_cast<size_t>(V));
  // BENCH_AUDIO_CHUNK=<rows>: the prompt in passes of that many rows (as the
  // scheduler's chunks; with BENCH_AUDIO_INT8 the small ones use int8).
  const int32_t chunk = std::getenv("BENCH_AUDIO_CHUNK") ? std::atoi(std::getenv("BENCH_AUDIO_CHUNK")) : n;
  for (int32_t b = 0; b < n; b += chunk) {
    const int32_t m = std::min(chunk, n - b);
    std::vector<float> part;
    const int32_t want = std::max(0, b + m - tail_start) - std::max(0, b - tail_start);
    SeqBatch sb{std::span<const TokenId>(tokens).subspan(static_cast<size_t>(b), static_cast<size_t>(m)), b,
                table.block_table(), want > 0, std::max(want, 1)};
    sb.media = media.get();
    part.resize(static_cast<size_t>(want > 0 ? want : 0) * static_cast<size_t>(V));
    if (Status s = (*tf)->forward_batch({&sb, 1}, **kv, part); !s.ok()) return fail(s);
    if (want > 0) {
      const int64_t first = std::max(b, tail_start) - tail_start;
      std::copy(part.begin(), part.end(), logits.begin() + first * V);
    }
  }
  dump(out + ".logits", logits.data(), tail, static_cast<int32_t>(V));
  {
    std::ofstream tf_out(out + ".tokens");
    for (int32_t i = tail_start; i < n; ++i) tf_out << tokens[static_cast<size_t>(i)] << "\n";
  }
  std::vector<float> last(logits.end() - V, logits.end());
  std::printf("greedy:");
  std::vector<TokenId> one(1), generated;
  for (int g = 0; g < n_gen; ++g) {
    TokenId best = 0;
    for (int64_t v = 1; v < V; ++v) {
      if (last[static_cast<size_t>(v)] > last[static_cast<size_t>(best)]) best = static_cast<TokenId>(v);
    }
    std::printf(" %d", best);
    if (tok.is_eog(best)) break;
    generated.push_back(best);
    one[0] = best;
    SeqBatch db{one, n + g, table.block_table(), true, 1};
    db.media = media.get();
    if (Status s = (*tf)->forward_batch({&db, 1}, **kv, last); !s.ok()) return fail(s);
  }
  std::printf("\n");
  std::fprintf(stderr, "text: %s\n", tok.decode(generated).c_str());
  return 0;
}
