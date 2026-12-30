// Image-input check against llama.cpp's mtmd: encodes an image with the
// vision model, runs a chat prompt with it through the text model, and writes
// what a reference run writes, for tools/vision_parity.py to compare.
//
//   bench_vision <model.gguf> <mmproj.gguf> <image> <prompt.txt> <out_prefix> [n_gen] [threads]
//
// prompt.txt holds the rendered prompt with one <__media__> marker. Writes
// <out>.embd (int32 rows, int32 cols, f32 rows: the image rows), <out>.logits
// (the logits of every token from <|vision_end|> on) and <out>.tokens (those
// token ids), and prints the greedy continuation's ids. The arithmetic is the
// fp32 reference (no int8 activations).
//   BENCH_VISION_INT8=<rows>: int8 activations up to that many rows, as the engine.
//   BENCH_VISION_CHUNK=<rows>: the prompt in passes of that many rows.
//   BENCH_VISION_EXPERT_CACHE=<MiB>: MoE experts read into a RAM cache of that size.
//   BENCH_VISION_CAUSAL=1: the image rows causal even where the model attends
//   bidirectionally over them (Gemma 4 larger than E4B), for a control run.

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
#include "vision/vision_model.h"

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
    std::fprintf(stderr, "usage: bench_vision model.gguf mmproj.gguf image prompt.txt out_prefix [n_gen] [threads]\n");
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
  auto vm = vision::VisionModel::load(argv[2], threads);
  if (!vm.ok()) return fail(vm.status());
  auto img = vision::load_image_file(argv[3]);
  if (!img.ok()) return fail(img.status());
  const vision::ImageSize ts = (*vm)->target_size({img->width, img->height});
  std::fprintf(stderr, "image %dx%d -> %dx%d\n", img->width, img->height, ts.width, ts.height);
  // As VisionModel::encode, with the pixels written out (<out>.pixels: 3 * h rows of w).
  const vision::RgbImage resized = vision::resize_pillow(*img, ts.width, ts.height, vision::ResizeFilter::kBicubic);
  const std::vector<float> px = vision::normalize_planar(resized, (*vm)->config().mean, (*vm)->config().std);
  dump(out + ".pixels", px.data(), 3 * ts.height, ts.width);
  const auto t0 = std::chrono::steady_clock::now();
  auto seg = (*vm)->encode_pixels(px, ts.width, ts.height);
  if (!seg.ok()) return fail(seg.status());
  std::fprintf(stderr, "encode: %.1f ms\n",
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  std::fprintf(stderr, "image rows: %d (%dx%d), %lld values each\n", seg->rows(), seg->grid_w, seg->grid_h,
               static_cast<long long>((*vm)->config().output_width()));
  dump(out + ".embd", seg->embd.data(), seg->rows(), static_cast<int32_t>((*vm)->config().output_width()));

  // Tokens: the text around the marker, <|vision_start|> pads <|vision_end|> (as the engine does).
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
    tokens.push_back(tok.find_token((*vm)->config().image_begin));
    media = std::make_shared<MediaInput>();
    media->width = c.input_embedding_width();
    seg->start = static_cast<int32_t>(tokens.size());
    tokens.insert(tokens.end(), static_cast<size_t>(seg->rows()), tok.find_token((*vm)->config().image_pad));
    tail_start = static_cast<int32_t>(tokens.size());
    tokens.push_back(tok.find_token((*vm)->config().image_end));
    if (Status s = tok.encode(prompt.substr(at + kMediaMarker.size()), false, true, tokens); !s.ok()) return fail(s);
    if (std::getenv("BENCH_VISION_CAUSAL")) seg->bidirectional = false;
    media->segments.push_back(std::move(*seg));
  }

  ThreadPool pool(threads > 0 ? threads : static_cast<int>(dynacore::cpu_info().physical_cores));
  dynacore::CpuDevice dev(pool, dynacore::select_best_isa(dynacore::cpu_info().features));
  const auto n = static_cast<int32_t>(tokens.size());
  const int32_t ctx = n + n_gen + 16;
  auto tf = Transformer::create(c, (*lm)->weights, dev, ctx, ctx);
  if (!tf.ok()) return fail(tf.status());
  KernelPlan base = KernelPlan::defaults();
  base.int8_decode_max_rows = std::getenv("BENCH_VISION_INT8") ? std::atoi(std::getenv("BENCH_VISION_INT8")) : 0;
  (*tf)->set_kernel_base(base);
  // BENCH_VISION_EXPERT_CACHE=<MiB>: MoE experts from the file into a RAM cache (--experts-from-disk).
  if (const char* ec = std::getenv("BENCH_VISION_EXPERT_CACHE")) {
    ExpertCache::Options eo;
    eo.budget_bytes = static_cast<int64_t>(std::atoll(ec)) << 20;
    if (Status s = (*tf)->enable_expert_cache(eo); !s.ok()) return fail(s);
  }
  KvGeometry geo = kv_geometry_for(c, DType::kF16, 16, ctx);
  auto kv = KvBlockPool::create(geo, dev, kv_layer_shapes(c));
  if (!kv.ok()) return fail(kv.status());
  KvBlockTable table(**kv);
  if (Status s = table.reserve(ctx); !s.ok()) return fail(s);

  const int64_t V = c.vocab_size;
  const int32_t tail = n - tail_start;
  std::vector<float> logits(static_cast<size_t>(tail) * static_cast<size_t>(V));
  // BENCH_VISION_CHUNK=<rows>: the prompt in passes of that many rows (as the
  // scheduler's chunks; with BENCH_VISION_INT8 the small ones use int8).
  const int32_t chunk = std::getenv("BENCH_VISION_CHUNK") ? std::atoi(std::getenv("BENCH_VISION_CHUNK")) : n;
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
