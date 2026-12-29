// `dynalm speak <model> "text" -o out.wav`: text to speech with a Kokoro folder.

#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>

#include "audio/kokoro.h"
#include "audio/tts_model.h"
#include "audio/wav.h"
#include "cli/commands.h"
#include "common/core.h"

namespace dynalm::cli {
namespace {

void usage() {
  std::fprintf(stderr,
               "usage: dynalm speak <model> <text> [options]\n"
               "\n"
               "  <model>              a Kokoro folder: config.json, kokoro-v1_0.pth, voices/*.pt, and for text\n"
               "                       input misaki's us_gold.json and us_silver.json (see docs/cli.md)\n"
               "  <text>               what to say; - reads standard input\n"
               "  -o, --output FILE    where to write the audio (default: speech.wav)\n"
               "  --voice NAME         a voice from voices/ (default: af_heart)\n"
               "  --speed X            0.25 to 4 (default: 1)\n"
               "  --format FORMAT      wav (16-bit, default), pcm (raw 16-bit little-endian) or f32 (raw float32)\n"
               "  --phonemes           <text> is already phonemes in the model's alphabet\n"
               "  --print-phonemes     print the phonemes and exit\n"
               "  --voices             list the voices and exit\n"
               "  --no-noise           leave out the vocoder's random excitation noise (repeatable output)\n"
               "  --seed N             noise seed (default: random)\n"
               "  --threads N          CPU threads (default: the performance cores)\n"
               "  --dump-durations FILE  write the frames per phoneme id (int32) of a single piece\n");
}

}  // namespace

int cmd_speak(std::span<const std::string_view> args) {
  std::vector<std::string> pos;
  audio::SpeechOptions opts;
  std::string out = "speech.wav", format = "wav", dump_dur;
  bool print_phonemes = false, list_voices = false;
  int threads = 0;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string_view a = args[i];
    auto next = [&](std::string& o) {
      if (i + 1 >= args.size()) return false;
      o = std::string(args[++i]);
      return true;
    };
    std::string v;
    if (a == "--help" || a == "-h") {
      usage();
      return 0;
    } else if (a == "-o" || a == "--output") {
      if (!next(out)) return usage(), 2;
    } else if (a == "--voice") {
      if (!next(opts.voice)) return usage(), 2;
    } else if (a == "--speed") {
      if (!next(v)) return usage(), 2;
      opts.speed = std::strtof(v.c_str(), nullptr);
    } else if (a == "--format") {
      if (!next(format)) return usage(), 2;
    } else if (a == "--phonemes") {
      opts.phonemes = true;
    } else if (a == "--print-phonemes") {
      print_phonemes = true;
    } else if (a == "--voices") {
      list_voices = true;
    } else if (a == "--no-noise") {
      opts.noise = false;
    } else if (a == "--seed") {
      if (!next(v)) return usage(), 2;
      opts.seed = std::strtoull(v.c_str(), nullptr, 10);
    } else if (a == "--threads" || a == "-t") {
      if (!next(v)) return usage(), 2;
      threads = std::atoi(v.c_str());
    } else if (a == "--dump-durations") {
      if (!next(dump_dur)) return usage(), 2;
    } else if (a.starts_with("-") && a != "-") {
      std::fprintf(stderr, "dynalm speak: unknown option '%.*s'\n", static_cast<int>(a.size()), a.data());
      return 2;
    } else {
      pos.emplace_back(a);
    }
  }
  if (pos.size() != (list_voices ? 1u : 2u)) {
    usage();
    return 2;
  }
  if (format != "wav" && format != "pcm" && format != "f32") {
    std::fprintf(stderr, "dynalm speak: --format is wav, pcm or f32\n");
    return 2;
  }
  auto loaded = audio::load_tts_model(pos[0], threads);
  if (!loaded.ok()) {
    std::fprintf(stderr, "dynalm speak: %s\n", loaded.status().message().c_str());
    return 1;
  }
  audio::TextToSpeech& model = **loaded;
  if (list_voices) {
    for (const std::string& v : model.voices()) std::printf("%s\n", v.c_str());
    return 0;
  }
  std::string text = pos[1];
  if (text == "-") text.assign(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());
  auto* kokoro = dynamic_cast<audio::KokoroModel*>(&model);
  if (print_phonemes) {
    auto ps = opts.phonemes ? Result<std::string>(text) : kokoro->phonemize(text);
    if (!ps.ok()) {
      std::fprintf(stderr, "dynalm speak: %s\n", ps.status().message().c_str());
      return 1;
    }
    std::printf("%s\n", ps->c_str());
    return 0;
  }
  if (!dump_dur.empty()) {  // one piece through generate(), for checks
    auto ps = opts.phonemes ? Result<std::string>(text) : kokoro->phonemize(text);
    if (!ps.ok()) {
      std::fprintf(stderr, "dynalm speak: %s\n", ps.status().message().c_str());
      return 1;
    }
    int64_t n = 0;
    for (unsigned char c : *ps) n += (c & 0xC0) != 0x80;
    auto style = kokoro->voice_style(opts.voice.empty() ? "af_heart" : opts.voice, n);
    if (!style.ok()) {
      std::fprintf(stderr, "dynalm speak: %s\n", style.status().message().c_str());
      return 1;
    }
    std::vector<int32_t> dur;
    auto audio = kokoro->generate(kokoro->phoneme_ids(*ps), *style, opts.speed, opts.noise, opts.seed, &dur);
    if (!audio.ok()) {
      std::fprintf(stderr, "dynalm speak: %s\n", audio.status().message().c_str());
      return 1;
    }
    std::ofstream d(dump_dur, std::ios::binary);
    d.write(reinterpret_cast<const char*>(dur.data()), static_cast<std::streamsize>(dur.size() * 4));
    std::ofstream f(out, std::ios::binary);
    f.write(reinterpret_cast<const char*>(audio->data()), static_cast<std::streamsize>(audio->size() * 4));
    std::fprintf(stderr, "%zu ids, %zu samples\n", dur.size(), audio->size());
    return 0;
  }
  auto r = model.synthesize(text, opts);
  if (!r.ok()) {
    std::fprintf(stderr, "dynalm speak: %s\n", r.status().message().c_str());
    return 1;
  }
  std::string bytes;
  if (format == "wav") {
    bytes = audio::encode_wav16(r->pcm, r->sample_rate);
  } else if (format == "pcm") {
    bytes = audio::encode_pcm16(r->pcm);
  } else {
    bytes.assign(reinterpret_cast<const char*>(r->pcm.data()), r->pcm.size() * sizeof(float));
  }
  std::ofstream f(out, std::ios::binary);
  f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!f) {
    std::fprintf(stderr, "dynalm speak: cannot write %s\n", out.c_str());
    return 1;
  }
  const double secs = static_cast<double>(r->pcm.size()) / r->sample_rate;
  std::fprintf(stderr, "%s: %.2f s of audio in %d piece%s; text %.0f ms, model %.0f ms (%.1fx real time)\n", out.c_str(), secs,
               r->chunks, r->chunks == 1 ? "" : "s", r->g2p_ms, r->model_ms, r->model_ms > 0 ? secs * 1000 / r->model_ms : 0.0);
  return 0;
}

}  // namespace dynalm::cli
