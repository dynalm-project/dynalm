// `dynalm transcribe <model> <audio.wav>`: speech to text with a Whisper model
// (whisper.cpp ggml file) or a Parakeet TDT folder.

#include <cstdio>
#include <fstream>
#include <string>
#include <string_view>

#include "api/json.h"
#include "audio/wav.h"
#include "audio/cohere.h"
#include "audio/parakeet.h"
#include "audio/speech_model.h"
#include "audio/whisper.h"
#include "cli/commands.h"
#include "common/core.h"

namespace dynalm::cli {
namespace {

void usage() {
  std::fprintf(stderr,
               "usage: dynalm transcribe <model> <audio.wav> [options]\n"
               "\n"
               "  <model>              a Whisper model in whisper.cpp's format, for example\n"
               "                       https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin,\n"
               "                       or a Parakeet TDT folder (config.json, model.safetensors, tokenizer.json), for\n"
               "                       example a download of nvidia/parakeet-tdt-0.6b-v3, or a Cohere Transcribe folder\n"
               "                       (CohereLabs/cohere-transcribe-2.0)\n"
               "  <audio.wav>          WAV (PCM or float, any rate and channel count; resampled to 16 kHz mono)\n"
               "  --language CODE      en, de, ... or auto (default: auto; Parakeet always detects it)\n"
               "  --translate          translate to English\n"
               "  --no-fallback        greedy only: no re-decoding of failed windows at higher temperatures\n"
               "  --format FORMAT      text (default), json, verbose_json (segments with start and end times, and\n"
               "                       word times from Parakeet), srt or vtt (subtitles)\n"
               "  --timestamps         print one \"[start --> end]  text\" line per segment instead of the text\n"
               "  --threads N          CPU threads (default: the performance cores)\n"
               "  --dump-mel FILE      write the model's input features (float32) and exit: Whisper [mels][frames],\n"
               "                       Parakeet and Cohere [frames][mels]\n"
               "  --dump-encoder FILE  write the encoder output (float32) and exit: Whisper's first 30 s window,\n"
               "                       Parakeet's whole recording, Cohere's (audio up to 30 s)\n");
}

bool write_f32(const std::string& path, const std::vector<float>& v) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
  return static_cast<bool>(f);
}

}  // namespace

int cmd_transcribe(std::span<const std::string_view> args) {
  std::vector<std::string> pos;
  audio::TranscribeOptions opts;
  std::string format = "text", dump_mel, dump_enc;
  bool timestamps = false;
  int threads = 0;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string_view a = args[i];
    auto next = [&](std::string& out) {
      if (i + 1 >= args.size()) return false;
      out = std::string(args[++i]);
      return true;
    };
    std::string v;
    if (a == "--help" || a == "-h") {
      usage();
      return 0;
    } else if (a == "--language" || a == "-l") {
      if (!next(opts.language)) return usage(), 2;
    } else if (a == "--translate") {
      opts.translate = true;
    } else if (a == "--no-fallback") {
      opts.temperature_fallback = false;
    } else if (a == "--timestamps") {
      timestamps = true;
    } else if (a == "--format") {
      if (!next(format)) return usage(), 2;
    } else if (a == "--threads" || a == "-t") {
      if (!next(v)) return usage(), 2;
      threads = std::atoi(v.c_str());
    } else if (a == "--dump-mel") {
      if (!next(dump_mel)) return usage(), 2;
    } else if (a == "--dump-encoder") {
      if (!next(dump_enc)) return usage(), 2;
    } else if (a.starts_with("-")) {
      std::fprintf(stderr, "dynalm transcribe: unknown option '%.*s'\n", static_cast<int>(a.size()), a.data());
      return 2;
    } else {
      pos.emplace_back(a);
    }
  }
  if (pos.size() != 2) {
    usage();
    return 2;
  }
  if (format != "text" && format != "json" && format != "verbose_json" && format != "srt" && format != "vtt") {
    std::fprintf(stderr, "dynalm transcribe: --format is text, json, verbose_json, srt or vtt\n");
    return 2;
  }
  if (timestamps && format != "text") {
    std::fprintf(stderr, "dynalm transcribe: --timestamps goes with --format text\n");
    return 2;
  }
  opts.timestamps = timestamps || format == "verbose_json" || format == "srt" || format == "vtt";
  auto pcm = audio::read_wav(pos[1]);
  if (!pcm.ok()) {
    std::fprintf(stderr, "dynalm transcribe: %s\n", pcm.status().message().c_str());
    return 1;
  }
  const std::vector<float> samples = audio::resample(pcm->samples, pcm->sample_rate, audio::kSampleRate);
  auto model = audio::load_speech_model(pos[0], threads);
  if (!model.ok()) {
    std::fprintf(stderr, "dynalm transcribe: %s\n", model.status().message().c_str());
    return 1;
  }
  if (auto* pk = dynamic_cast<audio::ParakeetModel*>(model->get()); pk != nullptr && (!dump_mel.empty() || !dump_enc.empty())) {
    int frames = 0;
    const std::vector<float> feat = pk->features(samples, &frames);
    std::fprintf(stderr, "features: %d frames\n", frames);
    if (!dump_mel.empty() && !write_f32(dump_mel, feat)) return 1;
    if (!dump_enc.empty()) {
      auto enc = pk->encode(feat, frames);
      if (!enc.ok()) {
        std::fprintf(stderr, "dynalm transcribe: %s\n", enc.status().message().c_str());
        return 1;
      }
      if (!write_f32(dump_enc, *enc)) return 1;
    }
    return 0;
  }
  if (auto* co = dynamic_cast<audio::CohereTranscribeModel*>(model->get()); co != nullptr && (!dump_mel.empty() || !dump_enc.empty())) {
    int frames = 0;
    const std::vector<float> feat = co->features(samples, &frames);
    std::fprintf(stderr, "features: %d frames\n", frames);
    if (!dump_mel.empty() && !write_f32(dump_mel, feat)) return 1;
    if (!dump_enc.empty()) {
      auto enc = co->encode(feat, frames);
      if (!enc.ok()) {
        std::fprintf(stderr, "dynalm transcribe: %s\n", enc.status().message().c_str());
        return 1;
      }
      if (!write_f32(dump_enc, *enc)) return 1;
    }
    return 0;
  }
  auto* wm = dynamic_cast<audio::WhisperModel*>(model->get());
  if (wm != nullptr && (!dump_mel.empty() || !dump_enc.empty())) {
    int n_len = 0, n_len_org = 0;
    const std::vector<float> mel = wm->log_mel(samples, &n_len, &n_len_org);
    std::fprintf(stderr, "mel: %d bins x %d frames (%d cover the audio)\n", wm->hparams().n_mels, n_len, n_len_org);
    if (!dump_mel.empty() && !write_f32(dump_mel, mel)) return 1;
    if (!dump_enc.empty()) {
      auto enc = wm->encode(mel, n_len, 0);
      if (!enc.ok()) {
        std::fprintf(stderr, "dynalm transcribe: %s\n", enc.status().message().c_str());
        return 1;
      }
      if (!write_f32(dump_enc, *enc)) return 1;
    }
    return 0;
  }
  auto tr = (*model)->transcribe(samples, opts);
  if (!tr.ok()) {
    std::fprintf(stderr, "dynalm transcribe: %s\n", tr.status().message().c_str());
    return 1;
  }
  if (format == "text" && timestamps) {
    std::fputs(audio::transcript_lines(*tr).c_str(), stdout);
  } else if (format == "text") {
    std::printf("%s\n", tr->text.c_str());
  } else if (format == "srt") {
    std::fputs(audio::transcript_srt(*tr).c_str(), stdout);
  } else if (format == "vtt") {
    std::fputs(audio::transcript_vtt(*tr).c_str(), stdout);
  } else {
    const bool verbose = format == "verbose_json";
    std::printf("%s\n", json::dump(audio::transcript_json(*tr, verbose, verbose && (*model)->word_timestamps())).c_str());
  }
  const double total = tr->mel_ms + tr->encode_ms + tr->decode_ms;
  std::fprintf(stderr,
               "audio %.2f s, language %s, %d tokens, %d fallbacks | mel %.0f ms, encode %.0f ms, decode %.0f ms | "
               "real-time factor %.3f\n",
               tr->audio_seconds, tr->language.c_str(), tr->tokens, tr->fallbacks, tr->mel_ms, tr->encode_ms, tr->decode_ms,
               tr->audio_seconds > 0 ? total / 1000.0 / tr->audio_seconds : 0.0);
  return 0;
}

}  // namespace dynalm::cli
