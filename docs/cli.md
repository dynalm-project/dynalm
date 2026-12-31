# DynaLM CLI Reference: Commands, Options & Ollama Migration

<!--
SEO Keywords: local LLM CLI, terminal chat LLM, run LLM command line, Ollama CLI alternative, dynalm run, dynalm serve, dynalm pull, offline AI CLI, CPU LLM runner, command line AI assistant.
AEO Direct Answer: DynaLM provides a developer-friendly command-line interface (CLI) to pull, run, chat, benchmark, and serve local LLMs directly on CPUs without GPUs or Python dependencies.
-->

The `dynalm` command-line interface provides complete control over model downloads, terminal chat, system diagnostics, performance benchmarking, and local OpenAI-compatible REST serving. Run `dynalm help`, or any command without arguments, to inspect help menus directly in your shell.

**Quick Start Workflow:**

```sh
dynalm doctor                 # System diagnostics & CPU SIMD tier check
dynalm pull qwen3:4b          # Download model from registry or Hugging Face
dynalm run qwen3:4b           # Interactive terminal chat (Ctrl+D or /bye to exit)
dynalm serve qwen3:4b         # OpenAI-compatible API on http://127.0.0.1:8000/v1
```

`run`, `serve` and `benchmark` automatically download a named model on first use if not already cached locally.

| Ollama | DynaLM |
|---|---|
| `ollama pull qwen3:4b` | `dynalm pull qwen3:4b` |
| `ollama run qwen3:4b` | `dynalm run qwen3:4b` |
| `ollama run qwen3:4b "question"` | `dynalm run qwen3:4b -p "question"` |
| `ollama list` | `dynalm models` |
| `ollama rm qwen3:4b` | `dynalm models rm qwen3:4b` |
| `ollama show qwen3:4b` | `dynalm inspect qwen3:4b` |
| `ollama serve` | `dynalm serve qwen3:4b` (one model per server) |
| `ollama stop` | `dynalm stop` |

## Model references

Wherever a command takes `<model>`, any of these work:

| Form | Example |
|---|---|
| Registry name `family:size` | `qwen3:4b`, `llama3.2:3b`, `gemma3:270m`, `granite3.1-moe:1b` |
| Alias or family | `qwen3`, `llama:3b`, `gemma:270m`, `phi` |
| Another quantization `name-quant` | `qwen3:8b-q8_0`, `llama3.1:8b-q5_k_m` (see [Other quantizations](#other-quantizations)) |
| GGUF file | `./models/qwen3-4b.gguf` |
| Hugging Face model folder | `./models/st/qwen2.5-0.5b-instruct` |

`dynalm models --available` lists the names (145). Each name maps to one tested GGUF download (source,
quantization and size are listed there). The plain names are the files measured against llama.cpp in
[perf/cpu-model-sweep-2026-12.md](perf/cpu-model-sweep-2026-12.md); `qwen3:0.6b-q8_0`,
`qwen3:1.7b-q8_0` and `smollm2:135m-q8_0` are the 8-bit files those names gave before. Downloads go to `$DYNALM_MODELS_DIR`, or
`~/.dynalm/models` when that variable is unset. `./models` is also searched.

---

## Global options

```text
dynalm [-q | -v | --log-level LEVEL] <command> [args]
dynalm help | --help | --version
```

| Option | Effect |
|---|---|
| `-q`, `--quiet` | errors only |
| `-v`, `--verbose` | debug detail |
| `--log-level L` | `quiet`, `normal` (default), `verbose`, `debug`, `trace` (also `error`, `warn`, `info`, `off`) |

`DYNALM_LOG_LEVEL` sets the default.

---

## Models

### `dynalm pull`: download a model

```text
dynalm pull <name|link> [--quant Q] [-o DIR] [--force] [--check]
```

| Option | Meaning |
|---|---|
| `<name>` | A registry name: `qwen3:4b`, `llama:3b`, ... (`dynalm models --available`) |
| `<link>` | A Hugging Face file link (page or download link), the short form `<owner>/<repo>/<file>.gguf`, or any http(s) URL to a `.gguf` |
| `--quant Q` | Another quantization of `<name>` from the same Hugging Face repository, e.g. `--quant q8_0`. Same as the name `qwen3:8b-q8_0`. Not benchmarked; see [Other quantizations](#other-quantizations) |
| `-o DIR` | Where to save (default `$DYNALM_MODELS_DIR` or `~/.dynalm/models`) |
| `--check` | Only check whether DynaLM can run it (reads 256 KiB, saves nothing): the architecture, and the tokenizer when its keys are in those bytes |
| `--force` | Download even if it looks unsupported, or download again |

```sh
dynalm pull qwen3:4b
dynalm pull https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/main/Qwen3-4B-Q4_K_M.gguf
dynalm pull bartowski/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf
dynalm pull unsloth/gemma-3-4b-it-GGUF/gemma-3-4b-it-Q4_K_M.gguf --check
```

- Unsupported architectures are refused before the download starts.
- Interrupted downloads resume when you run the same command again.
- Files from Hugging Face are checked against the SHA-256 that Hugging Face publishes for them
  (about 20 s for a 5 GB file). A file that does not match is deleted and the pull fails.
  Files from other servers, which publish no checksum, are not checked; pull says so.
- Gated models (e.g. official Llama): accept the license on Hugging Face, then set `HF_TOKEN`.
- Needs `curl`, which is built into Windows 10+, macOS and Linux.

Which models to pick: run `dynalm models --available` or see the README catalog.

### Other quantizations

Each registry name is one measured file, usually Q4_K_M. The Hugging Face repository it comes
from often has other quantizations too. You can pull, run and serve them by adding the
quantization to the name, or with `--quant`:

```sh
dynalm models --quants qwen3:8b            # what the repository has (one listing request)
dynalm pull qwen3:8b --quant q8_0          # same as: dynalm pull qwen3:8b-q8_0
dynalm run qwen3:8b-q8_0 -p "Hello"
dynalm serve qwen3:8b --quant q5_k_m       # /v1/models reports qwen3:8b-q5_k_m
dynalm rm qwen3:8b-q8_0
```

```text
qwen3:8b: unsloth/Qwen3-8B-GGUF (main)

NAME                QUANT             SIZE  PARTS  STATUS
qwen3:8b-q3_k_m     Q3_K_M          4.1 GB      1  not benchmarked
qwen3:8b            Q4_K_M          5.0 GB      1  benchmarked
qwen3:8b-q8_0       Q8_0            8.7 GB      1  not benchmarked
qwen3:8b-ud-iq3_xxs UD-IQ3_XXS      3.4 GB      1  not benchmarked
...
```

- **Not benchmarked.** DynaLM measures speed and accuracy only for the registry file. Pull prints
  this note, and `run` and `serve` print it again when they start one of these files.
- **Checked.** The file list (Hugging Face tree API) gives each file's SHA-256 (its LFS object
  id). The download must match it, and the `X-Linked-ETag` header if the server sends one too.
- **Names.** The quantization is read from the file name, so the different naming styles of
  bartowski, unsloth, lmstudio-community, mradermacher (`.i1-Q4_K_M`) and Qwen (`q4_k_m`) all
  work. Unsloth's dynamic files are `ud-q4_k_xl` and similar. Case does not matter.
- **Split files** (`Q8_0/Model-Q8_0-00001-of-00002.gguf`, ...) are downloaded part by part into
  the model store and loaded from the first part.
- **Errors.** When the repository has no such file, pull fails and lists the quantizations it
  has. Quantizations DynaLM cannot run yet (IQ1_M, IQ3_XS, TQ1_0,
  TQ2_0) are refused before the download; `--force` downloads them anyway.
- A name that is already in the registry wins: `qwen3:0.6b --quant q8_0` is the measured
  `qwen3:0.6b-q8_0`.
- `dynalm models --quants <name> --json` prints the list as JSON (name, quant, repo, size,
  status, files with path, size and sha256).

### `dynalm models`: local models

```text
dynalm models [--dir DIR]          (aliases: dynalm list, dynalm ls)
dynalm models --available          names that pull/run accept
dynalm models --available --json   the same, as JSON (name, arch, quant, url, file, size)
dynalm models --quants <name>      other quantizations in the name's Hugging Face repository
dynalm models rm <name>... [-y]
```

```text
NAME                                     FORMAT           SIZE  LOCATION             QUANTIZATION STATUS
qwen3:4b                                 GGUF           2.5 GB  ~/.dynalm/models     Q4_K_M       ready
st/qwen2.5-0.5b-instruct/                SafeTensors    988 MB  models               bfloat16     ready
```

Lists GGUF files, Hugging Face model folders and unfinished downloads in the model store and
`./models`. Files from the registry show their name, and other quantizations of a registry
model show their tag (`qwen3:8b-q8_0`). Nothing is loaded into RAM.

### `dynalm rm`: delete models

```text
dynalm rm <model>... [-y] [--dir DIR]       (also: dynalm models rm, dynalm delete)
```

```sh
dynalm rm qwen3:4b                         # asks "delete ... ? [y/N]"
dynalm rm modelA modelB -y                 # no question
dynalm rm st/qwen2.5-0.5b-instruct         # a Hugging Face folder
```

Deletes only GGUF files, `.gguf.part` downloads and Hugging Face model folders. Anything else is refused.

### `dynalm inspect`: model details

```text
dynalm inspect <model> [--metadata] [--tensors]
```

Shows architecture, parameter count, layers, attention heads and GQA grouping, MoE experts, context length,
vocabulary, quantization by tensor type and the RAM estimate. Registry names work for downloaded models.
`--metadata` adds every GGUF key; `--tensors` lists every tensor. Works on GGUF files and Hugging Face folders.

**Support** is checked in three parts, each by the same code a load runs:
- **Architecture:** an adapter exists.
- **Tokenizer:** the tokenizer model and pre-tokenizer load.
- **Weights:** every tensor type runs (GGUF), or the quantization is supported (safetensors).

`Supported: YES` only when all three pass; otherwise `NO (...)` names the failing parts. A Hugging
Face folder that holds only `config.json` and the tokenizer files (no weights yet) is checked too,
and reported as `PARTIAL`.

---

## Chat and generation

### `dynalm chat`: interactive chat (like `ollama run`)

```text
dynalm chat <model> [options]
dynalm run  <model> [options]          (same thing: run without -p)
```

```text
$ dynalm --log-level warn chat models/Qwen3-4B-Q4_K_M.gguf
Chatting with Qwen3 4B. Type /help for commands, /bye to exit.
>>> /think off
Thinking off.
>>> My name is Sam. What is 2+3?
5, Sam.
>>> What is my name?
Your name is Sam.
>>> /bye
```

The model is loaded once and the conversation is remembered. Follow-up messages start quickly because
DynaLM reuses the earlier conversation instead of reprocessing it. When the conversation outgrows the
context (`-c`), the oldest exchanges are dropped.

**Commands inside the chat:**

| Command | What it does |
|---|---|
| `/help` | List the commands |
| `/bye`, `/exit`, `/quit` | Leave (also Ctrl+D, or Ctrl+Z then Enter on Windows) |
| `/clear` | Forget the conversation |
| `/system TEXT` | Set the system message and start over. `/system` alone shows it |
| `/think on` / `/think off` | Qwen3 reasoning on/off (off = direct answers, much faster) |
| `/set temp 0.7` | Temperature (0 = always the most likely word) |
| `/set top_p 0.9`, `/set top_k 40`, `/set min_p 0.05` | Sampling filters |
| `/set repeat_penalty 1.1` | Discourage repetition |
| `/set max_tokens 4096` | Longest reply |
| `/set seed 42` | Reproducible replies |
| `/show` | Model, settings, messages in history |
| `/stats on` / `/stats off` | Print speed after each reply |
| `"""` | Start a multi-line message; finish it with another `"""` |
| Ctrl+C | Stop the current reply (the chat keeps going) |

Chat uses the same options as `run`, below. Its defaults are conversational: temp 0.8, top-k 40, top-p 0.9,
repeat-penalty 1.1, and up to 2048 tokens per reply. Any sampling flag you pass replaces them.

### `dynalm run`: one prompt, one answer

```text
dynalm run <model> -p <prompt> [options]
```

| Option | Meaning |
|---|---|
| `-p, --prompt TEXT` | The prompt (without it, `run` starts a chat) |
| `--quant Q` | Another quantization of a registry name, pulled if missing ([Other quantizations](#other-quantizations)) |
| `-n, --max-tokens N` | Tokens to generate (default: until the model stops or the context is full; chat: 2048 per reply) |
| `--system TEXT` | System message |
| `--chat` / `--raw` | Use the model's chat template (default) / send the text as is |
| `--stop TEXT` | Stop when this text appears (repeatable; it is not printed) |
| `-t, --threads N` | Compute threads (default: physical cores; performance cores on hybrid CPUs) |
| `-c, --ctx N` | Context / KV cache size in tokens (default 4096) |
| `--batch N` | Max tokens per forward pass (default 256) |
| `--kv f16\|f32\|q8_0` | KV cache precision (default f16; `q8_0` halves its memory) |
| `--int8-decode N` | DynaLM's CPU kernels (`--mode exact` on the CPU): int8 activations for matmuls of ≤ N rows (default 4, 64 on ARM64; 0 = off, making output independent of batching) |
| `--gpu` / `--cpu` | Use the GPU (the default when it can run the model) / use the CPU. Same as `--backend gpu` / `--backend cpu` |
| `--backend auto\|gpu\|cpu\|metal\|vulkan\|cuda` | Compute backend. `auto` (default): a GPU built into this binary (CUDA, then Metal, then Vulkan) when it starts and runs the model, else the CPU (the reason is logged). Each GPU needs its build option (`-DENABLE_METAL/VULKAN/CUDA=ON`); see [gpu.md](gpu.md). `DYNACORE_GPU_INDEX=N` picks the N-th GPU of that kind |
| `--backend cpu` / `ggml-cpu` | The CPU. On CPUs with SME (Apple M4 class), `cpu` (and `auto` without a GPU) uses DynaLM's own CPU kernels (qmm, SME prefill): 1.53× llama.cpp on CPU suite v1, mean KL ≤ 4e-7 against llama.cpp's logits (docs/perf/cpu-suite-v1.md). On other CPUs it uses ggml's CPU kernels: 8-bit activations as in llama.cpp, llama.cpp-level accuracy (Qwen2.5-1.5B: mean KL 0.023 against the fp32 reference). Models they cannot run use DynaLM's own kernels. `ggml-cpu`: the fast kernels only, an error if they cannot run the model. For DD-053 accuracy on the CPU use `--mode exact` (DynaLM's own kernels: int8 activations per 32 values for up to 4 rows, 64 on ARM64, with SIMD on AVX2 and on ARM with dot-product instructions; fp32 otherwise). `--backend native-cpu` is not part of this release: it is an error that names `--mode exact` |
| `--mode M` | `auto` (default), `performance`, `exact` (DD-053 accuracy on every device, never ggml's 8-bit CPU kernels) or `safe` (fp32 CPU reference kernels only). See [Execution modes and AutoTune](#execution-modes-and-autotune) |
| `--no-stream` | Print the answer at the end instead of word by word |
| `--mmproj FILE` | The model's vision encoder (an mmproj GGUF; projectors `qwen3vl_merger` for Qwen3-VL and Qwen4, `gemma4v` for Gemma 4 E2B / E4B / 26B-A4B / 31B, `gemma4uv` for Gemma 4 12B; Gemma 4 E2B / E4B files also hold the `gemma4a` audio encoder (the 12B file's `gemma4ua` audio encoder is not loaded); LFM3-Audio files hold the `lfm3a` audio encoder). CPU only |
| `--image FILE` | An image for the prompt (repeatable; PNG, JPEG, BMP, GIF, TGA; needs `--mmproj`). It goes where the prompt has `<__media__>`, else before the prompt |
| `--audio FILE` | An audio clip for the prompt (repeatable; WAV in any sample rate and channel count; needs a Gemma 4 E2B / E4B or LFM3-Audio `--mmproj`, which holds the audio encoder). It goes where the prompt has `<__audio__>`, else before the prompt ([perf/gemma4-audio-2026-12.md](perf/gemma4-audio-2026-12.md)) |

Sampling (default for `run`: greedy, i.e. always the most likely token):

| Option | Meaning |
|---|---|
| `--temp T` | Temperature (0 = greedy; 0.7–1.0 for more varied text) |
| `--top-k K`, `--top-p P`, `--min-p P` | Limit the choice to the most likely tokens |
| `--repeat-penalty R`, `--presence-penalty P`, `--frequency-penalty F` | Discourage repetition |
| `--repeat-last-n N` | How many recent tokens the penalties look at |
| `--seed S` | Reproducible output |

Speculative decoding (a small drafter proposes tokens and the model checks several at once;
with greedy sampling every kept token is the model's own choice):

| Option | Meaning |
|---|---|
| `--spec ngram` | Draft from text already in the prompt (good for summaries and code edits) |
| `--spec models/small.gguf` | Use a small model with the same vocabulary as the draft model |
| `--spec-k K` | Most tokens drafted per step (default 4) |
| `--spec-fixed` | Always draft K tokens. By default k is chosen from {0, 3, K} by measured speed, and speculation turns itself off when it is slower |

```sh
dynalm run models/Qwen3-4B-Q4_K_M.gguf -p "Explain recursion /no_think"
dynalm run models/model.gguf -p "Write a haiku" --temp 0.9 --seed 7
dynalm run models/qwen2.5-1.5b-instruct-q4_k_m.gguf -p "..." --spec models/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

---

## Speech to text

### `dynalm transcribe`: audio to text (Whisper, Parakeet, Cohere Transcribe)

```bash
curl -LO https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin
dynalm transcribe ggml-large-v3-turbo-q8_0.bin speech.wav
dynalm transcribe ggml-large-v3-turbo-q8_0.bin interview.wav --language de --format verbose_json
```

The model is a Whisper file in whisper.cpp's format (`ggml-*.bin` from
[ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp)): it holds the mel filters
and the vocabulary, so nothing else is needed. Tested with large-v3-turbo in f16, q8_0 and q5_0
([perf/stt-whisper-2026-12.md](perf/stt-whisper-2026-12.md)). The loader also takes the other
Whisper sizes and English-only `.en` files (same format; f32, f16, q4_0, q4_1, q5_0, q5_1, q8_0),
but those were not tested on real files. The audio is a WAV file in any sample rate and channel
count; it is resampled to 16 kHz mono.

**Parakeet TDT** (`nvidia/parakeet-tdt-0.6b-v3`, 25 European languages): give the Hugging Face
folder (`config.json`, `model.safetensors`, `tokenizer.json`):

```bash
hf download nvidia/parakeet-tdt-0.6b-v3 --local-dir parakeet-tdt-0.6b-v3   # 2.5 GB
dynalm transcribe parakeet-tdt-0.6b-v3 speech.wav
```

It gives the same text as transformers' `ParakeetForTDT` (73 of 73 LibriSpeech clips) at about
40x real time on an M4 Pro ([perf/stt-parakeet-2026-12.md](perf/stt-parakeet-2026-12.md)). It
detects the language itself (`--language` and `--translate` do not apply) and encodes the whole
recording at once, up to 24 minutes.

**Cohere Transcribe 2.0** (`CohereLabs/cohere-transcribe-2.0`, 14 languages: ar de el en es fr
it ja ko nl pl pt vi zh): give the Hugging Face folder (bf16 `model.safetensors`, 4.3 GB; DynaLM
keeps the weights in bf16):

```bash
hf download CohereLabs/cohere-transcribe-2.0 --local-dir cohere-transcribe-2.0
dynalm transcribe cohere-transcribe-2.0 speech.wav --language en
```

It gives the same text as transformers' `CohereAsrV2ForConditionalGeneration`
([perf/stt-cohere-2026-12.md](perf/stt-cohere-2026-12.md)). `--language` picks one of the 14
codes; `auto` lets the model detect it. Audio over 30 s is cut into pieces of up to 35 s at the
quietest point, as the model's processor does.

| Option | Meaning |
|---|---|
| `--language CODE` | Whisper: `en`, `de`, ... or `auto` (default: detect from the first 30 s) |
| `--translate` | Whisper: translate to English |
| `--no-fallback` | greedy only: do not decode failed windows again at higher temperatures (`whisper-cli -nf`) |
| `--format FORMAT` | `text` (default), `json`, `verbose_json` (segments with start and end times; Parakeet adds `words`), `srt` or `vtt` (subtitles) |
| `--timestamps` | print one `[00:00:00.000 --> 00:00:10.400]  text` line per segment instead of the plain text |
| `--threads N` | CPU threads (default: the performance cores) |

Decoding follows whisper.cpp without timestamps and beam search (`whisper-cli -nt -bs 1`): 30 s
windows, the previous windows' text as the prompt, the same token filters, and the same temperature
fallback (a window that loops or is unlikely is decoded again at 0.2 ... 1.0, best of 5).

**Timestamps.** `--timestamps`, `--format verbose_json`, `srt` and `vtt` give each segment a start
and end time. Whisper then decodes with its timestamp tokens (`<|0.00|>` ... `<|30.00|>`, 20 ms
steps) as `whisper-cli` does without `-nt`: segments run between timestamp tokens, and the next
window starts at the last timestamp instead of a fixed 30 s, so the text can differ slightly from
the plain `text` output. Parakeet times every token from the decoder (80 ms encoder frames: 10 ms
feature hop x 8x subsampling) and gives sentence segments plus per-word times (`words` in
`verbose_json`), as transformers' `ParakeetProcessor` and NeMo compute them. Cohere Transcribe
gives one segment per audio chunk (up to 35 s) and no word times. The plain `text` output is
unchanged.

```bash
dynalm transcribe ggml-large-v3-turbo-q8_0.bin jfk.wav --timestamps
# [00:00:00.000 --> 00:00:10.400]  And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
dynalm transcribe parakeet-tdt-0.6b-v3 speech.wav --format srt > speech.srt
``` Use q8_0
or q5_0 files: f16 weights run on DynaCore's generic kernels, about 4x slower. The timing line
on stderr gives the real-time factor (processing time / audio length; below 1 is faster than
real time). `dynalm serve --stt MODEL` serves the same model at
`POST /v1/audio/transcriptions` ([api.md](api.md)).

## Server (OpenAI-compatible API)

## Text to speech

### `dynalm speak`: text to audio (Kokoro-82M, Qwen3-TTS)

```bash
hf download hexgrad/Kokoro-82M config.json kokoro-v1_0.pth voices/af_heart.pt --local-dir kokoro   # 330 MB
curl -L -o kokoro/us_gold.json https://raw.githubusercontent.com/hexgrad/misaki/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data/us_gold.json
curl -L -o kokoro/us_silver.json https://raw.githubusercontent.com/hexgrad/misaki/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data/us_silver.json
dynalm speak kokoro "Hello! This is DynaLM speaking." -o hello.wav
```

The model is a [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) folder: `config.json`,
the PyTorch checkpoint `kokoro-v1_0.pth` (read directly; no Python needed), and one or more voices in
`voices/` (download more from the same repository, for example `voices/am_michael.pt`). English text
needs misaki's lexicons `us_gold.json` and `us_silver.json` (Apache 2.0) in the same folder. The output
is 24 kHz mono.

Text becomes phonemes with a port of misaki 0.9.4's English rules (lexicon lookup, stress, -s / -ed /
-ing endings, numbers, currencies, letter spelling). Two differences from Kokoro's own Python package:
words that are in neither lexicon are **dropped** (misaki falls back to espeak-ng, which is GPL and not
part of DynaLM), and a rule-based tagger replaces spaCy, so a few heteronyms ("I read ...") can take
the other pronunciation. To control pronunciation exactly, pass phonemes with `--phonemes`. On 70 test
sentences the phonemes equal misaki's, and the audio matches the reference to a log-mel cosine of
0.999999 ([perf/tts-kokoro-2026-12.md](perf/tts-kokoro-2026-12.md)).

| Option | Meaning |
|---|---|
| `-o`, `--output FILE` | where to write the audio (default `speech.wav`) |
| `--voice NAME` | a voice from `voices/` (default `af_heart`); `--voices` lists them |
| `--speed X` | 0.25 to 4 (default 1) |
| `--format FORMAT` | `wav` (16-bit, default), `pcm` (raw 16-bit little-endian) or `f32` (raw float32) |
| `--phonemes` | the text is already phonemes in Kokoro's alphabet |
| `--print-phonemes` | print the phonemes and exit |
| `--no-noise`, `--seed N` | the vocoder adds random excitation noise, as the reference does; leave it out, or fix its seed, for repeatable output |
| `--threads N` | CPU threads (default: the performance cores) |

Long text is split into pieces of at most 510 phonemes at sentence ends. `<text>` can be `-` to read
standard input. `dynalm serve --tts FOLDER` serves the same model at `POST /v1/audio/speech`
([api.md](api.md)).

### `dynalm speak` with Qwen3-TTS (12 Hz CustomVoice)

```bash
hf download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --local-dir qwen3-tts   # 4.2 GB
dynalm speak qwen3-tts "Hello! This is DynaLM speaking." --voice ryan --language english -o hello.wav
dynalm speak qwen3-tts "I can't believe it worked." --instruct "Speak with excitement" -o excited.wav
```

The model is a Hugging Face folder of `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (the 0.6B CustomVoice folder has the same layout but was not tested):
`config.json`, `generation_config.json`, `model.safetensors`, the text tokenizer (`vocab.json`,
`merges.txt`, `tokenizer_config.json`) and `speech_tokenizer/` (the 12 Hz codec). No Python is needed.
It runs on the CPU in fp32 (6.9 GB of weights for the 1.7B model): a Qwen3 talker predicts the first
of 16 codebooks per 80 ms frame, a 5-layer code predictor the other 15, and the codec decoder turns
the codes into 24 kHz mono audio. Only the CustomVoice models (built-in speakers) are supported, not
the Base (voice cloning) or VoiceDesign models.

| Option | Meaning |
|---|---|
| `--voice NAME` | a speaker from `config.json` (default `ryan`); `--voices` lists them |
| `--language L` | `auto` (default), `english`, `chinese`, `japanese`, `korean`, `german`, `french`, ... |
| `--instruct TEXT` | a style instruction, for example `"Speak slowly and warmly"` (1.7B models) |
| `--greedy` | pick the most likely codes instead of sampling (repeatable output) |
| `--seed N` | sampling seed (default: random) |
| `--dump-codes FILE`, `--codes FILE` | write the generated codes, or decode given codes (`[frames][16]` int32) |

Sampling uses `generation_config.json` as the reference package does (temperature 0.9, top-k 50,
repetition penalty 1.05). With `--greedy` the codes equal the `qwen-tts` 0.1.1 reference's, and the
codec decoder's audio matches it to an SNR above 110 dB
([perf/tts-qwen3-2026-12.md](perf/tts-qwen3-2026-12.md)). `--speed` is not supported (use an
instruction). The whole text is spoken in one pass, without streaming.

### `dynalm serve`

```text
dynalm serve <model> [options]
```

| Option | Meaning |
|---|---|
| `--config FILE` | Read options from a file (`key = value` lines) |
| `--host ADDR` | Bind address (default `127.0.0.1`). A non-loopback address (`0.0.0.0`, a LAN IP) needs an API key ([security.md](security.md)) |
| `--port N` | Port (default 8000) |
| `--model-id NAME` | Name reported by `/v1/models` (default: file name) |
| `--quant Q` | Another quantization of a registry name, pulled if missing ([Other quantizations](#other-quantizations)) |
| `-t, --threads N\|auto` | Compute threads |
| `-c, --ctx N\|auto` | KV cache capacity in tokens (auto: sized from free RAM) |
| `--batch N\|auto` | Max tokens per forward pass |
| `--kv f16\|f32\|q8_0` | KV cache precision (default f16; `q8_0` halves its memory) |
| `--int8-decode N` | int8 activations for matmuls of ≤ N rows (default 4; 0 = off) |
| `--max-active N` | Concurrent requests before answering 503 (default 64). The scheduler generates for at most 64 at once; above 64, the others wait in its queue until a stream finishes |
| `--policy P` | `balanced` (default), `latency` (smooth streaming, slower first token under load) or `throughput` (fast first token, burstier streaming) |
| `--http-threads N\|auto` | HTTP worker threads |
| `--max-tokens N` | Default `max_tokens` per request (default 1024) |
| `--temperature T` | Default temperature when a request omits it (default 1.0) |
| `--request-timeout S` | Per-request timeout in seconds, 0 = none (default 600) |
| `--shutdown-timeout S` | Time to finish in-flight requests on stop (default 30) |
| `--disable-admin` | Turn off `POST /admin/shutdown` (used by `dynalm stop`) |
| `--api-key-file FILE` | Require `Authorization: Bearer <key>` on every endpoint except `GET /health`; the key is the first line of FILE (or set `DYNALM_API_KEY`), at least 16 characters |
| `--api-keys-file FILE` | Accept several keys, one per line (blank lines and lines starting with `#` are skipped; each at least 16 characters). Give each user or app its own key; to revoke one, delete its line and restart. Combines with `--api-key-file` and `DYNALM_API_KEY` |
| `--disable-metrics` | Turn off `GET /metrics` (404) |
| `--disable-studio` | Turn off DynaLM Studio (`GET /studio`, `GET /v1/status`, `GET /v1/studio/models`; 404) |
| `--allow-unauthenticated` | Allow a non-loopback `--host` without a key (only behind an authenticating gateway; [deployment.md](deployment.md)) |
| `--spec ngram\|DRAFT` | Speculative decoding for every stream, same output as without it. `ngram`: drafts from text already in the conversation (good for summaries, code edits, extraction). `DRAFT`: a small model with the same vocabulary, a file or a name (for a Qwen2.5 target, `qwen2.5:0.5b`); it drafts for all streams in a few batched passes on the same device. A stream whose drafts keep failing stops drafting for a while. `/metrics`: `dynalm_spec_drafted_tokens_total`, `dynalm_spec_accepted_tokens_total` |
| `--spec-k K` | With `--spec` or `--spec-eagle`: most drafted tokens per stream and step (default 4) |
| `--spec-eagle DIR` | Speculative decoding with an EAGLE-3 head trained for this model (a directory with `config.json` and `model.safetensors`, for example `AngelSlim/Qwen3-4B_eagle3`). The head reads the model's own features and drafts for every stream; output is the same as without it. CPU only |
| `--experts-from-disk` | Mixture-of-experts models larger than RAM: the experts are read from the model file into a RAM cache when the router picks them, the rest of the model stays in RAM. Same output as with the whole model in RAM. Runs on DynaCore's CPU kernels. [perf/moe-ssd-plan.md](perf/moe-ssd-plan.md) |
| `--expert-cache SIZE` | The expert cache's size (`8GB`, `512MB`; implies `--experts-from-disk`). Default: a third of RAM minus the rest of the model, at least two layers' experts |
| `--engram FILE` | qwen4exp (Qwen4) models: the per-layer n-gram embedding (PLE / engram) table, a separate GGUF such as unsloth's `*-engram-Q5_1.gguf_file`. Default: the table inside the model file, else the one `*engram*` file next to the model. The table is read a few rows per token through the file mapping, so it does not count toward the RAM the model needs |
| `--stt MODEL` | Also serve speech to text at `POST /v1/audio/transcriptions` and `/v1/audio/translations`: a Whisper `ggml-*.bin` file, or a Parakeet TDT or Cohere Transcribe folder (see [Speech to text](#speech-to-text)). `--whisper` is the same. CPU only |
| `--tts MODEL` | Also serve text to speech at `POST /v1/audio/speech`: a Kokoro-82M or Qwen3-TTS 12 Hz CustomVoice folder (see [Text to speech](#text-to-speech)). CPU only |
| `--prompt-cache DIR` | Keep the KV cache of prompts as files in DIR and reuse it for prompts that start the same way, also after a restart; a request paused for lack of KV memory resumes from these files instead of recomputing. CPU only |
| `--prompt-cache-size SIZE` | The most the prompt cache files take; the oldest are deleted first (default: no limit) |

Every option can also be set as `DYNALM_<OPTION>` (e.g. `DYNALM_PORT=9000`) or in the config file.
Precedence: command line > environment > file.

### `dynalm stop` (alias `unload`)

```text
dynalm stop [--host 127.0.0.1] [--port 8000]
```

Asks the running server to finish its current requests and exit.

### HTTP endpoints

| Method and path | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat (OpenAI format, `"stream": true` for streaming) |
| `POST /v1/completions` | Plain text completion |
| `GET /v1/models` | The served model |
| `GET /health` | `200` when ready, `503` while draining |
| `GET /metrics` | Prometheus metrics (requests, TTFT, inter-token latency, tokens; matmul calls and rows per CPU kernel: `dynacore_matmul_calls_total{kernel=...}`, `dynacore_matmul_rows_total{kernel=...}`) |
| `POST /admin/shutdown` | Graceful stop (loopback only; what `dynalm stop` calls) |

```sh
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true,"temperature":0.7}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(model="any", messages=[{"role": "user", "content": "Hi"}])
print(reply.choices[0].message.content)
```

Request fields: `messages` / `prompt`, `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
`stop`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `stream`.

Images (server started with `--mmproj`): a message `content` array may hold
`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` parts between text
parts. Only base64 data URLs are accepted: the server never fetches an http URL or opens a file a
request names.

```sh
dynalm serve Qwen3-VL-2B-Instruct-Q8_0.gguf --mmproj mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf --cpu
dynalm run Qwen3-VL-2B-Instruct-Q8_0.gguf --mmproj mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf \
  --image photo.png -p "Describe this image."
```

Audio (Gemma 4 E2B / E4B, server started with their `--mmproj`): `{"type": "input_audio",
"input_audio": {"data": "<base64 WAV>", "format": "wav"}}` parts, as in OpenAI's API. Other formats
return `400`; convert with `ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`.

```sh
dynalm run gemma-4-E2B-it-Q8_0.gguf --mmproj mmproj-gemma-4-E2B-it-Q8_0.gguf --cpu \
  --audio speech.wav -p "Transcribe this audio."
```

---

## Diagnostics and configuration

| Command | What it shows |
|---|---|
| `dynalm doctor [--json]` | System report for bug reports; loads no model and runs no benchmark. Versions (DynaLM, DynaCore), OS, CPU and cores (P/E), caches, ISA support (detected at run time), RAM, the backends built in (DynaLM's CPU kernels for `--mode exact`, ggml CPU, Metal / Vulkan / CUDA with the devices each finds), the device `--backend auto` tries first, default thread counts, model store, config file, the AutoTune cache state, a short kernel self-test, actionable warnings, and status. Exit code 1 when not ready. (`dynalm info` is an alias.) |
| `dynalm version` | DynaLM and DynaCore versions, build type, compiler, compiled and selected kernels |
| `dynalm config [show]` | Every configuration key, its effective value and its source (default, file, environment) |
| `dynalm config path` / `init` | The config file in use / write a commented starter `~/.dynalm/config.yaml` |
| `dynalm benchmark <model> [options]` | Load test: throughput and P50-P99 latency |
| `dynalm autotune` | The CPU features detected at run time, the GPU backends built in, which kernels each CPU path uses, what each `--mode` runs, and the tuned settings stored for this machine |
| `dynalm autotune --run <model>` | Measures decode speed at a few CPU thread counts and stores the fastest for this model and device (see below) |
| `dynalm autotune --clear` | Deletes the tuning cache |

Configuration keys and precedence: [configuration.md](configuration.md).

### `dynalm cpu-report`: measure DynaLM against llama.cpp on this CPU

```text
dynalm cpu-report [--quick] [--models 1.5b,4b,8b] [--llama DIR] [--out DIR]
                  [--rounds N] [--threads N] [--anonymous] [--dry-run]
```

Measures DynaLM's CPU paths against llama.cpp on this machine, on the same model files with the
same client, and writes `cpu-report-<host>-<time>.json` and `.md` to attach to
[issue #31](https://github.com/dynalm-project/dynalm/issues/31). CPU only.

- **Paths, picked from the CPU's features:**
  - DynaLM's default;
  - the other kernel family: ggml's kernels where DynaLM's own are the default, DynaLM's own
    (`--mode exact`) elsewhere;
  - each further DynaCore tier the CPU has (NEON dot-product without i8mm, SME off, AVX-VNNI on);
  - llama.cpp's `llama-server`.
- **Workload:** Qwen2.5-1.5B, Qwen3-4B and Qwen3-8B (Q4_K_M), 512-token prompts, 128 output
  tokens, 1 and 4 users, 2 rounds with the engine order alternated.
- **Agreement with llama.cpp:** for every DynaLM path, on the 1.5B model, the same tokens of
  wikitext-2 are scored by both engines. A path passes with top-1 agreement of at least 94% and a
  perplexity at most 1% above llama.cpp's.
- **Downloads, each checked against its SHA-256:**
  - the models: 1.1, 2.5 and 5.0 GB;
  - llama.cpp b11695, about 15 MB (`--llama DIR` uses your own build instead);
  - wikitext-2: 5 MB.
- **Uncontrolled runs:** a run on battery, or with a busy machine, is marked **uncontrolled** in
  the report.
- **Time:** about 1–2 hours. `--quick`: the 1.5B model, 1 round, about 15–20 minutes.
- **Privacy:** prompts and outputs are not stored. `--anonymous` keeps the host name out of the
  report.
- **Progress:** the run prints seven numbered steps, each line stamped with the time since the
  start (`[+00:12:03]`):
  1. Detecting the machine: CPU, OS, cores (performance and efficiency), memory, caches,
     features, CPU family (for example `x86-64 AVX2 + AVX-VNNI`), DynaLM's default kernels, and
     the thread count with the reason for it.
  2. Planning: each model to run or skip (with the RAM it needs), each path with its exact
     command and environment, the workload, and the number of speed runs. `--dry-run` stops
     here.
  3. Getting llama.cpp: the download, its SHA-256 check and its version.
  4. Checking power and machine load.
  5. Getting the models.
  6. Checking accuracy: llama.cpp's perplexity, then each path's top-1 agreement, KL divergence,
     perplexity and verdict.
  7. Measuring speed: for each run, the server's start time, then per user count the throughput,
     time to first token, time per token (p50, p99), completed requests and errors.

  Each server's output and each download go to a log file under `~/.dynalm/cpu-report/logs`; the
  progress lines name the log to look at when something fails.

Design and decisions: [docs/perf/cpu-report-design.md](perf/cpu-report-design.md).

### Execution modes and AutoTune

`run`, `chat`, `serve` and `benchmark` take `--mode` (config key `runtime.mode`,
`DYNALM_MODE`):

| Mode | What runs |
|---|---|
| `auto` (default), `performance` | The fastest validated path: a GPU that runs the model, else the CPU: DynaLM's kernels on CPUs with SME (Apple M4 class), elsewhere ggml's CPU kernels (llama.cpp-level accuracy), else DynaLM's CPU kernels |
| `exact` | DD-053 accuracy everywhere: the GPU (validated per backend), else DynaLM's CPU kernels; never ggml's 8-bit CPU kernels. `--backend ggml-cpu` with `--mode exact` is an error |
| `safe` | DynaLM's fp32 CPU reference kernels only: no GPU, no int8. For debugging and unusual hardware. A GPU request (`--gpu`, `--backend metal`, ...) with `--mode safe` is an error |

An explicitly requested GPU (`--gpu`, `--backend metal`, ...) never falls back to the CPU in any mode.

`dynalm autotune --run MODEL` tunes the CPU thread count, the setting with the
largest effect on a hybrid CPU (M4 Pro, Qwen2.5-1.5B decode with ggml's kernels:
138 tok/s on the 8 performance cores, 81 tok/s on all 12):

1. It checks the machine: on AC power, not thermally limited, load average below 1.5. Where it
   cannot read these (Windows), the result counts as unverified and needs `--force`.
2. For a few thread counts (around the performance-core count, and the default)
   it loads the model, warms up, and generates 64 tokens three times; the median counts.
3. It keeps the default unless another count is at least 3% faster.
4. It stores the result in `~/.dynalm/autotune.json` (`DYNALM_AUTOTUNE_CACHE`
   overrides the path). If the machine was not quiet, it does not store the
   result; `--force` stores it marked `UNRELIABLE`.

Options: `--backend cpu|ggml-cpu` (default `cpu`), `--mode exact` (tune exact mode's CPU
kernels instead), `--budget S` (stop
trying more counts after about S seconds, default 120), `--tokens N`, `--force`.

The stored setting is used only when `--threads` is not given. Each entry is keyed
by the device and the model (architecture, width, depth, quantization). The file
is keyed by the CPU, its features, the core counts, the OS, the DynaLM version,
the compiler, the ggml revision and the binary itself, so any rebuild or other
machine ignores it (`dynalm autotune` says why). `DYNALM_AUTOTUNE=0` ignores it;
`dynalm autotune --clear` deletes it. Tuning only runs DynaLM's built-in kernels:
nothing is downloaded or compiled.

`dynalm benchmark` options:

| Option | Meaning |
|---|---|
| `--concurrency LIST` | e.g. `1,4,16` (default `1,4`) |
| `--prompt LIST` | Prompt lengths in tokens (default `128,512`) |
| `--output LIST` | Output lengths (default `128`) |
| `--requests N` | Requests per point (default 2 × concurrency, at least 4) |
| `--url http://HOST:PORT` | Benchmark a running server (DynaLM, llama.cpp, vLLM, Ollama…) instead of in-process |
| `--model-name NAME` | `model` field sent with `--url` |
| `-t N`, `-c N` | Threads and KV capacity (in-process) |
| `--out FILE` | Append results as JSON lines |

---

## Environment variables

| Variable | Meaning |
|---|---|
| `DYNALM_MODELS_DIR` | Model store for `pull`, `models`, `rm` and name lookup (default `~/.dynalm/models`) |
| `DYNALM_CONFIG` | Config file (default `~/.dynalm/config.yaml` when present) |
| `DYNALM_LOG_LEVEL` | Default log level |
| `DYNALM_AUTOTUNE` | `0`: ignore the tuning cache |
| `DYNALM_AUTOTUNE_CACHE` | Tuning cache file (default `~/.dynalm/autotune.json`) |
| `DYNALM_EXPERT_PREFETCH` | `0`: with `--experts-from-disk`, do not read the next layer's predicted experts ahead (A/B measurements) |
| `DYNALM_<OPTION>` | Any configurable `serve`/`run` option, e.g. `DYNALM_PORT`, `DYNALM_HOST`, `DYNALM_THREADS` |
| `HF_TOKEN` | Hugging Face token for gated models (`pull`) |

## Tips

- **Faster answers:**
  - Smaller model or `Q4_K_M` quantization.
  - `/think off` (Qwen3).
  - Keep the model in free RAM: close Docker/WSL and heavy apps.
  - `dynalm chat` or `dynalm serve` keep the model loaded between questions.
- **Hide the `[INFO]` lines:** `dynalm --log-level warn chat ...`.
- **Building and testing DynaLM:** [build.md](build.md).
