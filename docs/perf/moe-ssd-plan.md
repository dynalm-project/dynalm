# MoE models larger than RAM, on the CPU: plan

Status: phases 1, 2, 4, 5 and 6 implemented; phase 3 dropped on measurement. First measurements below.

## Goal

Run mixture-of-experts (MoE) models whose files are larger than RAM, on the CPU, with answers
bit-identical to the same model held entirely in RAM. Experts that are not in RAM are read from
the SSD when the router picks them.

Each token uses only a few experts per layer (Qwen3-30B-A3B: 8 of 128, about 3.3B of 30.5B
parameters), so the bytes read per token are a small part of the file.

## Baseline first: `tools/bench/moe_ssd_bench.py`

The script measures today's speed before any engine change:
- **Engines:** llama.cpp (`llama-bench`, reading the file through mmap) and DynaLM, both CPU only.
- **Models:**

  | Model | Size | Architecture |
  |---|---|---|
  | Qwen3-30B-A3B Q4_K_M | 18.6 GB | qwen3moe |
  | Mixtral-8x7B Q4_K_M | 26.4 GB | llama with experts |
  | Qwen3-235B-A22B Q4_K_M | 142.2 GB (3 parts) | qwen3moe |
  | DeepSeek-V3-0324 UD-IQ1_S | 186.2 GB | deepseek2; not supported by DynaLM |

- **Safety:** each download is checked against its SHA-256. A model is skipped when its download
  would leave less than 15 GB of disk free.

```sh
python3 tools/bench/moe_ssd_bench.py --dry-run                  # what it would do here
python3 tools/bench/moe_ssd_bench.py --download --models 30b,mixtral
python3 tools/bench/moe_ssd_bench.py --download --delete-after   # one large model at a time
```

On a 24 GB machine, Qwen3-30B fits in RAM, so it is the reference speed. Mixtral (26.4 GB) does
not fit, so it is a true from-SSD test. On a 16 GB machine, both run from the SSD.

## Phases

Each phase is a separate PR. A phase is kept only if its output is bit-identical to the all-in-RAM
run, and if it is measurably faster than the phase before.

0. **Baseline:** the script above.
1. **Expert cache:**
   - `--experts-from-disk [--expert-cache SIZE]`;
   - only the non-expert weights must fit in RAM (`check_memory_fit`);
   - a fixed-size RAM cache that keeps experts used both often and recently;
   - parallel reads that bypass the operating system's file cache (`F_NOCACHE`, `O_DIRECT` /
     `io_uring`, unbuffered I/O on Windows);
   - hook point: `Transformer::moe_mlp`, where the CPU path already knows the chosen experts
     before the matrix multiplications.
2. **Expert prediction:** while a layer computes, read the experts the next layer will probably
   need (its router applied to the current input).
3. **Compressed experts on disk: dropped.** Lossless compression, unpacked on the CPU, was to
   be kept only if measured at least 10% faster. Measured on Qwen3-8B Q4_K_M, 16 MiB samples at
   30%, 50% and 70% of the file (2026-11-02):
   - zlib level 6: 98.0–98.2% of the original size;
   - xz preset 1: 98.5–98.7%;
   - 4-bit values: entropy 3.90 bits of 4, so even an ideal coder saves at most 2.5%.

   Quantized weights are already close to random bits, so reading fewer bytes this way cannot
   reach the 10% bar.
4. **Shared reads across users: by design.** A batched step routes every row of every request
   first, then acquires each layer's experts once. An expert is read at most once per step,
   however many requests use it (test: one step of 4 sequences, reads <= experts per layer x
   layers).
5. **Speculative decoding:** prompt lookup, EAGLE-3 heads, and drafts that limit how many new
   experts they need. This extends `runtime/speculative.cpp`.
6. **Saved prompt caches on disk and KV cache spilled to SSD.** These apply to every model.

DeepSeek-V3 / Kimi (deepseek2, with MLA attention) need the architecture added first: separate
work.

## First measurements (2026-11-02, uncontrolled)

These are not results: an Apple M4 Pro (24 GB) on battery, with other apps (Docker) leaving about 5 GB
of RAM free, one round each. The model file had just been downloaded and hashed, so some expert
reads may have been served from the OS file cache rather than the SSD.

Qwen3-30B-A3B Q4_K_M (18.6 GB; 16.7 GB of experts), `dynalm benchmark --cpu`, 128-token
prompts, 64 output tokens:

| Setup | 1 user tok/s | 4 users tok/s | Experts resident when needed | GB read per token (1 user) |
|---|---|---|---|---|
| Whole model mapped (default) | 5.6 | 10.3 | – | – |
| `--expert-cache 4GB` | 10.9 | 18.4 | 97.0% | 0.240 |
| `--expert-cache 8GB` | 12.7 | 19.8 | 98.7% | 0.133 |
| `--expert-cache 12GB` | 10.3 | 23.1 | 99.6% | 0.046 |

- **The mapped model was the slowest** here: 18.6 GB of mapped weights with about 5 GB free
  means the OS keeps evicting and re-reading pages. The expert cache keeps a fixed working set.
- **Expert prediction**, 8 GB cache, 1 user, alternated off / on / off / on: 12.9, 14.2, 13.9 and
  14.7 tok/s. With prediction, waiting on reads fell from about 6.4 s to 2.6 s per run, and 98.7%
  of experts were resident vs 92.6% without it, for 16% more bytes read. A first, single A/B
  run had shown the opposite (14.1 off vs 12.7 on); the alternated runs did not repeat it.
- **Output** was identical, word for word, with the whole model in RAM and with a 4 GB cache.

## Small memory budgets (2026-12-18)

The question: which MoE models run on a laptop with 8 GB, 12 GB or 16 GB of RAM? Every run is on
an Apple M4 Pro (24 GB) with the expert cache capped, so the process stays inside the budget. A test
on a real 8 GB laptop is still to come: it may have a slower SSD and less free RAM.

**Method** (`tools/bench/moe_budget_bench.py`, fixed before any result):
- one `dynalm serve --cpu -c 4096 --experts-from-disk --expert-cache SIZE` per setup, DynaLM 0.7.0;
- a fixed ~100-word prompt, 128 output tokens, greedy, one warm-up request;
- median of 3 runs for 1 user, and of 3 runs of 4 concurrent requests for 4 users;
- the same prompt every run, so the prefix cache serves it after the first.

**Memory:** the process's peak memory footprint (`/usr/bin/time -l`), in GiB, as macOS reports it.
File sizes are as listed on Hugging Face (GB).

### Measured: within 8 GB (4 GB expert cache)

On AC power, Docker closed. During the V2-Lite and 30B runs a download (about 4 MB/s) ran in
the background.

| Model (Q4_K_M) | File | Peak memory | 1 user tok/s | 4 users tok/s | Experts reused from the cache |
|---|---|---|---|---|---|
| DeepSeek-V2-Lite | 10.4 GB | 4.8 GiB | 16.2 | 46.4 | 65% |
| Qwen3-30B-A3B | 18.6 GB | 5.1 GiB | 12.4 | 26.5 | 77% |
| Qwen3-Next-80B-A3B | 48.4 GB | 5.6 GiB | 9.2 | 18.8 | 60% |

- With a 3 GB cache: V2-Lite 13.9 tok/s at 3.8 GiB, Qwen3-30B 9.3 tok/s at 4.1 GiB.
- "Reused" counts experts found in the cache that were not read for this step by the next-layer
  prediction. Hits that the prediction had read ahead are not counted.
- Output with the experts read from disk was identical to the whole model in RAM (V2-Lite, 30B).

### First results for larger models (more to come)

Mixtral-8x7B Q4_K_M (28.4 GB), uncontrolled (partly on battery):

| Expert cache | Peak memory | 1 user tok/s | 4 users tok/s |
|---|---|---|---|
| 3 GB | 3.9 GiB | 0.5 | 1.9 |
| 6 GB | 6.9 GiB | 0.5 | 1.4 |

An earlier round of the same runs, with a download in the background, gave 0.3–0.5 tok/s for
1 user and 0.9–1.0 for 4 users.

Expected speed with a larger budget (**estimates, not measured**):

| Model | Budget | Expected 1 user tok/s |
|---|---|---|
| Mixtral-8x7B Q4_K_M | 12 GB | about 0.7–0.9 |
| Qwen3-235B-A22B Q2_K (85.7 GB, 2 files) | 16 GB | about 1–2 |

### Why the expert size matters

From the GGUF headers (expert data per token = the experts used per token in every MoE layer):

| Model | One expert | Expert data per token | Other weights (always in RAM) |
|---|---|---|---|
| DeepSeek-V2-Lite Q4_K_M | 6.0 MiB | 0.9 GiB | about 0.8 GiB |
| Qwen3-30B-A3B Q4_K_M | 2.9 MiB | 1.1 GiB | about 1 GiB |
| Qwen3-Next-80B-A3B Q4_K_M | 1.9 MiB | 0.9 GiB | about 1.5 GiB |
| Mixtral-8x7B Q4_K_M | 109 MiB | 6.4 GiB | 1.1 GiB |
| Qwen3-235B-A22B Q2_K | 6.5 MiB | 4.8 GiB | 3.2 GiB |
| Qwen3-235B-A22B Q4_K_M | 11.7 MiB | 8.0 GiB | 4.5 GiB |
| DeepSeek-V3-0324 UD-IQ1_S | 13.3 MiB | 5.1 GiB | 10.3 GiB |

- Speed is about SSD read rate / bytes read per token, and bytes read per token = expert data per
  token x (1 - reuse).
- The three models that fit 8 GB need about 1 GiB of experts per token, in small experts, so a
  4 GB cache holds several tokens' worth and most experts are reused.
- A Mixtral token needs 6.4 GiB in 109 MiB experts. A 3–6 GB cache holds less than one token's
  experts, so almost every expert is read again for each token. In the 6 GB run the cache reused
  none: every hit came from the next-layer prediction, and 6.9 TB was read in the run.
- DeepSeek-V3 needs 10.3 GiB of other weights plus a cache of at least one layer's experts
  (256 x 13.3 MiB = 3.3 GiB), so it does not fit 16 GB.
- The estimates use a read rate of about 3.4 GB/s (derived from the Mixtral runs) and a reuse
  rate taken from the measured models with a similar cache share.
