# Qwen4 (qwen4exp) on the Metal GPU: what it needs, and whether it pays on 24 GB

Status: investigation only. DynaLM runs Qwen4 on the CPU; nothing here changes that.

## Summary

- DynaLM cannot run Qwen4-35B-A3B on Metal today. Four parts of the model run as host loops on
  DynaLM's CPU device and have no GPU op: the Gated DeltaNet layers, the hyper-connection mixers,
  the PLE (engram) block and the sparse-attention (QSA) block selection. `--experts-from-disk`
  (needed on 24 GB) also runs on the CPU only, and DynaLM has no way to put some weights on the
  GPU and the experts on the CPU.
- On a 24 GB Mac the GPU would not help much anyway. The UD-Q4_K_M file is 32.8 GiB, and Metal
  may use about 19 GB, so most of the experts must stay on the CPU side. In that setup,
  llama.cpp's best Metal configuration decodes at 15.9 tok/s. DynaLM's CPU path decodes at
  26.6 tok/s on the same machine.
- A Metal port pays off only on Macs that can hold the whole model in GPU memory (48 GB or more).
  That needs new device ops for the four parts above. ggml already has Metal kernels for two of
  them (`GGML_OP_GATED_DELTA_NET` and `GGML_OP_LIGHTNING_INDEXER`).

## Measurements

Machine: Apple M4 Pro (8 performance + 4 efficiency cores), 24 GB, on AC power, macOS reports
Metal `recommendedMaxWorkingSetSize` = 19069.67 MB. Each run started with a 1-minute load average
below 3, and no other benchmark ran at the same time (shared bench lock).

Model: `unsloth/Qwen4-35B-A3B-GGUF`, UD-Q4_K_M (2 parts: 23.7 GB + 11.5 GB; the second part is
the engram table), SHA-256 checked against Hugging Face earlier in this work.

llama.cpp b13741 (`llama-bench -p 512 -n 64 -r 2 -t 8 -fa on`):

| llama.cpp configuration | prompt (pp512), tok/s | decode (tg64), tok/s |
|---|---:|---:|
| `-ngl 0` (weights on the CPU; ggml still offloads large prompt matmuls to Metal) | 76.66 ± 2.78 | 5.02 ± 0.95 |
| `-ngl 99 -ncmoe 99` (all experts on the CPU, the rest on Metal) | 73.76 ± 5.11 | 10.24 ± 0.88 |
| `-ngl 99 -ncmoe 28` (experts of 12 of 40 layers on Metal too) | 61.02 ± 10.01 | 15.93 ± 1.20 |

DynaLM 0.7.1 (main, `dynalm benchmark --experts-from-disk --concurrency 1 --prompt 512
--output 64 --requests 2`, CPU, 4.8 GB expert cache):

| | value |
|---|---:|
| first token after a 512-token prompt (TTFT p50) | 3831 ms (about 134 prompt tok/s) |
| time per output token (TPOT p50) | 37.6 ms (26.6 tok/s) |
| experts already in RAM when needed | 89.6% |

The two tools do not measure decode the same way. llama-bench's tg64 starts from an empty
context, while DynaLM's TPOT comes after a 512-token prompt. Only 2 DynaLM requests were measured.
Read the rows as a rough comparison, not as a ranked result.

## What a DynaLM Metal path would need

1. **Device ops for the four host-loop parts:**
   - The DeltaNet layer: the causal conv, Q/K L2 norm, the delta rule over the tokens in order,
     and the gated RMSNorm. ggml has `ssm_conv` and `gated_delta_net`, both with Metal kernels.
   - The hyper-connection mixer and combine: per-stream RMSNorm, low-rank projections and a
     sigmoid mix. These are matmuls plus element-wise ops that ggml already has.
   - The PLE block: hashing on the host is fine (it needs only token ids), then a gather from the
     table, two matmuls, grouped norms, a dilated depthwise conv and a gated add.
   - QSA block selection past 2051 tokens: ggml has `lightning_indexer` with a Metal kernel.
2. **Recurrent state on the device:** the conv state and the delta-rule state per sequence
   (60 MiB each for this model) and the indexer keys. This includes the prefix-reuse
   checkpoints added in the CPU prompt-cache work.
3. **Placement:** either the whole model in GPU memory (48 GB Macs and up), or a split with the
   experts on the CPU (llama.cpp's `--n-cpu-moe`). The split is the only option on 24 GB, and the
   table above shows it is slower than DynaLM's CPU path there.
4. **The same accuracy gate as every GPU model (DD-053):** KL divergence and top-1 agreement
   against the CPU path and against llama.cpp.

## Recommendation

Keep Qwen4 on the CPU for 24 GB machines. Start a Metal port only when there is a 48 GB or
larger Mac to measure on; begin with the DeltaNet layer (shared with Qwen3-Next), then the
hyper-connection mixer and PLE.
