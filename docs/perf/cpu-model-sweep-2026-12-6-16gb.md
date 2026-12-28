# CPU model sweep, December 2026: 10–24B models (6–16 GB files)

One machine: Apple M4 Pro (12-core CPU), 24 GB, AC power. DynaLM `main` (0.7.1, 9fe5999), CPU and Metal.
llama.cpp b11695 (`llama-server`) and Ollama 0.40.13, the same GGUF file for all three, the same client.
Measured 2026-12-27 and 2026-12-28. Each server start waited for AC power and a quiet machine.

## Summary

**24 of 25 models are at least 1.2× faster than llama.cpp per request on the CPU, with 1 user and with 4 users.**
Medians over the 24 models (above 1× means DynaLM is faster):

| Metric | 1 user | 4 users |
|---|---:|---:|
| Per request: output tokens/s | **1.53×** | **1.71×** |
| First token (time to read the prompt) | **2.13× sooner** | |
| Gap between tokens, median | **1.03×** | **1.09×** |
| Peak memory | **1.47× less** | |

- Per request, 1 user: 1.24×–1.70×. Per request, 4 users: 1.60×–1.87×.
- On Metal, DynaLM is about even with llama.cpp with 1 user and 3–12% behind with 4 users (#81, #82).
- Next-token agreement with llama.cpp passes on Metal (99.7–100%) except virtuoso-lite:10b (96.47%), and is
  below the 99.9% target on the CPU (93.6–98.9%). CPU perplexity differs from llama.cpp's by at most 0.6%,
  except virtuoso-lite:10b (2.0%) and gemma3:12b (1.3%, lower than llama.cpp's) (#84).

## Method

- `tools/bench/model_sweep.py --min-gb 6 --max-gb 16` (models: `tools/bench/models-200.tsv`; per-model values:
  [data/cpu-model-sweep-2026-12-6-16gb.json](data/cpu-model-sweep-2026-12-6-16gb.json)), the same workload as
  [the 0–6 GB sweep](cpu-model-sweep-2026-12.md): 512-token prompt, 128 output tokens, 1 user and 4 users.
- One round per model. Per request is DynaLM's output tokens/s divided by llama.cpp's; first token and gap
  between tokens are llama.cpp's time divided by DynaLM's.
- Listed: models at 1.2× or more per request on the CPU with both 1 and 4 users.

## Every listed model (CPU)

| Model | 1 user tok/s: DynaLM / llama.cpp / Ollama | Per request, 1 user | Per request, 4 users | First token, 1 user | Less memory |
|---|---:|---:|---:|---:|---:|
| qwen2.5-coder:14b | 12.8 / 7.5 / 8.6 | **1.70×** | **1.76×** | 2.35× | 1.39× |
| llama2:13b | 13.4 / 7.9 / 9.2 | **1.70×** | **1.87×** | 2.29× | 1.29× |
| codellama:13b | 13.3 / 7.9 / 9.3 | **1.68×** | **1.86×** | 2.40× | 1.28× |
| wizardlm:13b | 13.1 / 7.8 / 8.9 | **1.67×** | **1.82×** | 2.35× | 1.25× |
| qwen2.5-coder:14b-base | 12.9 / 8.1 / 7.7 | **1.59×** | **1.81×** | 2.23× | 1.39× |
| phi4-reasoning:14b-plus | 12.5 / 8.0 / 8.4 | **1.56×** | **1.69×** | 2.22× | 1.49× |
| phi3:14b-128k | 12.6 / 8.1 / – | **1.55×** | **1.69×** | 2.23× | 1.54× |
| januscoder:14b | 13.0 / 8.4 / 8.2 | **1.55×** | **1.70×** | 2.18× | 1.51× |
| gemma3:12b | 14.3 / 9.2 / – | **1.55×** | **1.79×** | 2.15× | 1.59× |
| qwen2.5:14b | 12.8 / 8.3 / 8.3 | **1.54×** | **1.75×** | 2.18× | 1.42× |
| mistral-nemo:12b | 15.7 / 10.2 / – | **1.54×** | **1.66×** | 2.19× | 1.61× |
| solar:10.7b | 17.0 / 11.1 / – | **1.53×** | **1.77×** | 2.11× | 1.66× |
| deepseek-coder-v2:16b | 43.3 / 28.3 / 31.3 | **1.53×** | **1.82×** | 1.99× | 1.10× |
| falcon3:10b | 18.0 / 11.8 / – | **1.52×** | **1.62×** | 2.13× | 1.66× |
| openreasoning-nemotron:14b | 12.7 / 8.4 / 8.3 | **1.51×** | **1.76×** | 2.12× | 1.45× |
| qwen:14b | 12.2 / 8.1 / 8.9 | **1.51×** | **1.60×** | 2.11× | 1.21× |
| qwen3:14b | 12.8 / 8.5 / 7.6 | **1.51×** | **1.69×** | 2.08× | 1.44× |
| phi4-reasoning:14b | 12.3 / 8.2 / 8.3 | **1.49×** | **1.65×** | 2.11× | 1.42× |
| phi4:14b | 11.7 / 7.9 / – | **1.47×** | **1.66×** | 2.14× | 1.50× |
| deepseek-r1:14b | 11.9 / 8.4 / 8.9 | **1.42×** | **1.71×** | 2.03× | 1.46× |
| gemma3:12b-base | 13.1 / 9.3 / – | **1.41×** | **1.64×** | 2.08× | 1.55× |
| virtuoso-lite:10b | 16.8 / 12.2 / 12.8 | **1.37×** | **1.61×** | 1.92× | 1.69× |
| qwen2.5:14b-1m | 11.0 / 8.2 / – | **1.34×** | **1.68×** | 2.03× | 1.50× |
| phi3:14b | 10.4 / 8.4 / 8.5 | **1.24×** | **1.78×** | 1.89× | 1.53× |

## Metal

| Model | 1 user tok/s: DynaLM / llama.cpp / Ollama | 4 users tok/s: DynaLM / llama.cpp / Ollama |
|---|---:|---:|
| apriel-thinker:15b | 16.1 / – / – | 22.9 / – / – |
| codellama:13b | – / – / 8.9 | – / – / 8.8 |
| deepseek-coder-v2:16b | – / 66.3 / – | – / 87.8 / 83.7 |
| deepseek-r1:14b | 16.4 / 16.3 / 16.4 | 23.5 / 24.7 / 23.8 |
| falcon3:10b | 22.8 / 22.8 / – | 33.5 / 34.4 / 33.8 |
| gemma3:12b | 18.6 / 18.4 / – | 26.9 / 28.2 / – |
| gemma3:12b-base | 18.7 / 18.6 / – | 27.2 / 28.1 / – |
| januscoder:14b | 16.6 / 16.3 / 16.6 | 23.8 / 24.7 / 24.3 |
| llama2:13b | – / – / 7.0 | – / – / 7.2 |
| mistral-nemo:12b | 20.0 / 19.9 / 19.8 | 29.2 / 30.5 / 28.1 |
| openreasoning-nemotron:14b | 16.2 / 16.5 / 13.7 | 23.2 / 24.9 / 23.2 |
| phi3:14b | 15.4 / 16.0 / 16.0 | 21.9 / 24.7 / 22.7 |
| phi3:14b-128k | 15.4 / 16.0 / – | 21.9 / 24.7 / – |
| phi4-reasoning:14b | 15.1 / 15.8 / 15.6 | 21.6 / 24.3 / 23.0 |
| phi4-reasoning:14b-plus | 15.1 / 15.8 / 15.6 | 21.7 / 24.2 / 23.1 |
| phi4:14b | 15.1 / 15.8 / – | 21.6 / 24.1 / – |
| qwen2.5-coder:14b | 14.3 / 16.4 / 16.2 | 21.8 / 24.7 / 24.0 |
| qwen2.5-coder:14b-base | 14.3 / 16.4 / – | 21.7 / 24.8 / – |
| qwen2.5:14b | 16.4 / 16.3 / 13.7 | 23.2 / 24.9 / 22.9 |
| qwen2.5:14b-1m | 16.2 / 16.5 / – | 23.2 / 24.9 / 22.7 |
| qwen3:14b | 16.4 / 16.7 / 15.4 | 22.9 / 25.1 / 23.2 |
| qwen:14b | – / – / 0.2 | – / – / 3.6 |
| solar:10.7b | 21.1 / 21.2 / – | 30.0 / 32.2 / – |
| virtuoso-lite:10b | 22.6 / 23.0 / 22.8 | 32.4 / 35.7 / 33.1 |
| wizardlm:13b | – / – / 6.4 | – / – / 5.7 |

– : not measured. deepseek-coder-v2:16b runs on DynaLM's CPU kernels only (multi-head latent attention), so
it has no DynaLM Metal value and no next-token agreement check. On Metal, llama2:13b, codellama:13b, wizardlm:13b and qwen:14b do not fit 4 users of
4,096 tokens on a 24 GB Mac in DynaLM or llama.cpp (no grouped-query attention; #83). An Ollama value is left
out when one of its replies stopped before 128 tokens.

## Not listed

- apriel-thinker:15b: llama.cpp b11695 cannot parse its chat template, so there is no comparison.
- codestral:22b, devstral:24b, magistral:24b and mistral-small:24b: not measured yet.
