# Parakeet TDT speech to text: checks against transformers (December 2026)

DynaLM runs NVIDIA Parakeet TDT on the CPU from its Hugging Face folder (`dynalm transcribe`,
`dynalm serve --stt`). These are the checks against transformers 5.27.1 (`ParakeetForTDT`,
PyTorch 2.16.0, CPU, fp32) on the same folder.

**Setup:** Apple M4 Pro (8 performance + 4 efficiency cores), 24 GB, on AC power; 8 threads for
both (`torch.set_num_threads(8)`). Model: `nvidia/parakeet-tdt-0.6b-v3` (`model.safetensors`,
fp32, 2.5 GB). Audio: the same 73 LibriSpeech clips as the Whisper checks
(`hf-internal-testing/librispeech_asr_dummy`, 481 s, 1150 words). PyTorch's oneDNN LSTM failed on
this Mac ("could not create a primitive"), so the reference runs with
`torch.backends.mkldnn.enabled = False` (PyTorch's own LSTM).

## Features and encoder

On `jfk.wav` (11 s):

| | Result |
|---|---|
| Features (1100 x 128, normalized log-mel) | largest difference 0.00027, mean 1.2e-6 |
| Encoder output (138 x 1024) | cosine 1.000000 on every frame, largest difference 1.4e-6 |
| Transcript | identical |

DynaLM computes in fp32 with exact weights, like the reference; the small feature difference is
the FFT (DynaLM's in double, PyTorch's in float).

## Transcripts (greedy TDT)

| Test | Identical to transformers | WER transformers | WER DynaLM |
|---|---|---|---|
| 73 clips, one at a time | 73 of 73 | 3.83% | 3.83% |
| The 73 clips joined (481 s, one pass) | yes | 4.09% | 4.09% |

Word error rate against the LibriSpeech text, after upper-casing and removing punctuation.

## Speed

Load average 2.8 to 4.9 during the runs (uncontrolled).

| Test | transformers | DynaLM |
|---|---|---|
| 481 s file, compute | 25.6 / 24.3 s | 11.8 / 12.5 s (real-time factor 0.025) |
| 481 s file, wall time including model load | 27.9 / 27.1 s | 12.8 / 13.4 s |
| 73 clips, sum of per-clip compute | 63.4 s | 8.5 s |

DynaLM is about 2x faster than PyTorch on the long file and 7x on short clips, where PyTorch's
per-call overhead dominates. The encoder runs its linears, convolutions as linears, and attention
products on DynaCore's SME panel GEMM with the weights packed once at load (exact fp32).

## Not done

- Timestamps (TDT gives a frame per token; not output yet).
- Recordings longer than 24 minutes: the encoder attends over the whole recording at once, as
  transformers does; longer audio is refused.
- Quantized weights (the folder is fp32; NVIDIA's `parakeet-tdt-0.6b-v3.q8_0.gguf` uses a custom
  `asr` GGUF layout that is not supported).
