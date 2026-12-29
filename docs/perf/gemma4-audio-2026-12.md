# Gemma 4 audio input: checks against llama.cpp (December 2026)

DynaLM takes audio for Gemma 4 E2B / E4B through the mmproj's `gemma4a` Conformer encoder
(`dynalm run --audio`, `input_audio` parts in `/v1/chat/completions`). These are the checks
against llama.cpp b13759 (CPU build, mtmd, no flash attention) with the same files.

**Setup:** Apple M4 Pro, 24 GB. `gemma-4-E2B-it-Q8_0.gguf` with `mmproj-gemma-4-E2B-it-Q8_0.gguf`
and `mmproj-gemma-4-E2B-it-BF16.gguf` from `ggml-org/gemma-4-E2B-it-GGUF` (SHA-256 equal to Hugging
Face). Audio: `jfk.wav` (11 s, 16 kHz). Prompt: `<|turn>user\n<audio>Transcribe this
audio.<turn|>\n<|turn>model\n`. DynaLM: `bench_audio` (fp32 activations); llama.cpp: a small
program over libmtmd (`mtmd_tokenize`, `mtmd_encode_chunk`, `mtmd_helper_decode_image_chunk`).
fp64: `tools/ref_gemma4a.py`, an independent NumPy port of llama.cpp's graph.

## Audio rows (275 x 1536)

| mmproj | DynaLM vs fp64 | llama.cpp vs fp64 | DynaLM vs llama.cpp |
|---|---|---|---|
| BF16 | relative error 4.8e-6; cosine 1.000000 on every row | 2.5e-3; cosine min 0.999916 | cosine min 0.999916, mean 0.999997 |
| Q8_0 | | | cosine min 0.996149, mean 0.999892 (relative error 1.5%) |

The log-mel input matches the fp64 one to 0.0014 (largest difference of 140,672 values). DynaLM
runs the encoder in fp32 with exact weights; llama.cpp rounds activations (BF16 / 8-bit), which
accounts for the difference.

## Logits after the audio, greedy answer

| mmproj | Positions | Mean KL | Max KL | Same top-1 | Greedy answer |
|---|---|---|---|---|---|
| BF16 | 11 | 0.032 | 0.314 | 11 of 11 | identical (23 tokens + end) |
| Q8_0 | 11 | 0.043 | 0.424 | 10 of 11 | identical (23 tokens + end) |

Both answers: "And so my fellow Americans ask not what your country can do for you ask what you can
do for your country." The large KL is at one position, the `model` token of `<|turn>model`, where
llama.cpp itself has two close choices (0.50 / 0.42). The same prompt without audio gives mean KL
0.017 (max 0.064) between the two engines: the text model's own difference, which this PR does not
change.

## Speed

DynaLM encodes the 11 s clip in 0.44 s (Q8_0 mmproj) or 0.58 s (BF16) on 8 threads; llama.cpp does
not report its encode time separately, so there is no comparison here. `dynalm run --audio jfk.wav`:
291 prompt tokens, first token after 1.06 s, 77 tokens/s.

## Not done

- Audio for Gemma 4 models larger than E4B (no audio encoder in their mmproj), GPU.
- Formats other than WAV (convert first: `ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`).
