# Gemma 4 12B image input: checks against llama.cpp (December 2026)

Image input used to be refused on Gemma 4 models larger than E4B. Two things were missing:

- **Attention over the image.** llama.cpp's mtmd decodes an image's rows non-causally on every
  Gemma 4 model except E2B (projection width 1536) and E4B (2560): each image row also sees the
  rows after it. DynaLM now does the same (`AttentionParams::key_end` on the CPU device). The
  scheduler keeps such an image in one prefill chunk (`MediaInput::fit_chunk`), and the engine
  raises `max_batch_tokens` so a whole image fits in one step (280 rows by default: 345 rows
  with the 64 decode rows).
- **The 12B vision encoder.** The 12B mmproj uses another projector, `gemma4uv` ("unified"):
  there is no ViT. Each 48 x 48 patch goes through a LayerNorm, one linear layer with bias, a
  LayerNorm, x / y position tables and a LayerNorm, then an RMS norm and the projection to 3840.
  The code follows llama.cpp's `models/gemma4uv.cpp`. `tools/ref_gemma4uv.py` is an independent
  fp64 NumPy port of the same steps.

The 31B mmproj uses the `gemma4v` ViT, which was already supported. With bidirectional attention
added it now loads too, but it was **not checked**: its files do not fit on this machine's disk.
The 26B-A4B mixture-of-experts model is still refused.

**Setup:** Apple M4 Pro, 24 GB. `gemma-4-12b-it-Q4_K_M.gguf` (7.12 GB) from
`unsloth/gemma-4-12b-it-GGUF` with `mmproj-gemma-4-12B-it-BF16.gguf` (175 MB) from
`ggml-org/gemma-4-12B-it-GGUF`. Both SHA-256 values match Hugging Face. Image: the same
`test1.png` as the E2B check (640 x 488, resized to 624 x 480, giving 130 image rows in both
engines). Prompt: `<|turn>user\n<__media__>Describe this image in one sentence.<turn|>\n<|turn>model\n`.
DynaLM: `bench_vision` (fp32 activations, one pass). llama.cpp: b13759, CPU build, no flash
attention, a small program over libmtmd (`mtmd_tokenize`, `mtmd_encode_chunk`,
`mtmd_helper_decode_image_chunk`). These are the same checks the E2B image PR used.

## Image rows (130 x 3840)

| Comparison | Result |
|---|---|
| DynaLM vs fp64 (`tools/ref_gemma4uv.py`, same pixels) | relative error 2.7e-7; cosine 1.000000 on every row |
| llama.cpp vs fp64 | relative error 1.1e-3; cosine min 0.999999 |
| DynaLM vs llama.cpp | cosine min 0.999999, mean 1.000000 |

## Logits after the image, greedy answer

The 13 positions from `<image|>` to the end of the prompt:

| Run | Mean KL | Max KL | Same top-1 |
|---|---|---|---|
| DynaLM (bidirectional image rows) vs llama.cpp | 0.053 | 0.257 | 12 of 13 |
| Control: DynaLM with causal image rows (`BENCH_VISION_CAUSAL=1`) vs llama.cpp | 1.863 | 9.68 | 8 of 13 |
| Control: the same prompt without the image, DynaLM vs llama.cpp (last 13 positions) | 0.034 | 0.142 | 13 of 13 |

The text-only control shows how far apart the two engines are on this Q4_K_M model even with no
image: llama.cpp's CPU path rounds activations to 8 bits for these weights. That accounts for
most of the 0.053. Running the image rows causally (the old behavior, had it not been refused)
is far off.

Greedy answers (thinking channel empty in both):

- llama.cpp: "The image shows a front-page news headline from The New York Times dated July 21,
  1969, announcing that "MEN WALK ON MOON" and describing the astronauts' activities."
- DynaLM: "The image shows a front-page news article from The New York Times dated July 21, 1969,
  with the headline "MEN WALK ON MOON.""
- DynaLM with causal image rows (control): "A collage of newspaper clippings featuring headlines
  and articles about the "New York Times" and "New York City" is displayed."

The first 12 generated tokens are identical. The answers then split at "headline" / "article".
Both answers are correct. The causal control is wrong.

End to end through the engine and scheduler (32-row prompt chunks; the image gets a chunk of
its own): `dynalm run gemma-4-12b-it-Q4_K_M.gguf --mmproj mmproj-gemma-4-12B-it-BF16.gguf --cpu
--image test1.png -p "What is the headline?" --temp 0` answered "**MEN WALK ON MOON** /
**ASTRONAUTS LAND ON PLANET, COLLECT ROCKS, PLANT FLAG**".

Speed was not measured. The `gemma4uv` encoder took 23.9 ms for this image (one uncontrolled
run). The 12B mmproj also holds a `gemma4ua` audio encoder, which is not loaded, so audio input
on the 12B is not supported.
