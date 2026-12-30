# Whisper speech to text: checks against whisper.cpp (December 2026)

DynaLM runs Whisper on the CPU (`dynalm transcribe`, `POST /v1/audio/transcriptions`). These are
the checks against whisper.cpp v1.9.6 (CPU build, `-DGGML_METAL=OFF`), with the same model files.

**Setup:** Apple M4 Pro (8 performance + 4 efficiency cores), 24 GB, on AC power. Both engines
use 8 threads. Models: `ggml-large-v3-turbo.bin` (f16), `-q8_0.bin` and `-q5_0.bin` from
[ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp); every SHA-256 matches
Hugging Face. Audio: the 73 clips of `hf-internal-testing/librispeech_asr_dummy` (LibriSpeech
validation-clean, 481 s, 1150 words), as 16 kHz WAV.

## Log-mel spectrogram

Bit-identical to whisper.cpp on `samples/jfk.wav` (128 x 3000 window: largest difference 0).

## Encoder output

Cosine similarity of the encoder output (1500 x 1280) on `jfk.wav`. "float64" is an independent
NumPy implementation of the same graph in double precision from the same file (dequantized
weights, tanh GELU), written for this check.

| Model | DynaLM vs float64 | whisper.cpp vs float64 | DynaLM vs whisper.cpp |
|---|---|---|---|
| f16 | 1.000000 (every frame ≥ 0.999999) | 0.999957 | 0.999957 (audio frames ≥ 0.999008) |
| q8_0 | 1.000000 (every frame ≥ 0.999999) | 0.982549 | 0.982549 |

DynaLM computes the encoder in fp32 (the SME panel GEMM dequantizes weights exactly), so it equals
the float64 reference. whisper.cpp rounds more: with q8_0 its matmuls quantize the activations to
8 bits, and its GELU uses an fp16 table. Its frames in the silent 30 s padding drift furthest (one
frame at cosine −0.02 against float64; whisper.cpp's own flash and non-flash attention paths differ
by 0.9956 there). So the "≥ 0.999 against whisper.cpp" target holds for f16 and does not hold for
q8_0, where whisper.cpp itself is 0.9825 away from the exact result.

## Transcripts (greedy, no timestamps, no fallback)

`whisper-cli -nt -bs 1 -bo 1 -nf -l en` against `dynalm transcribe --language en --no-fallback`,
one clip at a time. Word error rate against the LibriSpeech text after upper-casing and removing
punctuation.

| Model | Identical transcripts | WER whisper.cpp | WER DynaLM |
|---|---|---|---|
| f16 | 73 of 73 | 4.43% | 4.43% |
| q8_0 | 66 of 73 | 4.35% | 4.43% |

The 7 q8_0 differences are punctuation, case, or one word ("swirr" / "swerve", "a" / "the"),
from the encoder difference above.

## One long file (481 s, the 73 clips joined)

Without timestamps, Whisper works in fixed 30 s windows that cut words at the clip joins. With
greedy decoding alone, both engines lost text and DynaLM's f16 run looped ("the most, the most, ...")
to the token limit. DynaLM now has whisper.cpp's default temperature fallback (failed or repeating
windows decoded again at 0.2 ... 1.0, best of 5). With fallback on in both (`whisper-cli -nt -bs 1`,
`dynalm transcribe`):

| Model | Words whisper.cpp / DynaLM (reference 1150) | WER whisper.cpp | WER DynaLM | DynaLM fallback windows |
|---|---|---|---|---|
| f16 | 1175 / 1205 | 21.22% | 13.83% | 3 of 17 |
| q8_0 | 817 / 1229 | 45.30% | 15.74% | 4 of 17 |
| q5_0 | 605 / 1095 | 54.52% | 32.00% | 5 of 17 |

One file only, and the sampled windows use different random streams in the two engines, so this
shows that the loops are gone, not that one engine transcribes better.

## Speed

Wall time for the 481 s file, 2 rounds each (the load average rose from 2.3 to about 9 during the
runs, mostly from these runs themselves; uncontrolled). Real-time factor = time / audio length.

Greedy, no fallback:

| Model | whisper.cpp | DynaLM | DynaLM real-time factor |
|---|---|---|---|
| q8_0 | 33.9 / 38.4 s | 35.2 / 35.9 s | 0.073 |
| q5_0 | 29.1 / 30.2 s | 38.4 / 40.5 s | 0.08 |
| f16 | 36.9 / 34.8 s | 149.0 / 134.3 s | 0.28–0.31 |

With fallback (the default in both):

| Model | whisper.cpp | DynaLM |
|---|---|---|
| q8_0 | 47.6 / 43.9 s | 38.5 / 49.0 s |
| q5_0 | 34.0 / 35.1 s | 44.5 / 45.4 s |
| f16 | 40.4 / 42.7 s | 149.3 / 141.4 s |

q8_0 is on par with whisper.cpp; q5_0 is about 1.3x slower; f16 is about 3.5-4x slower, because
DynaCore's fast matmul tiers (qmm, SME) cover the quantized formats but not f16, so f16 weights
take the generic kernels. Use q8_0 (or q5_0).

Where the encoder time went: the first version spent two thirds of it in the CPU device's attention
kernel, which is built for decode-shaped batches (a few query rows). The encoder now computes its
bidirectional attention as two GEMMs per head (Q·Kᵀ, then softmax and P·V) on the SME panel GEMM:
encoder time per 30 s window went from 3.6 s to 1.75 s (q8_0, `jfk.wav`), with the output still
equal to the float64 reference.

## Timestamps

With `--timestamps`, `verbose_json`, `srt` or `vtt`, DynaLM decodes with Whisper's timestamp tokens
as `whisper-cli` does without `-nt` (the same timestamp logit rules, segments between timestamp
tokens, windows that start at the last timestamp). `whisper-cli -bs 1 -bo 1 -nf -l en -oj` against
`dynalm transcribe --language en --no-fallback --format verbose_json`, q8_0, on `jfk.wav`, the 73
clips and the joined 481 s file (75 files):

| | Result |
|---|---|
| `jfk.wav` | identical: one segment 0.00-10.40 s |
| Same segment texts | 69 of 75 |
| Same texts and same times | 66 of 75 |
| Largest time difference where the texts match | 0.52 s (one clip's last segment end, 1.32 / 1.84 s); the other two differ by 0.01 s |
| 481 s file | 131 segments (whisper.cpp) / 107 (DynaLM): the texts part after the first differing token, as without timestamps |

The text differences are the same kind as without timestamps (punctuation and case, "Brienne" /
"Brion"), from whisper.cpp's 8-bit activations in q8_0 matmuls. Every DynaLM segment is in order
and inside the audio.

## Not done

- Word timestamps (whisper.cpp's experimental token-level times), and `prompt`.
- Whisper on the GPU, and fast f16 matmuls in DynaCore.
- Beam search (`whisper-cli` uses beam size 5 by default; the comparisons above use `-bs 1`).
