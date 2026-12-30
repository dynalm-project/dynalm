# Cohere Transcribe 2.0: checks against transformers (December 2026)

DynaLM runs Cohere Transcribe 2.0 on the CPU from its Hugging Face folder (`dynalm transcribe`,
`dynalm serve --stt`). These are the checks against transformers 5.27.1
(`CohereAsrV2ForConditionalGeneration`, `CohereAsrV2Processor`, PyTorch 2.16.0, CPU, loaded in fp32)
on the same folder.

**Setup:** Apple M4 Pro (8 performance + 4 efficiency cores), 24 GB, on AC power; 8 threads for
both. Model: `CohereLabs/cohere-transcribe-2.0` (`model.safetensors`, bf16, 4.3 GB; SHA-256 equal
to Hugging Face). DynaLM keeps the weights in bf16 and widens them to fp32 inside the matmuls, so it
computes what the fp32 reference computes. Audio: the 73 LibriSpeech clips used for Whisper and
Parakeet (481 s, 1150 words); `language="en"` unless noted.

## Features and encoder

On `jfk.wav` (11 s):

| | Result |
|---|---|
| Features (1100 x 128) | largest difference 0.00027, mean 1.3e-6 |
| Encoder output (138 x 1280) | cosine 1.000000 on every frame, largest difference 3.7e-5 |
| Transcript | identical |

The feature extractor adds dither (1e-5 x N(0, 1), seeded with the sample count). DynaLM
reproduces PyTorch's `torch.randn` for it (checked against PyTorch's own values in `test_audio`).

## Transcripts (greedy)

| Test | Identical to transformers | WER transformers | WER DynaLM |
|---|---|---|---|
| 73 clips, one at a time | 73 of 73 | 3.30% | 3.30% |
| The 73 clips joined (481 s: 15 chunks of up to 35 s) | yes | 3.30% | 3.30% |
| `language=None` (detect), 2 clips | 2 of 2 | | |

Word error rate against the LibriSpeech text, after upper-casing and removing punctuation. Long
audio is cut at the quietest 0.1 s of each 35 s window's last 5 s, as the processor does; the
cut points and the joined text match.

## Speed

Load average 2.3 to 5.2 during the runs (uncontrolled).

| Test | transformers | DynaLM |
|---|---|---|
| 481 s file | 18.0 / 18.1 s compute (21.7 / 21.5 s with model load) | 18.9 / 19.3 s with model load (real-time factor 0.038) |
| 73 clips, sum of per-clip compute | 44.3 s | 36.6 s |

On par with PyTorch on the long file and about 20% faster on short clips. transformers decodes the
15 chunks of the long file as one batch; DynaLM encodes them as one batch (each bf16 weight panel
widened once per recording) and decodes them one after another. The first version decoded with
scalar bf16 dot products and encoded chunk by chunk: 38.5 s for the long file.

## Not done

- Word timestamps (the model's alignment head) and the `clean` transcript mode. Segments are one
  per audio chunk (up to 35 s), with the chunk's start and end.
- Decoding the chunks of a long recording as one batch.
