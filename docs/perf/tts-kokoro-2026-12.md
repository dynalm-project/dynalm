# Kokoro-82M text to speech: checks against the reference package (December 2026)

DynaLM runs hexgrad's Kokoro-82M on the CPU from its PyTorch files (`dynalm speak`,
`dynalm serve --tts`). These are the checks against the official `kokoro` 0.9.4 package
(PyTorch 2.16.0, CPU, fp32) and misaki 0.9.4 (its G2P, with spaCy's `en_core_web_sm` tagger and
no espeak-ng fallback) on the same files.

**Setup:** Apple M4 Pro (8 performance + 4 efficiency cores), 24 GB, on AC power. Model:
`hexgrad/Kokoro-82M` `kokoro-v1_0.pth` (sha256 `496dba11...`, equal to Hugging Face's), voices
`af_heart`, `am_michael`, `bf_emma`. Lexicons: misaki's `us_gold.json` and `us_silver.json`.

## Phonemes (G2P)

| Set | Sentences | Phonemes equal to misaki's |
|---|---|---|
| Used while writing the tagging rules | 40 | 40 |
| Held out (written after the rules) | 30 | 30 |

The sentences cover numbers, years, ordinals, currencies, percentages, abbreviations, initialisms,
contractions, quotes, ellipses and heteronyms (object, present, refuse, read, live, close). DynaLM
has no spaCy: a rule-based tagger with one word of lookahead stands in for it, so heteronyms can
still differ in other sentences (the unit test keeps one such case: "I read ..." in the present
tense where spaCy guesses the past). Words in neither lexicon are dropped, as misaki does without a
fallback; Kokoro's own pipeline would pass them to espeak-ng, which is GPL and not used.

## Audio

The vocoder adds Gaussian excitation noise. To compare waveforms, DynaLM's noise was replayed in
the reference (`torch.randn_like` patched to return it). Turning the noise off on both sides is not
a valid comparison: unvoiced stretches of the harmonic source are then constant, and the STFT phase
of those near-silent bins (|X| about 1e-8) is rounding noise in both implementations.

"Hello world. This is a test of the speech system." (`af_heart`, 52 phoneme ids, 3.5 s):

| Stage | Largest relative difference |
|---|---|
| ALBERT output | 1.1e-6 |
| F0 and energy curves | 2.8e-6, 1.4e-6 |
| Decoder output (into the vocoder) | 2.4e-6 |
| Vocoder alone, same inputs as the reference | audio SNR 98.2 dB |
| End to end | durations identical; audio SNR 43.4 dB, log-mel cosine 0.999999 |

End to end, the F0 curve's 3e-6 rounding difference is integrated into the harmonic phase over
the whole utterance, which bounds the waveform SNR; the spectrum is unchanged. Bug found on the
way: the source STFT's Nyquist bin must have an exactly zero imaginary part (phase +pi, as
torch.stft returns), or its phase flips to -pi.

Other voices and speeds (each side with its own random noise, so only the spectra are compared):

| Voice, speed | Phoneme ids | Durations | Log-mel cosine |
|---|---|---|---|
| `am_michael`, 1.0 | 62 | identical | 0.999725 |
| `bf_emma`, 1.3 | 88 | identical | 0.999851 |

**Intelligibility:** 10 held-out sentences spoken by each implementation (`af_heart`, random noise)
and transcribed with DynaLM's Whisper large-v3-turbo q8_0: word error rate 2.1% for both (2 of 96
words, number formatting such as "3" against "three").

## Speed

18.75 s of speech from one 300-phoneme piece, `af_heart`, 8 threads for both. Load average 2.8 to
3.3 from other jobs on the machine, so treat these as approximate.

| | Time | Real-time factor |
|---|---|---|
| Reference (kokoro 0.9.4, PyTorch 2.16, 8 threads) | 0.93 to 0.97 s | 19x to 20x |
| DynaLM, first version | 2.06 s | 9x |
| DynaLM | 1.05 s | 18x |

The changes between the two DynaLM rows: InstanceNorm walks channel blocks row by row, the STFTs
use twiddle tables (the inverse in parallel), convolutions pack their im2col straight into SME
panels instead of a separate buffer, and the Snake activation uses a vectorizable sine (SLEEF's
`xsinf_u35` polynomial, 1.2e-7 largest error). Each step kept the output unchanged.

## Not done

Streaming output, other languages' G2P (the model takes their phonemes through `--phonemes`),
mp3 / opus output, the GPU.
