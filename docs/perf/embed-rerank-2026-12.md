# Embedding and reranker models: checks against llama.cpp (December 2026)

Seven popular embedding and reranker models were tried on DynaLM (branch `feat/embed-rerank`,
Apple M4 Pro, CPU). Each was compared with llama.cpp b13741 (`llama-server --embeddings` /
`--reranking`) on the same GGUF, one request per text so batching cannot change either side.
Two were also compared with the official sentence-transformers Python output. Speed was not
measured.

## Results

| Model (GGUF) | Kind | Before this change | Now | Check |
|---|---|---|---|---|
| Qwen3-Embedding-0.6B (`Qwen/Qwen3-Embedding-0.6B-GGUF`, Q8_0) | embeddings | worked | works | cosine vs llama.cpp 1.000000 (8 texts) |
| bge-m3 (`ggml-org/bge-m3-Q8_0-GGUF`) | embeddings | refused: tokenizer `t5` | works | cosine ≥ 0.999989; tokens equal to llama-tokenize on a 152 KB mixed-script text (40,165 tokens) |
| all-MiniLM-L6-v2 (`second-state/…-Embedding-GGUF`, Q8_0) | embeddings | wrong on accented / Japanese text (cosine 0.962, 0.977) | works | cosine ≥ 0.999999 vs llama.cpp; ≥ 0.999785 vs sentence-transformers (main: 0.963) |
| EmbeddingGemma-2 (`ggml-org/embeddinggemma-2-GGUF`) | embeddings | refused | works since #109 | new architecture `gemma-embedding2` (Gemma 4 layers: per-layer KV heads and head sizes, two-sided sliding window, per-layer inputs, the gemma4 tokenizer); cosine 0.99932 to 0.99992 against llama.cpp b13759 on 5 texts (CHANGELOG) |
| Qwen3-Reranker-0.6B (`ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF`) | reranker | no rerank support | works | scores vs llama.cpp: max difference 0.0014 (probabilities), same order, same token counts |
| Qwen3-Reranker-4B (`Voodisss/Qwen3-Reranker-4B-GGUF-llama_cpp`, Q8_0) | reranker | no rerank support | works | max difference 0.00015, same order, same token counts |
| ms-marco-MiniLM-L6-v2 (converted with llama.cpp's `convert_hf_to_gguf.py`, F16) | reranker | no rerank support | works | matches sentence-transformers `CrossEncoder` within 0.003 (logits); llama.cpp differs, see below |

Unchanged and rechecked: bge-small-en-v1.5 (cosine ≥ 0.999998), nomic-embed-text-v1.5 (1.000000),
EmbeddingGemma-300M (≥ 0.999688).

## What changed

- **BERT WordPiece normalizer** as llama.cpp's: accents are stripped for uncased vocabularies (a code
  point's first NFD code point, then combining marks dropped; `tokenizer.ggml.normalizer.lowercase` /
  `strip_accents`), control characters are skipped, and non-ASCII symbols such as `€` stay inside the
  word. The NFD table (`dynalm/src/tokenizer/unicode_wpm_tables.inc`, from `tools/gen_unicode_tables.py
  --wpm`) is entry for entry the same as llama.cpp's `unicode_ranges_nfd` (13,233 code points). Tokens
  now equal llama-tokenize on the 152 KB text for all-MiniLM-L6-v2 (32,681 tokens; main gave 32,513).
- **SentencePiece unigram tokenizer** (llama.cpp UGM, `tokenizer.ggml.model = "t5"`): the precompiled
  charsmap normalizer and the Viterbi search, ported from llama.cpp's `llm_tokenizer_ugm`.
- **bge-m3's** single token-type row stored as `[hidden]` is read as `[1, hidden]`.
- **Rerankers** (`pooling_type` 4, llama.cpp's RANK): the classifier head (`cls.weight` + tanh,
  `cls.output`) on the first token, or the last for a causal model, with a softmax over
  `[yes, no]` for Qwen3. A BERT file with `cls.output.weight` and no `pooling_type` is a reranker.
  The pair is built as llama.cpp's server builds it: the model's `tokenizer.chat_template.rerank`,
  else `[BOS] query [EOS] [SEP] document [EOS]` by the tokenizer's flags.
- **`POST /v1/rerank`** (also `/rerank`, `/v1/reranking`, `/reranking`), llama.cpp-compatible: the
  Jina form (`query`, `documents`, `top_n`) and the TEI form (`texts`, `return_text`).

## Where DynaLM and llama.cpp differ on purpose

BERT cross-encoders were trained with segment id 1 on the document (HF `token_type_ids`). llama.cpp
adds the segment-0 row to every token, so its scores for ms-marco-MiniLM-L6-v2 are far from the
model's own: for "What is the capital of France?" and "Paris is the capital and most populous city
of France." sentence-transformers gives 7.613, DynaLM 7.614, llama.cpp 0.517. DynaLM gives the
document segment 1 when the model has two token types. With segment 0 everywhere, DynaLM matched
llama.cpp within 0.009.

## GGUF files to avoid

- `mradermacher/Qwen3-Reranker-4B-GGUF` and `QuantFactory/Qwen3-Reranker-4B-GGUF` are plain
  language-model conversions: no `cls.output`, no rank pooling, no rerank template. Neither engine
  can rerank with them.
- `sinjab/ms-marco-MiniLM-L6-v2-Q8_0-GGUF` has no pooler (`cls.weight`), and
  `cstr/ms-marco-MiniLM-L-6-v2-GGUF` names its head `classifier.*` with mean pooling. Both give
  wrong scores in llama.cpp and DynaLM (all near 0). Convert the HF model with llama.cpp's
  `convert_hf_to_gguf.py` instead; no correct public GGUF was found, so ms-marco has no registry name.

## Method

Texts: 8 sentences (English, German, Japanese, code, one letter). Rerank cases: 3 queries with 3–5
documents each (English and German, one Japanese distractor). Scripts: `cmp_embed.py`,
`cmp_rerank.py`, `st_embed.py`, `st_rerank.py` in the PR's working notes. All GGUF files had the
sha256 Hugging Face lists.
