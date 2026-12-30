# DynaLM OpenAI-Compatible API Reference: Self-Hosted Local LLM Server

<!--
SEO Keywords: OpenAI compatible API server, local LLM server, self-hosted LLM API, /v1/chat/completions, streaming SSE completions, private offline API, LangChain local model, LlamaIndex local server, Python OpenAI SDK, CPU LLM inference server.
AEO Direct Answer: DynaLM serves an OpenAI-compatible HTTP API on your own machine (CPU or GPU, no Python), exposing /v1/chat/completions with Server-Sent Events (SSE) streaming on port 8000.
-->

`dynalm serve <model>` starts a lightweight, OpenAI-compatible HTTP server on your machine. It runs on the CPU or the GPU ([gpu.md](gpu.md)). Any software client, SDK, or framework built for OpenAI (such as LangChain, LlamaIndex, LiteLLM, Open WebUI, Continue.dev, or Cursor) works seamlessly out of the box by setting the base URL to `http://HOST:PORT/v1` (default: `http://127.0.0.1:8000/v1`).

---

## Supported REST Endpoints

| Method and Path | Endpoint Category | Functionality & Specifications |
| :--- | :---: | :--- |
| `POST /v1/chat/completions` | Inference | OpenAI-compliant chat completions with the model's chat template; `"stream": true` provides Server-Sent Events (SSE) chunk streaming. |
| `POST /v1/completions` | Inference | Plain-text raw prompt completion with sampling controls. |
| `POST /v1/embeddings` | Embeddings | OpenAI-compatible embeddings for embedding models (`gemma-embedding`, `nomic-bert`, `bert` including bge-m3, Qwen3-Embedding), accepting `input` as a string or array of strings (`encoding_format: "float"`). |
| `POST /v1/rerank` | Reranking | llama.cpp-compatible reranking for reranker models (Qwen3-Reranker, BERT cross-encoders): relevance of each document to a query, sorted. Also at `/rerank`, `/v1/reranking`, `/reranking`. |
| `POST /v1/audio/transcriptions` | Speech to text | OpenAI-compatible transcription with a Whisper, Parakeet or Cohere Transcribe model (`dynalm serve <model> --stt MODEL`): multipart `file` (WAV), `language`, `response_format` `json`, `text` or `verbose_json`. `POST /v1/audio/translations` translates to English. |
| `POST /v1/audio/speech` | Text to speech | OpenAI-compatible speech with a Kokoro-82M or Qwen3-TTS 12 Hz CustomVoice model (`dynalm serve <model> --tts FOLDER`): JSON `input`, `voice`, `response_format` `wav` or `pcm`, `speed` (Kokoro), `instructions` and `language` (Qwen3-TTS). |
| `GET /v1/models` | Registry | List active served model metadata (`id` reflects catalog name like `qwen3:4b`, `--model-id`, or filename). |
| `GET /health` | Health Check | Kubernetes / Docker liveness probe (`200 OK` when ready, `503` with `draining` during graceful shutdown). |
| `GET /metrics` | Observability | Prometheus text-format metrics covering TTFT, tokens/sec, KV cache blocks, and process RSS memory. |
| `GET /v1/status` | Observability | The server's live state as JSON: model, device, active and waiting requests, tokens, latency averages, KV cache, memory and (with `--experts-from-disk`) the expert cache. DynaLM Studio reads it. Off with `--disable-studio`. |
| `GET /v1/studio/models` | Registry | The GGUF models on this computer (file names, sizes, the running one) and the registry's models for `dynalm pull`. DynaLM Studio reads it. Off with `--disable-studio`. |
| `GET /studio` | Web page | DynaLM Studio: chat with the model and watch the server in a browser (see below). Off with `--disable-studio`. |
| `POST /admin/shutdown` | Management | Graceful server stop (restricted to loopback `127.0.0.1`, `Content-Type: application/json`; used by `dynalm stop`). |

---

## Request Schema & Sampling Parameters

Supported JSON payload fields:
- `messages` (required for chat): Array of `{"role": "system"|"user"|"assistant", "content": "..."}` objects.
- `prompt` (required for completions): Raw text prompt string.
- `stream` (boolean): `true` for streaming tokens via Server-Sent Events (SSE).
- `temperature` (float): Randomness / creativity control (default: `0.7`).
- `top_p` (float): Nucleus sampling cutoff.
- `top_k` (int): Top-K sampling cutoff.
- `min_p` (float): Minimum probability threshold relative to the most likely token.
- `max_tokens` (int): Maximum output tokens to generate.
- `seed` (int): Deterministic RNG seed for reproducible generation.
- `stop` (string | array): Stop sequences that halt generation.
- `presence_penalty`, `frequency_penalty`, `repetition_penalty`: Penalties against repeated tokens.
- `stream_options.include_usage` (boolean): Emits token usage statistics in the final chunk.
- `response_format` (object): Structured output, see below.
- `reasoning_format` (string, chat): `"auto"` (default) or `"deepseek"` returns the thinking of
  reasoning models in `reasoning_content`; `"none"` keeps the `<think>...</think>` block in `content`.

### Thinking (`reasoning_content`)

Reasoning models (Qwen3, Qwen4, DeepSeek-R1) think before they answer. In `/v1/chat/completions`
the thinking is returned apart from the answer, as llama.cpp's server does: in
`choices[0].message.reasoning_content`, and when streaming in `delta.reasoning_content` chunks
before the `delta.content` chunks. The field is left out when the model did not think. The answer
in `content` has no think tags. Send `"reasoning_format": "none"` for the old raw text.

### Structured output (`response_format`)

The answer is forced to be valid JSON, and optionally to match a JSON Schema. Tokens that would
break the JSON are never chosen, and generation ends as soon as the document is complete.

| `response_format` | Output |
| :--- | :--- |
| `{"type": "text"}` (default) | Free text |
| `{"type": "json_object"}` | Any JSON object |
| `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}` | JSON matching the schema |
| `{"type": "json_object", "schema": {...}}` | Same as `json_schema` (llama.cpp's form) |

```python
response = client.chat.completions.create(
    model="qwen2.5:1.5b",
    messages=[{"role": "user", "content": "Capital of France, as JSON with city and country."}],
    response_format={"type": "json_schema", "json_schema": {"name": "place", "schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
        "required": ["city", "country"], "additionalProperties": False}}},
)
# '{\n  "city": "Paris",\n  "country": "France"\n}'
```

**Supported JSON Schema subset:**
- `type`: one type, or a list of types;
- `properties`, `required`, and `additionalProperties: false`;
- `items`, `enum` and `const`;
- `anyOf` / `oneOf`, when the alternatives start with different characters (for example a string
  or `null`).

Annotations (`title`, `description`, `default`, `examples`, `$schema`) are ignored. Any other
keyword (`pattern`, `minLength`, `minimum`, `$ref`, `format`, ...) is refused with a 400 error
naming it, never silently ignored.

**Behaviour:**
- **Key order:** object keys may come in any order, each at most once.
- **Whitespace:** the document starts at its first character, and at most 32 whitespace
  characters may come in a row.
- **Length limit:** if `max_tokens` runs out first, the answer stops mid-document with
  `finish_reason: "length"`, as with OpenAI. Give it enough tokens.
- **Speculative decoding:** structured requests do not use it.
- **Speed:** on an Apple M4 Pro, Qwen2.5-0.5B, the speed was the same as without structured
  output.
- **Prompting:** say in the prompt that you want JSON. The constraint guarantees valid JSON, but
  the model writes better JSON when it is told to.

---

## Client Integration Examples

### 1. cURL (Streaming Server-Sent Events)

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3:4b",
    "messages": [
      {"role": "system", "content": "You are a concise, helpful programming assistant."},
      {"role": "user", "content": "How do I optimize CPU cache locality in C++?"}
    ],
    "stream": true,
    "temperature": 0.7
  }'
```

### 2. Python (`openai` Official SDK)

```python
from openai import OpenAI

# Connect to local DynaLM server (no API key required on localhost)
client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="unused"
)

stream = client.chat.completions.create(
    model="qwen3:4b",
    messages=[{"role": "user", "content": "Explain AVX2 SIMD in two sentences."}],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

### 3. LangChain Integration

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="unused",
    model="qwen3:4b",
    temperature=0.2
)

response = llm.invoke("Summarize the benefits of CPU inference for private AI.")
print(response.content)
```

### 4. LlamaIndex Integration

```python
from llama_index.llms.openai_like import OpenAILike

llm = OpenAILike(
    api_base="http://127.0.0.1:8000/v1",
    api_key="unused",
    model="qwen3:4b",
    is_chat_model=True
)

response = llm.complete("Explain paged attention.")
print(response)
```

### 5. Node.js / TypeScript (`openai` npm package)

```typescript
import OpenAI from "openai";

const openai = new OpenAI({
  baseURL: "http://127.0.0.1:8000/v1",
  apiKey: "unused",
});

const response = await openai.chat.completions.create({
  model: "qwen3:4b",
  messages: [{ role: "user", content: "What is continuous batching?" }],
});

console.log(response.choices[0].message.content);
```

---

## Streaming Behavior & Cancellation

When `"stream": true` is requested:
1. The server transmits `data: {chat.completion.chunk}` events containing incremental token updates in `choices[0].delta.content`.
2. The terminating chunk provides `finish_reason` (`stop`, `length`), followed by `data: [DONE]\n\n`.
3. **Mid-stream cancellation:** If the client disconnects before generation finishes, DynaLM immediately halts token generation and recycles the assigned paged KV cache blocks back to the memory pool.

---

## Embeddings (`POST /v1/embeddings`)

For embedding models (`gemma-embedding`, e.g. `ggml-org/embeddinggemma-300M-GGUF`,
`nomic-bert`, e.g. `nomic-ai/nomic-embed-text-v1.5-GGUF`,
`bert`, e.g. `ggml-org/bge-small-en-v1.5-Q8_0-GGUF`, `all-minilm`, `bge-m3`, and Qwen3 embedding
models, e.g. `qwen3-embedding`),
`POST /v1/embeddings` accepts `input` as a single string or an array of strings and returns
L2-normalized vectors in OpenAI's response format:

```bash
curl http://127.0.0.1:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "input": ["How do I bake bread?", "Recipe for making homemade bread"]
  }'
```

**Current limits:**
- Only `encoding_format: "float"` is supported; `dimensions` truncation is refused with `400`.
- Calling `/v1/embeddings` on a generative-only model, or `/v1/chat/completions` /
  `/v1/completions` on an embedding-only model, returns `400`.

---

## Reranking (`POST /v1/rerank`)

For reranker models (`qwen3-reranker:0.6b`, `qwen3-reranker:4b`, or a BERT cross-encoder such as
ms-marco-MiniLM converted with llama.cpp's `convert_hf_to_gguf.py`), `POST /v1/rerank` scores each
document against the query and returns them best first, in the form llama.cpp's server uses:

```bash
curl http://127.0.0.1:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the capital of France?",
    "documents": ["Paris is the capital of France.", "Bananas are rich in potassium."],
    "top_n": 2
  }'
```

```json
{"model": "qwen3-reranker:0.6b", "object": "list",
 "results": [{"index": 0, "relevance_score": 0.99747616052627563},
             {"index": 1, "relevance_score": 1.3975521142128855e-05}],
 "usage": {"prompt_tokens": 170, "total_tokens": 170}}
```

- `documents` (or `texts`) is a non-empty array of strings; `top_n` (optional) keeps the best `n`.
- With `texts` instead of `documents` (the TEI form), the response is the bare array
  `[{"index", "score"}]`, and `"return_text": true` adds each document's `text`.
- Qwen3 rerankers give a probability (softmax over "yes" / "no"); BERT cross-encoders give the raw
  logit. The query and document are joined by the model's rerank template, else
  `[CLS] query [SEP] document [SEP]`. BERT cross-encoders get segment id 1 on the document, as they
  were trained; llama.cpp leaves it at 0, which changes their scores
  ([perf/embed-rerank-2026-12.md](perf/embed-rerank-2026-12.md)).
- Calling `/v1/rerank` on a model that is not a reranker, or `/v1/embeddings` on a reranker,
  returns `400`.

---

## Speech to text (`POST /v1/audio/transcriptions`)

Start the server with a speech-to-text model next to the chat model: a Whisper file in whisper.cpp's
format, or a Parakeet TDT or Cohere Transcribe folder (`--stt parakeet-tdt-0.6b-v3`):

```bash
curl -LO https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin
dynalm serve qwen3:4b --stt ggml-large-v3-turbo-q8_0.bin
```

Then send audio the way OpenAI's API takes it (multipart form data):

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@speech.wav -F model=whisper -F response_format=verbose_json
```

- `file`: a WAV file (8/16/24/32-bit PCM or 32/64-bit float, any sample rate and channel
  count; DynaLM resamples to 16 kHz mono). Other formats: convert first, for example
  `ffmpeg -i speech.mp3 -ar 16000 -ac 1 speech.wav`. Uploads up to 25 MB.
- `language`: an ISO 639-1 code (`en`, `de`, ...); detected from the first 30 s when omitted.
- `response_format`: `json` (`{"text": ...}`, the default), `text`, `verbose_json`
  (`language`, `duration` and `segments`, each with `id`, `start`, `end` in seconds and `text`),
  `srt` or `vtt` (subtitles of the segments).
- `timestamp_granularities[]` (with `verbose_json`): `segment` (always given) and `word`, which adds
  `words` (`word`, `start`, `end`). Word times come from Parakeet TDT; other models return `400`
  for `word`.
- Segment times: Whisper decodes with its timestamp tokens for `verbose_json`, `srt` and `vtt`
  (as `whisper-cli` without `-nt`); Parakeet times each token from its decoder (80 ms frames) and
  splits segments at sentence ends; Cohere Transcribe gives one segment per audio chunk (up to 35 s).
- `POST /v1/audio/translations` takes the same form and returns English.
- Parakeet detects the language itself (`language` is ignored) and does not translate
  (`/v1/audio/translations` returns `400`).
- Cohere Transcribe takes `language` as one of its 14 codes (others return `400`) and does not
  translate either.

**Current limits:** decoding is greedy without beam search, as `whisper-cli -bs 1` (with
temperature fallback); `json` and `text` decode Whisper without timestamps (`-nt`);
`prompt` and `temperature` above 0 return `400`. Whisper has no word times. One transcription
runs at a time; others wait. The model runs on the CPU.


---

## Text to speech (`POST /v1/audio/speech`)

Start the server with a Kokoro-82M folder next to the chat model (see
[cli.md](cli.md#text-to-speech) for the files it needs):

```bash
dynalm serve qwen3:4b --tts kokoro
curl http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello from DynaLM.","voice":"af_heart"}' -o hello.wav
```

- `input` (required): the text, up to 4096 characters.
- `voice`: a file name from the folder's `voices/` without `.pt` (default `af_heart`). OpenAI's voice
  names (`alloy`, ...) are not mapped and return `400`.
- `response_format`: `wav` (16-bit mono, the default) or `pcm` (raw 16-bit little-endian at 24 kHz,
  as OpenAI's `pcm`). `mp3`, `opus`, `aac` and `flac` return `400`.
- `speed`: 0.25 to 4 (default 1).
- `phonemes` (DynaLM extension): `true` when `input` is already in Kokoro's phoneme alphabet.
- `model` is accepted and ignored; `/v1/models` lists the folder name.

**Current limits:** English text only (other languages through `phonemes`); words outside misaki's
lexicons are dropped (no espeak-ng fallback); the whole file is returned at once (no streaming).
One request is synthesized at a time; others wait. The model runs on the CPU.

**Qwen3-TTS:** start the server with a `Qwen3-TTS-12Hz-*-CustomVoice` folder instead
([cli.md](cli.md#dynalm-speak-with-qwen3-tts-12-hz-customvoice)):

```bash
dynalm serve qwen3:4b --tts qwen3-tts
curl http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","input":"Hello from DynaLM.","voice":"vivian","language":"english",
       "instructions":"Speak warmly"}' -o hello.wav
```

- `voice`: a speaker from the folder's `config.json` (`aiden`, `dylan`, `eric`, `ono_anna`, `ryan`,
  `serena`, `sohee`, `uncle_fu`, `vivian`; default `ryan`).
- `instructions`: a style instruction, as OpenAI's field (1.7B models).
- `language` (DynaLM extension): `auto` (default), `english`, `chinese`, ...
- `speed` other than 1 and `phonemes` return `400`. Codes are sampled as the reference does, so
  each request sounds a little different. The model is large (6.9 GB in fp32) and slower than real
  time on the CPU.

---

## Limits, Error Handling & HTTP Status Codes

| Condition | Status Code | Error Shape (`error.type`) | Resolution |
| :--- | :---: | :--- | :--- |
| Request body exceeds maximum size | `413 Payload Too Large` | `invalid_request_error` | Reduce prompt size or increase limit |
| Malformed JSON or invalid parameter types | `400 Bad Request` | `invalid_request_error` | Validate JSON structure and field types |
| In-flight requests exceed `--max-active` | `503 Service Unavailable` | `overloaded_error` | Implement client backoff or increase `--max-active` |
| Server is draining during graceful shutdown | `503 Service Unavailable` | `draining` | Re-route traffic to another instance |
| Request duration exceeds `--request-timeout` | `504 Gateway Timeout` | `timeout_error` | Reduce `max_tokens` or increase timeout limit |
| Missing or incorrect Bearer authentication token | `401 Unauthorized` | `authentication_error` | Supply valid `Authorization: Bearer <token>` |

Error responses follow OpenAI's standard structure:
```json
{
  "error": {
    "message": "Model 'invalid-name' not found",
    "type": "invalid_request_error",
    "code": "model_not_found"
  }
}
```

---

## Prometheus Metrics Endpoint (`/metrics`)

DynaLM exposes fine-grained inference and systems metrics in Prometheus text format:

| Metric Group | Series Names | Description |
| :--- | :--- | :--- |
| **Request Counts** | `dynalm_requests_total`, `_failed_total`, `_cancelled_total`, `_rejected_total`, `_timed_out_total` | Monotonic counters of request outcomes |
| **Active Requests** | `dynalm_requests_active` | Current in-flight requests running through the scheduler |
| **Token Counters** | `dynalm_prompt_tokens_total`, `dynalm_generation_tokens_total`, `dynalm_prefill_tokens_total` | Volume of tokens processed and decoded |
| **Throughput** | `dynalm_tokens_per_second` | Real-time token generation velocity |
| **Latency Histograms** | `dynalm_ttft_seconds_bucket`, `dynalm_inter_token_latency_seconds_bucket` | Time-to-First-Token and per-token decoding latency (p50/p95/p99) |
| **Paged KV Cache** | `dynalm_kv_blocks_used`, `dynalm_kv_blocks_total`, `dynalm_prefix_cache_hits_total` | Memory block pool utilization and prefix cache efficiency |
| **Process Memory** | `dynalm_process_resident_memory_bytes` | Real Resident Set Size (RSS) memory consumption |
| **Compiled Backend** | `dynalm_execution_compiled`, `dynalm_compiled_segments_total`, `_plan_cache_hits_total` | DynaCore IR compiler execution diagnostics |

---

## DynaLM Studio (`/studio`)

`dynalm serve` prints `Studio: http://127.0.0.1:8000/studio` at startup. Open it in a browser:

- **Home:** the model, device, memory and uptime of this server.
- **Chat:** conversations with the model (streamed), with a system prompt, temperature, top-p and max
  tokens; each answer shows its tokens, speed and time to the first token. Conversations are kept in
  the browser (`localStorage`), not on the server.
- **Dashboard:** generation speed and memory over the last two minutes, active and waiting requests,
  KV cache use, request counts, latency averages, and the expert cache with `--experts-from-disk`.
  Refreshed every second from `GET /v1/status`.
- **Models:** the models on this computer (the running one marked, with the `dynalm serve` command
  for the others) and the registry's models with their `dynalm pull` commands
  (`GET /v1/studio/models`, which lists file names only, never directories).
- **Benchmarks:** a speed test with a fixed workload (a prompt of about 100 words, 128 output tokens,
  greedy, end of text ignored; 1 user, then 4 users at once) sent through this server's API and
  measured in the browser: time to the first token and tokens per second. The history stays in the
  browser.
- **Connect an app:** the base URL and ready-to-copy `curl` and Python examples.

The page and its files, with the dynalm.in theme, logo and fonts (Geist, Geist Mono, Bricolage
Grotesque; SIL Open Font License), are compiled into the `dynalm` binary: it loads nothing from the
network and works offline. It is served with a strict Content-Security-Policy (same-origin only, no framing). With
an API key, the page itself opens without one (it holds no data) and asks for the key in Settings; the
key stays in that browser tab and is sent only to this server. DynaLM Studio is in development: request
history, logs, and switching or downloading models from the page come next.

## Security & Access Control

- **Bearer Token Authentication:** Provide `--api-key-file <path>` or set `DYNALM_API_KEY=<token>` to enforce authorization on all endpoints except `/health` and DynaLM Studio's own files (`/studio`, which hold no data).
- **DNS Rebinding Protection:** When binding loopback (`127.0.0.1`), DynaLM strictly verifies the `Host` header against `localhost`, `127.0.0.1`, or `[::1]` (rejecting foreign hosts with `403 Forbidden`).
- **Content-Type Enforcement:** All POST requests require `Content-Type: application/json` (rejecting invalid formats with `415 Unsupported Media Type`).

For container and network deployment best practices, refer to [security.md](security.md) and [deployment.md](deployment.md).
