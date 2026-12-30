// HTTP server security and robustness on the tiny synthetic model, over real
// sockets on 127.0.0.1 (docs/security.md):
//   access control: Host allowlist on a loopback bind (DNS rebinding), API key
//   (401 without / with a wrong key, /health open), JSON-only POST (415), the
//   admin endpoint; limits: body size (413), malformed JSON and invalid
//   parameters (400), overload (503 + Retry-After), client disconnect frees
//   the request, drain (503, /health draining); error bodies never echo local
//   paths; API key loading (file, length rule); DynaLM Studio (/studio files
//   open, /v1/status behind the key, both off with enable_studio = false);
//   speech to text (/v1/audio/transcriptions: multipart only, 404 without
//   a Whisper model, response formats, unsupported options as 400s).

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>

#include "httplib.h"
#include "api/json.h"
#include "audio/parakeet.h"
#include "audio/tts_model.h"
#include "audio/whisper.h"
#include "runtime/engine.h"
#include "server/server.h"
#include "tests/tiny_gguf.h"
#include "tests/tiny_parakeet.h"
#include "tests/tiny_whisper.h"

using namespace dynalm;

namespace {

int g_checks = 0;
#define CHECK(cond)                                                                    \
  do {                                                                                 \
    ++g_checks;                                                                        \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::_Exit(1);                                                                   \
    }                                                                                  \
  } while (0)

const char* kJson = "application/json";
const std::string kBody = R"({"prompt":"hello there","max_tokens":4,"temperature":0})";

// POST with a streaming body receiver (return false to abort the transfer).
void stream_post(int port, const std::string& body, const std::function<bool(size_t)>& on_chunk) {
  httplib::Client c("127.0.0.1", port);
  c.set_read_timeout(120, 0);
  httplib::Request req;
  req.method = "POST";
  req.path = "/v1/completions";
  req.body = body;
  req.set_header("Content-Type", "application/json");
  req.content_receiver = [&](const char*, size_t n, uint64_t, uint64_t) { return on_chunk(n); };
  (void)c.send(req);
}

struct Fixture {
  std::unique_ptr<Engine> engine;
  std::unique_ptr<Server> server;
  std::atomic<bool> shutdown_requested{false};
  int port = 0;

  Fixture(const std::string& model, ServerOptions so) {
    EngineOptions o;
    o.model_path = model;
    o.threads = 2;
    o.kv_tokens = 1024;
    auto e = Engine::create(o);
    CHECK(e.ok());
    engine = std::move(*e);
    so.host = so.host.empty() ? "127.0.0.1" : so.host;
    so.port = 0;
    so.on_shutdown_request = [this] { shutdown_requested.store(true); };
    server = std::make_unique<Server>(*engine, so);
    CHECK(server->start().ok());
    port = server->port();
  }
  ~Fixture() {
    server->stop();
    server.reset();
  }
  httplib::Client client() const {
    httplib::Client c("127.0.0.1", port);
    c.set_read_timeout(120, 0);
    return c;
  }
};

void test_open_server(const std::string& model) {
  ServerOptions so;
  so.max_body_bytes = 4096;
  so.max_active = 1;
  Fixture f(model, so);
  auto c = f.client();

  auto r = c.Get("/health");
  CHECK(r && r->status == 200);
  r = c.Post("/v1/completions", kBody, kJson);
  CHECK(r && r->status == 200 && r->body.find("\"choices\"") != std::string::npos);

  // DNS rebinding: a non-loopback Host on a loopback bind.
  r = c.Post("/v1/completions", httplib::Headers{{"Host", "evil.example.com"}}, kBody, kJson);
  CHECK(r && r->status == 403);
  r = c.Get("/v1/models", httplib::Headers{{"Host", "attacker.test:8000"}});
  CHECK(r && r->status == 403);
  r = c.Get("/health", httplib::Headers{{"Host", "localhost:1234"}});
  CHECK(r && r->status == 200);
  r = c.Get("/health", httplib::Headers{{"Host", "[::1]:8000"}});
  CHECK(r && r->status == 200);

  // Browser "simple" requests (text/plain, forms) are refused, admin included.
  r = c.Post("/v1/completions", kBody, "text/plain");
  CHECK(r && r->status == 415);
  r = c.Post("/admin/shutdown", "", "application/x-www-form-urlencoded");
  CHECK(r && r->status == 415);
  CHECK(!f.shutdown_requested.load());

  // Limits and validation.
  r = c.Post("/v1/completions", std::string(8192, 'a'), kJson);
  CHECK(r && r->status == 413);
  r = c.Post("/v1/completions", "{not json", kJson);
  CHECK(r && r->status == 400);
  r = c.Post("/v1/completions", R"({"prompt":"x","max_tokens":-5})", kJson);
  CHECK(r && r->status == 400);
  r = c.Post("/v1/completions", R"({"prompt":"x","temperature":"hot"})", kJson);
  CHECK(r && r->status == 400);
  // DynaLM Studio: its page and files, locked down by CSP; the live status as JSON.
  r = c.Get("/studio");
  CHECK(r && r->status == 200 && r->get_header_value("Content-Type").starts_with("text/html"));
  CHECK(r->body.find("DynaLM Studio") != std::string::npos);
  CHECK(r->get_header_value("Content-Security-Policy").find("frame-ancestors 'none'") != std::string::npos);
  r = c.Get("/studio/studio.js");
  CHECK(r && r->status == 200 && r->get_header_value("Content-Type").starts_with("text/javascript"));
  r = c.Get("/studio/studio.css");
  CHECK(r && r->status == 200 && r->get_header_value("Content-Type").starts_with("text/css"));
  r = c.Get("/studio/missing.js");
  CHECK(r && r->status == 404);
  r = c.Get("/studio/../v1/models");
  CHECK(r && r->status != 200);
  r = c.Get("/v1/status");
  CHECK(r && r->status == 200 && r->body.find("\"tokens\"") != std::string::npos &&
        r->body.find("\"generated\":") != std::string::npos && r->body.find("\"status\":\"ok\"") != std::string::npos);
  CHECK(r->body.find(model) == std::string::npos);  // no local path
  r = c.Get("/v1/studio/models");
  CHECK(r && r->status == 200 && r->body.find("\"catalog\":[") != std::string::npos &&
        r->body.find("qwen3:4b") != std::string::npos);
  CHECK(r->body.find(std::filesystem::path(model).parent_path().string()) == std::string::npos);  // no directories

  r = c.Get("/nope");
  CHECK(r && r->status == 404);
  // Error bodies never echo the model path.
  CHECK(r->body.find(model) == std::string::npos);

  // Overload: max_active = 1, a long streaming request holds the slot. The second request is sent
  // from the holder's first chunk, while that stream is certainly open, and the holder ignores EOS
  // so it cannot end early (a fast runner used to finish the holder first and get a 200).
  bool overload_sent = false;
  httplib::Result overload;
  std::thread holder([&] {
    stream_post(f.port, R"({"prompt":"hold","max_tokens":900,"ignore_eos":true,"stream":true,"temperature":0})",
                [&](size_t) {
                  if (!overload_sent) {
                    overload_sent = true;
                    auto c2 = f.client();
                    overload = c2.Post("/v1/completions", kBody, kJson);
                  }
                  return true;
                });
  });
  holder.join();
  CHECK(overload_sent);
  CHECK(overload && overload->status == 503 && overload->has_header("Retry-After"));

  // Disconnect mid-stream frees the request (slot back to 0).
  {
    int chunks = 0;
    stream_post(f.port, R"({"prompt":"bye","max_tokens":600,"stream":true,"temperature":0})",
                [&](size_t) { return ++chunks < 3; });  // abort the transfer
  }
  bool freed = false;
  for (int i = 0; i < 2000 && !freed; ++i) {
    freed = f.server->active_requests() == 0;
    if (!freed) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  CHECK(freed);
  r = c.Post("/v1/completions", kBody, kJson);  // and the server still serves
  CHECK(r && r->status == 200);

  // Admin from loopback with JSON: accepted; then draining.
  r = c.Post("/admin/shutdown", "{}", kJson);
  CHECK(r && r->status == 202 && f.shutdown_requested.load());
  f.server->begin_drain();
  r = c.Post("/v1/completions", kBody, kJson);
  CHECK(r && r->status == 503);
  r = c.Get("/health");
  CHECK(r && r->status == 503);
  std::printf("  open loopback server: Host allowlist, JSON-only POST, limits, overload, disconnect, admin, drain\n");
}

void test_api_key(const std::string& model) {
  ServerOptions so;
  so.api_keys = {"test-key-0123456789abcdef", "other-key-0123456789abcdef"};
  Fixture f(model, so);
  auto c = f.client();
  auto r = c.Get("/health");
  CHECK(r && r->status == 200);  // liveness stays open
  r = c.Post("/v1/completions", kBody, kJson);
  CHECK(r && r->status == 401 && r->has_header("WWW-Authenticate"));
  r = c.Get("/metrics");
  CHECK(r && r->status == 401);
  // The Studio's files hold no data and stay open (the page asks for the key); its status does not.
  r = c.Get("/studio");
  CHECK(r && r->status == 200);
  r = c.Get("/studio/missing.js");
  CHECK(r && r->status == 401);
  r = c.Get("/v1/status");
  CHECK(r && r->status == 401);
  r = c.Get("/v1/studio/models");
  CHECK(r && r->status == 401);
  r = c.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer wrong-key-0123456789abc"}});
  CHECK(r && r->status == 401);
  r = c.Get("/v1/models", httplib::Headers{{"Authorization", "Basic dGVzdA=="}});
  CHECK(r && r->status == 401);
  r = c.Post("/admin/shutdown", "{}", kJson);
  CHECK(r && r->status == 401 && !f.shutdown_requested.load());
  r = c.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer " + so.api_keys[1]}});
  CHECK(r && r->status == 200);  // any of the keys
  c.set_bearer_token_auth(so.api_keys[0]);
  r = c.Post("/v1/completions", kBody, kJson);
  CHECK(r && r->status == 200);
  r = c.Get("/metrics");
  CHECK(r && r->status == 200);
  for (const std::string& k : so.api_keys) CHECK(r->body.find(k) == std::string::npos);
  CHECK(request_server_shutdown("127.0.0.1", f.port, so.api_keys[1]).ok());
  CHECK(f.shutdown_requested.load());
  std::printf("  API keys: 401 without / wrong / non-bearer, any key accepted, /health open, admin needs a key, keys never echoed\n");
}

void test_metrics_disabled(const std::string& model) {
  ServerOptions so;
  so.enable_metrics = false;
  so.enable_studio = false;
  Fixture f(model, so);
  auto c = f.client();
  auto r = c.Get("/metrics");
  CHECK(r && r->status == 404);
  r = c.Get("/studio");
  CHECK(r && r->status == 404);
  r = c.Get("/v1/status");
  CHECK(r && r->status == 404);
  r = c.Get("/v1/studio/models");
  CHECK(r && r->status == 404);
  r = c.Get("/health");
  CHECK(r && r->status == 200);
  std::printf("  --disable-metrics, --disable-studio: /metrics, /studio and /v1/status 404, /health still answers\n");
}

// Reasoning models: the thinking comes back as reasoning_content, streamed or not, and the same
// text either way. The tiny model has Qwen4's chat format, whose prompt opens "<think>", so its
// whole (random) reply is thinking unless it happens to emit "</think>".
void test_reasoning_content(const std::string& model) {
  ServerOptions so;
  Fixture f(model, so);
  auto c = f.client();
  const std::string req = R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":12,"temperature":0)";
  auto r = c.Post("/v1/chat/completions", req + "}", kJson);
  CHECK(r && r->status == 200);
  auto body = json::parse(r->body);
  CHECK(body.ok());
  const json::Value& msg = *body->find("choices")->as_array()[0].find("message");
  CHECK(msg.find("reasoning_content") && msg.find("reasoning_content")->is_string());
  const std::string reasoning = msg.find("reasoning_content")->as_string();
  const std::string content = msg.find("content")->as_string();
  CHECK(!reasoning.empty());

  // reasoning_format "none": the think block stays in the content.
  r = c.Post("/v1/chat/completions", req + R"(,"reasoning_format":"none"})", kJson);
  CHECK(r && r->status == 200 && r->body.find("reasoning_content") == std::string::npos);
  body = json::parse(r->body);
  CHECK(body.ok());
  const std::string raw = body->find("choices")->as_array()[0].find("message")->find("content")->as_string();
  CHECK(raw.starts_with("<think>") && raw.find(reasoning) != std::string::npos);

  // Streaming: reasoning_content deltas, then content deltas; the same text as one response.
  r = c.Post("/v1/chat/completions", req + R"(,"stream":true})", kJson);
  CHECK(r && r->status == 200);
  std::string s_reasoning, s_content;
  size_t pos = 0;
  while ((pos = r->body.find("data: ", pos)) != std::string::npos) {
    const size_t end = r->body.find("\n\n", pos);
    const std::string data = r->body.substr(pos + 6, end - pos - 6);
    pos = end;
    if (data == "[DONE]") break;
    auto chunk = json::parse(data);
    CHECK(chunk.ok());
    const json::Value* choices = chunk->find("choices");
    if (!choices || choices->as_array().empty()) continue;
    const json::Value& delta = *choices->as_array()[0].find("delta");
    if (const json::Value* v = delta.find("reasoning_content")) s_reasoning += v->as_string();
    if (const json::Value* v = delta.find("content")) s_content += v->as_string();
  }
  CHECK(s_reasoning == reasoning && s_content == content);
  std::printf("  reasoning_content (Qwen4 chat format): streamed == one response, reasoning_format none keeps <think>\n");
}

void test_key_loading(const std::filesystem::path& dir) {
  const auto file = dir / "key.txt";
  CHECK(test::write_file(file.string(), std::vector<uint8_t>{'s', 'h', 'o', 'r', 't', '\n'}));
  CHECK(!load_api_key(file.string()).ok());  // < 16 characters
  const std::string good = "0123456789abcdef-good\nsecond line ignored\n";
  CHECK(test::write_file(file.string(), std::vector<uint8_t>(good.begin(), good.end())));
  auto k = load_api_key(file.string());
  CHECK(k.ok() && *k == "0123456789abcdef-good");
  CHECK(!load_api_key((dir / "missing").string()).ok());
  const std::string multi = "# team keys\n0123456789abcdef-alice\r\n\n  0123456789abcdef-bob  \n";
  CHECK(test::write_file(file.string(), std::vector<uint8_t>(multi.begin(), multi.end())));
  auto ks = load_api_keys(file.string());
  CHECK(ks.ok() && ks->size() == 2 && (*ks)[0] == "0123456789abcdef-alice" && (*ks)[1] == "0123456789abcdef-bob");
  const std::string bad = "0123456789abcdef-alice\nshort\n";
  CHECK(test::write_file(file.string(), std::vector<uint8_t>(bad.begin(), bad.end())));
  CHECK(!load_api_keys(file.string()).ok());  // every key >= 16 characters
  const std::string none = "# no keys\n\n";
  CHECK(test::write_file(file.string(), std::vector<uint8_t>(none.begin(), none.end())));
  CHECK(!load_api_keys(file.string()).ok());
  CHECK(!load_api_keys((dir / "missing").string()).ok());
  CHECK(is_loopback_host("127.0.0.1") && is_loopback_host("localhost") && is_loopback_host("::1"));
  CHECK(!is_loopback_host("0.0.0.0") && !is_loopback_host("192.168.1.2") && !is_loopback_host("localhost.evil.com"));
  std::printf("  API key loading (file, first line, >= 16 chars; multi-key file), loopback host classification\n");
}

void test_embeddings(const std::string& gen_model, const std::string& emb_model) {
  {
    Fixture f(gen_model, ServerOptions{});
    auto c = f.client();
    auto r = c.Post("/v1/embeddings", R"({"input":"hello"})", kJson);
    CHECK(r && r->status == 400);
    r = c.Post("/v1/embeddings", R"({})", kJson);
    CHECK(r && r->status == 400);
    r = c.Post("/v1/embeddings", R"({"input":""})", kJson);
    CHECK(r && r->status == 400);
    r = c.Post("/v1/embeddings", R"({"input":"hello","encoding_format":"base64"})", kJson);
    CHECK(r && r->status == 400);
    r = c.Post("/v1/embeddings", R"({"input":"hello","dimensions":16})", kJson);
    CHECK(r && r->status == 400);
  }
  {
    Fixture f(emb_model, ServerOptions{});
    auto c = f.client();
    auto r = c.Post("/v1/completions", kBody, kJson);
    CHECK(r && r->status == 400);
    r = c.Post("/v1/embeddings", R"({"input":"hello"})", kJson);
    CHECK(r && r->status == 200);
    CHECK(r->body.find(R"("object":"list")") != std::string::npos);
    CHECK(r->body.find(R"("object":"embedding")") != std::string::npos);
    CHECK(r->body.find(R"("prompt_tokens")") != std::string::npos);
    r = c.Post("/v1/embeddings", R"({"input":["hello","world"]})", kJson);
    CHECK(r && r->status == 200);
    CHECK(r->body.find(R"("index":0)") != std::string::npos);
    CHECK(r->body.find(R"("index":1)") != std::string::npos);
    auto er = f.engine->embed(std::vector<std::string>{"hello"});
    CHECK(er.ok() && er->embeddings.size() == 1 && er->embeddings[0].size() == 64);
    double sq = 0.0;
    for (float v : er->embeddings[0]) sq += static_cast<double>(v) * static_cast<double>(v);
    CHECK(std::abs(std::sqrt(sq) - 1.0) < 1e-4);
  }
  std::printf("  embeddings: /v1/embeddings string + batch list, L2 norm = 1, clean 400s on mismatch/invalid input\n");
}

void test_nomic_bert(const std::string& nomic_model) {
  Fixture f(nomic_model, ServerOptions{});
  // Verify WordPiece tokenization: [CLS], "▁hello", "▁bak", "e", "▁?", "▁world", [UNK], [SEP].
  auto ids = f.engine->model().tokenizer->encode("Hello bake? world unknownword", /*add_special=*/true);
  CHECK((ids == std::vector<TokenId>{2, 4, 6, 7, 8, 5, 1, 3}));
  // Full Unicode lowercasing: "Ωcole" -> "▁ωcole" (id 10). Uncased vocabularies also strip
  // accents, as llama.cpp does: "Ωcóle" gives the same token.
  auto uni = f.engine->model().tokenizer->encode("\xCE\xA9" "cole", /*add_special=*/true);
  CHECK((uni == std::vector<TokenId>{2, 10, 3}));
  uni = f.engine->model().tokenizer->encode("\xCE\xA9" "c\xC3\xB3" "le", /*add_special=*/true);
  CHECK((uni == std::vector<TokenId>{2, 10, 3}));
  auto c = f.client();
  auto r = c.Post("/v1/embeddings", R"({"input":["hello world","bake?"]})", kJson);
  CHECK(r && r->status == 200);
  CHECK(r->body.find(R"("index":0)") != std::string::npos);
  CHECK(r->body.find(R"("index":1)") != std::string::npos);
  auto er = f.engine->embed(std::vector<std::string>{"hello world"});
  CHECK(er.ok() && er->embeddings.size() == 1 && er->embeddings[0].size() == 128);
  double sq = 0.0;
  for (float v : er->embeddings[0]) sq += static_cast<double>(v) * static_cast<double>(v);
  CHECK(std::abs(std::sqrt(sq) - 1.0) < 1e-4);
  std::printf("  nomic-bert: BERT WordPiece tokenization, /v1/embeddings batch list, L2 norm = 1\n");
}

void test_bert_bge(const std::string& bge_model) {
  Fixture f(bge_model, ServerOptions{});
  // Without bos/eos keys, [CLS] (2) and seperator_token_id [SEP] (3) wrap the tokens.
  auto ids = f.engine->model().tokenizer->encode("Hello bake?", /*add_special=*/true);
  CHECK((ids == std::vector<TokenId>{2, 4, 6, 7, 8, 3}));
  auto c = f.client();
  auto r = c.Post("/v1/embeddings", R"({"input":["hello world","bake?"]})", kJson);
  CHECK(r && r->status == 200);
  CHECK(r->body.find(R"("index":0)") != std::string::npos);
  CHECK(r->body.find(R"("index":1)") != std::string::npos);
  auto er = f.engine->embed(std::vector<std::string>{"hello world"});
  CHECK(er.ok() && er->embeddings.size() == 1 && er->embeddings[0].size() == 128);
  double sq = 0.0;
  for (float v : er->embeddings[0]) sq += static_cast<double>(v) * static_cast<double>(v);
  CHECK(std::abs(std::sqrt(sq) - 1.0) < 1e-4);
  std::printf("  bert/bge: [CLS]/[SEP] fallback, learned pos_embd, GELU plain MLP, CLS pooling, L2 norm = 1\n");
}

// A position table shorter than context_length would be read past its end: the load fails.
void test_bert_position_table(const std::filesystem::path& dir) {
  const std::string path = (dir / "tiny-bge-positions.gguf").string();
  EngineOptions o;
  o.model_path = path;
  o.threads = 2;
  CHECK(test::write_file(path,
                         test::tiny_bert_bge_gguf(23, /*cross_encoder=*/false, /*pos_rows=*/127)));
  auto short_table = Engine::create(o);
  CHECK(!short_table.ok() && short_table.status().code() == StatusCode::kInvalidArgument);
  CHECK(short_table.status().message().find("127 rows, fewer than context_length 128") !=
        std::string::npos);
  // Spare rows are never read: the model still loads.
  CHECK(test::write_file(path,
                         test::tiny_bert_bge_gguf(23, /*cross_encoder=*/false, /*pos_rows=*/130)));
  auto long_table = Engine::create(o);
  CHECK(long_table.ok() && (*long_table)->embed(std::vector<std::string>{"hello world"}).ok());
  std::printf(
      "  bert/bge: position table shorter than context_length refused at load, longer accepted\n");
}

// A BERT cross-encoder reranker: /v1/rerank in the Jina and TEI forms, the llama.cpp pair
// layout, segment ids on the document, and clean 400s for the wrong kind of model.
void test_rerank(const std::string& rerank_model, const std::string& emb_model) {
  {
    Fixture f(rerank_model, ServerOptions{});
    const Tokenizer& tok = *f.engine->model().tokenizer;
    size_t second = 0;
    // [CLS] ▁hello [SEP] ▁world [SEP]: add_eos_token true, add_sep_token false.
    CHECK((tok.encode_pair("hello", "world", &second) == std::vector<TokenId>{2, 4, 3, 5, 3}));
    CHECK(second == 3);
    auto rr = f.engine->rerank("hello", std::vector<std::string>{"world", "bake?", "hello"});
    CHECK(rr.ok() && rr->scores.size() == 3 && rr->prompt_tokens == 5 + 7 + 5);
    auto c = f.client();
    auto r = c.Post("/v1/rerank", R"({"query":"hello","documents":["world","bake?","hello"]})", kJson);
    CHECK(r && r->status == 200);
    CHECK(r->body.find(R"("object":"list")") != std::string::npos);
    CHECK(r->body.find(R"("relevance_score")") != std::string::npos);
    CHECK(r->body.find(R"("prompt_tokens":17)") != std::string::npos);
    auto parsed = json::parse(r->body);
    CHECK(parsed.ok());
    const json::Array& res = parsed->find("results")->as_array();
    CHECK(res.size() == 3);
    for (size_t i = 1; i < res.size(); ++i) {
      CHECK(res[i - 1].find("relevance_score")->as_number() >= res[i].find("relevance_score")->as_number());
    }
    const auto top = static_cast<size_t>(res[0].find("index")->as_number());
    CHECK(std::abs(res[0].find("relevance_score")->as_number() - rr->scores[top]) < 1e-5);
    r = c.Post("/rerank", R"({"query":"hello","documents":["world","bake?"],"top_n":1})", kJson);
    CHECK(r && r->status == 200);
    parsed = json::parse(r->body);
    CHECK(parsed.ok() && parsed->find("results")->as_array().size() == 1);
    r = c.Post("/v1/rerank", R"({"query":"hello","texts":["world"],"return_text":true})", kJson);
    CHECK(r && r->status == 200);
    CHECK(r->body.find(R"("score")") != std::string::npos && r->body.find(R"("text":"world")") != std::string::npos);
    CHECK(r->body.front() == '[');
    r = c.Post("/v1/rerank", R"({"query":"hello","documents":[]})", kJson);
    CHECK(r && r->status == 400);
    r = c.Post("/v1/rerank", R"({"documents":["x"]})", kJson);
    CHECK(r && r->status == 400);
    r = c.Post("/v1/embeddings", R"({"input":"hello"})", kJson);
    CHECK(r && r->status == 400);
  }
  {
    Fixture f(emb_model, ServerOptions{});
    auto c = f.client();
    auto r = c.Post("/v1/rerank", R"({"query":"hello","documents":["world"]})", kJson);
    CHECK(r && r->status == 400);
  }
  std::printf("  rerank: /v1/rerank Jina + TEI forms, top_n, sorted scores, [CLS] q [SEP] d [SEP], 400s on misuse\n");
}

}  // namespace

std::string wav16k(size_t samples) {
  std::vector<uint8_t> b = {'R', 'I', 'F', 'F'};
  test::wput32(b, static_cast<uint32_t>(36 + samples * 2));
  for (char c : std::string("WAVEfmt ")) b.push_back(static_cast<uint8_t>(c));
  test::wput32(b, 16);
  test::wput16(b, 1);
  test::wput16(b, 1);
  test::wput32(b, 16000);
  test::wput32(b, 32000);
  test::wput16(b, 2);
  test::wput16(b, 16);
  for (char c : std::string("data")) b.push_back(static_cast<uint8_t>(c));
  test::wput32(b, static_cast<uint32_t>(samples * 2));
  for (size_t i = 0; i < samples; ++i) test::wput16(b, static_cast<uint16_t>(static_cast<int16_t>(3000.0 * std::sin(0.05 * static_cast<double>(i)))));
  return {b.begin(), b.end()};
}

void test_transcriptions(const std::string& model, const std::string& whisper_path) {
  const std::string audio = wav16k(16000);
  const httplib::UploadFormDataItems ok_form = {{"file", audio, "a.wav", "audio/wav"}, {"model", "whisper", "", ""}};
  {
    Fixture f(model, ServerOptions{});
    auto r = f.client().Post("/v1/audio/transcriptions", ok_form);
    CHECK(r && r->status == 404);  // no --whisper model
  }
  auto wm = audio::WhisperModel::load(whisper_path, 2);
  CHECK(wm.ok());
  ServerOptions so;
  so.transcriber = wm->get();
  so.transcriber_id = "tiny-whisper";
  Fixture f(model, so);
  auto c = f.client();
  auto r = c.Post("/v1/audio/transcriptions", ok_form);
  CHECK(r && r->status == 200);
  auto body = json::parse(r->body);
  CHECK(body.ok() && body->find("text") != nullptr && body->find("text")->is_string());
  CHECK(body->find("segments") == nullptr);
  httplib::UploadFormDataItems form = ok_form;
  form.push_back({"response_format", "verbose_json", "", ""});
  r = c.Post("/v1/audio/transcriptions", form);
  CHECK(r && r->status == 200);
  body = json::parse(r->body);
  CHECK(body.ok() && body->find("segments") != nullptr && body->find("language") != nullptr && body->find("duration") != nullptr);
  CHECK(std::abs(body->find("duration")->as_number() - 1.0) < 1e-9);
  CHECK(body->find("words") == nullptr);
  for (const json::Value& sg : body->find("segments")->as_array()) {
    CHECK(sg.find("id") != nullptr && sg.find("start") != nullptr && sg.find("end") != nullptr && sg.find("text") != nullptr);
    CHECK(sg.find("start")->as_number() <= sg.find("end")->as_number() && sg.find("end")->as_number() <= 1.0 + 1e-9);
  }
  form.push_back({"timestamp_granularities[]", "segment", "", ""});
  r = c.Post("/v1/audio/transcriptions", form);
  CHECK(r && r->status == 200);
  form.push_back({"timestamp_granularities[]", "word", "", ""});
  r = c.Post("/v1/audio/transcriptions", form);
  CHECK(r && r->status == 400 && r->body.find("word timestamps") != std::string::npos);  // Whisper: no word times
  form = ok_form;
  form.push_back({"response_format", "srt", "", ""});
  r = c.Post("/v1/audio/transcriptions", form);
  CHECK(r && r->status == 200 && r->get_header_value("Content-Type").starts_with("text/plain"));
  form = ok_form;
  form.push_back({"response_format", "vtt", "", ""});
  r = c.Post("/v1/audio/transcriptions", form);
  CHECK(r && r->status == 200 && r->body.starts_with("WEBVTT") && r->get_header_value("Content-Type").starts_with("text/vtt"));
  form = ok_form;
  form.push_back({"timestamp_granularities[]", "segment", "", ""});
  r = c.Post("/v1/audio/transcriptions", form);
  CHECK(r && r->status == 400);  // granularities need verbose_json
  form = ok_form;
  form.push_back({"response_format", "text", "", ""});
  r = c.Post("/v1/audio/translations", form);
  CHECK(r && r->status == 200 && r->get_header_value("Content-Type").starts_with("text/plain"));
  // Clean 400s: no file, not a WAV, unsupported options.
  r = c.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"model", "whisper", "", ""}});
  CHECK(r && r->status == 400);
  r = c.Post("/v1/audio/transcriptions", httplib::UploadFormDataItems{{"file", "not audio", "a.mp3", "audio/mpeg"}});
  CHECK(r && r->status == 400);
  for (const auto& [k, v] : {std::pair<const char*, const char*>{"response_format", "mp3"}, {"prompt", "hi"}, {"temperature", "0.4"},
                             {"language", "de"}}) {
    form = ok_form;
    form.push_back({k, v, "", ""});
    r = c.Post("/v1/audio/transcriptions", form);
    CHECK(r && r->status == 400);
  }
  r = c.Post("/v1/audio/transcriptions", R"({"file":"x"})", kJson);  // JSON is not accepted here
  CHECK(r && r->status == 415);
  r = c.Get("/v1/models");
  CHECK(r && r->status == 200 && r->body.find("tiny-whisper") != std::string::npos);
  {
    // Word times: a tiny Parakeet TDT model.
    test::TinyParakeet tp;
    const auto dir = std::filesystem::temp_directory_path() / "dynalm_server_tiny_parakeet";
    CHECK(tp.write(dir));
    auto pm = audio::ParakeetModel::load(dir.string(), 2);
    CHECK(pm.ok());
    if (pm.ok()) {
      ServerOptions ps;
      ps.transcriber = pm->get();
      ps.transcriber_id = "tiny-parakeet";
      Fixture pf(model, ps);
      httplib::UploadFormDataItems wf = ok_form;
      wf.push_back({"response_format", "verbose_json", "", ""});
      wf.push_back({"timestamp_granularities[]", "word", "", ""});
      wf.push_back({"timestamp_granularities[]", "segment", "", ""});
      auto pr = pf.client().Post("/v1/audio/transcriptions", wf);
      CHECK(pr && pr->status == 200);
      auto pb = json::parse(pr ? pr->body : "");
      CHECK(pb.ok() && pb->find("words") != nullptr && pb->find("words")->is_array() && pb->find("segments") != nullptr);
      if (pb.ok() && pb->find("words") != nullptr) {
        for (const json::Value& w : pb->find("words")->as_array()) {
          CHECK(w.find("word") != nullptr && w.find("start") != nullptr && w.find("end") != nullptr);
        }
      }
    }
    std::filesystem::remove_all(dir);
  }
  std::printf("  transcriptions: multipart WAV, json / verbose_json / text / srt / vtt, word times (Parakeet), 404 without a model, clean 400s and 415\n");
}

// A text-to-speech stand-in: 0.1 s of a 440 Hz tone per input character,
// at 24 kHz; "fail" in the input is an invalid argument.
class ToneSpeech final : public audio::TextToSpeech {
 public:
  Result<audio::SpeechAudio> synthesize(std::string_view input, const audio::SpeechOptions& opts) override {
    if (input.find("fail") != std::string_view::npos) return InvalidArgument("cannot say that");
    if (!opts.voice.empty() && opts.voice != "tone") return InvalidArgument("no voice named " + opts.voice);
    last = opts;
    audio::SpeechAudio a;
    a.sample_rate = 24000;
    a.pcm.resize(input.size() * 2400);
    for (size_t i = 0; i < a.pcm.size(); ++i) a.pcm[i] = 0.25f * static_cast<float>(std::sin(2 * 3.14159265 * 440 * static_cast<double>(i) / 24000));
    return a;
  }
  std::string_view family() const override { return "tone"; }
  std::vector<std::string> voices() const override { return {"tone"}; }
  int sample_rate() const override { return 24000; }
  int64_t weight_bytes() const override { return 0; }
  audio::SpeechOptions last;
};

void test_speech(const std::string& model) {
  const std::string ok = R"({"model":"tts","input":"hi","voice":"tone"})";
  {
    Fixture f(model, ServerOptions{});
    auto r = f.client().Post("/v1/audio/speech", ok, kJson);
    CHECK(r && r->status == 404);  // no --tts model
  }
  ToneSpeech tone;
  ServerOptions so;
  so.speaker = &tone;
  so.speaker_id = "tone-tts";
  Fixture f(model, so);
  auto c = f.client();
  auto r = c.Post("/v1/audio/speech", ok, kJson);
  CHECK(r && r->status == 200 && r->get_header_value("Content-Type") == "audio/wav");
  CHECK(r && r->body.size() == 44 + 2 * 4800 && r->body.compare(0, 4, "RIFF") == 0 && r->body.compare(8, 4, "WAVE") == 0);
  r = c.Post("/v1/audio/speech", R"({"input":"abc","response_format":"pcm","speed":1.5,"phonemes":true})", kJson);
  CHECK(r && r->status == 200 && r->get_header_value("Content-Type") == "audio/pcm" && r->body.size() == 2 * 7200);
  CHECK(std::abs(tone.last.speed - 1.5f) < 1e-6f && tone.last.phonemes);
  // Clean 400s: missing or empty input, unsupported formats, wrong types, model errors.
  for (const char* body : {R"({"voice":"tone"})", R"({"input":""})", R"({"input":"hi","response_format":"mp3"})",
                           R"({"input":"hi","speed":"fast"})", R"({"input":"hi","phonemes":1})", R"({"input":"fail"})",
                           R"({"input":"hi","voice":"alloy"})", R"({"input":"hi","stream_format":"sse"})", "[1]"}) {
    r = c.Post("/v1/audio/speech", body, kJson);
    CHECK(r && r->status == 400);
  }
  r = c.Post("/v1/audio/speech", std::string(4097, 'a'), kJson);
  CHECK(r && r->status == 400);
  r = c.Get("/v1/models");
  CHECK(r && r->status == 200 && r->body.find("tone-tts") != std::string::npos);
  std::printf("  speech: wav and pcm, options passed through, 404 without a model, clean 400s\n");
}

int main() {
  const auto dir = std::filesystem::temp_directory_path() / ("dynalm-srv-" + test::unique_suffix());
  std::filesystem::create_directories(dir);
  const std::string model = (dir / "tiny.gguf").string();
  const std::string emb_model = (dir / "tiny-emb.gguf").string();
  const std::string nomic_model = (dir / "tiny-nomic.gguf").string();
  const std::string bge_model = (dir / "tiny-bge.gguf").string();
  const std::string rerank_model = (dir / "tiny-rerank.gguf").string();
  CHECK(test::write_file(model, test::tiny_model_gguf()));
  CHECK(test::write_file(emb_model, test::tiny_gemma_embedding_gguf()));
  CHECK(test::write_file(nomic_model, test::tiny_nomic_bert_gguf()));
  CHECK(test::write_file(bge_model, test::tiny_bert_bge_gguf()));
  CHECK(test::write_file(rerank_model, test::tiny_bert_bge_gguf(29, /*cross_encoder=*/true)));
  test_open_server(model);
  test_api_key(model);
  test_metrics_disabled(model);
  {
    test::TinyModelSpec spec;
    spec.think_tokens = true;
    spec.chat_template = "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}";
    const std::string q4chat = (dir / "tiny-qwen4-chat.gguf").string();
    CHECK(test::write_file(q4chat, test::tiny_model_gguf(spec)));
    test_reasoning_content(q4chat);
  }
  test_key_loading(dir);
  test_embeddings(model, emb_model);
  test_nomic_bert(nomic_model);
  test_bert_bge(bge_model);
  test_bert_position_table(dir);
  test_rerank(rerank_model, bge_model);
  {
    test::TinyWhisper tw;
    const std::string wpath = (dir / "tiny-whisper.bin").string();
    const std::vector<uint8_t> wb = test::tiny_whisper(tw);
    CHECK(test::write_file(wpath, wb));
    test_transcriptions(model, wpath);
    test_speech(model);
  }
  std::filesystem::remove_all(dir);
  std::printf("all server tests passed (%d checks)\n", g_checks);
  return 0;
}
