#include "server/server.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <thread>

// cpp-httplib (pinned single header, fetched by CMake). Kept private to this TU.
#include "httplib.h"

#include "api/json.h"
#include "api/openai.h"
#include "audio/wav.h"
#include "audio/speech_model.h"
#include "audio/tts_model.h"
#include "dynacore/base/timer.h"
#include "dynacore/cpu/cpu_device.h"
#include "dynacore/hardware/cpu_info.h"
#include "dynacore/hardware/process_stats.h"
#include "dynacore/kernel/kernel_plan.h"
#include "common/version.h"
#include "logging/log.h"
#include "metrics/metrics.h"
#include "registry/model_registry.h"
#include "runtime/reasoning.h"
#include "server/studio_files.h"
#include "common/core.h"

namespace dynalm {
namespace {

int64_t unix_now() {
  return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string random_id(const char* prefix) {
  static std::atomic<uint64_t> counter{0};
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%s-%llx%04llx", prefix, static_cast<unsigned long long>(now_ns() & 0xffffffffffull),
                static_cast<unsigned long long>(counter.fetch_add(1) & 0xffff));
  return buf;
}

std::string_view error_type(int status) {
  switch (status) {
    case 400:
    case 403:
    case 404:
    case 415: return "invalid_request_error";
    case 401: return "authentication_error";
    case 503: return "overloaded_error";
    case 504: return "timeout_error";
    default: return "server_error";
  }
}

void send_error(httplib::Response& res, int status, std::string_view message) {
  res.status = status;
  res.set_content(api::error_json(message, error_type(status)), "application/json");
}

// The Studio's file for a GET path ("/studio" is its page); nullptr otherwise.
const studio::File* studio_file(std::string_view path) {
  if (path == "/studio" || path == "/studio/") path = "/studio/index.html";
  if (!path.starts_with("/studio/")) return nullptr;
  path.remove_prefix(8);
  for (size_t i = 0; i < studio::kFileCount; ++i) {
    if (path == studio::kFiles[i].name) return &studio::kFiles[i];
  }
  return nullptr;
}

bool is_loopback(const std::string& addr) {
  return addr == "127.0.0.1" || addr == "::1" || addr == "::ffff:127.0.0.1" || addr.starts_with("127.");
}

// Constant-time string comparison (the length is not secret).
bool equal_ct(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  unsigned char diff = 0;
  for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  return diff == 0;
}

// Host header without its port ("[::1]:8000" -> "::1", "localhost:8000" -> "localhost").
std::string_view host_name(std::string_view h) {
  if (h.starts_with("[")) {
    const size_t e = h.find(']');
    return e == std::string_view::npos ? h : h.substr(1, e - 1);
  }
  const size_t c = h.rfind(':');
  return c == std::string_view::npos ? h : h.substr(0, c);
}

// Message for an error raised while generating: request errors keep their
// text, internal ones are reported by category (details are logged).
std::string client_message(const Status& st) {
  switch (st.code()) {
    case StatusCode::kInvalidArgument: return st.message();
    case StatusCode::kDeadlineExceeded: return "request deadline exceeded";
    case StatusCode::kResourceExhausted: return "server overloaded";
    case StatusCode::kCancelled: return "request cancelled";
    case StatusCode::kUnsupported: return "the request uses a feature this model or device does not support";
    default: return "internal error";
  }
}

}  // namespace

Result<std::string> load_api_key(const std::string& file) {
  std::string key;
  if (!file.empty()) {
    std::FILE* f = std::fopen(file.c_str(), "rb");
    if (f == nullptr) return NotFound("cannot read the API key file");
    char buf[512];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    key.assign(buf, n);
    if (const size_t eol = key.find_first_of("\r\n"); eol != std::string::npos) key.resize(eol);
  } else if (const char* env = std::getenv("DYNALM_API_KEY"); env != nullptr) {
    key = env;
  }
  while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.pop_back();
  if (!key.empty() && key.size() < 16) return InvalidArgument("the API key must be at least 16 characters");
  return key;
}

Result<std::vector<std::string>> load_api_keys(const std::string& file) {
  constexpr size_t kMaxBytes = 1 << 20;
  std::FILE* f = std::fopen(file.c_str(), "rb");
  if (f == nullptr) return NotFound("cannot read the API keys file");
  std::string text(kMaxBytes + 1, '\0');
  text.resize(std::fread(text.data(), 1, text.size(), f));
  std::fclose(f);
  if (text.size() > kMaxBytes) return InvalidArgument("the API keys file is larger than 1 MiB");
  std::vector<std::string> keys;
  size_t line = 0;
  for (size_t pos = 0; pos < text.size();) {
    size_t eol = text.find('\n', pos);
    if (eol == std::string::npos) eol = text.size();
    std::string_view k(text.data() + pos, eol - pos);
    pos = eol + 1;
    ++line;
    while (!k.empty() && (k.back() == '\r' || k.back() == ' ' || k.back() == '\t')) k.remove_suffix(1);
    while (!k.empty() && (k.front() == ' ' || k.front() == '\t')) k.remove_prefix(1);
    if (k.empty() || k.front() == '#') continue;
    if (k.size() < 16) {
      return InvalidArgument("the API keys file: the key on line " + std::to_string(line) +
                             " is shorter than 16 characters");
    }
    keys.emplace_back(k);
  }
  if (keys.empty()) return InvalidArgument("the API keys file has no keys");
  return keys;
}

bool is_loopback_host(std::string_view host) {
  return host == "localhost" || host == "::1" || host == "::ffff:127.0.0.1" || host.starts_with("127.");
}

int http_status_for(StatusCode code) {
  switch (code) {
    case StatusCode::kInvalidArgument:
    case StatusCode::kUnsupported: return 400;
    case StatusCode::kResourceExhausted:
    case StatusCode::kCancelled: return 503;
    case StatusCode::kDeadlineExceeded: return 504;
    default: return 500;
  }
}

Status request_server_shutdown(const std::string& host, int port, const std::string& api_key) {
  httplib::Client cli(host, port);
  cli.set_connection_timeout(5, 0);
  cli.set_read_timeout(10, 0);
  if (!api_key.empty()) cli.set_bearer_token_auth(api_key);
  auto res = cli.Post("/admin/shutdown", "{}", "application/json");
  if (!res) return IoError("no server at " + host + ":" + std::to_string(port) + " (" + httplib::to_string(res.error()) + ")");
  if (res->status != 202) {
    return InvalidArgument("server refused shutdown (HTTP " + std::to_string(res->status) + "): " + res->body);
  }
  return Status::Ok();
}

struct Server::Impl {
  Engine& engine;
  ServerOptions opts;
  httplib::Server http;
  std::thread listener;
  int bound_port = 0;
  int64_t created = unix_now();
  std::atomic<bool> draining{false};
  std::atomic<int> active{0};

  // Metrics.
  metrics::Counter requests_total, requests_failed, requests_cancelled, requests_rejected;
  metrics::Histogram ttft_ms{metrics::latency_buckets_ms()};
  metrics::Histogram itl_ms{metrics::latency_buckets_ms()};
  metrics::Histogram tpot_ms{metrics::latency_buckets_ms()};
  metrics::Histogram e2e_ms{metrics::latency_buckets_ms()};
  metrics::Counter prompt_tokens, completion_tokens;

  Impl(Engine& e, ServerOptions o) : engine(e), opts(std::move(o)) {}

  // One admitted completion request. Its destructor runs when the response
  // (and any streaming provider holding it) is released, whatever path the
  // request took — so the admission slot and the engine request are never
  // leaked, even if the client vanished before the provider ever ran.
  struct Inflight {
    Impl& srv;
    std::shared_ptr<RequestStream> stream;
    int64_t t0 = now_ns();
    int64_t first_ns = 0;
    bool finished = false;

    Inflight(Impl& s, std::shared_ptr<RequestStream> st) : srv(s), stream(std::move(st)) {}
    ~Inflight() {
      if (!finished) {
        stream->cancel();  // frees its KV on the next scheduler step
        srv.requests_cancelled.inc();
      }
      srv.active.fetch_sub(1);
    }
    void on_token(int64_t now) {
      if (first_ns == 0) {
        first_ns = now;
        srv.ttft_ms.observe(static_cast<double>(now - t0) * 1e-6);
      }
    }
    void finish(const StreamEvent& last) {
      finished = true;
      const int64_t now = now_ns();
      srv.e2e_ms.observe(static_cast<double>(now - t0) * 1e-6);
      if (first_ns != 0 && last.completion_tokens > 1) {
        srv.tpot_ms.observe(static_cast<double>(now - first_ns) * 1e-6 / (last.completion_tokens - 1));
      }
      srv.prompt_tokens.inc(static_cast<uint64_t>(last.prompt_tokens));
      srv.completion_tokens.inc(static_cast<uint64_t>(last.completion_tokens));
      if (last.finish == StreamFinish::kError) srv.requests_failed.inc();
      if (last.finish == StreamFinish::kCancelled) srv.requests_cancelled.inc();
    }
  };

  void setup();
  void completions(const httplib::Request& req, httplib::Response& res, bool chat);
  void embeddings(const httplib::Request& req, httplib::Response& res);
  void rerank(const httplib::Request& req, httplib::Response& res);
  void transcriptions(const httplib::Request& req, httplib::Response& res, bool translate);
  void speech(const httplib::Request& req, httplib::Response& res);
  std::string render_metrics() const;
  std::string status_json() const;
  std::string models_json() const;
};

void Server::Impl::setup() {
  const int workers = opts.http_threads > 0 ? opts.http_threads : opts.max_active + 8;
  http.new_task_queue = [workers] { return new httplib::ThreadPool(static_cast<size_t>(workers)); };
  // Audio uploads: up to 25 MB, as OpenAI's API.
  http.set_payload_max_length(opts.transcriber != nullptr ? std::max<size_t>(opts.max_body_bytes, 25u << 20)
                                                          : opts.max_body_bytes);
  http.set_read_timeout(30, 0);
  http.set_write_timeout(30, 0);

  // Access control before routing (docs/security.md).
  const bool loopback_bind = is_loopback_host(opts.host);
  http.set_pre_routing_handler([this, loopback_bind](const httplib::Request& req, httplib::Response& res) {
    using R = httplib::Server::HandlerResponse;
    if (loopback_bind && !is_loopback_host(host_name(req.get_header_value("Host")))) {
      send_error(res, 403, "host not allowed");  // DNS rebinding: a remote name resolved to loopback
      return R::Handled;
    }
    // Open without a key: liveness, and the Studio's own files (no data; the page asks for the key).
    const bool open_path =
        req.method == "GET" && (req.path == "/health" || (opts.enable_studio && studio_file(req.path) != nullptr));
    if (!opts.api_keys.empty() && !open_path) {
      const std::string auth = req.get_header_value("Authorization");
      constexpr std::string_view kBearer = "Bearer ";
      // Every key is compared (no early exit), so timing does not reveal which one matched.
      bool match = false;
      if (auth.starts_with(kBearer)) {
        for (const std::string& k : opts.api_keys) match |= equal_ct(std::string_view(auth).substr(kBearer.size()), k);
      }
      if (!match) {
        res.set_header("WWW-Authenticate", "Bearer");
        send_error(res, 401, "missing or invalid API key");
        return R::Handled;
      }
    }
    const bool audio_path = req.path == "/v1/audio/transcriptions" || req.path == "/v1/audio/translations";
    if (req.method == "POST" && audio_path && !req.get_header_value("Content-Type").starts_with("multipart/form-data")) {
      send_error(res, 415, "Content-Type must be multipart/form-data");
      return R::Handled;
    }
    if (req.method == "POST" && !audio_path && !req.get_header_value("Content-Type").starts_with("application/json")) {
      send_error(res, 415, "Content-Type must be application/json");
      return R::Handled;
    }
    return R::Unhandled;
  });

  http.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
    if (draining.load()) {
      res.status = 503;
      res.set_content(R"({"status":"draining"})", "application/json");
      return;
    }
    res.set_content(R"({"status":"ok"})", "application/json");
  });
  http.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
    if (opts.transcriber == nullptr && opts.speaker == nullptr) {
      return res.set_content(api::models_json(opts.model_id, created), "application/json");
    }
    auto list = json::parse(api::models_json(opts.model_id, created));
    for (const std::string* id : {opts.transcriber != nullptr ? &opts.transcriber_id : nullptr,
                                  opts.speaker != nullptr ? &opts.speaker_id : nullptr}) {
      if (id == nullptr) continue;
      json::Object m;
      m["id"] = *id;
      m["object"] = "model";
      m["created"] = created;
      m["owned_by"] = "dynalm";
      list->as_object()["data"].as_array().emplace_back(std::move(m));
    }
    res.set_content(json::dump(*list), "application/json");
  });
  if (opts.enable_metrics) {
    http.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
      res.set_content(render_metrics(), "text/plain; version=0.0.4");
    });
  }
  if (opts.enable_studio) {
    http.Get("/v1/status", [this](const httplib::Request&, httplib::Response& res) {
      res.set_header("Cache-Control", "no-store");
      res.set_content(status_json(), "application/json");
    });
    http.Get("/v1/studio/models", [this](const httplib::Request&, httplib::Response& res) {
      res.set_header("Cache-Control", "no-store");
      res.set_content(models_json(), "application/json");
    });
    http.Get(R"(/studio(/[A-Za-z0-9._-]*)?)", [](const httplib::Request& req, httplib::Response& res) {
      const studio::File* f = studio_file(req.path);
      if (f == nullptr) return send_error(res, 404, "not found");
      // Same-origin only: the page loads nothing from elsewhere and cannot be framed.
      res.set_header("Content-Security-Policy",
                     "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
                     "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'");
      res.set_header("X-Content-Type-Options", "nosniff");
      res.set_header("Referrer-Policy", "no-referrer");
      res.set_header("Cache-Control", "no-cache");
      res.set_content(reinterpret_cast<const char*>(f->data), f->size, f->content_type);
    });
  }
  http.Post("/v1/chat/completions",
            [this](const httplib::Request& req, httplib::Response& res) { completions(req, res, true); });
  http.Post("/v1/completions",
            [this](const httplib::Request& req, httplib::Response& res) { completions(req, res, false); });
  http.Post("/v1/embeddings",
            [this](const httplib::Request& req, httplib::Response& res) { embeddings(req, res); });
  http.Post("/v1/audio/transcriptions",
            [this](const httplib::Request& req, httplib::Response& res) { transcriptions(req, res, false); });
  http.Post("/v1/audio/translations",
            [this](const httplib::Request& req, httplib::Response& res) { transcriptions(req, res, true); });
  http.Post("/v1/audio/speech", [this](const httplib::Request& req, httplib::Response& res) { speech(req, res); });
  // The paths llama.cpp's server answers rerank requests on.
  for (const char* path : {"/v1/rerank", "/rerank", "/v1/reranking", "/reranking"}) {
    http.Post(path, [this](const httplib::Request& req, httplib::Response& res) { rerank(req, res); });
  }
  http.Post("/admin/shutdown", [this](const httplib::Request& req, httplib::Response& res) {
    if (!opts.enable_admin) return send_error(res, 404, "not found");
    if (!is_loopback(req.remote_addr)) return send_error(res, 403, "admin endpoints are loopback-only");
    LOG_INFO("shutdown requested via /admin/shutdown");
    draining.store(true);
    if (opts.on_shutdown_request) opts.on_shutdown_request();
    res.status = 202;
    res.set_content(R"({"status":"draining"})", "application/json");
  });
  http.set_error_handler([](const httplib::Request&, httplib::Response& res) {
    if (res.body.empty()) {
      res.set_content(api::error_json(res.status == 404 ? "not found" : "request error", "invalid_request_error"),
                      "application/json");
    }
  });
  http.set_exception_handler([](const httplib::Request&, httplib::Response& res, std::exception_ptr) {
    send_error(res, 500, "internal server error");
  });
}

void Server::Impl::completions(const httplib::Request& req, httplib::Response& res, bool chat) {
  requests_total.inc();
  if (draining.load()) {
    requests_rejected.inc();
    res.set_header("Retry-After", "5");
    return send_error(res, 503, "server is shutting down");
  }
  if (active.fetch_add(1) >= opts.max_active) {
    active.fetch_sub(1);
    requests_rejected.inc();
    res.set_header("Retry-After", "1");
    return send_error(res, 503, "server overloaded: too many concurrent requests");
  }
  bool admitted = false;  // until an Inflight owns the slot
  struct SlotGuard {
    std::atomic<int>& a;
    bool& owned;
    ~SlotGuard() {
      if (!owned) a.fetch_sub(1);
    }
  } guard{active, admitted};

  auto body = json::parse(req.body);
  if (!body.ok()) {
    requests_failed.inc();
    return send_error(res, 400, body.status().message());
  }
  auto parsed = chat ? api::parse_chat_request(*body, opts.default_max_tokens, opts.default_temperature)
                     : api::parse_completion_request(*body, opts.default_max_tokens, opts.default_temperature);
  if (!parsed.ok()) {
    requests_failed.inc();
    return send_error(res, 400, parsed.status().message());
  }
  api::CompletionRequest r = std::move(*parsed);
  if (r.params.timeout_ms <= 0) r.params.timeout_ms = opts.request_timeout_ms;

  auto stream = chat ? engine.generate_chat(r.messages, r.params)
                     : engine.generate_text(r.prompt, /*parse_special=*/false, r.params);
  if (!stream.ok()) {
    requests_failed.inc();
    if (stream.status().code() != StatusCode::kInvalidArgument) LOG_WARN("request failed: {}", stream.status().to_string());
    return send_error(res, http_status_for(stream.status().code()), client_message(stream.status()));
  }
  auto inflight = std::make_shared<Inflight>(*this, std::move(*stream));
  admitted = true;
  const std::string id = random_id(chat ? "chatcmpl" : "cmpl");
  const std::string model = r.model.empty() ? opts.model_id : r.model;
  const int64_t created_at = unix_now();

  if (!r.stream) {
    std::string text;
    StreamEvent ev;
    // Bounded wait: the request's own timeout ends it; this only guards
    // against a wedged engine.
    while (inflight->stream->next(ev, std::chrono::milliseconds(600000))) {
      if (!ev.text.empty()) inflight->on_token(now_ns());
      text += ev.text;
      if (ev.done) break;
    }
    if (!ev.done) return send_error(res, 504, "generation timed out");
    inflight->finish(ev);
    if (ev.finish == StreamFinish::kError) {
      LOG_WARN("request failed while generating: {}", ev.error.to_string());
      return send_error(res, http_status_for(ev.error.code()), client_message(ev.error));
    }
    if (ev.finish == StreamFinish::kCancelled) return send_error(res, 503, "request cancelled");
    const api::Usage usage{ev.prompt_tokens, ev.completion_tokens};
    if (!chat) {
      res.set_content(api::text_completion_json(id, model, created_at, text, ev.finish, usage), "application/json");
      return;
    }
    std::string reasoning;
    if (r.split_reasoning) {
      ReasoningSplitter split;
      ReasoningSplitter::Delta a = split.feed(text), b = split.finish();
      reasoning = std::move(a.reasoning) + b.reasoning;
      text = std::move(a.content) + b.content;
    }
    res.set_content(api::chat_completion_json(id, model, created_at, text, ev.finish, usage, reasoning),
                    "application/json");
    return;
  }

  // Streaming: Server-Sent Events, one chunk per text delta.
  res.set_header("Cache-Control", "no-cache");
  res.set_header("X-Accel-Buffering", "no");
  res.set_chunked_content_provider(
      "text/event-stream",
      [this, inflight, id, model, created_at, chat, usage_wanted = r.stream_usage,
       split = r.split_reasoning ? std::make_shared<ReasoningSplitter>() : nullptr](size_t, httplib::DataSink& sink) {
        auto send = [&sink](const std::string& payload) {
          const std::string frame = "data: " + payload + "\n\n";
          return sink.write(frame.data(), frame.size());
        };
        RequestStream& s = *inflight->stream;
        bool first = true;
        int64_t last_ns = 0;
        StreamEvent ev;
        for (;;) {
          if (!s.next(ev, std::chrono::milliseconds(200))) {
            if (!sink.is_writable()) return false;  // client went away; ~Inflight cancels
            continue;
          }
          if (!ev.text.empty() || (first && chat)) {
            const int64_t now = now_ns();
            if (!ev.text.empty()) {
              if (inflight->first_ns != 0) itl_ms.observe(static_cast<double>(now - last_ns) * 1e-6);
              inflight->on_token(now);
              last_ns = now;
            }
            // Chat: the thinking goes out as reasoning_content (held back while it may be a tag).
            ReasoningSplitter::Delta d;
            if (chat && split) {
              d = split->feed(ev.text);
              if (ev.done) {
                ReasoningSplitter::Delta rest = split->finish();
                d.reasoning += rest.reasoning;
                d.content += rest.content;
              }
            } else {
              d.content = ev.text;
            }
            if (!chat) {
              if (!send(api::text_chunk_json(id, model, created_at, d.content, StreamFinish::kNone))) return false;
            } else if (first || !d.content.empty() || !d.reasoning.empty()) {
              if (!send(api::chat_chunk_json(id, model, created_at, d.content, first, StreamFinish::kNone, d.reasoning))) {
                return false;  // client disconnected; ~Inflight cancels, KV freed
              }
              first = false;
            }
          } else if (ev.done && chat && split) {
            ReasoningSplitter::Delta rest = split->finish();
            if ((!rest.content.empty() || !rest.reasoning.empty()) &&
                !send(api::chat_chunk_json(id, model, created_at, rest.content, false, StreamFinish::kNone, rest.reasoning))) {
              return false;
            }
          }
          if (ev.done) break;
        }
        inflight->finish(ev);
        if (ev.finish == StreamFinish::kError || ev.finish == StreamFinish::kCancelled) {
          const int status = ev.finish == StreamFinish::kError ? http_status_for(ev.error.code()) : 503;
          if (ev.finish == StreamFinish::kError) LOG_WARN("request failed while streaming: {}", ev.error.to_string());
          send(api::error_json(ev.finish == StreamFinish::kError ? client_message(ev.error) : "request cancelled",
                               error_type(status)));
        } else {
          send(chat ? api::chat_chunk_json(id, model, created_at, "", false, ev.finish)
                    : api::text_chunk_json(id, model, created_at, "", ev.finish));
          if (usage_wanted) {
            send(api::usage_chunk_json(id, model, created_at, chat, {ev.prompt_tokens, ev.completion_tokens}));
          }
        }
        send("[DONE]");
        sink.done();
        return true;
      });
}

void Server::Impl::embeddings(const httplib::Request& req, httplib::Response& res) {
  requests_total.inc();
  if (draining.load()) {
    requests_rejected.inc();
    res.set_header("Retry-After", "5");
    return send_error(res, 503, "server is shutting down");
  }
  if (active.fetch_add(1) >= opts.max_active) {
    active.fetch_sub(1);
    requests_rejected.inc();
    res.set_header("Retry-After", "1");
    return send_error(res, 503, "server overloaded: too many concurrent requests");
  }
  struct SlotGuard {
    std::atomic<int>& a;
    ~SlotGuard() { a.fetch_sub(1); }
  } guard{active};
  auto body = json::parse(req.body);
  if (!body.ok()) {
    requests_failed.inc();
    return send_error(res, 400, body.status().message());
  }
  auto parsed = api::parse_embedding_request(*body);
  if (!parsed.ok()) {
    requests_failed.inc();
    return send_error(res, 400, parsed.status().message());
  }
  const int64_t t0 = now_ns();
  auto out = engine.embed(parsed->inputs);
  if (!out.ok()) {
    requests_failed.inc();
    if (out.status().code() != StatusCode::kInvalidArgument && out.status().code() != StatusCode::kUnsupported) {
      LOG_WARN("embedding request failed: {}", out.status().to_string());
    }
    return send_error(res, http_status_for(out.status().code()), client_message(out.status()));
  }
  e2e_ms.observe(static_cast<double>(now_ns() - t0) * 1e-6);
  prompt_tokens.inc(static_cast<uint64_t>(out->prompt_tokens));
  const std::string model = parsed->model.empty() ? opts.model_id : parsed->model;
  res.set_content(api::embedding_json(model, out->embeddings, out->prompt_tokens), "application/json");
}

void Server::Impl::rerank(const httplib::Request& req, httplib::Response& res) {
  requests_total.inc();
  if (draining.load()) {
    requests_rejected.inc();
    res.set_header("Retry-After", "5");
    return send_error(res, 503, "server is shutting down");
  }
  if (active.fetch_add(1) >= opts.max_active) {
    active.fetch_sub(1);
    requests_rejected.inc();
    res.set_header("Retry-After", "1");
    return send_error(res, 503, "server overloaded: too many concurrent requests");
  }
  struct SlotGuard {
    std::atomic<int>& a;
    ~SlotGuard() { a.fetch_sub(1); }
  } guard{active};
  auto body = json::parse(req.body);
  if (!body.ok()) {
    requests_failed.inc();
    return send_error(res, 400, body.status().message());
  }
  auto parsed = api::parse_rerank_request(*body);
  if (!parsed.ok()) {
    requests_failed.inc();
    return send_error(res, 400, parsed.status().message());
  }
  const int64_t t0 = now_ns();
  auto out = engine.rerank(parsed->query, parsed->documents);
  if (!out.ok()) {
    requests_failed.inc();
    if (out.status().code() != StatusCode::kInvalidArgument && out.status().code() != StatusCode::kUnsupported) {
      LOG_WARN("rerank request failed: {}", out.status().to_string());
    }
    return send_error(res, http_status_for(out.status().code()), client_message(out.status()));
  }
  e2e_ms.observe(static_cast<double>(now_ns() - t0) * 1e-6);
  prompt_tokens.inc(static_cast<uint64_t>(out->prompt_tokens));
  const std::string model = parsed->model.empty() ? opts.model_id : parsed->model;
  res.set_content(api::rerank_json(*parsed, model, out->scores, out->prompt_tokens), "application/json");
}

// OpenAI's audio API: multipart fields file (WAV), model, language, prompt,
// response_format (json, text, verbose_json, srt, vtt), timestamp_granularities[]
// (segment, word; with verbose_json), temperature (only 0).
void Server::Impl::transcriptions(const httplib::Request& req, httplib::Response& res, bool translate) {
  if (opts.transcriber == nullptr) {
    return send_error(res, 404, "no speech-to-text model loaded (start the server with --stt MODEL)");
  }
  requests_total.inc();
  if (draining.load()) {
    requests_rejected.inc();
    res.set_header("Retry-After", "5");
    return send_error(res, 503, "server is shutting down");
  }
  if (active.fetch_add(1) >= opts.max_active) {
    active.fetch_sub(1);
    requests_rejected.inc();
    res.set_header("Retry-After", "1");
    return send_error(res, 503, "server overloaded: too many concurrent requests");
  }
  struct SlotGuard {
    std::atomic<int>& a;
    ~SlotGuard() { a.fetch_sub(1); }
  } guard{active};
  auto fail = [&](int status, const std::string& msg) {
    requests_failed.inc();
    send_error(res, status, msg);
  };
  if (!req.form.has_file("file")) return fail(400, "missing the 'file' part (the audio)");
  auto field = [&](const char* key) { return req.form.has_field(key) ? req.form.get_field(key) : std::string(); };
  const std::string format = field("response_format").empty() ? "json" : field("response_format");
  if (format != "json" && format != "text" && format != "verbose_json" && format != "srt" && format != "vtt") {
    return fail(400, "response_format must be json, text, verbose_json, srt or vtt");
  }
  bool want_words = false;
  for (const char* key : {"timestamp_granularities[]", "timestamp_granularities"}) {
    for (const std::string& g : req.form.get_fields(key)) {
      if (g != "word" && g != "segment") return fail(400, "timestamp_granularities must be segment or word");
      want_words = want_words || g == "word";
      if (format != "verbose_json") return fail(400, "timestamp_granularities needs response_format verbose_json");
    }
  }
  if (want_words && !opts.transcriber->word_timestamps()) {
    return fail(400, "word timestamps are not supported by this model (" + std::string(opts.transcriber->family()) +
                         "); Parakeet TDT has them");
  }
  if (!field("prompt").empty()) return fail(400, "'prompt' is not supported yet");
  if (const std::string t = field("temperature"); !t.empty() && std::atof(t.c_str()) != 0.0) {
    return fail(400, "only temperature 0 (greedy decoding) is supported");
  }
  const std::string& data = req.form.get_file("file").content;
  auto pcm = audio::load_wav_16k({reinterpret_cast<const uint8_t*>(data.data()), data.size()});
  if (!pcm.ok()) return fail(400, pcm.status().message());
  audio::TranscribeOptions to;
  to.language = translate ? "auto" : (field("language").empty() ? "auto" : field("language"));
  to.translate = translate;
  to.timestamps = format == "verbose_json" || format == "srt" || format == "vtt";
  const int64_t t0 = now_ns();
  auto tr = opts.transcriber->transcribe(*pcm, to);
  if (!tr.ok()) {
    if (tr.status().code() != StatusCode::kInvalidArgument) LOG_WARN("transcription failed: {}", tr.status().to_string());
    return fail(http_status_for(tr.status().code()), client_message(tr.status()));
  }
  e2e_ms.observe(static_cast<double>(now_ns() - t0) * 1e-6);
  completion_tokens.inc(static_cast<uint64_t>(tr->tokens));
  if (format == "text") return res.set_content(tr->text + "\n", "text/plain; charset=utf-8");
  if (format == "srt") return res.set_content(audio::transcript_srt(*tr), "text/plain; charset=utf-8");
  if (format == "vtt") return res.set_content(audio::transcript_vtt(*tr), "text/vtt; charset=utf-8");
  json::Value body = audio::transcript_json(*tr, format == "verbose_json", want_words);
  if (format == "verbose_json" && translate) body.as_object()["task"] = "translate";
  res.set_content(json::dump(body), "application/json");
}

// OpenAI's speech API: JSON {model, input, voice, response_format (wav or pcm:
// 16-bit mono at the model's rate, 24 kHz for Kokoro), speed}. DynaLM extension:
// "phonemes": true when input is already in the model's phoneme alphabet.
void Server::Impl::speech(const httplib::Request& req, httplib::Response& res) {
  if (opts.speaker == nullptr) {
    return send_error(res, 404, "no text-to-speech model loaded (start the server with --tts MODEL)");
  }
  requests_total.inc();
  if (draining.load()) {
    requests_rejected.inc();
    res.set_header("Retry-After", "5");
    return send_error(res, 503, "server is shutting down");
  }
  if (active.fetch_add(1) >= opts.max_active) {
    active.fetch_sub(1);
    requests_rejected.inc();
    res.set_header("Retry-After", "1");
    return send_error(res, 503, "server overloaded: too many concurrent requests");
  }
  struct SlotGuard {
    std::atomic<int>& a;
    ~SlotGuard() { a.fetch_sub(1); }
  } guard{active};
  auto fail = [&](int status, const std::string& msg) {
    requests_failed.inc();
    send_error(res, status, msg);
  };
  auto body = json::parse(req.body);
  if (!body.ok() || !body->is_object()) return fail(400, "the body must be a JSON object");
  const json::Value* input = body->find("input");
  if (input == nullptr || !input->is_string() || input->as_string().empty()) return fail(400, "'input' must be a non-empty string");
  if (input->as_string().size() > 4096) return fail(400, "'input' is longer than 4096 characters");
  audio::SpeechOptions so;
  std::string format = "wav";
  if (const json::Value* v = body->find("voice"); v != nullptr) {
    if (!v->is_string()) return fail(400, "'voice' must be a string");
    so.voice = v->as_string();
  }
  if (const json::Value* v = body->find("response_format"); v != nullptr) {
    if (!v->is_string()) return fail(400, "'response_format' must be a string");
    format = v->as_string();
  }
  if (format != "wav" && format != "pcm") return fail(400, "response_format must be wav or pcm (mp3, opus, aac and flac are not supported)");
  if (const json::Value* v = body->find("speed"); v != nullptr) {
    if (!v->is_number()) return fail(400, "'speed' must be a number");
    so.speed = static_cast<float>(v->as_number());
  }
  if (const json::Value* v = body->find("instructions"); v != nullptr) {
    if (!v->is_string()) return fail(400, "'instructions' must be a string");
    so.instruct = v->as_string();
  }
  if (const json::Value* v = body->find("language"); v != nullptr) {
    if (!v->is_string()) return fail(400, "'language' must be a string");
    so.language = v->as_string();
  }
  if (const json::Value* v = body->find("phonemes"); v != nullptr) {
    if (!v->is_bool()) return fail(400, "'phonemes' must be true or false");
    so.phonemes = v->as_bool();
  }
  if (const json::Value* v = body->find("stream_format"); v != nullptr && !(v->is_string() && v->as_string() == "audio")) {
    return fail(400, "only stream_format 'audio' (the whole file) is supported");
  }
  const int64_t t0 = now_ns();
  auto out = opts.speaker->synthesize(input->as_string(), so);
  if (!out.ok()) {
    if (out.status().code() != StatusCode::kInvalidArgument) LOG_WARN("speech failed: {}", out.status().to_string());
    return fail(http_status_for(out.status().code()), client_message(out.status()));
  }
  e2e_ms.observe(static_cast<double>(now_ns() - t0) * 1e-6);
  if (format == "pcm") return res.set_content(audio::encode_pcm16(out->pcm), "audio/pcm");
  res.set_content(audio::encode_wav16(out->pcm, out->sample_rate), "audio/wav");
}

std::string Server::Impl::render_metrics() const {
  const EngineStats st = engine.stats();
  std::string out;
  using metrics::render_counter;
  using metrics::render_gauge;
  auto counter = [&](std::string_view name, std::string_view help, uint64_t v) {
    render_counter(name, help, static_cast<double>(v), out);
  };
  counter("dynalm_requests_total", "HTTP completion requests received", requests_total.value());
  counter("dynalm_requests_failed_total", "Requests that ended in an error", requests_failed.value());
  counter("dynalm_requests_cancelled_total", "Requests cancelled (e.g. client disconnect)", requests_cancelled.value());
  counter("dynalm_requests_rejected_total", "Requests refused with 503 (overload or draining)", requests_rejected.value());
  counter("dynalm_requests_timed_out_total", "Requests that hit their timeout", st.scheduler.timed_out);
  render_gauge("dynalm_execution_compiled", "1 when the DynaCore compiled execution mode is on", st.compiled ? 1 : 0, out);
  if (st.compiled) {
    counter("dynalm_compiled_segments_total", "Recorded segments executed", static_cast<uint64_t>(st.compiled_segments));
    counter("dynalm_compiled_plan_cache_hits_total", "Segments that reused a cached plan",
            static_cast<uint64_t>(st.compiled_cache_hits));
    counter("dynalm_compiled_plan_cache_misses_total", "Segments compiled from IR",
            static_cast<uint64_t>(st.compiled_cache_misses));
    counter("dynalm_compiled_fallbacks_total", "Segments run unplanned after a compiler error",
            static_cast<uint64_t>(st.compiled_fallbacks));
    counter("dynalm_compiled_recorded_calls_total", "Device calls recorded", static_cast<uint64_t>(st.compiled_recorded_calls));
    counter("dynalm_compiled_device_calls_total", "Device calls executed after fusion",
            static_cast<uint64_t>(st.compiled_device_calls));
  }
  render_gauge("dynalm_requests_active", "Requests currently being served", active.load(), out);
  counter("dynalm_prompt_tokens_total", "Prompt tokens of completed requests", prompt_tokens.value());
  counter("dynalm_generation_tokens_total", "Tokens generated", st.scheduler.tokens_generated);
  counter("dynalm_spec_drafted_tokens_total", "Speculative draft tokens scored (--spec)", st.scheduler.spec_drafted);
  counter("dynalm_spec_accepted_tokens_total", "Speculative draft tokens accepted (--spec)", st.scheduler.spec_accepted);
  counter("dynalm_prefill_tokens_total", "Prompt tokens computed (excludes prefix-cache hits)", st.prefill_tokens);
  counter("dynalm_tokens_processed_total", "Token rows computed by the model (prefill + decode)",
          st.scheduler.tokens_computed);
  render_gauge("dynalm_generation_tokens_per_second", "Generation throughput over the last busy second",
               st.generation_tok_s, out);
  render_gauge("dynalm_prefill_tokens_per_second", "Prefill throughput over the last busy second", st.prefill_tok_s,
               out);
  render_gauge("dynalm_scheduler_running", "Sequences admitted", st.scheduler.running, out);
  render_gauge("dynalm_scheduler_waiting", "Sequences queued", st.scheduler.waiting, out);
  counter("dynalm_preemptions_total", "Sequences preempted under KV pressure", st.scheduler.preemptions);
  // Experimental 8-row packed INT8 kernel (KernelPlan::packed_int8_8rows,
  // DYNACORE_PACKED_8ROWS): read-only evidence of the setting and its use.
  render_gauge("dynacore_packed_8rows_enabled", "1 when DYNACORE_PACKED_8ROWS turned on the experimental 8-row packed int8 tiles",
               dynacore::KernelPlan::defaults().packed_int8_8rows ? 1 : 0, out);
  counter("dynacore_packed_rows8_dispatches_total", "int8_rows calls that used the experimental 8-row packed tiles",
          dynacore::CpuDevice::experimental_rows8_dispatches());
  render_gauge("dynacore_int16_prefill_max_rows", "Row limit of the experimental int16 prefill path (DYNACORE_INT16_PREFILL_ROWS; 0 = off)",
               dynacore::KernelPlan::defaults().int16_prefill_max_rows, out);
  counter("dynacore_int16_prefill_matmuls_total", "matmuls that used the experimental int16 prefill path",
          dynacore::CpuDevice::experimental_int16_prefill_calls());
  // Matmul kernel registry: which kernel ran how often (calls, rows).
  {
    const std::vector<dynacore::MatmulKernelStats> mm = dynacore::CpuDevice::matmul_stats();
    out += "# HELP dynacore_matmul_calls_total matmuls per selected kernel (dynacore matmul registry)\n"
           "# TYPE dynacore_matmul_calls_total counter\n";
    for (const dynacore::MatmulKernelStats& s : mm) {
      out += "dynacore_matmul_calls_total{kernel=\"" + std::string(dynacore::matmul_kernel_name(s.id)) + "\"} " +
             std::to_string(s.calls) + "\n";
    }
    out += "# HELP dynacore_matmul_rows_total activation rows per selected kernel\n"
           "# TYPE dynacore_matmul_rows_total counter\n";
    for (const dynacore::MatmulKernelStats& s : mm) {
      out += "dynacore_matmul_rows_total{kernel=\"" + std::string(dynacore::matmul_kernel_name(s.id)) + "\"} " +
             std::to_string(s.rows) + "\n";
    }
  }
  // Experimental solo-prefill chunking (SchedulerConfig::solo_prefill_chunk, --solo-prefill-chunk).
  render_gauge("dynalm_scheduler_solo_prefill_chunk", "Prefill chunk in steps without decode rows (--solo-prefill-chunk; 0 = off)",
               st.scheduler.solo_prefill_chunk, out);
  render_gauge("dynalm_scheduler_solo_prefill_split", "1 when the solo-prefill chunk is split across prefilling sequences",
               st.scheduler.solo_prefill_split ? 1 : 0, out);
  counter("dynalm_scheduler_solo_prefill_steps_total", "Scheduler steps planned with the solo-prefill chunk and budget",
          st.scheduler.steps_solo_prefill);
  render_counter("dynalm_scheduler_solo_prefill_ms_total", "Forward time of solo-prefill steps (ms)",
                 st.scheduler.forward_solo_prefill_ms, out);
  render_gauge("dynalm_scheduler_solo_prefill_step_ms_max", "Longest solo-prefill step (ms)",
               st.scheduler.solo_prefill_step_ms_max, out);
  counter("dynalm_scheduler_solo_prefill_skipped_total",
          "Steps without decode rows that kept the regular chunk because several prompts were prefilling",
          st.scheduler.steps_solo_prefill_skipped);
  render_gauge("dynalm_queue_latency_ms_avg", "Mean submission-to-admission latency",
               st.scheduler.admitted ? st.scheduler.queue_ms_total / static_cast<double>(st.scheduler.admitted) : 0.0, out);
  render_gauge("dynalm_queue_latency_ms_max", "Max submission-to-admission latency", st.scheduler.queue_ms_max, out);
  render_gauge("dynalm_kv_cache_used_blocks", "KV blocks in use", st.kv_blocks_used, out);
  render_gauge("dynalm_kv_cache_capacity_blocks", "KV blocks total", st.kv_blocks_total, out);
  render_gauge("dynalm_kv_cache_capacity_tokens", "KV capacity in tokens", static_cast<double>(engine.kv_capacity_tokens()),
               out);
  render_gauge("dynalm_kv_cache_hit_rate", "Prefix-cache hit rate (reused / eligible prompt tokens)", st.prefix.hit_rate(),
               out);
  render_gauge("dynalm_prefix_cache_blocks", "KV blocks held by the prefix cache", static_cast<double>(st.prefix.cached_blocks),
               out);
  engine.step_ms().render("dynalm_scheduler_step_ms", "Scheduler step (batched forward pass) latency (ms)", out);
  ttft_ms.render("dynalm_ttft_ms", "Time to first token (ms)", out);
  itl_ms.render("dynalm_itl_ms", "Inter-token latency of streamed responses (ms)", out);
  tpot_ms.render("dynalm_tpot_ms", "Time per output token after the first, per request (ms)", out);
  e2e_ms.render("dynalm_e2e_latency_ms", "End-to-end request latency (ms)", out);
  return out;
}

// GET /v1/status: what DynaLM Studio's dashboard shows. Sizes in bytes,
// latencies in ms (approximate quantiles from the /metrics histograms).
std::string Server::Impl::status_json() const {
  const EngineStats st = engine.stats();
  const LoadedModel& m = engine.model();
  const dynacore::MemoryInfo mem = dynacore::memory_info();
  using json::Object;
  auto latency = [](const metrics::Histogram& h) {
    return json::Value(Object{{"count", static_cast<int64_t>(h.count())},
                              {"p50", h.quantile(0.5)},
                              {"p95", h.quantile(0.95)},
                              {"mean", h.count() ? h.sum() / static_cast<double>(h.count()) : 0.0}});
  };
  json::Value experts = nullptr;
  if (const auto ec = engine.expert_cache_stats()) {
    experts = Object{{"cache_bytes", engine.expert_cache_bytes()},
                     {"hits", ec->hits},
                     {"misses", ec->misses},
                     {"prefetched", ec->prefetched},
                     {"prefetch_used", ec->prefetch_used},
                     {"bytes_read", ec->bytes_read},
                     {"wait_ms", ec->wait_ms}};
  }
  const Object out{
      {"version", ENGINE_VERSION_STRING},
      {"uptime_s", unix_now() - created},
      {"status", draining.load() ? "draining" : "ok"},
      {"model",
       Object{{"id", opts.model_id},
              {"name", m.config.name.empty() ? m.config.architecture : m.config.name},
              {"architecture", m.architecture != nullptr ? std::string(m.architecture->name()) : m.config.architecture},
              {"quantization", m.quantization},
              {"layers", static_cast<int64_t>(m.config.num_layers)},
              {"context_length", m.config.context_length},
              {"weight_bytes", engine.weight_bytes()}}},
      {"device", Object{{"name", engine.backend_name()}, {"threads", static_cast<int64_t>(engine.threads())}}},
      {"requests", Object{{"active", static_cast<int64_t>(active.load())},
                          {"max_active", static_cast<int64_t>(opts.max_active)},
                          {"total", static_cast<int64_t>(requests_total.value())},
                          {"failed", static_cast<int64_t>(requests_failed.value())},
                          {"cancelled", static_cast<int64_t>(requests_cancelled.value())},
                          {"rejected", static_cast<int64_t>(requests_rejected.value())},
                          {"running", static_cast<int64_t>(st.scheduler.running)},
                          {"waiting", static_cast<int64_t>(st.scheduler.waiting)}}},
      {"tokens", Object{{"generation_per_s", st.generation_tok_s},
                        {"prefill_per_s", st.prefill_tok_s},
                        {"generated", static_cast<int64_t>(st.scheduler.tokens_generated)},
                        {"prompt", static_cast<int64_t>(prompt_tokens.value())}}},
      {"latency_ms", Object{{"ttft", latency(ttft_ms)}, {"per_token", latency(tpot_ms)}, {"request", latency(e2e_ms)}}},
      {"kv_cache", Object{{"used_blocks", static_cast<int64_t>(st.kv_blocks_used)},
                          {"total_blocks", static_cast<int64_t>(st.kv_blocks_total)},
                          {"capacity_tokens", engine.kv_capacity_tokens()},
                          {"bytes", engine.kv_bytes()},
                          {"prefix_hit_rate", st.prefix.hit_rate()}}},
      {"memory", Object{{"process_bytes", dynacore::process_rss_bytes()},
                        {"process_peak_bytes", dynacore::process_peak_rss_bytes()},
                        {"system_total_bytes", mem.total_bytes},
                        {"system_available_bytes", mem.available_bytes}}},
      {"cpu_seconds", dynacore::process_cpu_seconds()},
      {"experts", experts},
  };
  return json::dump(out);
}

// GET /v1/studio/models: the GGUF files in the model store (and ./models),
// with the one this server runs marked, and the registry's names for
// `dynalm pull`. File names only: directories are never reported.
std::string Server::Impl::models_json() const {
  namespace fs = std::filesystem;
  const fs::path running = fs::path(engine.model().path).filename();
  json::Array local;
  std::error_code ec;
  for (const std::string& dir : model_search_dirs()) {
    for (auto it = fs::directory_iterator(dir, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
      if (!it->is_regular_file(ec) || it->path().extension() != ".gguf") continue;
      const std::string file = it->path().filename().string();
      // Later parts of a split model are loaded with the first one.
      if (file.find("-of-") != std::string::npos && file.find("-00001-of-") == std::string::npos) continue;
      const RegistryEntry* e = registry_entry_for_file(file);
      local.push_back(json::Object{{"file", file},
                                   {"name", e != nullptr ? std::string(e->name) : std::string()},
                                   {"size_bytes", static_cast<int64_t>(it->file_size(ec))},
                                   {"running", it->path().filename() == running}});
    }
  }
  json::Array catalog;
  for (const RegistryEntry& e : registry_entries()) {
    bool have = false;
    for (const json::Value& m : local) have |= m.find("file")->as_string() == e.file();
    catalog.push_back(json::Object{{"name", std::string(e.name)},
                                   {"note", std::string(e.note)},
                                   {"quantization", std::string(e.quant)},
                                   {"size_bytes", e.size_bytes},
                                   {"downloaded", have}});
  }
  return json::dump(json::Object{{"running", running.string()}, {"local", local}, {"catalog", catalog}});
}

Server::Server(Engine& engine, ServerOptions options) : impl_(std::make_unique<Impl>(engine, std::move(options))) {
  if (impl_->opts.model_id.empty()) {
    impl_->opts.model_id = std::filesystem::path(engine.model().path).stem().string();
  }
  impl_->setup();
}

Server::~Server() { stop(); }

Status Server::start() {
  Impl& s = *impl_;
  if (s.opts.port == 0) {
    s.bound_port = s.http.bind_to_any_port(s.opts.host);
  } else {
    s.bound_port = s.http.bind_to_port(s.opts.host, s.opts.port) ? s.opts.port : -1;
  }
  if (s.bound_port <= 0) return IoError("cannot bind " + s.opts.host + ":" + std::to_string(s.opts.port));
  s.listener = std::thread([&s] { s.http.listen_after_bind(); });
  return Status::Ok();
}

int Server::port() const { return impl_->bound_port; }

void Server::begin_drain() { impl_->draining.store(true); }
bool Server::draining() const { return impl_->draining.load(); }
int Server::active_requests() const { return impl_->active.load(); }

void Server::stop() {
  if (!impl_) return;
  impl_->http.stop();
  if (impl_->listener.joinable()) impl_->listener.join();
}

}  // namespace dynalm
