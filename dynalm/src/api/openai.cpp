#include "api/openai.h"
#include "sampling/json_constraint.h"

#include <algorithm>
#include <cmath>
#include "common/core.h"

namespace dynalm::api {
namespace {

Status bad(const std::string& msg) { return InvalidArgument(msg); }

// Reads a positive integer field (absent → keep `out`).
Status read_positive_int(const json::Value& body, std::string_view key, int32_t& out) {
  const json::Value* v = body.find(key);
  if (!v || v->is_null()) return Status::Ok();
  if (!v->is_number() || v->as_number() != std::floor(v->as_number()) || v->as_number() < 1 ||
      v->as_number() > 1e7) {
    return bad("'" + std::string(key) + "' must be a positive integer");
  }
  out = static_cast<int32_t>(v->as_number());
  return Status::Ok();
}

// Reads an optional number in [lo, hi] (absent or null -> keep `out`).
Status read_number(const json::Value& body, std::string_view key, double lo, double hi, float& out) {
  const json::Value* v = body.find(key);
  if (!v || v->is_null()) return Status::Ok();
  if (!v->is_number() || !(v->as_number() >= lo) || !(v->as_number() <= hi)) {
    return bad("'" + std::string(key) + "' must be a number in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  }
  out = static_cast<float>(v->as_number());
  return Status::Ok();
}

// OpenAI sampling fields plus common extensions (top_k, min_p,
// repetition_penalty, repeat_last_n) as llama.cpp / vLLM accept them.
Status read_sampling(const json::Value& body, float default_temperature, SamplingParams& sp) {
  sp.temperature = default_temperature;
  ENGINE_RETURN_IF_ERROR(read_number(body, "temperature", 0.0, 2.0, sp.temperature));
  ENGINE_RETURN_IF_ERROR(read_number(body, "top_p", 0.0, 1.0, sp.top_p));
  if (sp.top_p <= 0.0f) return bad("'top_p' must be > 0");
  ENGINE_RETURN_IF_ERROR(read_number(body, "min_p", 0.0, 1.0, sp.min_p));
  ENGINE_RETURN_IF_ERROR(read_number(body, "presence_penalty", -2.0, 2.0, sp.presence_penalty));
  ENGINE_RETURN_IF_ERROR(read_number(body, "frequency_penalty", -2.0, 2.0, sp.frequency_penalty));
  ENGINE_RETURN_IF_ERROR(read_number(body, "repetition_penalty", 0.01, 10.0, sp.repetition_penalty));
  float top_k = 0, last_n = static_cast<float>(sp.penalty_last_n);
  ENGINE_RETURN_IF_ERROR(read_number(body, "top_k", 0.0, 1e6, top_k));
  ENGINE_RETURN_IF_ERROR(read_number(body, "repeat_last_n", -1.0, 1e6, last_n));
  if (top_k != std::floor(top_k) || last_n != std::floor(last_n)) return bad("'top_k' and 'repeat_last_n' must be integers");
  sp.top_k = static_cast<int32_t>(top_k);
  sp.penalty_last_n = static_cast<int32_t>(last_n);
  if (const json::Value* seed = body.find("seed"); seed && !seed->is_null()) {
    if (!seed->is_number() || seed->as_number() != std::floor(seed->as_number()) || std::abs(seed->as_number()) > 9e15) {
      return bad("'seed' must be an integer");
    }
    sp.seed = static_cast<uint64_t>(static_cast<int64_t>(seed->as_number()));
    sp.has_seed = true;
  }
  return sp.validate();
}

Status read_common(const json::Value& body, int32_t default_max_tokens, float default_temperature,
                   CompletionRequest& r) {
  if (!body.is_object()) return bad("request body must be a JSON object");
  if (const json::Value* m = body.find("model"); m && m->is_string()) r.model = m->as_string();

  r.params.max_tokens = default_max_tokens;
  ENGINE_RETURN_IF_ERROR(read_positive_int(body, "max_tokens", r.params.max_tokens));
  ENGINE_RETURN_IF_ERROR(read_positive_int(body, "max_completion_tokens", r.params.max_tokens));

  if (const json::Value* s = body.find("stop"); s && !s->is_null()) {
    if (s->is_string()) {
      r.params.stop.push_back(s->as_string());
    } else if (s->is_array()) {
      if (s->as_array().size() > 4) return bad("'stop' accepts at most 4 sequences");
      for (const json::Value& e : s->as_array()) {
        if (!e.is_string()) return bad("'stop' entries must be strings");
        r.params.stop.push_back(e.as_string());
      }
    } else {
      return bad("'stop' must be a string or an array of strings");
    }
  }

  // llama.cpp-compatible extension used by benchmarks: keep generating
  // through end-of-generation tokens up to max_tokens.
  if (const json::Value* ie = body.find("ignore_eos"); ie && ie->is_bool()) r.params.stop_at_eog = !ie->as_bool();

  if (const json::Value* s = body.find("stream"); s && !s->is_null()) {
    if (!s->is_bool()) return bad("'stream' must be a boolean");
    r.stream = s->as_bool();
  }
  if (const json::Value* so = body.find("stream_options"); so && so->is_object()) {
    if (const json::Value* u = so->find("include_usage"); u && u->is_bool()) r.stream_usage = u->as_bool();
  }

  if (const json::Value* n = body.find("n"); n && !n->is_null()) {
    if (!n->is_number() || n->as_number() != 1) return bad("only n = 1 is supported");
  }
  // Structured output. OpenAI: {"type": "json_object"} and
  // {"type": "json_schema", "json_schema": {"schema": {...}}}; llama.cpp's
  // {"type": "json_object", "schema": {...}} is accepted too.
  if (const json::Value* rf = body.find("response_format"); rf && !rf->is_null()) {
    const json::Value* type = rf->is_object() ? rf->find("type") : nullptr;
    if (type == nullptr || !type->is_string()) return bad("'response_format' must be an object with a 'type'");
    const std::string& t = type->as_string();
    const json::Value* schema = nullptr;
    if (t == "json_schema") {
      const json::Value* js = rf->find("json_schema");
      schema = js && js->is_object() ? js->find("schema") : nullptr;
      if (schema == nullptr) return bad("'response_format': json_schema needs 'json_schema': {'schema': {...}}");
    } else if (t == "json_object") {
      schema = rf->find("schema");
    } else if (t != "text") {
      return bad("'response_format' type must be 'text', 'json_object' or 'json_schema'");
    }
    if (t != "text") {
      auto g = JsonGrammar::compile(schema);
      if (!g.ok()) return bad(g.status().message());
      r.params.json = *g;
    }
  }

  for (std::string_view unsupported : {"tools", "functions", "logprobs", "top_logprobs"}) {
    const json::Value* v = body.find(unsupported);
    if (v && !v->is_null() && !(v->is_bool() && !v->as_bool())) {
      return bad("'" + std::string(unsupported) + "' is not supported");
    }
  }
  return read_sampling(body, default_temperature, r.params.sampling);
}

// Standard base64 (RFC 4648, padding optional; whitespace ignored).
Result<std::string> base64_decode(std::string_view in) {
  std::string out;
  out.reserve(in.size() / 4 * 3);
  uint32_t acc = 0;
  int bits = 0;
  for (const char ch : in) {
    int v;
    if (ch >= 'A' && ch <= 'Z') v = ch - 'A';
    else if (ch >= 'a' && ch <= 'z') v = ch - 'a' + 26;
    else if (ch >= '0' && ch <= '9') v = ch - '0' + 52;
    else if (ch == '+' || ch == '-') v = 62;
    else if (ch == '/' || ch == '_') v = 63;
    else if (ch == '=') break;
    else if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
    else return bad("invalid base64 in an image data URL");
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<char>((acc >> bits) & 0xff));
    }
  }
  return out;
}

// An image_url part: a data URL ("data:image/png;base64,..."). Remote
// (http) and local (file) URLs are refused: the server never fetches or
// opens what a request names.
Status read_image_url(const json::Value& part, std::vector<std::string>& images) {
  const json::Value* iu = part.find("image_url");
  const json::Value* url = iu && iu->is_object() ? iu->find("url") : iu;
  if (!url || !url->is_string()) return bad("an image_url part needs 'image_url': {'url': ...}");
  const std::string& u = url->as_string();
  if (!u.starts_with("data:")) {
    return bad("image_url: only data URLs (data:image/...;base64,...) are supported; the server does not fetch URLs");
  }
  const size_t comma = u.find(',');
  if (comma == std::string::npos || !std::string_view(u).substr(0, comma).ends_with(";base64")) {
    return bad("image_url: the data URL must be base64-encoded");
  }
  if (!u.starts_with("data:image/")) return bad("image_url: the data URL is not an image");
  ENGINE_ASSIGN_OR_RETURN(std::string bytes, base64_decode(std::string_view(u).substr(comma + 1)));
  if (bytes.empty()) return bad("image_url: empty image");
  images.push_back(std::move(bytes));
  return Status::Ok();
}

// An input_audio part (OpenAI's form): {"input_audio": {"data": base64, "format": "wav"}}.
Status read_input_audio(const json::Value& part, std::vector<std::string>& audio) {
  const json::Value* ia = part.find("input_audio");
  const json::Value* data = ia && ia->is_object() ? ia->find("data") : nullptr;
  if (!data || !data->is_string()) return bad("an input_audio part needs 'input_audio': {'data': base64, 'format': 'wav'}");
  if (const json::Value* fmt = ia->find("format"); fmt && fmt->is_string() && fmt->as_string() != "wav") {
    return bad("input_audio: only the wav format is supported (convert with: ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav)");
  }
  ENGINE_ASSIGN_OR_RETURN(std::string bytes, base64_decode(data->as_string()));
  if (bytes.empty()) return bad("input_audio: empty audio");
  audio.push_back(std::move(bytes));
  return Status::Ok();
}

// Message content: a string, or an array of {"type": "text", "text": ...},
// {"type": "image_url", ...} and {"type": "input_audio", ...} parts. Each
// image becomes a kMediaMarker and each audio clip a kAudioMarker in the
// text, in order.
Status read_content(const json::Value& c, std::string& out, std::vector<std::string>* images = nullptr,
                    std::vector<std::string>* audio = nullptr) {
  if (c.is_string()) {
    out = c.as_string();
    return Status::Ok();
  }
  if (c.is_null()) return Status::Ok();
  if (!c.is_array()) return bad("message 'content' must be a string or an array of parts");
  for (const json::Value& part : c.as_array()) {
    const json::Value* type = part.find("type");
    if (type && type->is_string() && type->as_string() == "image_url" && images != nullptr) {
      ENGINE_RETURN_IF_ERROR(read_image_url(part, *images));
      out += kMediaMarker;
      continue;
    }
    if (type && type->is_string() && type->as_string() == "input_audio" && audio != nullptr) {
      ENGINE_RETURN_IF_ERROR(read_input_audio(part, *audio));
      out += kAudioMarker;
      continue;
    }
    const json::Value* text = part.find("text");
    if (!type || !type->is_string() || type->as_string() != "text" || !text || !text->is_string()) {
      return bad(images != nullptr ? "only text, image_url and input_audio content parts are supported"
                                   : "only text content parts are supported");
    }
    out += text->as_string();
  }
  return Status::Ok();
}

std::string_view finish_or_null(StreamFinish f) { return f == StreamFinish::kNone ? "" : finish_reason(f); }

json::Value usage_json(const Usage& u) {
  json::Object o;
  o["prompt_tokens"] = u.prompt_tokens;
  o["completion_tokens"] = u.completion_tokens;
  o["total_tokens"] = u.prompt_tokens + u.completion_tokens;
  return o;
}

json::Value finish_value(StreamFinish f) {
  const std::string_view r = finish_or_null(f);
  return r.empty() ? json::Value() : json::Value(std::string(r));
}

json::Object base(const std::string& id, const char* object, int64_t created, const std::string& model) {
  json::Object o;
  o["id"] = id;
  o["object"] = object;
  o["created"] = created;
  o["model"] = model;
  return o;
}

}  // namespace

Result<CompletionRequest> parse_chat_request(const json::Value& body, int32_t default_max_tokens,
                                             float default_temperature) {
  CompletionRequest r;
  r.chat = true;
  ENGINE_RETURN_IF_ERROR(read_common(body, default_max_tokens, default_temperature, r));
  const json::Value* msgs = body.find("messages");
  if (!msgs || !msgs->is_array() || msgs->as_array().empty()) return bad("'messages' must be a non-empty array");
  for (const json::Value& m : msgs->as_array()) {
    const json::Value* role = m.find("role");
    if (!role || !role->is_string()) return bad("each message needs a string 'role'");
    ChatMessage cm;
    cm.role = role->as_string() == "developer" ? "system" : role->as_string();
    if (cm.role != "system" && cm.role != "user" && cm.role != "assistant") {
      return bad("unsupported message role '" + role->as_string() + "'");
    }
    const json::Value* content = m.find("content");
    if (!content) return bad("each message needs 'content'");
    ENGINE_RETURN_IF_ERROR(read_content(*content, cm.content, &cm.images, &cm.audio));
    r.messages.push_back(std::move(cm));
  }
  // llama.cpp's reasoning_format: "none" keeps the think block in the content.
  if (const json::Value* rf = body.find("reasoning_format"); rf && !rf->is_null()) {
    const std::string f = rf->is_string() ? rf->as_string() : "";
    if (f == "none") {
      r.split_reasoning = false;
    } else if (f != "auto" && f != "deepseek") {
      return bad("'reasoning_format' must be \"auto\", \"deepseek\" or \"none\"");
    }
  }
  return r;
}

Result<CompletionRequest> parse_completion_request(const json::Value& body, int32_t default_max_tokens,
                                                   float default_temperature) {
  CompletionRequest r;
  r.chat = false;
  ENGINE_RETURN_IF_ERROR(read_common(body, default_max_tokens, default_temperature, r));
  const json::Value* p = body.find("prompt");
  if (!p) return bad("'prompt' is required");
  if (p->is_string()) {
    r.prompt = p->as_string();
  } else if (p->is_array() && p->as_array().size() == 1 && p->as_array()[0].is_string()) {
    r.prompt = p->as_array()[0].as_string();
  } else {
    return bad("'prompt' must be a string (batched prompts are not supported)");
  }
  if (r.prompt.empty()) return bad("'prompt' must not be empty");
  return r;
}

std::string_view finish_reason(StreamFinish f) {
  return f == StreamFinish::kLength ? "length" : "stop";
}

std::string chat_completion_json(const std::string& id, const std::string& model, int64_t created,
                                 const std::string& text, StreamFinish finish, const Usage& usage,
                                 const std::string& reasoning) {
  json::Object msg;
  msg["role"] = "assistant";
  msg["content"] = text;
  if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
  json::Object choice;
  choice["index"] = 0;
  choice["message"] = std::move(msg);
  choice["finish_reason"] = finish_value(finish);
  json::Object o = base(id, "chat.completion", created, model);
  o["choices"] = json::Array{std::move(choice)};
  o["usage"] = usage_json(usage);
  return json::dump(o);
}

std::string text_completion_json(const std::string& id, const std::string& model, int64_t created,
                                 const std::string& text, StreamFinish finish, const Usage& usage) {
  json::Object choice;
  choice["index"] = 0;
  choice["text"] = text;
  choice["finish_reason"] = finish_value(finish);
  json::Object o = base(id, "text_completion", created, model);
  o["choices"] = json::Array{std::move(choice)};
  o["usage"] = usage_json(usage);
  return json::dump(o);
}

std::string chat_chunk_json(const std::string& id, const std::string& model, int64_t created, const std::string& delta,
                            bool first, StreamFinish finish, const std::string& reasoning) {
  json::Object d;
  if (first) d["role"] = "assistant";
  if (!reasoning.empty()) d["reasoning_content"] = reasoning;
  if (!delta.empty()) d["content"] = delta;
  json::Object choice;
  choice["index"] = 0;
  choice["delta"] = std::move(d);
  choice["finish_reason"] = finish_value(finish);
  json::Object o = base(id, "chat.completion.chunk", created, model);
  o["choices"] = json::Array{std::move(choice)};
  return json::dump(o);
}

std::string text_chunk_json(const std::string& id, const std::string& model, int64_t created,
                            const std::string& delta, StreamFinish finish) {
  json::Object choice;
  choice["index"] = 0;
  choice["text"] = delta;
  choice["finish_reason"] = finish_value(finish);
  json::Object o = base(id, "text_completion", created, model);
  o["choices"] = json::Array{std::move(choice)};
  return json::dump(o);
}

std::string usage_chunk_json(const std::string& id, const std::string& model, int64_t created, bool chat,
                             const Usage& usage) {
  json::Object o = base(id, chat ? "chat.completion.chunk" : "text_completion", created, model);
  o["choices"] = json::Array{};
  o["usage"] = usage_json(usage);
  return json::dump(o);
}

std::string error_json(std::string_view message, std::string_view type, std::string_view code) {
  json::Object e;
  e["message"] = std::string(message);
  e["type"] = std::string(type);
  e["param"] = json::Value();
  e["code"] = code.empty() ? json::Value() : json::Value(std::string(code));
  json::Object o;
  o["error"] = std::move(e);
  return json::dump(o);
}

std::string models_json(const std::string& model_id, int64_t created) {
  json::Object m;
  m["id"] = model_id;
  m["object"] = "model";
  m["created"] = created;
  m["owned_by"] = "dynalm";
  json::Object o;
  o["object"] = "list";
  o["data"] = json::Array{std::move(m)};
  return json::dump(o);
}

Result<EmbeddingRequest> parse_embedding_request(const json::Value& body) {
  if (!body.is_object()) return bad("request body must be a JSON object");
  EmbeddingRequest r;
  if (const json::Value* m = body.find("model"); m && !m->is_null()) {
    if (!m->is_string()) return bad("'model' must be a string");
    r.model = m->as_string();
  }
  if (const json::Value* ef = body.find("encoding_format"); ef && !ef->is_null()) {
    if (!ef->is_string() || ef->as_string() != "float") {
      return bad("only encoding_format 'float' is supported");
    }
  }
  if (const json::Value* dims = body.find("dimensions"); dims && !dims->is_null()) {
    return bad("'dimensions' truncation is not supported yet");
  }
  const json::Value* in = body.find("input");
  if (!in) return bad("missing required field 'input'");
  if (in->is_string()) {
    if (in->as_string().empty()) return bad("'input' must not be empty");
    r.inputs.push_back(in->as_string());
  } else if (in->is_array()) {
    if (in->as_array().empty()) return bad("'input' must not be empty");
    for (const json::Value& e : in->as_array()) {
      if (!e.is_string() || e.as_string().empty()) {
        return bad("'input' array entries must be non-empty strings");
      }
      r.inputs.push_back(e.as_string());
    }
  } else {
    return bad("'input' must be a string or an array of strings");
  }
  return r;
}

std::string embedding_json(const std::string& model, const std::vector<std::vector<float>>& embeddings,
                           int32_t prompt_tokens) {
  json::Array data;
  data.reserve(embeddings.size());
  for (size_t i = 0; i < embeddings.size(); ++i) {
    json::Array vec;
    vec.reserve(embeddings[i].size());
    for (float v : embeddings[i]) vec.emplace_back(static_cast<double>(v));
    json::Object item;
    item["object"] = "embedding";
    item["index"] = static_cast<int64_t>(i);
    item["embedding"] = std::move(vec);
    data.emplace_back(std::move(item));
  }
  json::Object usage;
  usage["prompt_tokens"] = static_cast<int64_t>(prompt_tokens);
  usage["total_tokens"] = static_cast<int64_t>(prompt_tokens);
  json::Object o;
  o["object"] = "list";
  o["data"] = std::move(data);
  o["model"] = model;
  o["usage"] = std::move(usage);
  return json::dump(o);
}

Result<RerankRequest> parse_rerank_request(const json::Value& body) {
  if (!body.is_object()) return bad("request body must be a JSON object");
  RerankRequest r;
  if (const json::Value* m = body.find("model"); m && !m->is_null()) {
    if (!m->is_string()) return bad("'model' must be a string");
    r.model = m->as_string();
  }
  // A query or document is a string, or {"text": string} (llama.cpp also takes images there).
  auto text_of = [](const json::Value& v, std::string& out) -> bool {
    if (v.is_string()) {
      out = v.as_string();
      return true;
    }
    if (v.is_object()) {
      const json::Value* t = v.find("text");
      if (t && t->is_string() && v.as_object().size() == 1) {
        out = t->as_string();
        return true;
      }
    }
    return false;
  };
  const json::Value* q = body.find("query");
  if (!q) return bad("missing required field 'query'");
  if (!text_of(*q, r.query)) return bad("'query' must be a string or {\"text\": string}");
  r.tei = body.find("texts") != nullptr;
  const json::Value* docs = body.find("documents");
  if (!docs) docs = body.find("texts");
  if (!docs || !docs->is_array() || docs->as_array().empty()) {
    return bad("'documents' must be a non-empty array of strings");
  }
  for (const json::Value& d : docs->as_array()) {
    std::string s;
    if (!text_of(d, s)) return bad("'documents' entries must be strings or {\"text\": string}");
    r.documents.push_back(std::move(s));
  }
  if (const json::Value* n = body.find("top_n"); n && !n->is_null()) {
    if (!n->is_number() || n->as_number() != std::floor(n->as_number()) || n->as_number() < 0 ||
        n->as_number() > 1e7) {
      return bad("'top_n' must be an integer >= 0");
    }
    r.top_n = static_cast<int32_t>(n->as_number());
  }
  if (const json::Value* rt = body.find("return_text"); rt && !rt->is_null()) {
    if (!rt->is_bool()) return bad("'return_text' must be a boolean");
    r.return_text = r.tei && rt->as_bool();
  }
  return r;
}

std::string rerank_json(const RerankRequest& req, const std::string& model, const std::vector<float>& scores,
                        int32_t prompt_tokens) {
  std::vector<size_t> order(scores.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
  if (req.top_n >= 0 && static_cast<size_t>(req.top_n) < order.size()) order.resize(static_cast<size_t>(req.top_n));
  json::Array results;
  results.reserve(order.size());
  for (size_t i : order) {
    json::Object item;
    item["index"] = static_cast<int64_t>(i);
    item[req.tei ? "score" : "relevance_score"] = static_cast<double>(scores[i]);
    if (req.return_text) item["text"] = req.documents[i];
    results.emplace_back(std::move(item));
  }
  if (req.tei) return json::dump(json::Value(std::move(results)));
  json::Object usage;
  usage["prompt_tokens"] = static_cast<int64_t>(prompt_tokens);
  usage["total_tokens"] = static_cast<int64_t>(prompt_tokens);
  json::Object o;
  o["model"] = model;
  o["object"] = "list";
  o["usage"] = std::move(usage);
  o["results"] = std::move(results);
  return json::dump(o);
}

}  // namespace dynalm::api
