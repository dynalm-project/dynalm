#include "registry/hf_quants.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <map>
#include <tuple>

#include "api/json.h"

namespace dynalm {
namespace {

namespace fs = std::filesystem;

std::string lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

std::string upper(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return out;
}

std::string_view basename(std::string_view path) {
  const size_t slash = path.rfind('/');
  return slash == std::string_view::npos ? path : path.substr(slash + 1);
}

bool iends_with(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() && lower(s.substr(s.size() - suffix.size())) == suffix;
}

// One quantization token, upper case, without the "UD-" prefix: Q8_0, Q4_K_M,
// IQ3_XXS, TQ1_0, MXFP4, MXFP4_MOE, F16, BF16, F32 (FP16/FP32 too).
bool is_quant_token(std::string_view t) {
  if (t == "F16" || t == "F32" || t == "BF16" || t == "FP16" || t == "FP32") return true;
  if (t.starts_with("MXFP4")) return t == "MXFP4" || t == "MXFP4_MOE";
  size_t i = 0;
  if (t.starts_with("IQ") || t.starts_with("TQ")) i = 2;
  else if (t.starts_with("Q")) i = 1;
  else return false;
  if (i >= t.size() || !std::isdigit(static_cast<unsigned char>(t[i]))) return false;
  return std::all_of(t.begin(), t.end(), [](char c) {
    return std::isdigit(static_cast<unsigned char>(c)) || (c >= 'A' && c <= 'Z') || c == '_';
  });
}

// Strips ".gguf" and a llama.cpp split suffix "-00001-of-00003"; returns the
// part number and count (0, 0 if not split).
std::string_view strip_gguf(std::string_view name, int& part, int& count) {
  part = count = 0;
  if (iends_with(name, ".gguf")) name.remove_suffix(5);
  // -NNNNN-of-NNNNN is 15 characters.
  if (name.size() > 15 && name[name.size() - 15] == '-' && name.substr(name.size() - 9, 4) == "-of-") {
    const std::string_view a = name.substr(name.size() - 14, 5), b = name.substr(name.size() - 5);
    const auto digits = [](std::string_view s) {
      return std::all_of(s.begin(), s.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)); });
    };
    if (digits(a) && digits(b)) {
      part = std::stoi(std::string(a));
      count = std::stoi(std::string(b));
      name.remove_suffix(15);
    }
  }
  return name;
}

// Finds the quantization in a file stem: [begin, end) of its text and the
// normalized value. Returns false when there is none.
bool find_quant(std::string_view stem, size_t& begin, size_t& end, std::string& quant) {
  // Tokens split on '-' and '.'; the last one that reads as a quantization wins.
  std::vector<std::pair<size_t, size_t>> tokens;
  size_t start = 0;
  for (size_t i = 0; i <= stem.size(); ++i) {
    if (i == stem.size() || stem[i] == '-' || stem[i] == '.') {
      if (i > start) tokens.emplace_back(start, i);
      start = i + 1;
    }
  }
  for (size_t k = tokens.size(); k-- > 0;) {
    const std::string t = upper(stem.substr(tokens[k].first, tokens[k].second - tokens[k].first));
    if (!is_quant_token(t)) continue;
    begin = tokens[k].first;
    end = tokens[k].second;
    quant = normalize_quant(t);
    if (k > 0 && upper(stem.substr(tokens[k - 1].first, tokens[k - 1].second - tokens[k - 1].first)) == "UD" &&
        stem[tokens[k - 1].second] == '-') {
      begin = tokens[k - 1].first;
      quant = "UD-" + quant;
    }
    return true;
  }
  return false;
}

// A whole quantization string: "Q8_0", "ud-q4_k_xl", "bf16".
bool is_quant_name(std::string_view q) {
  std::string u = upper(q);
  if (u.starts_with("UD-")) u = u.substr(3);
  return is_quant_token(u);
}

}  // namespace

bool hf_repo_of_url(std::string_view url, std::string& repo, std::string& revision) {
  constexpr std::string_view kHf = "https://huggingface.co/";
  if (!url.starts_with(kHf)) return false;
  url.remove_prefix(kHf.size());
  // owner/repo/resolve/rev/...
  const size_t a = url.find('/');
  if (a == std::string_view::npos) return false;
  const size_t b = url.find('/', a + 1);
  if (b == std::string_view::npos || url.substr(b + 1, 8) != "resolve/") return false;
  const size_t c = url.find('/', b + 9);
  if (c == std::string_view::npos) return false;
  repo = std::string(url.substr(0, b));
  revision = std::string(url.substr(b + 9, c - b - 9));
  return !revision.empty();
}

std::string hf_tree_api_url(std::string_view repo, std::string_view revision) {
  return "https://huggingface.co/api/models/" + std::string(repo) + "/tree/" + std::string(revision) +
         "?recursive=true";
}

std::string hf_resolve_url(std::string_view repo, std::string_view revision, std::string_view path) {
  return "https://huggingface.co/" + std::string(repo) + "/resolve/" + std::string(revision) + "/" +
         std::string(path);
}

Result<std::vector<HfRepoFile>> parse_hf_tree(std::string_view json_text) {
  json::ParseLimits limits;
  limits.max_bytes = 64 << 20;
  auto v = json::parse(json_text, limits);
  if (!v.ok()) return InvalidArgument("the Hugging Face file list is not valid JSON: " + v.status().message());
  if (!v->is_array()) {
    const json::Value* err = v->find("error");
    return InvalidArgument("the Hugging Face file list is not a list" +
                           (err && err->is_string() ? ": " + err->as_string() : std::string()));
  }
  std::vector<HfRepoFile> out;
  for (const json::Value& e : v->as_array()) {
    const json::Value* type = e.find("type");
    const json::Value* path = e.find("path");
    if (!type || !type->is_string() || type->as_string() != "file" || !path || !path->is_string()) continue;
    HfRepoFile f;
    f.path = path->as_string();
    if (const json::Value* size = e.find("size"); size && size->is_number()) {
      f.size = static_cast<int64_t>(size->as_number());
    }
    if (const json::Value* lfs = e.find("lfs"); lfs && lfs->is_object()) {
      if (const json::Value* oid = lfs->find("oid"); oid && oid->is_string()) f.sha256 = lower(oid->as_string());
      if (const json::Value* size = lfs->find("size"); size && size->is_number()) {
        f.size = static_cast<int64_t>(size->as_number());
      }
    }
    out.push_back(std::move(f));
  }
  return out;
}

std::string hf_next_page_url(std::string_view headers) {
  // Link: <https://huggingface.co/api/...&cursor=...>; rel="next"
  size_t pos = 0;
  while (pos < headers.size()) {
    size_t eol = headers.find('\n', pos);
    if (eol == std::string_view::npos) eol = headers.size();
    const std::string_view line = headers.substr(pos, eol - pos);
    pos = eol + 1;
    if (lower(line.substr(0, 5)) != "link:") continue;
    if (line.find("rel=\"next\"") == std::string_view::npos) continue;
    const size_t a = line.find('<'), b = line.find('>');
    if (a != std::string_view::npos && b != std::string_view::npos && b > a) {
      return std::string(line.substr(a + 1, b - a - 1));
    }
  }
  return {};
}

std::string normalize_quant(std::string_view q) {
  std::string u = upper(q);
  if (u == "FP16") return "F16";
  if (u == "FP32") return "F32";
  if (u == "UD-FP16") return "UD-F16";
  return u;
}

std::string quant_of_file(std::string_view file_name) {
  int part = 0, count = 0;
  const std::string_view stem = strip_gguf(basename(file_name), part, count);
  size_t b = 0, e = 0;
  std::string q;
  return find_quant(stem, b, e, q) ? q : std::string();
}

std::string quant_stem(std::string_view file_name) {
  int part = 0, count = 0;
  const std::string_view stem = strip_gguf(basename(file_name), part, count);
  size_t b = 0, e = 0;
  std::string q;
  if (!find_quant(stem, b, e, q)) return lower(stem);
  return lower(std::string(stem.substr(0, b)) + "{q}" + std::string(stem.substr(e)));
}

std::vector<QuantFiles> group_quants(const std::vector<HfRepoFile>& files) {
  struct Group {
    QuantFiles q;
    int count = 0;
    std::map<int, HfRepoFile> parts;
  };
  // Keyed by (quant, stem, directory, split count): parts of one file share all four.
  std::map<std::tuple<std::string, std::string, std::string, int>, Group> groups;
  for (const HfRepoFile& f : files) {
    const std::string_view name = basename(f.path);
    const std::string l = lower(name);
    if (!l.ends_with(".gguf") || l.find("mmproj") != std::string::npos || l.find("imatrix") != std::string::npos) {
      continue;
    }
    const std::string quant = quant_of_file(name);
    if (quant.empty()) continue;
    int part = 0, count = 0;
    (void)strip_gguf(name, part, count);
    const std::string dir = f.path.substr(0, f.path.size() - name.size());
    Group& g = groups[{quant, quant_stem(name), dir, count}];
    g.q.quant = quant;
    g.q.stem = quant_stem(name);
    g.count = count;
    g.parts[count == 0 ? 0 : part] = f;
  }
  std::vector<QuantFiles> out;
  for (auto& [key, g] : groups) {
    if (g.count > 0) {
      bool complete = static_cast<int>(g.parts.size()) == g.count;
      for (int i = 1; i <= g.count && complete; ++i) complete = g.parts.count(i) == 1;
      if (!complete) continue;
    }
    for (auto& [i, f] : g.parts) g.q.parts.push_back(f);
    out.push_back(std::move(g.q));
  }
  return out;
}

std::string list_quants(const std::vector<QuantFiles>& groups) {
  std::vector<std::string> names;
  for (const QuantFiles& g : groups) {
    if (std::find(names.begin(), names.end(), g.quant) == names.end()) names.push_back(g.quant);
  }
  std::string s;
  for (const std::string& n : names) s += (s.empty() ? "" : ", ") + n;
  return s.empty() ? "none" : s;
}

Result<QuantFiles> pick_quant(const std::vector<HfRepoFile>& files, std::string_view quant,
                              std::string_view prefer_file) {
  if (!is_quant_name(quant)) {
    return InvalidArgument("'" + std::string(quant) + "' is not a quantization name (e.g. Q8_0, Q5_K_M, Q3_K_M)");
  }
  const std::string q = normalize_quant(quant);
  const std::vector<QuantFiles> groups = group_quants(files);
  std::vector<const QuantFiles*> hits;
  for (const QuantFiles& g : groups) {
    if (g.quant == q) hits.push_back(&g);
  }
  if (hits.empty()) return NotFound("no " + q + " file; available: " + list_quants(groups));
  if (hits.size() == 1) return *hits[0];
  const std::string want = quant_stem(prefer_file);
  for (const QuantFiles* g : hits) {
    if (g->stem == want) return *g;
  }
  std::string names;
  for (const QuantFiles* g : hits) names += "\n  " + g->parts.front().path;
  return InvalidArgument("several " + q + " files, none named like the registry file; pull one by its link:" + names);
}

std::string QuantRef::name() const { return std::string(entry->name) + "-" + lower(quant); }

std::optional<QuantRef> parse_quant_ref(std::string_view name) {
  if (find_registry_entry(name) != nullptr) return std::nullopt;
  for (size_t p = name.find('-'); p != std::string_view::npos; p = name.find('-', p + 1)) {
    const std::string_view q = name.substr(p + 1);
    if (!is_quant_name(q)) continue;
    if (const RegistryEntry* e = find_registry_entry(name.substr(0, p)); e != nullptr) {
      return QuantRef{e, normalize_quant(q)};
    }
  }
  return std::nullopt;
}

Result<std::string> quant_ref_name(std::string_view name, std::string_view quant) {
  const RegistryEntry* e = find_registry_entry(name);
  if (e == nullptr) {
    return InvalidArgument("--quant needs a model name from the registry (dynalm models --available), not '" +
                           std::string(name) + "'");
  }
  if (!is_quant_name(quant)) {
    return InvalidArgument("'" + std::string(quant) + "' is not a quantization name (e.g. Q8_0, Q5_K_M, Q3_K_M)");
  }
  if (normalize_quant(quant) == normalize_quant(e->quant)) return std::string(e->name);
  return std::string(e->name) + "-" + lower(normalize_quant(quant));
}

std::string find_downloaded_quant(const QuantRef& ref) {
  const std::string want = quant_stem(ref.entry->file());
  std::error_code ec;
  for (const std::string& dir : model_search_dirs()) {
    std::vector<fs::path> hits;
    for (const fs::directory_entry& d : fs::directory_iterator(dir, ec)) {
      if (!d.is_regular_file(ec)) continue;
      const std::string name = d.path().filename().string();
      if (!iends_with(name, ".gguf")) continue;
      int part = 0, count = 0;
      (void)strip_gguf(name, part, count);
      if (count > 0 && part != 1) continue;
      if (quant_of_file(name) == ref.quant && quant_stem(name) == want) hits.push_back(d.path());
    }
    if (!hits.empty()) {
      std::sort(hits.begin(), hits.end());
      return hits.front().string();
    }
  }
  return {};
}

std::string quant_ref_for_file(std::string_view file_name) {
  const std::string quant = quant_of_file(file_name);
  if (quant.empty()) return {};
  int part = 0, count = 0;
  (void)strip_gguf(basename(file_name), part, count);
  if (count > 0 && part != 1) return {};
  const std::string stem = quant_stem(file_name);
  for (const RegistryEntry& e : registry_entries()) {
    if (quant_stem(e.file()) != stem) continue;
    auto tag = quant_ref_name(e.name, quant);
    if (tag.ok()) return *tag;
  }
  return {};
}

}  // namespace dynalm
