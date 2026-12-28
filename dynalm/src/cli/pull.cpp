// dynalm pull <name|link> [--quant Q] [-o DIR] [--force]
//
// Downloads one GGUF model file into the model store. The argument is a
// registry name (qwen3:4b; registry/model_registry.h), or a
// Hugging Face file link (page or download form), the short form
// <owner>/<repo>/<file>.gguf, or any direct http(s) URL. Before the full
// download, the first 256 KiB are fetched and the architecture is checked, so
// an unsupported model is refused in seconds instead of after many GB. A file
// from Hugging Face is checked against the SHA-256 the server publishes for it
// (X-Linked-ETag) before it is moved into the model store.
//
// --quant Q (or the tag form qwen3:8b-q8_0) fetches another quantization of a
// registry model: the repository's file list (Hugging Face tree API) names
// the file(s), split files included, and their SHA-256 (the LFS object id),
// which must match. Such files are not benchmarked (registry/hf_quants.h).
//
// Transfers use the system `curl` (shipped with Windows 10+, macOS and every
// Linux distribution), which brings TLS, proxies, redirects, retries and
// resume without adding a TLS library to DynaLM (DD-047). HF_TOKEN, if set, is
// sent to huggingface.co for gated models (via a private header file, not the
// command line).

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "api/json.h"
#include "cli/commands.h"
#include "common/sha256.h"
#include "loader/gguf/gguf_tokenizer.h"
#include "loader/gguf/gguf.h"
#include "loader/model_source.h"
#include "model/architecture.h"
#include "registry/hf_quants.h"
#include "registry/model_registry.h"
#include "common/core.h"

#if defined(_WIN32)
#include <process.h>
#else
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif

namespace dynalm::cli {
namespace {

namespace fs = std::filesystem;

constexpr size_t kProbeBytes = 256 * 1024;

// Runs argv[0] from PATH and waits; returns its exit code, -1 if it could not start.
int run_process(const std::vector<std::string>& argv) {
#if defined(_WIN32)
  // _spawnvp joins arguments with spaces: quote those that contain one. Links
  // are validated to contain no spaces or quotes; paths cannot contain quotes.
  std::vector<std::string> quoted;
  for (const std::string& a : argv) {
    quoted.push_back(a.find_first_of(" \t") == std::string::npos && !a.empty() ? a : "\"" + a + "\"");
  }
  std::vector<const char*> p;
  for (const std::string& a : quoted) p.push_back(a.c_str());
  p.push_back(nullptr);
  const intptr_t rc = _spawnvp(_P_WAIT, p[0], p.data());
  return rc < 0 ? -1 : static_cast<int>(rc);
#else
  std::vector<char*> p;
  for (const std::string& a : argv) p.push_back(const_cast<char*>(a.c_str()));
  p.push_back(nullptr);
  pid_t pid = 0;
  if (posix_spawnp(&pid, p[0], nullptr, nullptr, p.data(), environ) != 0) return -1;
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

std::string temp_path(const char* tag) {
  std::random_device rd;
  return (fs::temp_directory_path() / ("dynalm-" + std::string(tag) + "-" + std::to_string(rd()))).string();
}

// Deletes a temporary file on scope exit.
struct TempFile {
  std::string path;
  ~TempFile() {
    if (path.empty()) return;
    std::error_code ec;
    fs::remove(path, ec);
  }
};

const char* hf_token() {
  if (const char* t = std::getenv("HF_TOKEN"); t && *t) return t;
  if (const char* t = std::getenv("HUGGING_FACE_HUB_TOKEN"); t && *t) return t;
  return nullptr;
}

// Network failures after which resuming the partial file can succeed: DNS or
// connect failure, partial file, timeout or stall, empty reply, send / receive
// failure, TLS handshake, HTTP/2 stream error.
bool resumable_error(int rc) {
  switch (rc) {
    case 6: case 7: case 18: case 28: case 35: case 52: case 55: case 56: case 92: return true;
    default: return false;
  }
}

// curl's exit codes, in words.
std::string curl_error(int rc) {
  switch (rc) {
    case -1: return "could not run curl (install it, or put it on PATH)";
    case 6: return "could not resolve the host (offline?)";
    case 7: return "could not connect to the server";
    case 22: return "the server returned an HTTP error: the file does not exist, or the model is gated "
                    "(accept its license on Hugging Face and set HF_TOKEN)";
    case 23: return "could not write the file (disk full or no permission?)";
    case 28: return "the connection timed out";
    case 35: case 60: return "TLS/certificate error";
    default: return "curl failed with exit code " + std::to_string(rc);
  }
}

void print_usage() {
  std::fprintf(stderr,
               "usage: dynalm pull <name|link> [--quant Q] [-o DIR] [--force]\n"
               "\n"
               "  <name>     a model name, e.g. qwen3:4b, llama3.2:3b, gemma3:270m (dynalm models --available)\n"
               "  <link>     a .gguf file on Hugging Face or any http(s) URL, e.g.\n"
               "               https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_k_m.gguf\n"
               "               Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf\n"
               "  --quant Q  another quantization of <name> from the same Hugging Face repository,\n"
               "             e.g. --quant q8_0 (same as the name qwen3:8b-q8_0); not benchmarked.\n"
               "             dynalm models --quants <name> lists them\n"
               "  -o DIR     where to save (default $DYNALM_MODELS_DIR or ~/.dynalm/models)\n"
               "  --force    download even if the model looks unsupported, or is already present\n"
               "  --check    only check whether DynaLM supports the model (reads 256 KiB, saves nothing)\n"
               "\n"
               "Interrupted downloads resume when the same command is run again.\n"
               "Gated models: accept the license on Hugging Face, then set HF_TOKEN.\n");
}

// The curl arguments every transfer shares, with the HF_TOKEN header for
// huggingface.co links (written to `header`, a file only this user can read).
std::vector<std::string> curl_common(bool huggingface, TempFile& header) {
  // A connection that goes silent must not hang forever: below 1 KB/s for 60 s
  // ends the attempt (curl exit 28). The download loop resumes it.
  std::vector<std::string> common = {"curl",          "-fL",          "--retry", "5",  "--retry-delay", "3",
                                     "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "60"};
  if (const char* tok = hf_token(); tok && huggingface) {
    // A file only this user can read keeps the token out of the process list.
    std::error_code ec;
    header.path = temp_path("auth");
    { std::ofstream(header.path, std::ios::binary).flush(); }
    fs::permissions(header.path, fs::perms::owner_read | fs::perms::owner_write, ec);
    std::ofstream(header.path, std::ios::binary) << "Authorization: Bearer " << tok << "\n";
    common.insert(common.end(), {"-H", "@" + header.path});
  }
  return common;
}

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// Every file of a Hugging Face repository at a revision (the tree API, all
// pages). DYNALM_TEST_HF_LISTING names a saved listing to use instead, so
// tests run without the network.
Result<std::vector<HfRepoFile>> fetch_hf_listing(const std::string& repo, const std::string& revision,
                                                 const std::vector<std::string>& common) {
  if (const char* mock = std::getenv("DYNALM_TEST_HF_LISTING"); mock && *mock) return parse_hf_tree(read_file(mock));
  std::vector<HfRepoFile> all;
  std::string url = hf_tree_api_url(repo, revision);
  for (int page = 0; page < 50 && !url.empty(); ++page) {
    TempFile body{temp_path("tree")}, headers{temp_path("treeh")};
    std::vector<std::string> cmd = common;
    cmd.insert(cmd.end(), {"-sS", "-D", headers.path, "-o", body.path, url});
    if (const int rc = run_process(cmd); rc != 0) {
      return IoError("could not list the files of " + repo + ": " + curl_error(rc));
    }
    auto files = parse_hf_tree(read_file(body.path));
    if (!files.ok()) return files.status();
    all.insert(all.end(), files->begin(), files->end());
    url = hf_next_page_url(read_file(headers.path));
  }
  return all;
}

// Downloads one GGUF file to `dest` (steps 1-3 below). `probe` checks the
// architecture and tokenizer from the first 256 KiB first (the first part of
// a split file; later parts hold no metadata). `listed_sha` is the SHA-256
// the repository listing gave (the LFS object id), if known. Returns
// std::nullopt when the file is in place, else the exit code to return
// (also the result of --check).
std::optional<int> fetch_gguf(const std::string& url, const fs::path& dest, bool probe, const std::string& listed_sha,
                              const std::vector<std::string>& common, bool force, bool check_only) {
  std::error_code ec;
  if (probe) {
    // 1. Check the header before downloading gigabytes. --max-filesize stops a
    //    server that ignores the range request from sending the whole file.
    std::printf("checking %s\n", url.c_str());
    std::fflush(stdout);
    TempFile probe_file{temp_path("probe")};
    std::vector<std::string> cmd = common;
    cmd.insert(cmd.end(), {"-sS", "--max-filesize", std::to_string(4 * kProbeBytes), "-r",
                           "0-" + std::to_string(kProbeBytes - 1), "-o", probe_file.path, url});
    const int rc = run_process(cmd);
    if (rc == 0) {
      std::vector<char> head(kProbeBytes);
      std::ifstream in(probe_file.path, std::ios::binary);
      in.read(head.data(), static_cast<std::streamsize>(head.size()));
      head.resize(static_cast<size_t>(in.gcount()));
      auto arch = peek_gguf_architecture(std::as_bytes(std::span(head)));
      const auto peek = peek_gguf_header(std::as_bytes(std::span(head)));
      if (arch.ok()) {
        if (find_architecture(*arch) == nullptr) {
          std::fprintf(stderr, "pull: architecture '%s' is not supported by DynaLM, so this model cannot run\n",
                       arch->c_str());
          if (check_only) return 1;
          if (!force) {
            std::fprintf(stderr, "      (supported models: docs/dynalm.md; download anyway with --force)\n");
            return 1;
          }
        } else {
          std::printf("architecture %s: supported\n", arch->c_str());
          // The tokenizer, by the loader's own rule, when its keys are in the header.
          if (peek.ok() && peek->has_tokenizer_model) {
            const Status tok = gguf::check_tokenizer_kind(peek->tokenizer_model, peek->tokenizer_pre);
            if (!tok.ok()) {
              std::fprintf(stderr, "pull: tokenizer not supported by DynaLM (%s), so this model cannot run\n",
                           tok.message().c_str());
              if (check_only || !force) return 1;
            } else {
              std::printf("tokenizer %s%s: supported\n", peek->tokenizer_model.c_str(),
                          peek->has_tokenizer_pre ? (", pre-tokenizer " + peek->tokenizer_pre).c_str() : "");
            }
          } else {
            std::printf("tokenizer: not in the first %zu KiB; it is checked after the download\n", head.size() >> 10);
          }
          if (check_only) return 0;
        }
      } else if (arch.status().code() == StatusCode::kNotFound && check_only) {
        std::printf("could not read the architecture from the file header\n");
        return 1;
      } else if (arch.status().code() == StatusCode::kNotFound) {
        std::printf("note: could not read the architecture from the file header; downloading anyway\n");
      } else {
        std::fprintf(stderr, "pull: %s\n", arch.status().message().c_str());
        return 1;
      }
    } else if (rc == 63 && check_only) {
      std::printf("the server does not support partial downloads; cannot check without downloading\n");
      return 1;
    } else if (rc == 63) {
      std::printf("note: the server does not support partial downloads; skipping the pre-check\n");
    } else {
      std::fprintf(stderr, "pull: %s\n", curl_error(rc).c_str());
      return 1;
    }
  }

  // 2. The checksum Hugging Face publishes for the file (LFS/Xet files only).
  std::string expected_sha = listed_sha;
  if (url.starts_with("https://huggingface.co/")) {
    TempFile head{temp_path("head")};
    std::vector<std::string> hc = common;
    hc.insert(hc.end(), {"-sS", "-I", "-o", head.path, url});
    if (run_process(hc) == 0) {
      const std::string etag = linked_etag_sha256(read_file(head.path));
      if (!etag.empty() && !expected_sha.empty() && etag != expected_sha) {
        std::fprintf(stderr, "pull: the repository listing and the download disagree on the checksum (%s, %s)\n",
                     expected_sha.c_str(), etag.c_str());
        return 1;
      }
      if (expected_sha.empty()) expected_sha = etag;
    }
  }

  // 3. Download to <name>.part (resumable), check it, then rename into place.
  const std::string part = dest.string() + ".part";
  std::printf("downloading to %s\n", dest.string().c_str());
  std::fflush(stdout);
  // Retried here, not with curl's --retry: curl retries from the offset the
  // transfer started at, so a stall would restart the file from the beginning.
  // Each attempt here resumes the partial file (-C -).
  std::vector<std::string> cmd;
  for (size_t i = 0; i < common.size(); ++i) {
    if (common[i] == "--retry" || common[i] == "--retry-delay") {
      ++i;  // and its value
      continue;
    }
    cmd.push_back(common[i]);
  }
  cmd.insert(cmd.end(), {"-#", "-C", "-", "-o", part, url});
  constexpr int kAttempts = 10;
  int dl = 0;
  for (int attempt = 1; attempt <= kAttempts; ++attempt) {
    dl = run_process(cmd);
    if (dl == 0 || !resumable_error(dl) || attempt == kAttempts) break;
    std::fprintf(stderr, "pull: %s; resuming (attempt %d of %d)\n", curl_error(dl).c_str(), attempt + 1, kAttempts);
    std::this_thread::sleep_for(std::chrono::seconds(std::min(3 * attempt, 30)));
  }
  if (dl != 0) {
    std::fprintf(stderr, "pull: %s\n      run the same command again to resume\n", curl_error(dl).c_str());
    return 1;
  }
  if (expected_sha.empty()) {
    std::printf("sha256: the server publishes no checksum for this file; not checked\n");
  } else {
    std::printf("checking sha256\n");
    std::fflush(stdout);
    auto got = sha256_file(part);
    if (!got.ok()) {
      std::fprintf(stderr, "pull: %s\n", got.status().message().c_str());
      return 1;
    }
    if (*got != expected_sha) {
      fs::remove(part, ec);
      std::fprintf(stderr,
                   "pull: the download is corrupt or was changed: sha256 %s, expected %s; the file was deleted, "
                   "run the same command again\n",
                   got->c_str(), expected_sha.c_str());
      return 1;
    }
    std::printf("sha256 %s: ok\n", got->c_str());
  }
  fs::rename(part, dest, ec);
  if (ec) {
    std::fprintf(stderr, "pull: cannot rename %s: %s\n", part.c_str(), ec.message().c_str());
    return 1;
  }
  return std::nullopt;
}

// 4. Full check of what arrived: metadata and every tensor type. For a split
// file, `dest` is the first part (it holds the metadata).
int check_saved(const fs::path& dest, bool found, const std::string& run_ref, std::string* saved_path) {
  auto f = gguf::GgufFile::open(dest.string());
  if (!f.ok()) {
    std::fprintf(stderr, "pull: the downloaded file is not a valid GGUF: %s\n", f.status().to_string().c_str());
    return 1;
  }
  const std::string verdict = gguf_support_status(**f);
  std::printf("%s %s (%.1f MiB): %s\n", found ? "found" : "saved", dest.string().c_str(),
              static_cast<double>((*f)->file().size()) / (1024.0 * 1024.0), verdict.c_str());
  if (verdict == "ok") std::printf("try it:  dynalm run %s\n", run_ref.c_str());
  if (saved_path != nullptr) *saved_path = dest.string();
  return 0;
}

// Quantizations DynaLM cannot load yet: their main tensor type has no kernel
// (gguf.cpp maps it to no DType). Checked before a multi-GB download.
bool quant_unsupported(std::string_view quant) {
  std::string q(quant);
  if (q.starts_with("UD-")) q = q.substr(3);
  for (std::string_view u : {"IQ1_M", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "TQ1_0", "TQ2_0", "MXFP4",
                             "MXFP4_MOE"}) {
    if (q == u) return true;
  }
  return false;
}

// The repository and revision of a registry entry's download link.
Result<std::pair<std::string, std::string>> entry_repo(const RegistryEntry& e) {
  std::string repo, rev;
  if (!hf_repo_of_url(e.url, repo, rev)) {
    return InvalidArgument(std::string(e.name) + " is not hosted on Hugging Face, so it has no other quantizations");
  }
  return std::pair{repo, rev};
}

// dynalm pull <name> --quant Q (or <name>-<q>): the file(s) for that
// quantization from the registry entry's repository.
int pull_quant(const QuantRef& ref, const std::string& dir, bool force, bool check_only, std::string* saved_path) {
  auto rr = entry_repo(*ref.entry);
  if (!rr.ok()) {
    std::fprintf(stderr, "pull: %s\n", rr.status().message().c_str());
    return 1;
  }
  const auto& [repo, rev] = *rr;
  TempFile header;
  const std::vector<std::string> common = curl_common(true, header);
  std::printf("listing the files of %s\n", repo.c_str());
  std::fflush(stdout);
  auto files = fetch_hf_listing(repo, rev, common);
  if (!files.ok()) {
    std::fprintf(stderr, "pull: %s\n", files.status().message().c_str());
    return 1;
  }
  auto pick = pick_quant(*files, ref.quant, ref.entry->file());
  if (!pick.ok()) {
    std::fprintf(stderr, "pull: %s (%s): %s\n", repo.c_str(), std::string(ref.entry->name).c_str(),
                 pick.status().message().c_str());
    return 1;
  }
  const QuantFiles& q = *pick;
  std::printf("pulling %s: %s, %s from %s, %s%.1f GB\n", ref.name().c_str(), std::string(ref.entry->note).c_str(),
              q.quant.c_str(), repo.c_str(),
              q.parts.size() > 1 ? (std::to_string(q.parts.size()) + " parts, ").c_str() : "",
              static_cast<double>(q.size()) / 1e9);
  std::printf("note: %s is not benchmarked. DynaLM measures speed and accuracy only for %s (%s); "
              "this file is checked for integrity (sha256) and support, nothing more.\n",
              ref.name().c_str(), std::string(ref.entry->name).c_str(), std::string(ref.entry->quant).c_str());
  if (quant_unsupported(q.quant)) {
    std::fprintf(stderr, "pull: DynaLM cannot run %s weights yet, so this file would not load\n", q.quant.c_str());
    if (check_only || !force) {
      if (!check_only) std::fprintf(stderr, "      (download anyway with --force)\n");
      return 1;
    }
  }
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (!fs::is_directory(dir, ec)) {
    std::fprintf(stderr, "pull: cannot create directory '%s'\n", dir.c_str());
    return 1;
  }
  bool all_present = true;
  for (size_t i = 0; i < q.parts.size(); ++i) {
    const HfRepoFile& p = q.parts[i];
    const std::string name = url_file_name(p.path);
    const bool safe_name = name.size() > 5 && name.front() != '.' &&
                           std::all_of(name.begin(), name.end(), [](char ch) {
                             return std::isalnum(static_cast<unsigned char>(ch)) || ch == '.' || ch == '-' ||
                                    ch == '_';
                           });
    if (!safe_name) {
      std::fprintf(stderr, "pull: '%s' is not a plain file name (letters, digits, . - _)\n", p.path.c_str());
      return 1;
    }
    const fs::path dest = fs::path(dir) / name;
    const bool present = !check_only && fs::exists(dest, ec);
    if (present && !force) {
      std::printf("%s is already downloaded (use --force to download again)\n", dest.string().c_str());
      continue;
    }
    all_present = false;
    if (q.parts.size() > 1) std::printf("part %zu of %zu\n", i + 1, q.parts.size());
    if (auto rc = fetch_gguf(hf_resolve_url(repo, rev, p.path), dest, i == 0, p.sha256, common, force, check_only)) {
      return *rc;
    }
  }
  return check_saved(fs::path(dir) / url_file_name(q.parts.front().path), all_present, ref.name(), saved_path);
}

// The pull behind cmd_pull and ensure_model; `saved_path` receives the file
// (the first part of a split file) on success.
int pull(std::span<const std::string_view> args, std::string* saved_path) {
  std::string link, dir = models_dir(), quant;
  bool force = false, check_only = false;
  for (size_t i = 0; i < args.size(); ++i) {
    if (args[i] == "--force") force = true;
    else if (args[i] == "--check") check_only = true;
    else if ((args[i] == "-o" || args[i] == "--output") && i + 1 < args.size()) dir = args[++i];
    else if ((args[i] == "-q" || args[i] == "--quant") && i + 1 < args.size()) quant = args[++i];
    else if (args[i] == "-h" || args[i] == "--help") { print_usage(); return 0; }
    else if (link.empty() && !args[i].starts_with("-")) link = args[i];
    else { print_usage(); return 1; }
  }
  if (link.empty()) { print_usage(); return 1; }
  if (!quant.empty()) {
    auto tag = quant_ref_name(link, quant);
    if (!tag.ok()) {
      std::fprintf(stderr, "pull: %s\n", tag.status().message().c_str());
      return 1;
    }
    link = *tag;  // qwen3:8b-q8_0, or a registry name when that quantization has one
  }

  const RegistryEntry* entry = is_model_name(link) ? find_registry_entry(link) : nullptr;
  if (entry == nullptr && is_model_name(link)) {
    if (auto q = parse_quant_ref(link)) return pull_quant(*q, dir, force, check_only, saved_path);
  }
  if (entry != nullptr) {
    std::printf("pulling %s: %s, %s, about %.1f GB\n", std::string(entry->name).c_str(),
                std::string(entry->note).c_str(), std::string(entry->quant).c_str(),
                static_cast<double>(entry->size_bytes) / 1e9);
  }
  auto url = entry != nullptr ? Result<std::string>(std::string(entry->url)) : resolve_model_url(link);
  if (!url.ok()) {
    std::fprintf(stderr, "pull: %s\n", url.status().message().c_str());
    return 1;
  }
  const std::string name = url_file_name(*url);
  // The saved name comes from the link: letters, digits, '.', '-', '_' only,
  // not starting with '.', so no separator ('/' or Windows '\'), drive
  // letter or relative component can move the file out of the model store.
  const bool safe_name = !name.empty() && name.front() != '.' &&
                         std::all_of(name.begin(), name.end(), [](char ch) {
                           return std::isalnum(static_cast<unsigned char>(ch)) || ch == '.' || ch == '-' || ch == '_';
                         });
  if (!safe_name) {
    std::fprintf(stderr, "pull: the file name in the link is not a plain file name (letters, digits, . - _)\n");
    return 1;
  }
  if (name.size() <= 5 || name.substr(name.size() - 5) != ".gguf") {
    std::fprintf(stderr, "pull: '%s' is not a .gguf file (pull downloads single GGUF files)\n", name.c_str());
    return 1;
  }

  std::error_code ec;
  fs::create_directories(dir, ec);
  if (!fs::is_directory(dir, ec)) {
    std::fprintf(stderr, "pull: cannot create directory '%s'\n", dir.c_str());
    return 1;
  }
  const fs::path dest = fs::path(dir) / name;
  const bool present = !check_only && fs::exists(dest, ec);

  TempFile header;
  const std::vector<std::string> common = curl_common(url->starts_with("https://huggingface.co/"), header);
  if (!present || force || check_only) {
    if (auto rc = fetch_gguf(*url, dest, true, "", common, force, check_only)) return *rc;
  } else {
    std::printf("%s is already downloaded (use --force to download again)\n", dest.string().c_str());
  }
  const std::string ref = entry != nullptr ? std::string(entry->name) : "\"" + dest.generic_string() + "\"";
  return check_saved(dest, present && !force, ref, saved_path);
}

}  // namespace

int cmd_pull(std::span<const std::string_view> args) { return pull(args, nullptr); }

int list_model_quants(std::string_view name, bool as_json) {
  const RegistryEntry* entry = find_registry_entry(name);
  if (entry == nullptr) {
    if (auto q = parse_quant_ref(name)) entry = q->entry;
  }
  if (entry == nullptr) {
    std::fprintf(stderr, "models: unknown model '%.*s' (dynalm models --available lists the names)\n",
                 static_cast<int>(name.size()), name.data());
    return 1;
  }
  auto rr = entry_repo(*entry);
  if (!rr.ok()) {
    std::fprintf(stderr, "models: %s\n", rr.status().message().c_str());
    return 1;
  }
  const auto& [repo, rev] = *rr;
  TempFile header;
  auto files = fetch_hf_listing(repo, rev, curl_common(true, header));
  if (!files.ok()) {
    std::fprintf(stderr, "models: %s\n", files.status().message().c_str());
    return 1;
  }
  const std::vector<QuantFiles> groups = group_quants(*files);
  // One row per quantization: the registry file's variant when there are several.
  const std::string want = quant_stem(entry->file());
  std::vector<const QuantFiles*> rows;
  for (const QuantFiles& g : groups) {
    auto same = std::find_if(rows.begin(), rows.end(), [&](const QuantFiles* r) { return r->quant == g.quant; });
    if (same == rows.end()) rows.push_back(&g);
    else if (g.stem == want) *same = &g;
  }
  const auto row_name = [&](const QuantFiles& g) {
    auto tag = quant_ref_name(entry->name, g.quant);
    return tag.ok() ? *tag : std::string(entry->name);
  };
  const auto row_status = [&](const QuantFiles& g) -> std::string {
    const std::string n = row_name(g);
    if (find_registry_entry(n) != nullptr) return "benchmarked";
    if (quant_unsupported(g.quant)) return "cannot run yet";
    return "not benchmarked";
  };
  if (as_json) {
    json::Array out;
    for (const QuantFiles* g : rows) {
      json::Array parts;
      for (const HfRepoFile& p : g->parts) {
        parts.emplace_back(json::Object{{"path", p.path}, {"size_bytes", p.size}, {"sha256", p.sha256}});
      }
      out.emplace_back(json::Object{{"name", row_name(*g)},
                                    {"quant", g->quant},
                                    {"repo", repo},
                                    {"size_bytes", g->size()},
                                    {"status", row_status(*g)},
                                    {"files", json::Value(std::move(parts))}});
    }
    std::printf("%s\n", json::dump(json::Value(std::move(out))).c_str());
    return 0;
  }
  std::printf("%s: %s (%s)\n\n", std::string(entry->name).c_str(), repo.c_str(), rev.c_str());
  int w = 4;
  for (const QuantFiles* g : rows) w = std::max(w, static_cast<int>(row_name(*g).size()));
  std::printf("%-*s %-12s %9s %6s  %s\n", w, "NAME", "QUANT", "SIZE", "PARTS", "STATUS");
  for (const QuantFiles* g : rows) {
    char size[32];
    std::snprintf(size, sizeof(size), "%.1f GB", static_cast<double>(g->size()) / 1e9);
    std::printf("%-*s %-12s %9s %6zu  %s\n", w, row_name(*g).c_str(), g->quant.c_str(), size, g->parts.size(),
                row_status(*g).c_str());
  }
  std::printf("\nPull one:  dynalm pull %s --quant <QUANT>\n", std::string(entry->name).c_str());
  return 0;
}

Result<std::string> ensure_model(std::string_view ref, bool pull_if_missing) {
  auto r = resolve_model(ref);
  if (!r.ok()) return r.status();
  if (r->downloaded && !r->quant.empty()) {
    std::fprintf(stderr, "note: %s is not benchmarked (DynaLM measures %s only)\n",
                 QuantRef{r->entry, r->quant}.name().c_str(), std::string(r->entry->quant).c_str());
  }
  if (r->downloaded) return r->path;
  const std::string name = r->quant.empty() ? std::string(r->entry->name) : QuantRef{r->entry, r->quant}.name();
  if (!pull_if_missing) return NotFound("model " + name + " is not downloaded; run: dynalm pull " + name);
  std::printf("%s is not downloaded yet\n", name.c_str());
  const std::string_view args[] = {name};
  std::string saved;
  if (pull(args, &saved) != 0 || saved.empty()) return IoError("could not download " + name);
  return saved;
}

}  // namespace dynalm::cli
