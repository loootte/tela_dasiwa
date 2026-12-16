#include "core/fetch.h"

#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/sha256.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <fstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tela::fetch {
namespace {

namespace fs = std::filesystem;
std::atomic<bool> g_offline{false};
thread_local int tl_offline = 0;
constexpr const char* k_curl_bin = os::k_is_windows ? "curl.exe" : "curl";

bool has_ctrl(std::string_view s) noexcept {
  return std::any_of(s.begin(), s.end(), [](unsigned char c) { return c < 0x20u || c == 0x7fu; });
}
bool is_digits(std::string_view s) noexcept {
  return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
}
int hex_nibble(char c) noexcept {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  return (c >= 'A' && c <= 'F') ? 10 + (c - 'A') : -1;
}
bool starts_with_ci(std::string_view s, std::string_view pfx) noexcept {
  return s.size() >= pfx.size() && std::equal(pfx.begin(), pfx.end(), s.begin(), [](unsigned char a, unsigned char b) {
    return std::tolower(a) == std::tolower(b);
  });
}

std::string url_decode(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '%' && i + 2 < s.size()) {
      const int hi = hex_nibble(s[i + 1]), lo = hex_nibble(s[i + 2]);
      if (hi >= 0 && lo >= 0) { out.push_back(static_cast<char>((hi << 4) | lo)); i += 2; continue; }
    }
    out.push_back(s[i]);
  }
  return out;
}

std::string parse_https_host(std::string_view url, std::string_view* after_auth = nullptr) {
  if (!starts_with_ci(url, "https://") || has_ctrl(url)) return {};
  const std::string_view rest = url.substr(8);
  const std::size_t end = rest.find_first_of("/?#");
  const std::string_view auth = rest.substr(0, end);
  if (auth.empty() || auth.find_first_of("@\\") != std::string_view::npos) return {};
  if (after_auth) *after_auth = (end == std::string_view::npos) ? std::string_view{} : rest.substr(end);
  return parse::ascii_lower(auth);
}

std::string curl_quote(std::string_view s) {
  std::string out = "\"";
  out.reserve(s.size() + 2);
  for (char c : s) {
    if (c == '\\' || c == '"') out.push_back('\\');
    out.push_back(c);
  }
  return out + "\"";
}

std::string build_curl_config(std::string_view url, ParsedUrl::Host host) {
  std::string raw = host == ParsedUrl::Host::huggingface ? os::env_var("HF_TOKEN") : os::env_var("CIVITAI_TOKEN");
  if (host == ParsedUrl::Host::huggingface && raw.empty()) raw = os::env_var("HUGGING_FACE_HUB_TOKEN");
  const std::string_view tok = parse::trim(raw);
  std::string cfg = "url = " + curl_quote(url) + "\n";
  if (!tok.empty() && !has_ctrl(tok)) cfg += "header = " + curl_quote("Authorization: Bearer " + std::string(tok)) + "\n";
  return cfg;
}

std::string hash_file_sha256(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("fetch: cannot read downloaded file " + parse::utf8_from_path(path));
  std::vector<char> buf(std::size_t(1) << 20);
  Sha256 sha;
  while (in) {
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    if (const std::streamsize got = in.gcount(); got > 0) sha.update(buf.data(), static_cast<std::size_t>(got));
  }
  return sha.hex();
}

std::string query_civitai_json(std::string_view api_url) {
  const std::vector<std::string> args = {
      k_curl_bin, "-sSfL", "--proto", "=https", "--proto-redir", "=https", "-g",
      "--connect-timeout", "15", "--max-time", "30", "-K", "-",
  };
  const std::string cfg = build_curl_config(api_url, ParsedUrl::Host::civitai);
  os::Process proc(args, true, true);
  proc.write_all(cfg.data(), cfg.size());
  proc.close_stdin();
  const auto body = proc.read_all(35000);
  if (const int code = proc.finish(5000); code != 0)
    throw std::runtime_error("fetch: Civitai API request failed (curl exit " + std::to_string(code) + ") for " + std::string(api_url));
  return std::string(body.begin(), body.end());
}

void run_curl_download(std::string_view dl_url, std::string_view display_url, ParsedUrl::Host host,
                       const fs::path& part_path, int max_time_s = 0,
                       const std::atomic<bool>* cancel = nullptr) {
  const bool background = cancel != nullptr;
  auto is_cancelled = [&] { return cancel && cancel->load(std::memory_order_acquire); };
  if (is_cancelled()) throw std::runtime_error("fetch: download cancelled for " + std::string(display_url));
  const std::string cfg = build_curl_config(dl_url, host);
  auto run = [&](bool resume) {
    std::vector<std::string> args = {
        k_curl_bin, "-fSL", "--proto", "=https", "--proto-redir", "=https", "-g",
        "--retry", background ? "0" : (max_time_s > 0 ? "1" : "3"), "--retry-delay", "2", "--connect-timeout", "15",
        background ? "-sS" : "--progress-bar", "-K", "-", "-o", parse::utf8_from_path(part_path),
    };
    if (max_time_s > 0) {
      args.insert(args.begin() + 2, {"--max-time", std::to_string(max_time_s)});
    }
    if (resume) args.insert(args.begin() + 2, {"-C", "-"});
    return os::run_subprocess_stdin(args, cfg.data(), cfg.size(), cancel);
  };
  std::error_code ec;
  const bool had_part = fs::exists(part_path, ec) && !ec;
  int code = run(true);
  if (is_cancelled()) throw std::runtime_error("fetch: download cancelled for " + std::string(display_url));
  if ((code == 22 || code == 33) && had_part) {
    fs::remove(part_path, ec);
    code = run(false);
    if (is_cancelled()) throw std::runtime_error("fetch: download cancelled for " + std::string(display_url));
  }
  if (code != 0)
    throw std::runtime_error("fetch: download failed (curl exit " + std::to_string(code) + ") for " + std::string(display_url));
}

ParsedUrl build_hf_url(std::string_view owner, std::string_view repo, std::string_view rev,
                       std::span<const std::string_view> segs, std::string_view raw_url) {
  auto bad = [](std::string_view s) { return s.empty() || s == "." || s == ".."; };
  if (bad(owner) || bad(repo) || bad(rev) || segs.empty())
    throw std::runtime_error("fetch: invalid HuggingFace URL '" + std::string(raw_url) + "'");
  std::string file_path;
  for (std::string_view seg : segs) {
    if (bad(seg)) throw std::runtime_error("fetch: invalid path segment in '" + std::string(raw_url) + "'");
    if (!file_path.empty()) file_path.push_back('/');
    file_path.append(seg);
  }
  return {ParsedUrl::Host::huggingface,
          "https://huggingface.co/" + std::string(owner) + "/" + std::string(repo) + "/resolve/" + std::string(rev) + "/" + file_path,
          sanitize_filename(url_decode(segs.back())), {}};
}

}

bool is_url(std::string_view spec) noexcept {
  return starts_with_ci(spec, "https://") || starts_with_ci(spec, "http://") || starts_with_ci(spec, "hf://");
}
bool is_offline() noexcept {
  return tl_offline != 0 ? (tl_offline > 0) : (g_offline.load(std::memory_order_acquire) || parse::bool_env("TELA_OFFLINE").value_or(false));
}
void set_offline(bool offline) noexcept { g_offline.store(offline, std::memory_order_release); }
ScopedOffline::ScopedOffline(bool offline) noexcept : prev_(tl_offline) { tl_offline = offline ? 1 : -1; }
ScopedOffline::~ScopedOffline() noexcept { tl_offline = prev_; }

std::string sanitize_filename(std::string_view raw) {
  if (raw.empty() || raw == "." || raw == "..")
    throw std::runtime_error("fetch: invalid filename '" + std::string(raw) + "'");
  for (unsigned char c : raw)
    if (c < 0x20u || c == 0x7fu || c == '/' || c == '\\' || c == ':')
      throw std::runtime_error("fetch: unsafe character in filename '" + std::string(raw) + "'");
  return std::string(raw);
}

ParsedUrl parse_url(std::string_view raw_url) {
  if (raw_url.empty() || has_ctrl(raw_url))
    throw std::runtime_error("fetch: invalid model URL (empty or contains control characters)");
  if (starts_with_ci(raw_url, "http://"))
    throw std::runtime_error("fetch: only https:// and hf:// model URLs are supported (got http://)");
  if (starts_with_ci(raw_url, "hf://")) {
    const std::string_view rest = raw_url.substr(5);
    const auto segs = parse::split(rest.substr(0, rest.find_first_of("?#")), '/');
    if (segs.size() < 3 || segs[0].find_first_of("@:") != std::string_view::npos)
      throw std::runtime_error("fetch: expected hf://<owner>/<repo>[@<rev>]/<path/to/file>, got '" + std::string(raw_url) + "'");
    std::string_view repo = segs[1], rev = "main";
    if (const std::size_t at = segs[1].find('@'); at != std::string_view::npos) {
      repo = segs[1].substr(0, at);
      rev = segs[1].substr(at + 1);
      if (rev.find('@') != std::string_view::npos) throw std::runtime_error("fetch: invalid HuggingFace repo/rev in '" + std::string(raw_url) + "'");
    }
    return build_hf_url(segs[0], repo, rev, std::span(segs).subspan(2), raw_url);
  }
  if (!starts_with_ci(raw_url, "https://"))
    throw std::runtime_error("fetch: only https:// and hf:// model URLs are supported");

  std::string_view after_auth;
  const std::string host = parse_https_host(raw_url, &after_auth);
  if (host.empty()) throw std::runtime_error("fetch: invalid URL authority in '" + std::string(raw_url) + "'");
  const std::string_view no_frag = after_auth.substr(0, after_auth.find('#'));
  const std::size_t q = no_frag.find('?');
  std::string_view path = no_frag.substr(0, q), query = (q == std::string_view::npos) ? std::string_view{} : no_frag.substr(q + 1);
  if (!path.empty() && path.front() == '/') path.remove_prefix(1);

  if (host == "huggingface.co") {
    const auto segs = parse::split(path, '/');
    if (segs.size() < 5 || (segs[2] != "resolve" && segs[2] != "blob"))
      throw std::runtime_error("fetch: expected https://huggingface.co/<owner>/<repo>/resolve/<rev>/<path/to/file>, got '" + std::string(raw_url) + "'");
    return build_hf_url(segs[0], segs[1], segs[3], std::span(segs).subspan(4), raw_url);
  }
  if (host == "civitai.com" || host == "civitai.red") {
    while (!path.empty() && path.back() == '/') path.remove_suffix(1);
    const auto segs = parse::split(path, '/');
    if ((segs.size() == 2 || segs.size() == 3) && segs[0] == "models" && is_digits(segs[1])) {
      std::string vid;
      for (std::string_view kv : parse::split(query, '&'))
        if (kv.starts_with("modelVersionId=")) { vid = std::string(kv.substr(15)); break; }
      if (!vid.empty() && !is_digits(vid)) throw std::runtime_error("fetch: invalid Civitai modelVersionId '" + vid + "'");
      return {ParsedUrl::Host::civitai, "https://" + host + "/api/v1/models/" + std::string(segs[1]), {}, std::move(vid)};
    }
    if (segs.size() == 4 && segs[0] == "api" && segs[1] == "download" && segs[2] == "models" && is_digits(segs[3]))
      return {ParsedUrl::Host::civitai, "https://" + host + "/api/v1/model-versions/" + std::string(segs[3]), {}, std::string(segs[3])};
    throw std::runtime_error("fetch: expected https://" + host + "/models/<id>[?modelVersionId=<vid>] or https://" + host + "/api/download/models/<version_id>, got '" + std::string(raw_url) + "'");
  }
  throw std::runtime_error("fetch: unsupported host '" + host + "' (supported: huggingface.co, civitai.com, civitai.red)");
}

CivitaiAsset select_civitai_asset(std::string_view json_body, std::string_view version_id) {
  nlohmann::json doc;
  try { doc = nlohmann::json::parse(json_body); }
  catch (const std::exception& e) { throw std::runtime_error(std::string("fetch: invalid Civitai API JSON: ") + e.what()); }
  if (!doc.is_object()) throw std::runtime_error("fetch: unexpected Civitai API JSON (expected object)");

  const nlohmann::json* ver = nullptr;
  if (doc.contains("modelVersions") && doc["modelVersions"].is_array()) {
    const auto& vers = doc["modelVersions"];
    if (vers.empty()) throw std::runtime_error("fetch: Civitai model has no versions");
    if (version_id.empty()) ver = &vers[0];
    else {
      for (const auto& v : vers) {
        if (!v.is_object() || !v.contains("id")) continue;
        const std::string vid = v["id"].is_number_unsigned() ? std::to_string(v["id"].get<std::uint64_t>())
                                : v["id"].is_number_integer() ? std::to_string(v["id"].get<std::int64_t>())
                                : v["id"].is_string()         ? v["id"].get<std::string>() : std::string{};
        if (vid == version_id) { ver = &v; break; }
      }
      if (!ver) throw std::runtime_error("fetch: Civitai modelVersionId " + std::string(version_id) + " not found");
    }
  } else if (doc.contains("files") && doc["files"].is_array()) ver = &doc;
  else throw std::runtime_error("fetch: unexpected Civitai API response (missing files)");
  if (!ver->is_object() || !ver->contains("files") || !(*ver)["files"].is_array() || (*ver)["files"].empty())
    throw std::runtime_error("fetch: Civitai version has no downloadable files");

  const nlohmann::json* best = nullptr;
  int best_rank = -1;
  for (const auto& f : (*ver)["files"]) {
    if (!f.is_object() || !f.contains("name") || !f["name"].is_string() || !f.contains("downloadUrl") || !f["downloadUrl"].is_string()) continue;
    const std::string name = f["name"].get<std::string>(), url = f["downloadUrl"].get<std::string>();
    if (name.empty() || url.empty()) continue;
    const bool primary = f.contains("primary") && f["primary"].is_boolean() && f["primary"].get<bool>();
    const bool st = parse::ascii_lower(name).ends_with(".safetensors");
    const int rank = (primary && st) ? 3 : (st ? 2 : (primary ? 1 : 0));
    if (rank > best_rank) { best_rank = rank; best = &f; }
  }
  if (!best) throw std::runtime_error("fetch: Civitai version has no valid file entries");

  CivitaiAsset asset{(*best)["downloadUrl"].get<std::string>(), sanitize_filename((*best)["name"].get<std::string>()), {}};
  const std::string h = parse_https_host(asset.download_url);
  const bool civitai_ok = h == "civitai.com" || h == "civitai.red" ||
                          (!h.empty() && h.front() != '.' && h.find(':') == std::string::npos &&
                           (h.ends_with(".civitai.com") || h.ends_with(".civitai.red")));
  if (!civitai_ok)
    throw std::runtime_error("fetch: Civitai file downloadUrl must be an https:// civitai.com or civitai.red URL");
  if (best->contains("hashes") && (*best)["hashes"].is_object()) {
    const auto& hs = (*best)["hashes"];
    const char* key = hs.contains("SHA256") ? "SHA256" : (hs.contains("sha256") ? "sha256" : nullptr);
    if (key && hs[key].is_string()) {
      const std::string s = parse::ascii_lower(parse::trim(hs[key].get<std::string>()));
      if (s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) { return hex_nibble(c) >= 0; })) asset.sha256_hex = s;
    }
  }
  return asset;
}

void verify_downloaded_file(const fs::path& path, std::string_view filename) {
  const std::string low = parse::ascii_lower(filename);
  if (!low.ends_with(".safetensors") && !low.ends_with(".gguf")) return;
  std::ifstream in(path, std::ios::binary);
  if (!in) return;
  char buf[64]{};
  in.read(buf, sizeof(buf));
  std::string_view head(buf, static_cast<std::size_t>(in.gcount()));
  auto reject = [&](std::string msg) { in.close(); std::error_code ec; fs::remove(path, ec); throw std::runtime_error(msg); };
  if (head.empty()) reject("fetch: downloaded file is empty for " + std::string(filename));
  if (head.starts_with("\xEF\xBB\xBF")) head.remove_prefix(3);
  head = parse::trim(head);
  if (starts_with_ci(head, "<!doctype") || starts_with_ci(head, "<html"))
    reject("fetch: download returned HTML instead of model weights (set CIVITAI_TOKEN or HF_TOKEN for gated/login-required models)");
}

fs::path resolve_url(std::string_view url, std::string_view folder, std::span<const parse::ModelRoot> roots,
                     std::string_view role, bool emit_log, int max_time_s, const std::atomic<bool>* cancel) {
  const ParsedUrl parsed = parse_url(url);
  const fs::path sub = parse::path_from_utf8(folder);
  const bool first_writable = !roots.empty() && !roots.front().dir.empty() &&
                              std::string_view(roots.front().source ? roots.front().source : "") != "comfyui";
  const fs::path write_base = first_writable ? roots.front().dir : parse::writable_models_dir();
  auto try_cache = [&](std::string_view fname) -> fs::path {
    std::error_code ec;
    const fs::path leaf = parse::path_from_utf8(fname);
    for (const parse::ModelRoot& r : roots)
      if (!r.dir.empty())
        if (const fs::path c = r.dir / sub / leaf; fs::is_regular_file(c, ec) && !ec) {
          if (emit_log) log("model", std::string(role) + "=" + parse::utf8_from_path(c) + " [" + r.source + ", url]");
          return c;
        }
    if (!write_base.empty())
      if (const fs::path c = write_base / sub / leaf; fs::is_regular_file(c, ec) && !ec) {
        if (emit_log) log("model", std::string(role) + "=" + parse::utf8_from_path(c) + " [cached, url]");
        return c;
      }
    return {};
  };

  if (!parsed.filename.empty())
    if (const fs::path hit = try_cache(parsed.filename); !hit.empty()) return hit;
  if (is_offline())
    throw std::runtime_error("fetch: remote model download disabled (--offline / TELA_OFFLINE=1): " + std::string(url));

  std::string dl_url = parsed.url, filename = parsed.filename, sha256_hex;
  if (parsed.host == ParsedUrl::Host::civitai) {
    const CivitaiAsset asset = select_civitai_asset(query_civitai_json(parsed.url), parsed.civitai_version_id);
    if (const fs::path hit = try_cache(asset.filename); !hit.empty()) return hit;
    dl_url = asset.download_url; filename = asset.filename; sha256_hex = asset.sha256_hex;
  }

  if (write_base.empty())
    throw std::runtime_error("fetch: no writable models directory (set TELA_MODELS or pass --models)");
  const fs::path dst_dir = write_base / sub;
  fs::create_directories(dst_dir);
  const fs::path dst_path = dst_dir / parse::path_from_utf8(filename);
  const fs::path part_path = parse::path_from_utf8(parse::utf8_from_path(dst_path) + ".part");
  if (cancel && cancel->load(std::memory_order_acquire))
    throw std::runtime_error("fetch: download cancelled for " + std::string(url));
  if (emit_log) log("fetch", "downloading " + filename + " -> " + parse::utf8_from_path(dst_path));
  run_curl_download(dl_url, url, parsed.host, part_path, max_time_s, cancel);
  if (cancel && cancel->load(std::memory_order_acquire))
    throw std::runtime_error("fetch: download cancelled for " + std::string(url));
  verify_downloaded_file(part_path, filename);
  if (!sha256_hex.empty()) {
    if (const std::string got = hash_file_sha256(part_path); got != sha256_hex) {
      std::error_code ec;
      fs::remove(part_path, ec);
      throw std::runtime_error("fetch: SHA256 mismatch for " + filename + " (expected " + sha256_hex + ", got " + got + ")");
    }
  }
  os::atomic_replace(part_path, dst_path, true);
  if (emit_log) log("model", std::string(role) + "=" + parse::utf8_from_path(dst_path) + " [downloaded]");
  return dst_path;
}

}
