#include "render_spec.h"

#include "core/base64.h"
#include "core/safetensors.h"
#include "output_name.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <random>

namespace tela::cli {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_max_prompt_bytes = 1u << 20;
constexpr std::int64_t k_fallback_model_created = 1700000000;

std::string normalize_key(std::string_view key) {
  std::string out = ascii_lower(key);
  std::replace(out.begin(), out.end(), '_', '-');
  if (out == "dials") out = "dial";
  return out;
}

std::string pick_upload_ext(std::string_view filename, std::string_view content_type, std::string_view fallback,
                            bool allow_latent = false) {
  static constexpr std::string_view k_exts[] = {
      ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".mp4", ".mov", ".mkv", ".webm", ".avi",
      ".wav", ".mp3", ".flac", ".ogg",  ".m4a", ".aac",
  };
  const std::string low = ascii_lower(parse::trim(content_type.substr(0, content_type.find(';'))));
  if (allow_latent && (low == "application/x-safetensors" || low == "application/vnd.safetensors"))
    return ".safetensors";
  if (!filename.empty()) {
    const std::string ext = ascii_lower(parse::utf8_from_path(parse::path_from_utf8(filename).extension()));
    if (allow_latent && ext == ".safetensors") return ext;
    if (std::find(std::begin(k_exts), std::end(k_exts), ext) != std::end(k_exts)) return ext;
  }
  static constexpr std::pair<std::string_view, std::string_view> k_mimes[] = {
      {"image/png", ".png"},   {"image/jpeg", ".jpg"},     {"image/jpg", ".jpg"},   {"image/webp", ".webp"},
      {"image/bmp", ".bmp"},   {"video/mp4", ".mp4"},      {"video/quicktime", ".mov"}, {"video/webm", ".webm"},
      {"audio/wav", ".wav"},   {"audio/x-wav", ".wav"},    {"audio/mpeg", ".mp3"},  {"audio/flac", ".flac"},
      {"audio/ogg", ".ogg"},
  };
  for (const auto& [m, e] : k_mimes)
    if (low == m) return std::string(e);
  return std::string(fallback);
}

void write_bytes_atomic(const fs::path& path, std::string_view data) {
  std::FILE* fp = os::open_file_write(path);
  const bool ok = fp != nullptr && (data.empty() || std::fwrite(data.data(), 1, data.size(), fp) == data.size());
  const bool closed = fp == nullptr || std::fclose(fp) == 0;
  if (!ok || !closed) {
    std::error_code ec;
    fs::remove(path, ec);
    throw std::runtime_error("cannot write temporary file: " + path.string());
  }
}

std::uint64_t parse_window_scope(std::string_view text, const std::string& full_spec) {
  auto bad = [&](std::string_view reason) -> std::uint64_t {
    throw BadRequest("--ref window scope ':" + std::string(text) + "' in '" + full_spec + "': " + std::string(reason), "refs");
  };
  if (text.size() < 2 || (text[0] != 'w' && text[0] != 'W')) return bad("expected :w<n>, :w<a>-<b>, or :w<a>,<b>");
  std::uint64_t mask = 0;
  for (std::string_view rest = text.substr(1);;) {
    const std::size_t comma = rest.find(',');
    const std::string_view item = rest.substr(0, comma);
    const std::size_t dash = item.find('-');
    int lo = -1, hi = -1;
    const bool ok = dash == std::string_view::npos
                        ? (read_integer(item, lo) && (hi = lo, true))
                        : (read_integer(item.substr(0, dash), lo) && read_integer(item.substr(dash + 1), hi));
    if (!ok || lo < 0 || hi < lo || hi >= 64) return bad("indices must satisfy 0 <= start <= end <= 63");
    for (int i = lo; i <= hi; ++i) mask |= std::uint64_t(1) << i;
    if (comma == std::string_view::npos) return mask;
    rest.remove_prefix(comma + 1);
  }
}

double parse_finite_double(std::string_view param, std::string_view value) {
  double out = 0.0;
  const auto [stop, ec] = std::from_chars(value.data(), value.data() + value.size(), out);
  if (ec != std::errc{} || stop != value.data() + value.size() || !std::isfinite(out))
    throw BadRequest("'" + std::string(param) + "' must be a finite number", std::string(param));
  return out;
}

std::string json_scalar_to_string(std::string_view param, const nlohmann::json& v) {
  if (v.is_string()) return v.get<std::string>();
  if (v.is_boolean()) return v.get<bool>() ? "on" : "off";
  if (v.is_number_integer()) return std::to_string(v.get<std::int64_t>());
  if (v.is_number_unsigned()) return std::to_string(v.get<std::uint64_t>());
  if (v.is_number_float()) {
    if (!std::isfinite(v.get<double>())) throw BadRequest("'" + std::string(param) + "' must be finite", std::string(param));
    return v.dump();
  }
  throw BadRequest("'" + std::string(param) + "' must be a scalar value", std::string(param));
}

bool is_bare_asset_spec(std::string_view value, bool allow_colon_suffix) noexcept {
  if (parse::has_drive_prefix(value) || value.find("..") != std::string_view::npos ||
      value.find('/') != std::string_view::npos || value.find('\\') != std::string_view::npos)
    return false;
  const std::size_t first_colon = value.find(':');
  const std::string_view base = allow_colon_suffix ? value.substr(0, first_colon) : value;
  if (base.empty() || !parse::is_bare_filename(parse::path_from_utf8(base))) return false;
  if (allow_colon_suffix && first_colon != std::string_view::npos) {
    std::size_t pos = first_colon + 1;
    while (pos <= value.size()) {
      const std::size_t next = value.find(':', pos);
      const std::string_view tok = value.substr(pos, next == std::string_view::npos ? next : next - pos);
      if (const std::size_t eq = tok.find('='); eq != std::string_view::npos) {
        const std::string_view mv = tok.substr(eq + 1);
        if (parse::has_drive_prefix(mv) || mv.find(':') != std::string_view::npos) return false;
        if (next != std::string_view::npos && mv.size() == 1 &&
            std::isalpha(static_cast<unsigned char>(mv[0])) != 0)
          return false;
      }
      if (next == std::string_view::npos) break;
      pos = next + 1;
    }
  }
  return true;
}

std::optional<engine::ProbedModel> probe_in_roots(std::string_view model, std::span<const parse::ModelRoot> roots) {
  if (model.empty()) return std::nullopt;
  std::error_code ec;
  const fs::path model_name = parse::path_from_utf8(model);
  const fs::path model_st = parse::path_from_utf8(std::string(model) + ".safetensors");
  for (const parse::ModelRoot& rt : roots) {
    if (rt.dir.empty()) continue;
    for (const char* folder : {"diffusion_models", "upscale_models"}) {
      for (const fs::path& cand : {rt.dir / folder / model_name, rt.dir / folder / model_st}) {
        if (fs::exists(cand, ec))
          if (auto p = probe_cached(cand)) return p;
      }
    }
  }
  for (const engine::Family& f : engine::families()) {
    if (!f.resolve_alias) continue;
    if (const fs::path hit = f.resolve_alias(model, roots); !hit.empty())
      if (auto p = probe_cached(hit)) return p;
  }
  return std::nullopt;
}

void normalize_prompt_file_bytes(std::string& text, const fs::path& file) {
  if (text.starts_with("\xEF\xBB\xBF")) text.erase(0, 3);
  else if (text.starts_with("\xFF\xFE") || text.starts_with("\xFE\xFF"))
    throw std::runtime_error("prompt file is UTF-16; save as UTF-8: " + parse::utf8_from_path(file));
  if (!parse::is_valid_utf8(text) || text.find('\0') != std::string::npos)
    throw std::runtime_error("prompt file is not valid UTF-8; save as UTF-8: " + parse::utf8_from_path(file));
  for (std::size_t r = 0, w = 0;;) {
    if (r == text.size()) { text.resize(w); break; }
    if (text[r] == '\r') { if (r + 1 < text.size() && text[r + 1] == '\n') ++r; text[w++] = '\n'; }
    else text[w++] = text[r];
    ++r;
  }
  const auto end = text.find_last_not_of(" \t\r\n");
  text.resize(end == std::string::npos ? 0 : end + 1);
}

bool is_digits(std::string_view sv) {
  if (sv.empty()) return false;
  for (char ch : sv)
    if (ch < '0' || ch > '9') return false;
  return true;
}

bool is_signed_digits(std::string_view sv) {
  if (sv.empty()) return false;
  return is_digits(sv[0] == '-' ? sv.substr(1) : sv);
}

bool is_extend_modifier(std::string_view sfx) {
  return sfx == "soft" || sfx == "audio" || sfx == "no-audio" || sfx == "no_audio" || is_digits(sfx) ||
         (sfx.starts_with("at=") && is_signed_digits(sfx.substr(3)));
}

}

std::pair<std::string_view, std::string_view> split_media_option_modifiers(std::string_view value,
                                                                            std::string_view key) {
  const bool extend = ascii_lower(key) == "extend";
  std::size_t end = value.size();
  const std::size_t sep = value.find_last_of("/\\");
  const bool drive_relative =
      value.size() > 1 && value[1] == ':' && std::isalpha(static_cast<unsigned char>(value[0])) != 0;
  while (true) {
    const std::size_t colon = value.substr(0, end).rfind(':');
    if (colon == std::string_view::npos) break;
    if (drive_relative && colon == 1) break;
    if (sep != std::string_view::npos && colon <= sep) break;
    const std::string sfx = ascii_lower(value.substr(colon + 1, end - colon - 1));
    if (sfx == "invert" || sfx.starts_with("grow=") || sfx.starts_with("feather=") ||
        (extend && is_extend_modifier(sfx))) {
      end = colon;
    } else {
      break;
    }
  }
  return {value.substr(0, end), value.substr(end)};
}

fs::path extract_media_option_path(std::string_view value, std::string_view key) {
  const std::string low = ascii_lower(value);
  if (low.empty() || low == "off" || low == "none") return {};
  return parse::path_from_utf8(split_media_option_modifiers(value, key).first);
}

namespace base64 {

std::string encode(std::string_view input) { return tela::base64::encode(input); }

std::string decode(std::string_view input) {
  try {
    return tela::base64::decode_string(input);
  } catch (const std::runtime_error& e) {
    throw BadRequest(e.what());
  }
}

}

void ScopedTempFiles::clear() noexcept {
  for (const fs::path& p : paths) { std::error_code ec; fs::remove(p, ec); }
  paths.clear();
}

std::string MediaResolver::resolve_prompt(std::string_view param, std::string_view value, bool strict_at_reject) const {
  if (policy == SpecPolicy::local_fs) {
    try {
      return resolve_prompt_text(std::string(value), param);
    } catch (const BadRequest&) {
      throw;
    } catch (const std::exception& e) {
      throw BadRequest(e.what(), std::string(param), 400, "invalid_value");
    }
  }
  if (value.size() > k_max_prompt_bytes)
    throw BadRequest("'" + std::string(param) + "' exceeds 1 MiB limit", std::string(param), 400, "invalid_value");
  const std::string_view trimmed = parse::trim(value);
  if (!trimmed.empty() && trimmed.front() == '@' &&
      (strict_at_reject || trimmed.size() == 1 || trimmed[1] == '/' || trimmed[1] == '\\' || trimmed[1] == '.' ||
       trimmed[1] == '~'))
    throw BadRequest("@file prompts are not allowed over HTTP", std::string(param), 400, "invalid_value");
  return std::string(value);
}

std::string MediaResolver::materialize_upload(std::string_view param, std::string_view bytes, std::string_view filename,
                                              std::string_view content_type, std::string_view fallback_ext) const {
  if (bytes.empty()) throw BadRequest("'" + std::string(param) + "' upload is empty", std::string(param));
  if (work_dir.empty() || !temps) throw std::runtime_error("media upload work_dir is not configured");
  const std::string ext = pick_upload_ext(filename, content_type, fallback_ext, normalize_key(param) == "canvas");
  const std::uint64_t n = seq ? (seq->fetch_add(1, std::memory_order_relaxed) + 1) : random_seed();
  const fs::path dst = work_dir / ("in_" + std::to_string(n) + "_" + std::to_string(random_seed()) + ext);
  write_bytes_atomic(dst, bytes);
  temps->paths.push_back(dst);
  return dst.string();
}

std::string MediaResolver::resolve_media(std::string_view param, std::string_view value, std::string_view fallback_ext) const {
  if (value.empty()) throw BadRequest("'" + std::string(param) + "' must not be empty", std::string(param));
  if (value.starts_with("data:")) {
    const std::size_t comma = value.find(',');
    if (comma == std::string_view::npos) throw BadRequest("malformed data URI for '" + std::string(param) + "'", std::string(param));
    const std::string_view meta = value.substr(5, comma - 5);
    if (ascii_lower(meta).find(";base64") == std::string::npos)
      throw BadRequest("data URI for '" + std::string(param) + "' must use ;base64", std::string(param));
    return materialize_upload(param, base64::decode(value.substr(comma + 1)), {}, meta, fallback_ext);
  }
  if (policy == SpecPolicy::local_fs || allow_local_paths) return std::string(value);
  throw BadRequest("local file paths are not allowed over HTTP for '" + std::string(param) + "'", std::string(param),
                   400, "invalid_value");
}

std::uint64_t random_seed() {
  std::random_device rd;
  return std::uniform_int_distribution<std::uint32_t>(1u, 0xFFFFFFFFu)(rd);
}

std::int64_t unix_now() noexcept {
  return static_cast<std::int64_t>(
      std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
}

bool is_audio_mode_word(std::string_view value) {
  const std::string l = ascii_lower(value);
  return l == "forced" || l == "generate" || l == "none";
}

AudioSpec parse_audio_spec(std::string_view raw) {
  const std::string_view trimmed = parse::trim(raw);
  if (trimmed.empty()) parse::fail("audio", raw, "is empty");
  const std::string low = ascii_lower(trimmed);
  if (is_audio_mode_word(low)) return {true, {}, low};
  const std::size_t first_colon = trimmed.find(':');
  if (first_colon != std::string_view::npos && is_audio_mode_word(trimmed.substr(0, first_colon))) {
    const std::string mode = ascii_lower(trimmed.substr(0, first_colon));
    if (mode != "forced")
      parse::fail("audio", raw, "audio window is only valid with forced audio (use forced:START-END or <path>:START-END)");
    const std::string_view range = trimmed.substr(first_colon + 1);
    (void)parse::time_window_ms("audio", raw, range);
    return {true, {}, "forced:" + std::string(range)};
  }
  const std::size_t sep = trimmed.find_last_of("/\\");
  const std::size_t base_start = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::size_t last_colon = trimmed.rfind(':');
  const bool has_suffix_colon =
      last_colon != std::string_view::npos && last_colon >= base_start &&
      !(sep == std::string_view::npos && last_colon == 1 &&
        std::isalpha(static_cast<unsigned char>(trimmed[0])) != 0);
  if (has_suffix_colon) {
    const std::string_view path_part = trimmed.substr(0, last_colon);
    const std::string_view tail = trimmed.substr(last_colon + 1);
    parse::TimeWindowMs win{};
    if (parse::try_time_window_ms(tail, win)) {
      if (path_part.empty())
        parse::fail("audio", raw, "missing audio path or 'forced' before :" + std::string(tail));
      return {false, std::string(path_part), "forced:" + std::string(tail)};
    }
    if (parse::looks_like_time_window(tail)) {
      if (path_part.empty())
        parse::fail("audio", raw, "missing audio path or 'forced' before :" + std::string(tail));
      (void)parse::time_window_ms("audio", raw, tail);
    }
  }
  return {false, std::string(trimmed), {}};
}

std::optional<SizeSpec> parse_size(std::string_view text) {
  if (text.size() > 2 && ascii_lower(text.substr(text.size() - 2)) == "mp") {
    const std::string_view num = text.substr(0, text.size() - 2);
    const std::string_view s = (!num.empty() && num.front() == '-') ? num.substr(1) : num;
    bool has_digit = false, has_dot = false;
    for (char c : s) {
      if (c >= '0' && c <= '9') has_digit = true;
      else if (c == '.' && !has_dot) has_dot = true;
      else return std::nullopt;
    }
    double val = 0.0;
    const auto [stop, ec] = std::from_chars(num.data(), num.data() + num.size(), val);
    if (!has_digit || ec != std::errc{} || stop != num.data() + num.size() || !std::isfinite(val)) return std::nullopt;
    return SizeSpec{false, val, std::string(num), 0, 0};
  }
  const std::size_t x = text.find_first_of("xX");
  int w = 0, h = 0;
  if (x != std::string_view::npos && text.find_first_of("xX", x + 1) == std::string_view::npos &&
      read_integer(text.substr(0, x), w) && read_integer(text.substr(x + 1), h))
    return SizeSpec{true, 0.0, {}, w, h};
  return std::nullopt;
}

std::optional<RefKind> classify_media_ext(std::string_view ext) noexcept {
  static constexpr std::string_view k_img[] = {".png", ".jpg", ".jpeg", ".webp", ".bmp"};
  static constexpr std::string_view k_vid[] = {".mp4", ".mov", ".mkv", ".webm", ".avi"};
  static constexpr std::string_view k_aud[] = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"};
  auto in = [&](auto& xs) { return std::find(std::begin(xs), std::end(xs), ext) != std::end(xs); };
  if (in(k_img)) return RefKind::image;
  if (in(k_vid)) return RefKind::video;
  if (in(k_aud)) return RefKind::audio;
  return std::nullopt;
}

ParsedRef parse_ref_spec(const std::string& spec) {
  std::string path_str = spec;
  std::optional<SizeSpec> size;
  std::uint64_t window_mask = 0;
  std::optional<int> short_edge;
  bool prompt_only = false;
  const std::size_t sep = spec.find_last_of("/\\");
  while (true) {
    const std::size_t colon = path_str.rfind(':');
    if (colon == std::string::npos || (sep != std::string::npos && colon <= sep)) break;
    const std::string_view suffix = std::string_view(path_str).substr(colon + 1);
    const std::string suffix_low = ascii_lower(suffix);
    if (suffix_low == "prompt") {
      if (prompt_only) throw BadRequest("--ref specifies duplicate :prompt suffix in '" + spec + "'", "refs");
      prompt_only = true;
      path_str.erase(colon);
      continue;
    }
    if (const std::optional<SizeSpec> parsed_sz = parse_size(suffix)) {
      if (size || short_edge) throw BadRequest("--ref specifies duplicate size suffix in '" + spec + "'", "refs");
      size = *parsed_sz;
      path_str.erase(colon);
      continue;
    }
    if (suffix_low == "match" || suffix_low == "max") {
      if (size || short_edge) throw BadRequest("--ref specifies duplicate size suffix in '" + spec + "'", "refs");
      short_edge = suffix_low == "max" ? k_ref_max_short_edge : 0;
      path_str.erase(colon);
      continue;
    }
    if (!suffix.empty() && (suffix[0] == 'w' || suffix[0] == 'W') && suffix.find('.') == std::string_view::npos) {
      if (window_mask != 0) throw BadRequest("--ref specifies duplicate window scope in '" + spec + "'", "refs");
      window_mask = parse_window_scope(suffix, spec);
      path_str.erase(colon);
      continue;
    }
    break;
  }
  const std::string_view base =
      sep == std::string::npos ? std::string_view(path_str) : std::string_view(path_str).substr(sep + 1);
  const std::size_t base_colon = base.rfind(':');
  const std::size_t base_dot = base.rfind('.');
  if (base_colon != std::string_view::npos &&
      !(sep == std::string::npos && base_colon == 1 && parse::has_drive_prefix(path_str)) &&
      (base_dot == std::string_view::npos || base_colon > base_dot)) {
    throw BadRequest("--ref '" + spec + "': unknown modifier ':" + std::string(base.substr(base_colon + 1)) +
                         "' (expected :<size>, :match, :max, :w<spec>, or :prompt)",
                     "refs");
  }
  const fs::path p = parse::path_from_utf8(path_str);
  const std::string ext =
      (base_dot != std::string_view::npos && base_dot > 0 && base != "..") ? ascii_lower(base.substr(base_dot)) : "";
  const std::optional<RefKind> kind = classify_media_ext(ext);
  if (!kind)
    throw BadRequest("unsupported --ref extension '" + ext + "' in '" + spec +
                         "' (expected .png/.jpg/.webp, .mp4/.mov/.mkv, or .wav/.mp3/.flac)",
                     "refs");
  double mp = 0.0;
  if (size) {
    if (*kind == RefKind::audio) throw BadRequest("--ref '" + spec + "': audio refs do not take a size suffix", "refs");
    if (size->is_wh && *kind == RefKind::video)
      throw BadRequest("--ref '" + spec + "': video refs take a <float>mp size suffix, not WxH", "refs");
    if (size->is_wh) {
      if (size->w <= 0 || size->h <= 0) throw BadRequest("--ref '" + spec + "': size must be positive", "refs");
      mp = double(size->w) * double(size->h) / (1024.0 * 1024.0);
    } else {
      if (!(size->mp > 0.0)) throw BadRequest("--ref '" + spec + "': megapixels must be positive", "refs");
      mp = size->mp;
    }
  }
  if (short_edge && *kind != RefKind::image)
    throw BadRequest("--ref '" + spec + "': the :match and :max size suffixes apply to image refs only", "refs");
  if (window_mask != 0 && *kind == RefKind::audio)
    throw BadRequest("--ref '" + spec + "': audio refs do not take a window scope", "refs");
  if (prompt_only && *kind == RefKind::audio)
    throw BadRequest("--ref '" + spec + "': :prompt does not apply to standalone audio refs", "refs");
  return ParsedRef{*kind, p, mp, window_mask, short_edge.value_or(0), prompt_only};
}

void RefBundle::add(const std::string& spec) {
  const ParsedRef r = parse_ref_spec(spec);
  if (r.kind == RefKind::video) guides.push_back({r.path, r.mp, r.window_mask, r.prompt_only});
  else if (r.kind == RefKind::image) sheets.push_back({r.path, r.mp, r.window_mask, r.short_edge, r.prompt_only});
  else audios.push_back(r.path);
}

bool RefBundle::has_prompt_refs() const noexcept {
  for (const SheetRef& s : sheets)
    if (s.prompt_only) return true;
  for (const GuideRef& g : guides)
    if (g.prompt_only) return true;
  return false;
}

void apply_size_spec(const std::string& value, int& width, int& height, std::vector<std::string>& options, const char* label) {
  const std::optional<SizeSpec> sz = parse_size(value);
  if (!sz) throw BadRequest(std::string(label) + " must be <float>mp or <int>x<int>, got '" + value + "'", "size");
  if (!sz->is_wh) {
    if (sz->mp <= 0.0) throw BadRequest(std::string(label) + " megapixels must be positive, got '" + value + "'", "size");
    width = height = 0;
    options.push_back("megapixels=" + sz->mp_text);
  } else {
    if (sz->w <= 0 || sz->h <= 0) throw BadRequest(std::string(label) + " dimensions must be positive, got '" + value + "'", "size");
    width = sz->w, height = sz->h;
  }
}

std::string resolve_prompt_text(const std::string& value, std::string_view param) {
  auto read_file = [&](const fs::path& file) {
    std::error_code ec;
    if (!fs::is_regular_file(file, ec))
      throw std::runtime_error(std::string(param) + ": cannot read " + file.string() + " (not a regular file)");
    if (const auto sz = fs::file_size(file, ec); !ec && sz > k_max_prompt_bytes)
      throw std::runtime_error(std::string(param) + ": file exceeds 1 MiB limit: " + file.string());
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error(std::string(param) + ": cannot read " + file.string());
    std::string text(k_max_prompt_bytes + 1, '\0');
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    const auto got = static_cast<std::size_t>(in.gcount());
    if (got > k_max_prompt_bytes)
      throw std::runtime_error(std::string(param) + ": file exceeds 1 MiB limit: " + file.string());
    text.resize(got);
    normalize_prompt_file_bytes(text, file);
    return text;
  };
  if (!value.empty() && value.front() == '@') {
    if (value.size() == 1) throw std::runtime_error("--" + std::string(param) + " '@' is missing a file path");
    return read_file(path_from_utf8(std::string_view(value).substr(1)));
  }
  if (value.size() > k_max_prompt_bytes)
    throw std::runtime_error(std::string(param) + " exceeds 1 MiB limit");
  if (value.find('\n') != std::string::npos || value.find('\r') != std::string::npos ||
      value.find('\0') != std::string::npos)
    return value;
  const fs::path probe = path_from_utf8(value);
  std::error_code ec;
  return fs::is_regular_file(probe, ec) ? read_file(probe) : value;
}

bool is_image_output_ext(const fs::path& path) { return output_name::detail::is_image_ext(path.extension().string()); }

bool serves_preloaded_codecs(const std::vector<std::string>& engine_options) {
  for (auto opt = engine_options.rbegin(); opt != engine_options.rend(); ++opt) {
    const auto [key, value, has_eq] = parse::split_pair(*opt, true);
    if (has_eq && key == "preload-codecs") return !(value == "off" || value == "0" || value == "false");
  }
  return true;
}

std::filesystem::path dub_source_video(const std::vector<std::string>& options) {
  std::string dub;
  for (const std::string& opt : options) {
    const auto [key, value, has_eq] = parse::split_pair(opt, true);
    if (key == "reset") {
      const std::string low = ascii_lower(value);
      if (!has_eq || low.empty() || low == "on" || low == "1" || low == "true") dub.clear();
    } else if (key == "dub" && has_eq) {
      const std::string low = ascii_lower(value);
      if (low.empty() || low == "off" || low == "none") dub.clear();
      else dub = std::string(value);
    }
  }
  return dub.empty() ? fs::path{} : parse::path_from_utf8(dub);
}

OwnedOutput copy_output(const tela_outputs& out) {
  OwnedOutput owned;
  owned.meta = out;
  if (out.frames && out.frame_count > 0 && out.width > 0 && out.height > 0) {
    const std::size_t n = std::size_t(out.frame_count) * out.width * out.height * 3;
    owned.frames.assign(out.frames, out.frames + n);
  }
  if (out.audio && out.audio_samples > 0)
    owned.audio.assign(out.audio, out.audio + std::size_t(out.audio_samples) * 2);
  return owned;
}

void write_output_media(const tela_outputs& outputs, const fs::path& path, const engine::VideoEncodeOptions& encode,
                        double fps, std::string_view metadata_json, const fs::path& remux_video,
                        int image_compression) {
  if (!outputs.frames && outputs.audio && outputs.audio_samples > 0) {
    if (is_image_output_ext(path))
      throw std::runtime_error("dub: cannot write audio-only output to image path " + parse::utf8_from_path(path));
    engine::remux_video_with_audio(remux_video, outputs.audio, outputs.audio_samples, outputs.audio_rate, path,
                                   metadata_json);
  } else if (is_image_output_ext(path)) {
    engine::write_image(outputs, path, metadata_json, image_compression);
  } else {
    engine::write_clip(outputs, path, encode, fps, metadata_json);
  }
}

MetadataMode parse_metadata_mode(std::string_view raw) {
  const std::string low = ascii_lower(parse::trim(raw));
  if (low == "none") return MetadataMode::none;
  if (low == "sidecar") return MetadataMode::sidecar;
  if (low == "embed") return MetadataMode::embed;
  throw BadRequest("--metadata must be none, sidecar, or embed, got '" + std::string(raw) + "'", "metadata");
}

fs::path metadata_sidecar_path(const fs::path& output_path) {
  fs::path p = output_path;
  if (ascii_lower(parse::utf8_from_path(p.extension())) == ".json") p.concat(".json");
  else p.replace_extension(".json");
  return p;
}

void write_metadata_sidecar(const fs::path& output_path, const RenderSpec& spec) {
  const fs::path dst = metadata_sidecar_path(output_path);
  fs::path tmp = dst;
  tmp.concat(".tmp." + std::to_string(os::process_id()) + "." + std::to_string(random_seed()));
  const std::string body = spec_to_json(spec).dump(2) + "\n";
  std::FILE* fp = os::open_file_write(tmp);
  if (!fp) throw std::runtime_error("cannot write metadata sidecar: " + parse::utf8_from_path(dst));
  try {
    const bool ok = std::fwrite(body.data(), 1, body.size(), fp) == body.size();
    if (ok) os::sync_file(fp, tmp);
    const bool closed = std::fclose(fp) == 0;
    fp = nullptr;
    if (!ok || !closed) throw std::runtime_error("cannot write metadata sidecar: " + parse::utf8_from_path(dst));
    os::atomic_replace(tmp, dst);
  } catch (...) {
    if (fp) std::fclose(fp);
    std::error_code ec;
    fs::remove(tmp, ec);
    throw;
  }
}

std::vector<tela_picture> make_sheet_views(const std::vector<engine::Picture>& sheets, const std::vector<SheetRef>& refs) {
  std::vector<tela_picture> views;
  views.reserve(sheets.size());
  for (std::size_t i = 0; i < sheets.size(); ++i) {
    const double mp = i < refs.size() && refs[i].short_edge > 0
                          ? engine::ref_short_edge_megapixels(sheets[i].width, sheets[i].height, refs[i].short_edge)
                          : (i < refs.size() ? refs[i].mp : 0.0);
    views.push_back({sheets[i].rgb.data(), sheets[i].width, sheets[i].height, mp,
                     i < refs.size() ? refs[i].window_mask : 0ull});
  }
  return views;
}

std::vector<tela_video> make_guide_views(const std::vector<engine::Clip>& clips, const std::vector<GuideRef>& refs) {
  std::vector<tela_video> views;
  views.reserve(clips.size());
  for (std::size_t i = 0; i < clips.size(); ++i)
    views.push_back({clips[i].frames.data(), clips[i].count, clips[i].width, clips[i].height, float(clips[i].fps),
                     i < refs.size() ? refs[i].mp : 0.0, clips[i].audio.empty() ? nullptr : clips[i].audio.data(),
                     clips[i].audio_samples, clips[i].audio_rate, clips[i].audio.empty() ? 0 : 2,
                     i < refs.size() ? refs[i].window_mask : 0ull});
  return views;
}

std::vector<tela_audio_ref> make_audio_views(const std::vector<engine::Pcm>& sounds) {
  std::vector<tela_audio_ref> views;
  views.reserve(sounds.size());
  for (const engine::Pcm& s : sounds)
    views.push_back({s.samples.empty() ? nullptr : s.samples.data(), s.count, s.rate, s.samples.empty() ? 0 : 2});
  return views;
}

tela_inputs build_inputs(const std::vector<tela_video>& guides, const std::vector<tela_picture>& sheets,
                       const std::vector<tela_audio_ref>& audios, const std::string& prompt, int width, int height,
                       int frames, std::uint64_t seed, const std::string& prompt_neg, float cfg_scale) {
  tela_inputs in{};
  if (!guides.empty()) {
    in.guide = guides[0].rgb, in.guide_frames = guides[0].frames, in.guide_width = guides[0].width;
    in.guide_height = guides[0].height, in.guide_fps = guides[0].fps;
    in.guides = guides.data(), in.guide_count = int(guides.size());
  }
  if (!sheets.empty()) {
    in.sheet = sheets[0].rgb, in.sheet_width = sheets[0].width, in.sheet_height = sheets[0].height;
    in.sheets = sheets.data(), in.sheet_count = int(sheets.size());
  }
  if (audios.size() == 1) {
    in.audio = audios[0].pcm, in.audio_samples = audios[0].samples, in.audio_rate = audios[0].rate,
    in.audio_channels = audios[0].channels;
  } else if (audios.size() > 1) {
    in.audio_refs = audios.data(), in.audio_ref_count = int(audios.size());
  } else if (guides.size() == 1 && guides[0].audio) {
    in.audio = guides[0].audio, in.audio_samples = guides[0].audio_samples, in.audio_rate = guides[0].audio_rate,
    in.audio_channels = guides[0].audio_channels;
  }
  in.prompt = prompt.c_str(), in.prompt_neg = prompt_neg.empty() ? nullptr : prompt_neg.c_str();
  in.cfg_scale = cfg_scale, in.width = width, in.height = height, in.frames = frames, in.seed = seed;
  return in;
}

RefBundle parse_refs(const std::vector<std::string>& refs) {
  RefBundle out;
  for (const std::string& r : refs) out.add(r);
  return out;
}

std::string prompt_refs_value(const RefBundle& refs) {
  std::string out;
  auto push = [&](char tag, std::size_t idx) {
    if (!out.empty()) out.push_back(',');
    out.push_back(tag);
    out += std::to_string(idx);
  };
  for (std::size_t i = 0; i < refs.sheets.size(); ++i)
    if (refs.sheets[i].prompt_only) push('s', i);
  for (std::size_t i = 0; i < refs.guides.size(); ++i)
    if (refs.guides[i].prompt_only) push('g', i);
  return out.empty() ? std::string("none") : out;
}

LoadedRefs load_refs(const RefBundle& refs, int max_clip_frames, double clip_target_fps) {
  LoadedRefs out;
  for (const SheetRef& s : refs.sheets) out.sheets.push_back(engine::read_picture(s.path));
  out.sheet_views = make_sheet_views(out.sheets, refs.sheets);
  if (refs.guides.size() <= 1) {
    for (const GuideRef& g : refs.guides)
      out.clips.push_back(engine::read_clip(g.path, max_clip_frames, clip_target_fps));
  } else {
    std::vector<std::future<engine::Clip>> futs;
    for (const GuideRef& g : refs.guides)
      futs.push_back(std::async(std::launch::async, [p = g.path, max_clip_frames, clip_target_fps] {
        return engine::read_clip(p, max_clip_frames, clip_target_fps);
      }));
    for (auto& f : futs) out.clips.push_back(f.get());
  }
  out.guide_views = make_guide_views(out.clips, refs.guides);
  for (const fs::path& p : refs.audios) out.sounds.push_back(engine::read_pcm(p));
  out.audio_views = make_audio_views(out.sounds);
  return out;
}

LoadedRefs load_render_refs(const RefBundle& refs, int frames, double clip_target_fps) {
  try { return load_refs(refs, frames > 0 ? frames + 32 : 0, clip_target_fps); }
  catch (const BadRequest&) { throw; }
  catch (const std::exception& e) { throw BadRequest(e.what(), "refs"); }
}

void check_audio_ref_mode(std::size_t audio_ref_count, std::span<const std::string> opts) {
  if (audio_ref_count <= 1) return;
  bool is_forced = false;
  for (const std::string& o : opts) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    if (!has_eq || k != "audio") continue;
    const std::string low = ascii_lower(v);
    if (low == "forced" || low.starts_with("forced:")) is_forced = true;
    else if (low == "generate" || low == "none") is_forced = false;
  }
  if (is_forced)
    throw std::runtime_error("forced audio takes a single soundtrack, got " + std::to_string(audio_ref_count) +
                             " audio refs (use --audio generate for multi-speaker reference audio)");
}

void check_refs_exist(const RefBundle& refs, const std::string& prefix) {
  for (const GuideRef& g : refs.guides)
    if (!fs::exists(g.path)) throw std::runtime_error(prefix + "no such guide " + g.path.string());
  for (const SheetRef& s : refs.sheets)
    if (!fs::exists(s.path)) throw std::runtime_error(prefix + "no such reference image " + s.path.string());
  for (const fs::path& a : refs.audios)
    if (!fs::exists(a)) throw std::runtime_error(prefix + "no such audio " + a.string());
}

const engine::OptionDef* find_known_option(std::string_view normalized_key, const engine::Family* family) noexcept {
  if (const engine::OptionDef* def = engine::find_option(normalized_key, family)) return def;
  if (family) return nullptr;
  for (const engine::Family& f : engine::families())
    if (const engine::OptionDef* def = engine::find_option(normalized_key, &f)) return def;
  return nullptr;
}

const engine::OptionDef* find_known_role(engine::OptionRole role, const engine::Family* family) noexcept {
  if (const engine::OptionDef* def = engine::find_option_by_role(role, family)) return def;
  if (family) return nullptr;
  for (const engine::Family& f : engine::families())
    if (const engine::OptionDef* def = engine::find_option_by_role(role, &f)) return def;
  return nullptr;
}

bool has_prompt_source(std::span<const std::string> opts, const engine::Family* family) noexcept {
  for (const std::string& o : opts) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    if (!has_eq || parse::trim(v).empty()) continue;
    const engine::OptionDef* def = find_known_option(k, family);
    if (def && def->role == engine::OptionRole::prompt_source) return true;
  }
  return false;
}

bool has_option_key(std::span<const std::string> opts, std::string_view key) {
  return std::any_of(opts.begin(), opts.end(), [&](const std::string& o) { return parse::split_pair(o, true).key == key; });
}

std::string find_option_value(std::span<const std::string> opts, std::string_view key) {
  std::string out;
  for (const std::string& o : opts) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    if (has_eq && k == key) out = std::string(v);
  }
  return out;
}

void validate_model_id(std::string_view requested) {
  if (!requested.empty() && !is_bare_asset_spec(requested, false))
    throw BadRequest("'model' must be a bare checkpoint name without path separators or traversal", "model", 400, "invalid_value");
}

void apply_spec_field(RenderSpec& spec, std::string_view raw_key, std::string_view value, SpecPolicy policy,
                      const engine::Family* family, const MediaResolver* resolver, bool trusted_upload_path,
                      std::string_view error_param) {
  const std::string key = normalize_key(raw_key);
  const std::string param = error_param.empty() ? std::string(raw_key) : std::string(error_param);
  const MediaResolver fallback_res{policy, {}, nullptr, nullptr, false};
  const MediaResolver& res = resolver ? *resolver : fallback_res;

  if (key == "prompt") { spec.prompt = res.resolve_prompt(param, value); return; }
  if (key == "prompt-neg") { spec.prompt_neg = res.resolve_prompt(param, value); return; }
  if (key == "model") { if (policy == SpecPolicy::http_upload) validate_model_id(value); spec.model = std::string(value); return; }
  if (key == "size") {
    if (policy == SpecPolicy::http_upload && ascii_lower(value) == "auto") { spec.size.clear(); spec.width = spec.height = 0; return; }
    apply_size_spec(std::string(value), spec.width, spec.height, spec.options, "size");
    spec.size = std::string(value);
    return;
  }
  if (key == "width" || key == "height") {
    int v = 0;
    if (!read_integer(value, v) || v <= 0) throw BadRequest("'" + param + "' must be a positive integer", param);
    (key == "width" ? spec.width : spec.height) = v;
    return;
  }
  if (key == "frames") {
    int v = 0;
    if (!read_integer(value, v) || v < 0) throw BadRequest("'frames' must be a non-negative integer", param);
    spec.frames = v;
    return;
  }
  if (key == "seconds") {
    const double s = parse_finite_double(param, value);
    if (!(s > 0.0 && s <= 120.0)) throw BadRequest("'seconds' must be in (0, 120]", param);
    spec.seconds = s;
    return;
  }
  if (key == "cfg") {
    const double c = parse_finite_double(param, value);
    if (c < 0.0) throw BadRequest("'cfg' must be 0 or more", param);
    spec.cfg = static_cast<float>(c);
    return;
  }
  if (key == "seed") {
    const std::string low = ascii_lower(value);
    if (low == "-1" || low == "random") { spec.seed = random_seed(); return; }
    std::uint64_t v = 0;
    if (!read_integer(value, v)) throw BadRequest("'seed' must be a non-negative integer or -1", param);
    spec.seed = v;
    return;
  }
  if (key == "crf") {
    int v = 0;
    if (!read_integer(value, v) || v < 0 || v > 51) throw BadRequest("'crf' must be in 0..51", param);
    spec.video_encode.crf = v, spec.has_crf = true;
    return;
  }
  if (key == "pix-fmt") {
    spec.video_encode.pix_fmt = ascii_lower(value);
    try { engine::validate_video_encode(spec.video_encode); }
    catch (const std::exception& e) { throw BadRequest(e.what(), param); }
    return;
  }
  if (key == "out") {
    if (policy == SpecPolicy::http_upload && !res.allow_local_paths)
      throw BadRequest("'out' is not allowed over HTTP", param, 400, "invalid_value");
    if (value.empty()) throw BadRequest("'out' must not be empty", param);
    spec.out = std::string(value);
    return;
  }
  if (key == "ref" || key == "refs") {
    spec.refs.push_back(trusted_upload_path ? std::string(value) : res.resolve_media(param, value));
    return;
  }

  const engine::OptionDef* def = find_known_option(key, family);
  if (!def) throw BadRequest("unknown option '" + key + "'", param, 400, "unknown_parameter");
  if (policy == SpecPolicy::http_upload) {
    const std::string low = ascii_lower(value);
    if (def->http == engine::HttpPolicy::deny)
      throw BadRequest("option '" + key + "' is not allowed over HTTP", param, 400, "invalid_value");
    if (def->http == engine::HttpPolicy::bare_model_id && low != "none" && low != "off" &&
        !is_bare_asset_spec(value, def->repeatable || def->allow_colon_suffix))
      throw BadRequest("'" + param + "' must be a bare model identifier without path separators", param, 400, "invalid_value");
    if (def->http == engine::HttpPolicy::upload_only && !trusted_upload_path && low != "off" && low != "none" &&
        !(res.allow_local_paths && !value.starts_with("data:"))) {
      const auto& field = key == "canvas" && value.starts_with("data:") ? key : param;
      try {
        const auto [media_base, media_suffix] = split_media_option_modifiers(value, key);
        spec.options.push_back(key + "=" + res.resolve_media(field, media_base) + std::string(media_suffix));
      } catch (BadRequest& e) {
        if (e.param) e.param = param;
        throw;
      }
      return;
    }
    if (def->allow_at_file) {
      spec.options.push_back(key + "=" + res.resolve_prompt(param, value, true));
      return;
    }
    spec.options.push_back(key + "=" + std::string(value));
    return;
  }
  if (key == "audio") {
    try {
      const AudioSpec parsed = parse_audio_spec(value);
      if (parsed.is_mode) {
        spec.options.push_back("audio=" + parsed.option_value);
        return;
      }
      spec.refs.push_back(parsed.path);
      if (!parsed.option_value.empty()) spec.options.push_back("audio=" + parsed.option_value);
      return;
    } catch (const parse::ValidationError& e) {
      throw BadRequest(e.what(), param, 400, "invalid_value");
    }
  }
  if (def->allow_at_file) {
    spec.options.push_back(key + "=" + res.resolve_prompt(param, value, true));
    return;
  }
  spec.options.push_back(key + "=" + std::string(value));
}

void parse_spec_json(const nlohmann::json& j, RenderSpec& spec, SpecPolicy policy, const engine::Family* family,
                     const MediaResolver* resolver, bool require_prompt) {
  if (!j.is_object()) throw BadRequest("JSON body must be an object");
  bool has_prompt = false;
  for (const auto& [raw_key, val] : j.items()) {
    if (val.is_null()) continue;
    const std::string norm = normalize_key(raw_key);
    if (norm == "tela-version") continue;
    if (norm == "prompt") {
      if (!val.is_string()) throw BadRequest("'" + raw_key + "' must be a string", raw_key);
      has_prompt = true;
    }
    if (norm == "refs" || norm == "ref") {
      if (val.is_string()) apply_spec_field(spec, "refs", val.get<std::string>(), policy, family, resolver);
      else if (val.is_array()) {
        for (const auto& item : val) {
          if (!item.is_string()) throw BadRequest("'refs' entries must be strings", "refs");
          apply_spec_field(spec, "refs", item.get<std::string>(), policy, family, resolver);
        }
      } else throw BadRequest("'" + raw_key + "' must be a string or array of strings", raw_key);
      continue;
    }
    if (norm == "options") {
      if (!val.is_array()) throw BadRequest("'options' must be an array of strings", "options");
      for (const auto& item : val) {
        if (!item.is_string()) throw BadRequest("'options' entries must be strings", "options");
        const std::string pair = item.get<std::string>();
        const auto [k, v, has_eq] = parse::split_pair(pair, true);
        if (k.empty() || !has_eq) throw BadRequest("option entry must have key=value form: '" + pair + "'", "options");
        apply_spec_field(spec, k, v, policy, family, resolver, false, "options");
      }
      continue;
    }
    const engine::OptionDef* def = find_known_option(norm, family);
    if (def && def->repeatable && val.is_array()) {
      for (const auto& item : val) {
        if (!item.is_string()) throw BadRequest("'" + raw_key + "' entries must be strings", raw_key);
        apply_spec_field(spec, raw_key, item.get<std::string>(), policy, family, resolver);
      }
      continue;
    }
    const bool must_be_string =
        norm == "prompt" || norm == "prompt-neg" || norm == "model" || norm == "out" || norm == "pix-fmt" ||
        (def && (def->kind == engine::OptionKind::media_input || def->kind == engine::OptionKind::model_asset ||
                 def->kind == engine::OptionKind::host_path));
    if (must_be_string && !val.is_string()) throw BadRequest("'" + raw_key + "' must be a string", raw_key);
    apply_spec_field(spec, raw_key, must_be_string ? val.get<std::string>() : json_scalar_to_string(raw_key, val),
                     policy, family, resolver);
  }
  if (require_prompt && !has_prompt && !has_prompt_source(spec.options, family))
    throw BadRequest("missing required string field 'prompt'", "prompt");
}

nlohmann::json spec_to_json(const RenderSpec& spec) {
  nlohmann::json j = nlohmann::json::object();
  j["tela_version"] = TELA_VERSION;
  j["prompt"] = spec.prompt;
  if (!spec.prompt_neg.empty()) j["prompt_neg"] = spec.prompt_neg;
  if (!spec.model.empty()) j["model"] = spec.model;
  std::string skip_mp_opt;
  if (!spec.size.empty()) {
    const std::optional<SizeSpec> parsed = parse_size(spec.size);
    if ((spec.width <= 0 && spec.height <= 0) ||
        (parsed && parsed->is_wh && parsed->w == spec.width && parsed->h == spec.height)) {
      j["size"] = spec.size;
      if (parsed && !parsed->is_wh) skip_mp_opt = "megapixels=" + parsed->mp_text;
    }
  }
  if (spec.width > 0) j["width"] = spec.width;
  if (spec.height > 0) j["height"] = spec.height;
  if (spec.frames > 0) j["frames"] = spec.frames;
  if (spec.seconds) j["seconds"] = *spec.seconds;
  if (spec.cfg > 0.0f) j["cfg"] = spec.cfg;
  j["seed"] = spec.seed;
  if (!spec.refs.empty()) j["refs"] = spec.refs;
  if (!spec.options.empty()) {
    nlohmann::json opts = nlohmann::json::array();
    for (const std::string& o : spec.options) {
      if (!skip_mp_opt.empty() && o == skip_mp_opt) { skip_mp_opt.clear(); continue; }
      opts.push_back(o);
    }
    if (!opts.empty()) j["options"] = std::move(opts);
  }
  if (spec.has_crf || spec.video_encode.crf != engine::k_default_video_crf) j["crf"] = spec.video_encode.crf;
  if (!spec.video_encode.pix_fmt.empty() && spec.video_encode.pix_fmt != "yuv420p")
    j["pix_fmt"] = spec.video_encode.pix_fmt;
  return j;
}

RenderSpec load_spec_file(const fs::path& path) {
  std::error_code ec;
  if (!fs::is_regular_file(path, ec))
    throw std::runtime_error("cannot read --from file: " + parse::utf8_from_path(path));
  const std::string ext = ascii_lower(parse::utf8_from_path(path.extension()));
  std::optional<std::string> raw;
  if (ext == ".json") {
    constexpr std::size_t k_max_meta_bytes = 4u << 20;
    if (const auto sz = fs::file_size(path, ec); !ec && sz > k_max_meta_bytes)
      throw std::runtime_error("--from JSON exceeds 4 MiB limit: " + parse::utf8_from_path(path));
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read --from file: " + parse::utf8_from_path(path));
    std::string text((std::istreambuf_iterator<char>(in)), {});
    if (text.starts_with("\xEF\xBB\xBF")) text.erase(0, 3);
    raw = std::move(text);
  } else if (ext == ".png") {
    raw = engine::read_png_metadata(path);
  } else if (ext == ".safetensors") {
    const Safetensors st(path);
    if (const auto it = st.metadata().find("tela"); it != st.metadata().end() && !it->second.empty())
      raw = it->second;
  } else if (ext == ".mp4" || ext == ".mov" || ext == ".mkv" || ext == ".webm" || ext == ".avi" || ext == ".jpg" ||
             ext == ".jpeg" || ext == ".webp") {
    raw = engine::read_media_comment(path);
  } else {
    throw std::runtime_error("unsupported --from extension '" + ext +
                             "' (expected .png, .json, .mp4, .mov, .mkv, .jpg, .webp, or .safetensors)");
  }
  if (!raw || raw->empty())
    throw std::runtime_error("no embedded tela metadata found in " + parse::utf8_from_path(path) +
                             " (re-render with --metadata embed or pass a .json sidecar)");
  nlohmann::json doc;
  try {
    doc = nlohmann::json::parse(*raw);
  } catch (const std::exception& e) {
    throw std::runtime_error("invalid tela metadata JSON in " + parse::utf8_from_path(path) + ": " + e.what());
  }
  RenderSpec spec;
  parse_spec_json(doc, spec, SpecPolicy::local_fs, nullptr, nullptr, false);
  spec.out.clear();
  return spec;
}

void validate_spec_geometry(const RenderSpec& spec) {
  if (spec.frames < 0) throw BadRequest("'frames' must be non-negative", "frames");
  if ((spec.width > 0) != (spec.height > 0)) throw BadRequest("both 'width' and 'height' must be set together", "size");
  if (spec.width < 0 || spec.height < 0) throw BadRequest("dimensions must be positive", "size");
}

void validate_local_media_inputs(const RenderSpec& spec, const engine::Family* family) {
  check_refs_exist(parse_refs(spec.refs));
  std::vector<std::pair<std::string, std::string>> active_media;
  for (const std::string& opt : spec.options) {
    const auto [k, v, has_eq] = parse::split_pair(opt, true);
    if (k == "reset") {
      const std::string low = ascii_lower(v);
      if (!has_eq || low.empty() || low == "on" || low == "1" || low == "true") active_media.clear();
      continue;
    }
    if (!has_eq) continue;
    const engine::OptionDef* def = find_known_option(k, family);
    if (!def || def->kind != engine::OptionKind::media_input) continue;
    if (!def->repeatable) {
      std::erase_if(active_media, [&](const auto& p) { return p.first == k; });
    }
    active_media.emplace_back(k, std::string(v));
  }
  for (const auto& [k, v] : active_media) {
    const fs::path p = extract_media_option_path(v, k);
    if (!p.empty() && !fs::exists(p)) {
      std::string label = k;
      std::replace(label.begin(), label.end(), '-', ' ');
      throw std::runtime_error("no such " + label + " " + p.string());
    }
  }
}

void preflight_validate_options(std::span<const std::string> opts, const engine::Family* family,
                                const engine::ModelSpec* spec) {
  std::vector<std::string_view> views(opts.begin(), opts.end());
  try {
    const engine::Options parsed = engine::parse(views);
    const engine::Family* target = family;
    std::optional<engine::ModelSpec> probed_spec;
    if (!target && !parsed.checkpoint.empty()) {
      if (const auto probed = probe_cached(parsed.checkpoint); probed && probed->family) {
        target = probed->family;
        probed_spec = probed->spec;
      }
    }
    const engine::ModelSpec* eff_spec = spec ? spec : (probed_spec ? &*probed_spec : nullptr);
    if (eff_spec) {
      engine::validate_control(parsed, *eff_spec, true);
      engine::validate_dials(parsed, *eff_spec);
      engine::validate_prompt_refs(parsed, *eff_spec);
      engine::validate_spectral_trace(parsed, *eff_spec);
    }
    if (target && target->validate) { target->validate(parsed); return; }
    std::exception_ptr first_err;
    bool ran_any = false;
    for (const engine::Family& f : engine::families()) {
      if (!f.validate) continue;
      ran_any = true;
      try {
        f.validate(parsed);
        return;
      } catch (...) {
        if (!first_err) first_err = std::current_exception();
      }
    }
    if (ran_any && first_err) std::rethrow_exception(first_err);
  } catch (const engine::ValidationError& e) {
    throw BadRequest(e.what(), e.param.empty() ? std::nullopt : std::optional<std::string>(e.param), 400, "invalid_value");
  }
}

void partition_startup_options(std::span<const std::string> engine_options, ServeOptionPolicy& policy,
                               const fs::path& default_preset) {
  policy.global_options.clear();
  policy.startup_family_options.clear();
  policy.default_preset_options.clear();

  std::size_t scan_from = 0;
  for (std::size_t i = 0; i < engine_options.size(); ++i)
    if (parse::split_pair(engine_options[i], true).key == "reset") scan_from = i + 1;
  bool has_preset_or_ckpt = false;
  bool has_active_upscaler = false;
  for (std::size_t i = scan_from; i < engine_options.size(); ++i) {
    const auto [k, v, has_eq] = parse::split_pair(engine_options[i], true);
    if (k == "preset" || k == "checkpoint") has_preset_or_ckpt = true;
    if (k == "upscaler" && has_eq) {
      const std::string low = ascii_lower(v);
      has_active_upscaler = (low != "off" && low != "none" && !low.empty());
    }
  }

  if (!has_preset_or_ckpt && !has_active_upscaler) {
    std::error_code ec;
    const fs::path preset_path =
        !default_preset.empty()
            ? (fs::is_regular_file(default_preset, ec) ? default_preset : engine::find_default_preset(default_preset))
            : engine::find_default_preset(os::executable_dir());
    if (!preset_path.empty()) {
      const std::string pair = "preset=" + preset_path.string();
      const std::string_view pv(pair);
      for (const engine::OptionEvent& ev : engine::parse(std::span(&pv, 1)).history)
        if (ev.kind == engine::OptionEvent::Kind::pair && parse::split_pair(ev.text, true).key != "checkpoint")
          policy.default_preset_options.push_back(ev.text);
    }
  }

  const std::vector<std::string_view> views(engine_options.begin(), engine_options.end());
  const engine::Options parsed = engine::parse(views);
  for (const std::string& ex : parsed.extra) policy.startup_family_options.push_back(ex);
  for (const engine::OptionEvent& ev : parsed.history) {
    if (ev.kind != engine::OptionEvent::Kind::pair) continue;
    const auto [k, v, has_eq] = parse::split_pair(ev.text, true);
    if (k == "checkpoint" || !engine::is_engine_option_key(k)) continue;
    if (k == "quant" && has_eq) {
      const std::string part = ascii_lower(v.substr(0, v.find('=')));
      if (part != "dit" && part != "attn" && part != "attn-dense" && part != "attn-sparse" && part != "text") continue;
    }
    if (k == "lora" && has_eq && ascii_lower(v).ends_with(":ref")) continue;
    policy.global_options.push_back(ev.text);
  }
  if (!parsed.has_explicit_preload_codecs) policy.global_options.insert(policy.global_options.begin(), "preload-codecs=on");
}

std::vector<std::string> build_effective_options(const ServeOptionPolicy& policy, const std::string& resolved_ckpt,
                                                 const std::string& target_family, std::span<const std::string> job_opts) {
  std::vector<std::string> eff;
  if (!policy.startup_checkpoint.empty() && (resolved_ckpt.empty() || resolved_ckpt == policy.startup_checkpoint))
    eff.insert(eff.end(), policy.default_preset_options.begin(), policy.default_preset_options.end());
  eff.insert(eff.end(), policy.global_options.begin(), policy.global_options.end());
  const bool suppress_startup_ckpt =
      policy.startup_is_upscaler && !resolved_ckpt.empty() && resolved_ckpt == policy.startup_checkpoint;
  const bool has_job_ckpt = has_option_key(job_opts, "checkpoint");
  if (!resolved_ckpt.empty() && !has_job_ckpt && !suppress_startup_ckpt) eff.push_back("checkpoint=" + resolved_ckpt);
  if (!target_family.empty() && target_family == policy.startup_family)
    eff.insert(eff.end(), policy.startup_family_options.begin(), policy.startup_family_options.end());
  for (const std::string& o : job_opts)
    if (parse::split_pair(o, true).key != "checkpoint") eff.push_back(o);
  if (!resolved_ckpt.empty() && has_job_ckpt && !suppress_startup_ckpt) eff.push_back("checkpoint=" + resolved_ckpt);
  return eff;
}

std::vector<std::string> build_shot_options(std::span<const std::string> base_opts,
                                            std::span<const std::string> shot_opts,
                                            std::string_view ff_key, std::string_view ff_val,
                                            std::string_view lf_key, std::string_view lf_val,
                                            std::string_view prompt_refs_val) {
  std::vector<std::string> out;
  out.reserve(1 + base_opts.size() + shot_opts.size() + 3);
  out.emplace_back("reset=on");
  out.insert(out.end(), base_opts.begin(), base_opts.end());
  out.insert(out.end(), shot_opts.begin(), shot_opts.end());
  if (!ff_key.empty()) out.push_back(std::string(ff_key) + "=" + std::string(ff_val));
  if (!lf_key.empty()) out.push_back(std::string(lf_key) + "=" + std::string(lf_val));
  out.push_back("prompt-refs=" + std::string(prompt_refs_val));
  return out;
}

std::string checkpoint_format_label(std::string_view name) {
  const std::string low = ascii_lower(name);
  if (low.find("nvfp4") != std::string::npos) return "NVFP4";
  if (low.find("w4a8") != std::string::npos) return "W4A8";
  if (low.find("w4a4") != std::string::npos) return "W4A4";
  if (low.find("w8a8") != std::string::npos) return "W8A8";
  if (low.find("int4") != std::string::npos) return "INT4";
  if (low.find("int8") != std::string::npos) return "INT8";
  if (low.find("bf16") != std::string::npos) return "BF16";
  if (low.find("fp16") != std::string::npos) return "FP16";
  return "safetensors";
}

bool is_probeable_model_entry(const fs::path& p) {
  return Safetensors::try_resolve_checkpoint_path(p).has_value();
}

std::optional<engine::ProbedModel> probe_cached(const fs::path& p) {
  struct CacheEntry { std::uint64_t size = 0; fs::file_time_type mtime{}; std::optional<engine::ProbedModel> probed; };
  static std::mutex mu;
  static std::map<std::string, CacheEntry> cache;

  std::error_code ec;
  const fs::path stat_target = Safetensors::try_resolve_checkpoint_path(p).value_or(p);
  const std::uint64_t sz = fs::file_size(stat_target, ec);
  if (ec) return std::nullopt;
  const fs::file_time_type mtime = fs::last_write_time(stat_target, ec);
  if (ec) return std::nullopt;
  const fs::path norm = fs::weakly_canonical(p, ec);
  const std::string key = (ec ? p.lexically_normal() : norm).string();
  {
    std::lock_guard<std::mutex> lk(mu);
    if (const auto it = cache.find(key); it != cache.end() && it->second.size == sz && it->second.mtime == mtime)
      return it->second.probed;
  }
  std::optional<engine::ProbedModel> probed = engine::probe_model(p);
  {
    std::lock_guard<std::mutex> lk(mu);
    cache[key] = CacheEntry{sz, mtime, probed};
  }
  return probed;
}

std::optional<engine::ModelSpec> probe_model_in_roots(std::string_view model, std::span<const parse::ModelRoot> roots) {
  const auto p = probe_in_roots(model, roots);
  return p ? std::optional<engine::ModelSpec>(p->spec) : std::nullopt;
}

const engine::Family* probe_family_in_roots(std::string_view model, std::span<const parse::ModelRoot> roots) {
  const auto p = probe_in_roots(model, roots);
  return p ? p->family : nullptr;
}

nlohmann::json scan_diffusion_models(std::span<const parse::ModelRoot> roots, std::string_view active_model) {
  struct Entry {
    std::string id, family, format, source;
    std::uint64_t bytes = 0;
    std::int64_t created = k_fallback_model_created;
    engine::ModelSpec spec{};
  };
  std::map<std::string, Entry> by_id;
  for (const parse::ModelRoot& rt : roots) {
    if (rt.dir.empty()) continue;
    for (const char* folder : {"diffusion_models", "upscale_models"}) {
      std::error_code ec;
      const fs::path diff_dir = rt.dir / folder;
      if (!fs::is_directory(diff_dir, ec)) continue;
      for (const auto& de : fs::directory_iterator(diff_dir, ec)) {
        if (!is_probeable_model_entry(de.path())) continue;
        const std::string name = de.path().filename().string();
        if (by_id.contains(name)) continue;
        const auto probed = probe_cached(de.path());
        if (!probed || !probed->family) continue;
        const std::string fam =
            probed->spec.family ? std::string(probed->spec.family) : std::string(probed->family->name);
        std::error_code m_ec;
        const fs::file_time_type ft = fs::last_write_time(de.path(), m_ec);
        const std::int64_t created = m_ec ? k_fallback_model_created
                                          : std::chrono::time_point_cast<std::chrono::seconds>(
                                                ft - fs::file_time_type::clock::now() + std::chrono::system_clock::now())
                                                .time_since_epoch()
                                                .count();
        by_id.emplace(name, Entry{name, fam, checkpoint_format_label(name), rt.source ? rt.source : "",
                                  probed->total_bytes, created, probed->spec});
      }
    }
  }
  if (!active_model.empty() && !by_id.contains(std::string(active_model)))
    by_id.emplace(std::string(active_model), Entry{std::string(active_model), "", checkpoint_format_label(active_model),
                                                   "active", 0ull, k_fallback_model_created, {}});
  nlohmann::json data = nlohmann::json::array();
  for (const auto& [_, e] : by_id) {
    data.push_back({{"id", e.id}, {"object", "model"}, {"created", e.created}, {"owned_by", "tela"},
                    {"family", e.family}, {"format", e.format}, {"bytes", e.bytes}, {"source", e.source},
                    {"upscaler", e.spec.is_upscaler},
                    {"capabilities",
                     {{"image", e.spec.supports_image},
                      {"video", e.spec.supports_video},
                      {"audio", e.spec.supports_audio},
                      {"controlnet", e.spec.supports_controlnet},
                      {"dials", e.spec.supports_dials},
                      {"spectral", e.spec.supports_spectral_trace}}},
                    {"default_fps", e.spec.default_fps}});
  }
  return {{"object", "list"}, {"data", std::move(data)}};
}

nlohmann::json scan_diffusion_models(const fs::path& models_dir, std::string_view active_model) {
  if (models_dir.empty()) return scan_diffusion_models(std::span<const parse::ModelRoot>{}, active_model);
  const parse::ModelRoot root{models_dir, "explicit"};
  return scan_diffusion_models(std::span<const parse::ModelRoot>(&root, 1), active_model);
}

std::optional<nlohmann::json> find_model_entry(const nlohmann::json& list, std::string_view id_or_stem) {
  if (!list.contains("data") || !list["data"].is_array()) return std::nullopt;
  const std::string with_ext = std::string(id_or_stem) + ".safetensors";
  for (const auto& item : list["data"]) {
    if (!item.contains("id") || !item["id"].is_string()) continue;
    const std::string& id = item["id"].get_ref<const std::string&>();
    if (id == id_or_stem || id == with_ext) return item;
  }
  return std::nullopt;
}

}
