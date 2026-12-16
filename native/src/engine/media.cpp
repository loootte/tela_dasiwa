#include "engine/media.h"

#include "core/os.h"
#include "core/parse.h"
#include "engine/inpaint.h"
#include "models/common/fit.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <future>
#include <queue>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

namespace tela::engine {

namespace {

namespace fs = std::filesystem;
using Args = std::vector<std::string>;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("media: " + what); }

const char* tool_env_var(std::string_view name) noexcept {
  if (name == "ffmpeg") return "TELA_FFMPEG";
  if (name == "ffprobe") return "TELA_FFPROBE";
  return nullptr;
}

std::optional<std::string> probe_tool_dir(const fs::path& dir, std::string_view name) {
  if (dir.empty()) return std::nullopt;
  if constexpr (os::k_is_windows) {
    if (const fs::path exe = dir / parse::path_from_utf8(std::string(name) + ".exe"); os::is_executable(exe))
      return parse::utf8_from_path(exe);
  }
  if (const fs::path p = dir / parse::path_from_utf8(name); os::is_executable(p))
    return parse::utf8_from_path(p);
  return std::nullopt;
}

std::optional<std::string> resolve_tool(std::string_view name, bool throw_on_bad_override) {
  if (name.empty()) return std::nullopt;
  if (const char* env_name = tool_env_var(name)) {
    if (const std::string from_env = os::env_var(env_name); !from_env.empty()) {
      const fs::path p = parse::path_from_utf8(from_env);
      if (os::is_executable(p)) return parse::utf8_from_path(p);
      if (throw_on_bad_override)
        fail(std::string(env_name) + " points to '" + from_env + "', which is not an executable file");
      return std::nullopt;
    }
  }
  const std::string path_env = os::env_var("PATH");
  constexpr char k_sep = os::k_is_windows ? ';' : ':';
  for (std::size_t pos = 0; !path_env.empty() && pos <= path_env.size();) {
    const std::size_t cut = path_env.find(k_sep, pos);
    std::string_view entry = std::string_view(path_env).substr(pos, cut == std::string::npos ? std::string::npos : cut - pos);
    if constexpr (os::k_is_windows) {
      if (entry.size() >= 2 && entry.front() == '"' && entry.back() == '"') entry = entry.substr(1, entry.size() - 2);
    }
    if (!entry.empty()) {
      if (auto hit = probe_tool_dir(parse::path_from_utf8(entry), name)) return hit;
    }
    if (cut == std::string::npos) break;
    pos = cut + 1;
  }
  if (auto hit = probe_tool_dir(os::executable_dir(), name)) return hit;
  if constexpr (!os::k_is_windows) {
    if (const fs::path home = os::home_dir(); !home.empty()) {
      if (auto hit = probe_tool_dir(home / ".local" / "bin", name)) return hit;
    }
  }
  return std::nullopt;
}

std::vector<std::uint8_t> capture(const Args& args) {
  os::Process process(args, false, true);
  std::vector<std::uint8_t> out = process.read_all();
  const int rc = process.finish();
  if (rc != 0) fail(args.at(0) + " failed (status " + std::to_string(rc) + ")");
  return out;
}

Args ffmpeg(const fs::path& input, const Args& output_options) {
  Args args = {require_media_tool("ffmpeg", "reading " + parse::utf8_from_path(input)), "-v", "error", "-nostdin", "-i", input.string()};
  args.insert(args.end(), output_options.begin(), output_options.end());
  args.push_back("-");
  return args;
}

std::pair<int, int> probe_size(const fs::path& file) {
  if (!fs::exists(file)) fail("no such file " + file.string());
  const auto text = capture({require_media_tool("ffprobe", "probing " + parse::utf8_from_path(file)), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", file.string()});
  int w = 0, h = 0;
  if (std::sscanf(std::string(text.begin(), text.end()).c_str(), "%d,%d", &w, &h) != 2 || w <= 0 || h <= 0) fail(file.string() + " has no video or picture stream");
  return {w, h};
}

std::string probe(const fs::path& file, const char* stream, const char* entry) {
  const auto text = capture({require_media_tool("ffprobe", "probing " + parse::utf8_from_path(file)), "-v", "error", "-select_streams", stream, "-show_entries", std::string("stream=") + entry, "-of", "csv=p=0", file.string()});
  return std::string(text.begin(), text.end());
}

bool has_sound(const fs::path& file) {
  return !probe(file, "a:0", "codec_type").empty();
}

std::vector<float> read_stereo_pcm(const fs::path& file) {
  const auto bytes = capture(ffmpeg(file, {"-vn", "-ac", "2", "-f", "f32le"}));
  std::vector<float> pcm(bytes.size() / sizeof(float));
  std::memcpy(pcm.data(), bytes.data(), pcm.size() * sizeof(float));
  if (pcm.size() % 2) pcm.pop_back();
  return pcm;
}

std::vector<float> read_stereo(const fs::path& file, int* rate) {
  *rate = std::atoi(probe(file, "a:0", "sample_rate").c_str());
  if (*rate <= 0) fail(file.string() + " has no audio sample rate");
  return read_stereo_pcm(file);
}

std::vector<int> pick_frames(int source_frames, double src_fps, double target_fps) {
  const double base = 1.0 / src_fps, step = 1.0 / target_fps;
  std::vector<int> picked;
  int current = 0;
  double clock = step;
  for (;;) {
    if (clock < step) {
      if (++current >= source_frames) break;
      clock += base;
    }
    if (clock < step) continue;
    clock -= step;
    picked.push_back(current);
  }
  return picked;
}

std::vector<std::uint8_t> read_rgb(const fs::path& file, int width, int height, int* count, int max_source_frames = 0) {
  Args opts = {"-f", "rawvideo", "-pix_fmt", "rgb24"};
  if (max_source_frames > 0) opts.insert(opts.end(), {"-frames:v", std::to_string(max_source_frames)});
  std::vector<std::uint8_t> rgb = capture(ffmpeg(file, opts));
  const std::size_t frame = std::size_t(width) * height * 3;
  if (rgb.empty() || rgb.size() % frame) fail(file.string() + ": ffmpeg gave " + std::to_string(rgb.size()) + " bytes, not whole " + std::to_string(width) + "x" + std::to_string(height) + " frames");
  *count = int(rgb.size() / frame);
  return rgb;
}

ClipProbe probe_clip_stream(const fs::path& file) {
  if (!fs::exists(file)) fail("no such file " + file.string());
  const auto raw = capture({require_media_tool("ffprobe", "probing " + parse::utf8_from_path(file)), "-v", "error", "-show_entries",
                            "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,sample_rate", "-of",
                            "default=noprint_wrappers=1", file.string()});
  ClipProbe p;
  std::string section;
  bool got_video = false, got_audio = false;
  double avg_fps = 0, r_fps = 0;
  auto parse_rate = [](const std::string& v) -> double {
    int num = 0, den = 0;
    return (std::sscanf(v.c_str(), "%d/%d", &num, &den) == 2 && num > 0 && den > 0) ? double(num) / den : 0.0;
  };
  std::istringstream in(std::string(raw.begin(), raw.end()));
  for (std::string line; std::getline(in, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string key = line.substr(0, eq), val = line.substr(eq + 1);
    if (key == "codec_type") {
      section = val;
      if (val == "video" && !got_video) got_video = true;
      else if (val == "audio" && !got_audio) { got_audio = true; p.has_audio = true; }
      else section.clear();
    } else if (section == "video") {
      if (key == "width") p.width = std::atoi(val.c_str());
      else if (key == "height") p.height = std::atoi(val.c_str());
      else if (key == "avg_frame_rate" && avg_fps <= 0) avg_fps = parse_rate(val);
      else if (key == "r_frame_rate" && r_fps <= 0) r_fps = parse_rate(val);
    } else if (section == "audio") {
      if (key == "sample_rate") p.audio_rate = std::atoi(val.c_str());
    }
  }
  if (!got_video || p.width <= 0 || p.height <= 0) fail(file.string() + " has no video or picture stream");
  p.fps = avg_fps > 0 ? avg_fps : r_fps;
  if (p.fps <= 0) fail(file.string() + " has no frame rate");
  if (p.has_audio && p.audio_rate <= 0) fail(file.string() + " has no audio sample rate");
  return p;
}

struct PngCrcTables {
  std::uint32_t t[8][256]{};
  PngCrcTables() noexcept {
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      t[0][i] = c;
    }
    for (std::uint32_t i = 0; i < 256; ++i) {
      std::uint32_t c = t[0][i];
      for (int k = 1; k < 8; ++k) {
        c = t[0][c & 0xFFu] ^ (c >> 8);
        t[k][i] = c;
      }
    }
  }
};

std::uint32_t crc32_update(std::uint32_t crc, const std::uint8_t* data, std::size_t len) noexcept {
  static const PngCrcTables tbl;
  std::uint32_t c = ~crc;
  std::size_t i = 0;
  while (i + 8 <= len) {
    std::uint32_t lo = 0, hi = 0;
    std::memcpy(&lo, data + i, 4);
    std::memcpy(&hi, data + i + 4, 4);
    lo ^= c;
    c = tbl.t[7][lo & 0xFFu] ^ tbl.t[6][(lo >> 8) & 0xFFu] ^ tbl.t[5][(lo >> 16) & 0xFFu] ^ tbl.t[4][lo >> 24] ^
        tbl.t[3][hi & 0xFFu] ^ tbl.t[2][(hi >> 8) & 0xFFu] ^ tbl.t[1][(hi >> 16) & 0xFFu] ^ tbl.t[0][hi >> 24];
    i += 8;
  }
  for (; i < len; ++i) c = tbl.t[0][(c ^ data[i]) & 0xFFu] ^ (c >> 8);
  return ~c;
}

constexpr std::uint32_t k_adler_base = 65521u;

std::uint32_t adler32_update(std::uint32_t adler, const std::uint8_t* data, std::size_t len) noexcept {
  std::uint32_t s1 = adler & 0xFFFFu;
  std::uint32_t s2 = (adler >> 16) & 0xFFFFu;
  for (std::size_t i = 0; i < len;) {
    const std::size_t n = std::min<std::size_t>(len - i, 5552u);
    for (std::size_t k = 0; k < n; ++k) {
      s1 += data[i + k];
      s2 += s1;
    }
    s1 %= k_adler_base;
    s2 %= k_adler_base;
    i += n;
  }
  return s1 | (s2 << 16);
}

std::uint32_t adler32_combine(std::uint32_t a1, std::uint32_t a2, std::size_t len2) noexcept {
  const std::uint32_t rem = static_cast<std::uint32_t>(len2 % k_adler_base);
  std::uint32_t sum1 = a1 & 0xFFFFu;
  std::uint32_t sum2 = (rem * sum1) % k_adler_base;
  sum1 += (a2 & 0xFFFFu) + k_adler_base - 1u;
  sum2 += ((a1 >> 16) & 0xFFFFu) + ((a2 >> 16) & 0xFFFFu) + k_adler_base - rem;
  if (sum1 >= k_adler_base) sum1 -= k_adler_base;
  if (sum1 >= k_adler_base) sum1 -= k_adler_base;
  if (sum2 >= (k_adler_base << 1)) sum2 -= (k_adler_base << 1);
  if (sum2 >= k_adler_base) sum2 -= k_adler_base;
  return sum1 | (sum2 << 16);
}

struct BitWriter {
  std::vector<std::uint8_t> out;
  std::uint64_t buf = 0;
  int bits = 0;

  void put(std::uint32_t val, int n) {
    buf |= std::uint64_t(val) << bits;
    bits += n;
    while (bits >= 8) {
      out.push_back(static_cast<std::uint8_t>(buf & 0xFFu));
      buf >>= 8;
      bits -= 8;
    }
  }

  void flush_byte() {
    if (bits > 0) {
      out.push_back(static_cast<std::uint8_t>(buf & 0xFFu));
      buf = 0;
      bits = 0;
    }
  }
};

std::uint16_t reverse_bits(std::uint16_t v, int n) noexcept {
  std::uint16_t r = 0;
  for (int i = 0; i < n; ++i) {
    r = static_cast<std::uint16_t>((r << 1) | (v & 1u));
    v >>= 1;
  }
  return r;
}

void build_huffman_15(const std::array<std::uint32_t, 286>& freq, std::array<std::uint8_t, 286>& lengths,
                      std::array<std::uint16_t, 286>& codes) {
  lengths.fill(0);
  codes.fill(0);
  struct Node {
    std::uint64_t w;
    int left, right, sym;
  };
  std::vector<Node> nodes;
  nodes.reserve(572);
  auto cmp = [&](int a, int b) { return nodes[a].w > nodes[b].w; };
  std::priority_queue<int, std::vector<int>, decltype(cmp)> pq(cmp);
  for (int s = 0; s < 286; ++s) {
    if (freq[s] == 0) continue;
    const int idx = int(nodes.size());
    nodes.push_back({freq[s], -1, -1, s});
    pq.push(idx);
  }
  if (pq.size() < 2) {
    const int fallback = freq[0] == 0 ? 0 : 1;
    const int idx = int(nodes.size());
    nodes.push_back({1, -1, -1, fallback});
    pq.push(idx);
  }
  while (pq.size() > 1) {
    const int a = pq.top(); pq.pop();
    const int b = pq.top(); pq.pop();
    const int idx = int(nodes.size());
    nodes.push_back({nodes[a].w + nodes[b].w, a, b, -1});
    pq.push(idx);
  }
  std::vector<std::pair<int, int>> stack;
  stack.push_back({pq.top(), 0});
  bool overflow = false;
  while (!stack.empty()) {
    const auto [idx, depth] = stack.back();
    stack.pop_back();
    if (nodes[idx].sym >= 0) {
      const int d = std::max(1, depth);
      if (d > 15) overflow = true;
      lengths[nodes[idx].sym] = static_cast<std::uint8_t>(std::min(15, d));
    } else {
      stack.push_back({nodes[idx].left, depth + 1});
      stack.push_back({nodes[idx].right, depth + 1});
    }
  }
  if (overflow) {
    std::uint32_t kraft = 0;
    for (int s = 0; s < 286; ++s)
      if (lengths[s] > 0) kraft += 1u << (15 - lengths[s]);
    while (kraft > 32768u) {
      int pick = -1;
      for (int s = 0; s < 286; ++s)
        if (lengths[s] > 0 && lengths[s] < 15 && (pick < 0 || lengths[s] > lengths[pick])) pick = s;
      ++lengths[pick];
      kraft -= 1u << (15 - lengths[pick]);
    }
    while (kraft < 32768u) {
      const std::uint32_t slack = 32768u - kraft;
      int pick = -1;
      for (int s = 0; s < 286; ++s) {
        if (lengths[s] <= 1) continue;
        const std::uint32_t add = 1u << (15 - lengths[s]);
        if (add <= slack && (pick < 0 || lengths[s] < lengths[pick])) pick = s;
      }
      if (pick < 0) break;
      kraft += 1u << (15 - lengths[pick]);
      --lengths[pick];
    }
  }
  std::array<std::uint16_t, 16> bl_count{};
  for (int s = 0; s < 286; ++s) ++bl_count[lengths[s]];
  bl_count[0] = 0;
  std::array<std::uint16_t, 16> next_code{};
  std::uint16_t code = 0;
  for (int bits = 1; bits <= 15; ++bits) {
    code = static_cast<std::uint16_t>((code + bl_count[bits - 1]) << 1);
    next_code[bits] = code;
  }
  for (int s = 0; s < 286; ++s) {
    if (lengths[s] > 0) codes[s] = reverse_bits(next_code[lengths[s]]++, lengths[s]);
  }
}

struct LenCode {
  std::uint16_t sym;
  std::uint8_t extra_bits;
  std::uint8_t extra_val;
};

LenCode encode_match_len(int len) noexcept {
  static constexpr int k_base[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11, 13, 15, 17, 19, 23, 27,
                                     31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  static constexpr std::uint8_t k_ebits[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                               2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  if (len >= 258) return {285, 0, 0};
  int lo = 0, hi = 27;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (k_base[mid] <= len) lo = mid;
    else hi = mid - 1;
  }
  return {static_cast<std::uint16_t>(257 + lo), k_ebits[lo], static_cast<std::uint8_t>(len - k_base[lo])};
}

struct StripeEncoded {
  std::vector<std::uint8_t> deflate;
  std::uint32_t adler = 1;
  std::size_t raw_bytes = 0;
};

StripeEncoded encode_png_stripe(const std::uint8_t* rgb, int width, int y0, int y1) {
  const std::size_t row_bytes = std::size_t(width) * 3;
  const std::size_t scan_bytes = 1 + row_bytes;
  const std::size_t rows = std::size_t(y1 - y0);
  const std::size_t total_raw = rows * scan_bytes;
  std::vector<std::uint8_t> filt(total_raw);
  std::uint32_t adler = 1;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* src = rgb + std::size_t(y0 + int(r)) * row_bytes;
    std::uint8_t* dst = filt.data() + r * scan_bytes;
    dst[0] = 1;
    dst[1] = src[0];
    dst[2] = src[1];
    dst[3] = src[2];
    for (std::size_t x = 3; x < row_bytes; ++x)
      dst[1 + x] = static_cast<std::uint8_t>(src[x] - src[x - 3]);
    adler = adler32_update(adler, dst, scan_bytes);
  }

  std::vector<std::uint16_t> tokens;
  tokens.reserve(total_raw);
  std::array<std::uint32_t, 286> freq{};
  for (std::size_t i = 0; i < total_raw;) {
    const std::uint8_t b = filt[i];
    tokens.push_back(b);
    ++freq[b];
    ++i;
    std::size_t run = 0;
    while (i + run < total_raw && filt[i + run] == b && run < 258) ++run;
    if (run >= 4) {
      const LenCode lc = encode_match_len(int(run));
      tokens.push_back(static_cast<std::uint16_t>(0x8000u | (run - 3)));
      ++freq[lc.sym];
      i += run;
    }
  }
  freq[256] = 1;

  std::array<std::uint8_t, 286> lengths{};
  std::array<std::uint16_t, 286> codes{};
  build_huffman_15(freq, lengths, codes);

  int hlit_count = 286;
  while (hlit_count > 257 && lengths[hlit_count - 1] == 0) --hlit_count;

  BitWriter bw;
  bw.out.reserve(total_raw / 2 + 1024);
  bw.put(0, 1);
  bw.put(2, 2);
  bw.put(static_cast<std::uint32_t>(hlit_count - 257), 5);
  bw.put(0, 5);
  bw.put(15, 4);
  static constexpr std::uint8_t k_cl_order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
  for (int i = 0; i < 19; ++i) bw.put(k_cl_order[i] < 16 ? 4u : 0u, 3);
  for (int s = 0; s < hlit_count; ++s) bw.put(reverse_bits(lengths[s], 4), 4);
  bw.put(reverse_bits(1, 4), 4);

  for (std::uint16_t tok : tokens) {
    if ((tok & 0x8000u) == 0) {
      bw.put(codes[tok], lengths[tok]);
    } else {
      const LenCode lc = encode_match_len(int(tok & 0x7FFFu) + 3);
      bw.put(codes[lc.sym], lengths[lc.sym]);
      if (lc.extra_bits > 0) bw.put(lc.extra_val, lc.extra_bits);
      bw.put(0, 1);
    }
  }
  bw.put(codes[256], lengths[256]);
  bw.put(0, 3);
  bw.flush_byte();
  bw.out.insert(bw.out.end(), {0x00, 0x00, 0xFF, 0xFF});

  if (bw.out.size() >= total_raw + (total_raw / 65535 + 1) * 5) {
    bw.out.clear();
    bw.out.reserve(total_raw + (total_raw / 65535 + 1) * 5);
    for (std::size_t off = 0; off < total_raw;) {
      const std::uint16_t n = static_cast<std::uint16_t>(std::min<std::size_t>(65535, total_raw - off));
      const std::uint16_t inv = static_cast<std::uint16_t>(~n);
      bw.out.push_back(0x00);
      bw.out.push_back(static_cast<std::uint8_t>(n & 0xFFu));
      bw.out.push_back(static_cast<std::uint8_t>(n >> 8));
      bw.out.push_back(static_cast<std::uint8_t>(inv & 0xFFu));
      bw.out.push_back(static_cast<std::uint8_t>(inv >> 8));
      bw.out.insert(bw.out.end(), filt.data() + off, filt.data() + off + n);
      off += n;
    }
  }
  return {std::move(bw.out), adler, total_raw};
}

void push_be32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
}

std::uint32_t read_be32(const std::uint8_t* p) noexcept {
  return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | std::uint32_t(p[3]);
}

void write_png_fast(const std::uint8_t* rgb, int width, int height, const fs::path& path,
                    std::string_view png_text_json = {}) {
  const std::size_t raw_bytes = std::size_t(height) * (1 + std::size_t(width) * 3);
  const int hw = std::max(1, int(std::thread::hardware_concurrency()));
  const int stripes = raw_bytes >= (std::size_t(256) << 10) ? std::min({hw, 8, height}) : 1;
  std::vector<StripeEncoded> parts(static_cast<std::size_t>(stripes));
  if (stripes == 1) {
    parts[0] = encode_png_stripe(rgb, width, 0, height);
  } else {
    std::vector<std::future<StripeEncoded>> futs;
    futs.reserve(static_cast<std::size_t>(stripes - 1));
    for (int s = 1; s < stripes; ++s) {
      const int y0 = (height * s) / stripes;
      const int y1 = (height * (s + 1)) / stripes;
      futs.push_back(std::async(std::launch::async, [=] { return encode_png_stripe(rgb, width, y0, y1); }));
    }
    parts[0] = encode_png_stripe(rgb, width, 0, height / stripes);
    for (int s = 1; s < stripes; ++s) parts[static_cast<std::size_t>(s)] = futs[static_cast<std::size_t>(s - 1)].get();
  }

  std::size_t idat_bytes = 2 + 5 + 4;
  std::uint32_t adler = 1;
  for (const StripeEncoded& p : parts) {
    idat_bytes += p.deflate.size();
    adler = adler32_combine(adler, p.adler, p.raw_bytes);
  }
  if (idat_bytes > 0x7FFFFFFFu) fail("PNG exceeds 2 GiB IDAT chunk limit");
  if (!png_text_json.empty() && 5 + png_text_json.size() > 0x7FFFFFFFu)
    fail("PNG tEXt metadata exceeds 2 GiB chunk limit");
  const std::size_t text_chunk_bytes = png_text_json.empty() ? 0 : (12 + 5 + png_text_json.size());

  std::vector<std::uint8_t> png;
  png.reserve(8 + 25 + text_chunk_bytes + 12 + idat_bytes + 12);
  static constexpr std::uint8_t k_sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  png.insert(png.end(), k_sig, k_sig + 8);

  std::uint8_t ihdr[17] = {'I', 'H', 'D', 'R', 0, 0, 0, 0, 0, 0, 0, 0, 8, 2, 0, 0, 0};
  ihdr[4] = static_cast<std::uint8_t>((width >> 24) & 0xFFu);
  ihdr[5] = static_cast<std::uint8_t>((width >> 16) & 0xFFu);
  ihdr[6] = static_cast<std::uint8_t>((width >> 8) & 0xFFu);
  ihdr[7] = static_cast<std::uint8_t>(width & 0xFFu);
  ihdr[8] = static_cast<std::uint8_t>((height >> 24) & 0xFFu);
  ihdr[9] = static_cast<std::uint8_t>((height >> 16) & 0xFFu);
  ihdr[10] = static_cast<std::uint8_t>((height >> 8) & 0xFFu);
  ihdr[11] = static_cast<std::uint8_t>(height & 0xFFu);
  push_be32(png, 13u);
  png.insert(png.end(), ihdr, ihdr + 17);
  push_be32(png, crc32_update(0, ihdr, 17));

  if (!png_text_json.empty()) {
    push_be32(png, static_cast<std::uint32_t>(5 + png_text_json.size()));
    const std::size_t text_type_pos = png.size();
    png.insert(png.end(), {'t', 'E', 'X', 't', 't', 'e', 'l', 'a', 0});
    for (char ch : png_text_json) png.push_back(static_cast<std::uint8_t>(ch));
    push_be32(png, crc32_update(0, png.data() + text_type_pos, png.size() - text_type_pos));
  }

  push_be32(png, static_cast<std::uint32_t>(idat_bytes));
  const std::size_t idat_type_pos = png.size();
  png.insert(png.end(), {'I', 'D', 'A', 'T', 0x78, 0x01});
  for (const StripeEncoded& p : parts) png.insert(png.end(), p.deflate.begin(), p.deflate.end());
  png.insert(png.end(), {0x01, 0x00, 0x00, 0xFF, 0xFF});
  push_be32(png, adler);
  push_be32(png, crc32_update(0, png.data() + idat_type_pos, png.size() - idat_type_pos));

  static constexpr std::uint8_t k_iend[12] = {0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xAE, 0x42, 0x60, 0x82};
  png.insert(png.end(), k_iend, k_iend + 12);

  std::FILE* fp = os::open_file_write(path);
  const bool ok = fp != nullptr && std::fwrite(png.data(), 1, png.size(), fp) == png.size();
  const bool closed = fp == nullptr || std::fclose(fp) == 0;
  if (!ok || !closed) fail("cannot write " + path.string());
}

}

void check_file(const fs::path& file, const char* what) {
  if (!fs::exists(file)) throw std::runtime_error(std::string(what) + " not found: " + file.string());
}

Clip read_clip(const fs::path& video, int max_frames, double target_fps) {
  if (!std::isfinite(target_fps) || target_fps < 0.0) fail("target_fps must be finite and non-negative");
  const ClipProbe info = probe_clip_stream(video);
  const bool keep_native_fps = (target_fps == 0.0);
  const double eff_fps = keep_native_fps ? info.fps : target_fps;
  Clip clip;
  clip.width = info.width;
  clip.height = info.height;
  clip.fps = eff_fps;

  std::future<std::vector<float>> audio_fut;
  if (info.has_audio) {
    audio_fut = std::async(std::launch::async, [&] { return read_stereo_pcm(video); });
  }
  const int src_limit =
      max_frames > 0 ? (keep_native_fps ? max_frames : int(std::ceil(max_frames * info.fps / eff_fps)) + 2) : 0;
  int source_frames = 0;
  std::vector<std::uint8_t> source = read_rgb(video, clip.width, clip.height, &source_frames, src_limit);
  if (keep_native_fps) {
    clip.frames = std::move(source);
    clip.count = source_frames;
  } else {
    std::vector<int> picked = pick_frames(source_frames, info.fps, eff_fps);
    if (max_frames > 0 && int(picked.size()) > max_frames) picked.resize(static_cast<std::size_t>(max_frames));
    bool is_identity = int(picked.size()) == source_frames;
    for (int k = 0; is_identity && k < source_frames; ++k)
      if (picked[k] != k) is_identity = false;
    if (is_identity) {
      clip.frames = std::move(source);
      clip.count = source_frames;
    } else {
      const std::size_t frame_bytes = std::size_t(clip.width) * clip.height * 3;
      clip.frames.reserve(picked.size() * frame_bytes);
      for (const int i : picked) {
        clip.frames.insert(clip.frames.end(), source.begin() + std::size_t(i) * frame_bytes,
                           source.begin() + std::size_t(i + 1) * frame_bytes);
        ++clip.count;
      }
    }
  }
  if (info.has_audio) {
    clip.audio = audio_fut.get();
    clip.audio_rate = info.audio_rate;
    clip.audio_samples = int(clip.audio.size() / 2);
  }
  return clip;
}

Picture read_picture(const fs::path& image) {
  Picture picture;
  std::tie(picture.width, picture.height) = probe_size(image);
  int count = 0;
  picture.rgb = read_rgb(image, picture.width, picture.height, &count);
  if (count != 1) fail(image.string() + " is not one picture");
  return picture;
}

Pcm read_pcm(const fs::path& file) {
  if (!fs::exists(file)) fail("no such file " + file.string());
  if (!has_sound(file)) fail(file.string() + " has no audio");
  Pcm pcm;
  pcm.samples = read_stereo(file, &pcm.rate);
  pcm.count = int(pcm.samples.size() / 2);
  return pcm;
}

void validate_video_encode(const VideoEncodeOptions& opt) {
  if (opt.crf < 0 || opt.crf > 51)
    fail("crf must be in 0..51 (0 = lossless), got " + std::to_string(opt.crf));
  if (opt.pix_fmt != "yuv420p" && opt.pix_fmt != "yuv444p")
    fail("pix-fmt must be yuv420p or yuv444p, got '" + opt.pix_fmt + "'");
}

int default_video_crf() {
  const std::string env = os::env_var("TELA_CRF");
  if (env.empty()) return k_default_video_crf;
  int crf = 0;
  const auto [stop, ec] = std::from_chars(env.data(), env.data() + env.size(), crf);
  if (ec != std::errc{} || stop != env.data() + env.size() || crf < 0 || crf > 51)
    fail("TELA_CRF must be an integer in 0..51, got '" + env + "'");
  return crf;
}

void write_clip(const tela_outputs& out, const fs::path& mp4, const VideoEncodeOptions& encode, double fps,
                std::string_view metadata_comment) {
  validate_video_encode(encode);
  if (!std::isfinite(fps) || fps <= 0.0) fail("fps must be positive and finite");
  if (out.frame_count <= 0 || out.width % 2 || out.height % 2) fail("the frames must be a positive, even size to encode as h264");

  const std::string fps_str = (std::abs(fps - std::round(fps)) < 1e-6)
                                  ? std::to_string(static_cast<long long>(std::llround(fps)))
                                  : std::format("{:.6g}", fps);
  fs::path sound = mp4;
  sound.concat(".f32");
  const bool is_sound = out.audio_samples > 0;
  Args args = {require_media_tool("ffmpeg", "encoding " + parse::utf8_from_path(mp4)), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", std::to_string(out.width) + "x" + std::to_string(out.height), "-r", fps_str, "-i", "-"};
  if (is_sound) {
    const std::size_t audio_bytes = std::size_t(out.audio_samples) * 2 * sizeof(float);
    std::FILE* file = os::open_file_write(sound);
    const bool ok = file != nullptr && std::fwrite(out.audio, 1, audio_bytes, file) == audio_bytes;
    const bool closed = file == nullptr || std::fclose(file) == 0;
    if (!ok || !closed) {
      fs::remove(sound);
      fail("cannot write " + sound.string());
    }
    args.insert(args.end(), {"-f", "f32le", "-ar", std::to_string(out.audio_rate), "-ac", "2", "-i", sound.string(), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k"});
  }
  args.insert(args.end(), {"-c:v", "libx264", "-crf", std::to_string(encode.crf), "-pix_fmt", encode.pix_fmt, "-movflags", "+faststart"});
  if (!metadata_comment.empty()) args.insert(args.end(), {"-metadata", "comment=" + std::string(metadata_comment)});
  args.push_back(mp4.string());

  try {
    const int rc = os::run_subprocess_stdin(args, out.frames, std::size_t(out.frame_count) * out.width * out.height * 3);
    if (rc != 0) fail("ffmpeg failed (status " + std::to_string(rc) + ")");
  } catch (...) {
    if (is_sound) fs::remove(sound);
    throw;
  }
  if (is_sound) fs::remove(sound);
}

void remux_video_with_audio(const fs::path& src_video, const float* pcm, int samples, int rate,
                            const fs::path& out_path, std::string_view metadata_comment) {
  if (!pcm || samples <= 0 || rate <= 0) fail("remux_video_with_audio: missing stereo audio PCM");
  if (!out_path.parent_path().empty()) fs::create_directories(out_path.parent_path());

  const std::string ext = parse::ascii_lower(parse::utf8_from_path(out_path.extension()));
  const bool audio_only =
      (ext == ".wav" || ext == ".flac" || ext == ".mp3" || ext == ".aac" || ext == ".m4a" || ext == ".ogg");
  if (!audio_only) check_file(src_video, "dub source video");

  const std::string tag = ".tmp." + std::to_string(os::process_id());
  fs::path sound = out_path;
  sound.concat(tag + ".f32");
  fs::path tmp_out = out_path.parent_path() / (out_path.stem().native() + parse::path_from_utf8(tag).native() +
                                               out_path.extension().native());

  struct TempCleanup {
    fs::path p;
    bool active = true;
    ~TempCleanup() {
      if (!active) return;
      std::error_code ec;
      fs::remove(p, ec);
    }
  };
  TempCleanup clean_sound{sound, true};
  TempCleanup clean_out{tmp_out, true};

  const std::size_t audio_bytes = std::size_t(samples) * 2 * sizeof(float);
  std::FILE* file = os::open_file_write(sound);
  const bool ok = file != nullptr && std::fwrite(pcm, 1, audio_bytes, file) == audio_bytes;
  const bool closed = file == nullptr || std::fclose(file) == 0;
  if (!ok || !closed) fail("cannot write " + parse::utf8_from_path(sound));

  const std::string ffmpeg = require_media_tool("ffmpeg", "remuxing " + parse::utf8_from_path(out_path));
  Args args;
  if (audio_only) {
    args = {ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", std::to_string(rate), "-ac", "2", "-i",
            parse::utf8_from_path(sound), parse::utf8_from_path(tmp_out)};
  } else {
    const bool is_webm = (ext == ".webm");
    args = {ffmpeg, "-nostdin", "-v", "error", "-y", "-i", parse::utf8_from_path(src_video), "-f", "f32le", "-ar",
            std::to_string(rate), "-ac", "2", "-i", parse::utf8_from_path(sound), "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", is_webm ? "libopus" : "aac", "-b:a", "192k"};
    if (ext == ".mp4" || ext == ".mov" || ext == ".m4v") args.insert(args.end(), {"-movflags", "+faststart"});
    if (!metadata_comment.empty()) args.insert(args.end(), {"-metadata", "comment=" + std::string(metadata_comment)});
    else args.insert(args.end(), {"-metadata", "comment="});
    args.push_back(parse::utf8_from_path(tmp_out));
  }

  os::Process proc(args, false, true, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  const int rc = proc.finish();
  if (rc != 0) {
    const std::string err = std::string(parse::trim(std::string_view(reinterpret_cast<const char*>(raw.data()),
                                                                     raw.size())));
    fail("ffmpeg remux failed (status " + std::to_string(rc) + ")" + (err.empty() ? "" : (": " + err)));
  }
  os::atomic_replace(tmp_out, out_path);
  clean_out.active = false;
}

void write_image(const tela_outputs& out, const fs::path& image, std::string_view metadata_json, int compression) {
  if (!out.frames || out.frame_count < 1 || out.width <= 0 || out.height <= 0)
    fail("no image frame to write");
  const std::string ext = parse::ascii_lower(image.extension().string());
  if (ext == ".png") {
    write_png_fast(out.frames, out.width, out.height, image, metadata_json);
    return;
  }
  if (ext != ".jpg" && ext != ".jpeg" && ext != ".webp")
    fail("unsupported image extension '" + ext + "' (wanted .png, .jpg, .jpeg, or .webp)");
  Args args = {require_media_tool("ffmpeg", "encoding " + parse::utf8_from_path(image)), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", std::to_string(out.width) + "x" + std::to_string(out.height),
               "-i", "-", "-frames:v", "1"};
  if (ext == ".jpg" || ext == ".jpeg") {
    const int qv = compression >= 0
                       ? std::clamp(2 + static_cast<int>(std::lround(double(100 - std::clamp(compression, 0, 100)) * 29.0 / 100.0)),
                                    2, 31)
                       : 2;
    args.insert(args.end(), {"-q:v", std::to_string(qv)});
  } else {
    const int webp_q = compression >= 0 ? std::clamp(compression, 0, 100) : 95;
    args.insert(args.end(), {"-c:v", "libwebp", "-quality", std::to_string(webp_q)});
  }
  if (!metadata_json.empty()) args.insert(args.end(), {"-metadata", "comment=" + std::string(metadata_json)});
  args.push_back(image.string());

  const int rc = os::run_subprocess_stdin(args, out.frames, std::size_t(out.width) * out.height * 3);
  if (rc != 0) fail("ffmpeg failed (status " + std::to_string(rc) + ")");
}

void concat_clips(std::span<const fs::path> inputs, const fs::path& mp4, const VideoEncodeOptions& encode,
                  std::string_view metadata_comment) {
  validate_video_encode(encode);
  if (inputs.empty()) fail("concat_clips: no input clips");
  const std::string ffmpeg_bin = require_media_tool("ffmpeg", "concatenating " + parse::utf8_from_path(mp4));
  if (!mp4.parent_path().empty()) fs::create_directories(mp4.parent_path());
  fs::path list_file = mp4;
  list_file.concat(".concat.txt");
  std::string body;
  for (const fs::path& p : inputs) {
    const std::string abs = fs::absolute(p).string();
    body += "file '";
    for (char c : abs) body += (c == '\'') ? "'\\''" : std::string(1, c);
    body += "'\n";
  }
  std::FILE* fp = os::open_file_write(list_file);
  const bool ok = fp != nullptr && std::fwrite(body.data(), 1, body.size(), fp) == body.size();
  const bool closed = fp == nullptr || std::fclose(fp) == 0;
  if (!ok || !closed) {
    std::error_code ec;
    fs::remove(list_file, ec);
    fail("cannot write " + list_file.string());
  }
  Args copy_args = {ffmpeg_bin, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", list_file.string(),
                    "-c", "copy", "-movflags", "+faststart"};
  if (!metadata_comment.empty()) copy_args.insert(copy_args.end(), {"-metadata", "comment=" + std::string(metadata_comment)});
  copy_args.push_back(mp4.string());
  int rc = 1;
  try {
    os::Process proc(copy_args, false, true);
    (void)proc.read_all();
    rc = proc.finish();
  } catch (...) {
    std::error_code ec;
    fs::remove(list_file, ec);
    throw;
  }
  std::error_code ec;
  fs::remove(list_file, ec);
  if (rc != 0) fail("ffmpeg concat failed (status " + std::to_string(rc) + ")");
}

std::optional<std::string> read_png_metadata(const fs::path& png) {
  constexpr std::uint32_t k_max_text_bytes = 4u << 20;
  std::ifstream in(png, std::ios::binary);
  if (!in) fail("cannot read " + parse::utf8_from_path(png));
  std::uint8_t sig[8]{};
  in.read(reinterpret_cast<char*>(sig), sizeof(sig));
  if (in.gcount() != 8 || std::memcmp(sig, "\x89PNG\r\n\x1A\n", 8) != 0)
    fail(parse::utf8_from_path(png) + " is not a valid PNG");
  while (true) {
    std::uint8_t hdr[8]{};
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (in.gcount() == 0 && in.eof()) break;
    if (in.gcount() != 8) fail("truncated PNG chunk header in " + parse::utf8_from_path(png));
    const std::uint32_t len = read_be32(hdr);
    if (len > 0x7FFFFFFFu) fail("invalid PNG chunk length in " + parse::utf8_from_path(png));
    if (std::memcmp(hdr + 4, "tEXt", 4) == 0) {
      if (len > k_max_text_bytes) fail("PNG tEXt metadata exceeds 4 MiB limit in " + parse::utf8_from_path(png));
      std::vector<std::uint8_t> body(std::size_t(len) + 4);
      in.read(reinterpret_cast<char*>(body.data()), static_cast<std::streamsize>(body.size()));
      if (static_cast<std::size_t>(in.gcount()) != body.size())
        fail("truncated PNG tEXt chunk in " + parse::utf8_from_path(png));
      const std::uint32_t want_crc = read_be32(body.data() + len);
      const std::uint32_t got_crc = crc32_update(crc32_update(0, hdr + 4, 4), body.data(), len);
      if (got_crc != want_crc) fail("corrupt PNG tEXt CRC32 in " + parse::utf8_from_path(png));
      if (len >= 5 && std::memcmp(body.data(), "tela\0", 5) == 0)
        return std::string(body.begin() + 5, body.begin() + len);
      continue;
    }
    if (std::memcmp(hdr + 4, "IEND", 4) == 0) break;
    in.seekg(static_cast<std::streamoff>(len) + 4, std::ios::cur);
    if (!in) fail("truncated PNG chunk in " + parse::utf8_from_path(png));
  }
  return std::nullopt;
}

std::optional<std::string> read_media_comment(const fs::path& file) {
  if (!fs::exists(file)) fail("no such file " + parse::utf8_from_path(file));
  const std::vector<std::uint8_t> raw =
      capture({require_media_tool("ffprobe", "reading metadata from " + parse::utf8_from_path(file)), "-v", "error",
               "-show_entries", "format_tags=comment", "-of", "default=nw=1:nk=1", file.string()});
  std::string text(raw.begin(), raw.end());
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
  return text.empty() ? std::nullopt : std::optional<std::string>(std::move(text));
}

bool convert_openai_rgba_mask(const fs::path& src, const fs::path& dst) {
  std::ifstream in(src, std::ios::binary);
  if (!in) return false;
  std::uint8_t hdr[33]{};
  in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (in.gcount() < 26) return false;
  static constexpr std::uint8_t k_sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  if (std::memcmp(hdr, k_sig, 8) != 0 || std::memcmp(hdr + 12, "IHDR", 4) != 0) return false;
  const std::uint8_t color_type = hdr[25];
  if (color_type != 4 && color_type != 6) return false;
  const std::uint32_t wu = (std::uint32_t(hdr[16]) << 24) | (std::uint32_t(hdr[17]) << 16) |
                           (std::uint32_t(hdr[18]) << 8) | std::uint32_t(hdr[19]);
  const std::uint32_t hu = (std::uint32_t(hdr[20]) << 24) | (std::uint32_t(hdr[21]) << 16) |
                           (std::uint32_t(hdr[22]) << 8) | std::uint32_t(hdr[23]);
  if (wu == 0 || hu == 0 || wu > 0x7FFFFFFFu || hu > 0x7FFFFFFFu) return false;
  const int w = static_cast<int>(wu), h = static_cast<int>(hu);

  std::vector<std::uint8_t> rgba;
  try {
    rgba = capture(ffmpeg(src, {"-f", "rawvideo", "-pix_fmt", "rgba", "-frames:v", "1"}));
  } catch (...) {
    return false;
  }
  const std::size_t pixels = std::size_t(w) * std::size_t(h);
  if (rgba.size() != pixels * 4) return false;
  bool has_transparency = false;
  for (std::size_t i = 0; i < pixels; ++i) {
    if (rgba[i * 4 + 3] < 255u) {
      has_transparency = true;
      break;
    }
  }
  if (!has_transparency) return false;
  std::vector<std::uint8_t> rgb(pixels * 3);
  for (std::size_t i = 0; i < pixels; ++i) {
    const std::uint8_t v = static_cast<std::uint8_t>(255u - rgba[i * 4 + 3]);
    rgb[i * 3 + 0] = v;
    rgb[i * 3 + 1] = v;
    rgb[i * 3 + 2] = v;
  }
  write_png_fast(rgb.data(), w, h, dst);
  return true;
}

ControlFrames fit_control_frames(const std::uint8_t* src_rgb, int src_frames, int src_w, int src_h,
                                 int target_frames, int target_w, int target_h) {
  if (!src_rgb || src_frames <= 0 || src_w <= 0 || src_h <= 0 || target_frames <= 0 || target_w <= 0 || target_h <= 0)
    throw std::invalid_argument("controlnet: invalid control frame dimensions");
  const int used = std::min(src_frames, target_frames);
  std::vector<std::uint8_t> rgb = vae::fit_cover(src_rgb, used, src_w, src_h, target_w, target_h);
  const int held_last = std::max(0, target_frames - src_frames);
  if (held_last > 0) {
    const std::size_t frame_bytes = std::size_t(target_w) * std::size_t(target_h) * 3;
    rgb.resize(frame_bytes * std::size_t(target_frames));
    const std::uint8_t* last = rgb.data() + frame_bytes * std::size_t(used - 1);
    for (int f = used; f < target_frames; ++f)
      std::memcpy(rgb.data() + frame_bytes * std::size_t(f), last, frame_bytes);
  }
  return {std::move(rgb), src_w, src_h, src_frames, target_w, target_h, target_frames, held_last};
}

ControlFrames load_control_frames(const std::filesystem::path& path, int target_frames, int target_w, int target_h,
                                  double target_fps) {
  check_file(path, "control");
  if (inpaint::is_image_path(path)) {
    const Picture pic = read_picture(path);
    return fit_control_frames(pic.rgb.data(), 1, pic.width, pic.height, target_frames, target_w, target_h);
  }
  const Clip clip = read_clip(path, target_frames, target_fps);
  if (clip.count <= 0) throw std::runtime_error("controlnet: " + parse::utf8_from_path(path) + " has no frames");
  return fit_control_frames(clip.frames.data(), clip.count, clip.width, clip.height, target_frames, target_w, target_h);
}

std::optional<std::string> find_media_tool(std::string_view name) {
  return resolve_tool(name, false);
}

std::string require_media_tool(std::string_view name, std::string_view purpose) {
  if (auto resolved = resolve_tool(name, true)) return std::move(*resolved);
  const char* const env_name = tool_env_var(name);
  std::string hint = "install it on PATH, next to the tela binary";
  if constexpr (!os::k_is_windows) hint += ", or in ~/.local/bin";
  if (env_name != nullptr) hint += std::string(", or set ") + env_name;
  fail(std::string(name) + " was not found (needed for " + std::string(purpose) + "): " + hint);
}

ClipProbe probe_clip(const fs::path& file) { return probe_clip_stream(file); }

}
