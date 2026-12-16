#include "preview.h"

#include "core/check.h"
#include "core/os.h"
#include "core/parse.h"
#include "engine/banner.h"

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <optional>

namespace tela::cli {
namespace {

using Clock = std::chrono::steady_clock;
namespace pal = engine::palette;

const std::array<float, 256>& srgb_to_linear_lut() {
  static const std::array<float, 256> lut = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      const float u = float(i) / 255.0f;
      t[std::size_t(i)] = (u <= 0.04045f) ? (u / 12.92f) : std::pow((u + 0.055f) / 1.055f, 2.4f);
    }
    return t;
  }();
  return lut;
}

std::uint8_t linear_to_srgb_u8(float x) {
  const float c = std::clamp(x, 0.0f, 1.0f);
  const float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
  return static_cast<std::uint8_t>(std::clamp(s * 255.0f, 0.0f, 255.0f) + 0.5f);
}

std::atomic<int> g_hud_tty_fd{-1};
std::atomic<bool> g_cli_signals_installed{false};
static_assert(std::atomic<int>::is_always_lock_free);

#ifdef _WIN32
constexpr int k_stderr_fd = 2;
BOOL WINAPI win_ctrl_handler(DWORD ctrl) {
  if (ctrl != CTRL_C_EVENT && ctrl != CTRL_BREAK_EVENT) return FALSE;
  if (const int fd = g_hud_tty_fd.load(std::memory_order_relaxed); fd >= 0) (void)::_write(fd, "\x1b[?25h\n", 7);
  ::_exit(130);
}
void query_term_size(int, int& cols, int& rows) {
  CONSOLE_SCREEN_BUFFER_INFO csbi{};
  if (::GetConsoleScreenBufferInfo(::GetStdHandle(STD_ERROR_HANDLE), &csbi)) {
    const int w = csbi.srWindow.Right - csbi.srWindow.Left + 1;
    if (w > 0) { cols = w; rows = csbi.srWindow.Bottom - csbi.srWindow.Top + 1; return; }
  }
  cols = rows = 0;
}
#define TELA_DUP ::_dup
#define TELA_DUP2 ::_dup2
#define TELA_CLOSE ::_close
#define TELA_FDOPEN ::_fdopen
#define TELA_OPEN_NULL() ::_open("NUL", _O_WRONLY)
#else
constexpr int k_stderr_fd = STDERR_FILENO;
void hud_signal_handler(int sig) {
  if (const int fd = g_hud_tty_fd.load(std::memory_order_relaxed); fd >= 0) { const ssize_t r = ::write(fd, "\x1b[?25h\n", 7); (void)r; }
  ::_exit(128 + sig);
}
void query_term_size(int fd, int& cols, int& rows) {
  struct winsize ws {};
  if (::ioctl(fd, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) { cols = int(ws.ws_col); rows = int(ws.ws_row); }
  else { cols = rows = 0; }
}
#define TELA_DUP ::dup
#define TELA_DUP2 ::dup2
#define TELA_CLOSE ::close
#define TELA_FDOPEN ::fdopen
#define TELA_OPEN_NULL() ::open("/dev/null", O_WRONLY)
#endif

void install_signal_handlers(int tty_fd) { g_hud_tty_fd.store(tty_fd, std::memory_order_release); }
void restore_signal_handlers() {
  const int fd = (g_cli_signals_installed.load(std::memory_order_acquire) && os::is_tty(k_stderr_fd)) ? k_stderr_fd : -1;
  g_hud_tty_fd.store(fd, std::memory_order_release);
}

double elapsed_sec(Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); }

constexpr std::uint32_t k_hud_kitty_image_id = 4242;

std::string build_kitty_preview_apc(const std::uint8_t* decoded_rgb, int decoded_w, int decoded_h,
                                   const PreviewGrid& grid, float scale, std::uint32_t image_id = 0) {
  if (!decoded_rgb || decoded_w <= 0 || decoded_h <= 0 || grid.cols <= 0 || grid.rows <= 0) return {};
  const auto [kw, kh] = kitty_preview_size(decoded_w, decoded_h, scale);
  if (kw <= 0 || kh <= 0) return {};
  std::vector<std::uint8_t> kitty_rgb(std::size_t(kw) * std::size_t(kh) * 3);
  downsample_rgb_box(decoded_rgb, decoded_w, decoded_h, kitty_rgb.data(), kw, kh);
  return render_kitty_image(kitty_rgb.data(), kw, kh, grid.cols, grid.rows, image_id);
}

template <class Payload, void (PreviewHud::*Method)(const Payload&)>
void launch_host_event(cudaStream_t stream, Payload payload) {
  TELA_CHECK(stream != nullptr, "PreviewHud: cudaLaunchHostFunc requires a non-null CUDA stream");
  auto* box = new Payload(std::move(payload));
  auto trampoline = [](void* data) {
    std::unique_ptr<Payload> p(static_cast<Payload*>(data));
    (p->hud->*Method)(*p);
  };
  const cudaError_t err = cudaLaunchHostFunc(stream, trampoline, box);
  if (err != cudaSuccess) { delete box; CUDA_CHECK(err); }
}

}

bool is_preview_enabled(int mode, bool is_tty, const char* term) {
  if (mode == TELA_PREVIEW_ON) return true;
  if (mode == TELA_PREVIEW_OFF) return false;
  return is_tty && !(term && std::string_view(term) == "dumb");
}

bool is_preview_enabled(int mode, int fd) {
  const std::string term = os::env_var("TERM");
  return is_preview_enabled(mode, os::is_tty(fd), term.empty() ? nullptr : term.c_str());
}

std::vector<int> select_keyframe_indices(int video_t, int max_frames) {
  std::vector<int> all;
  if (video_t <= 0 || max_frames <= 0) return all;
  for (int t = 0; t < video_t; t += 5) all.push_back(t);
  if (all.empty()) all.push_back(0);
  if (int(all.size()) <= max_frames) return all;
  std::vector<int> out;
  out.reserve(std::size_t(max_frames));
  for (int i = 0; i < max_frames; ++i) {
    const int idx = (max_frames == 1) ? 0 : int(std::lround(double(i) * double(all.size() - 1) / double(max_frames - 1)));
    out.push_back(all[std::size_t(std::clamp(idx, 0, int(all.size()) - 1))]);
  }
  return out;
}

PreviewGrid fit_preview_grid(int video_w, int video_h, int term_cols, int term_rows, float scale) {
  const auto scaled = [scale](int cells) { return int(std::lround(cells * scale)); };
  const bool wide_term = (term_cols >= 92) && (term_rows == 0 || term_rows >= 28);
  const int min_rows = std::min(std::clamp(scaled(12), 9, 12), term_rows > 0 ? term_rows : 12);
  int max_rows = std::max(min_rows, scaled(wide_term ? 20 : 15));
  if (term_rows > 0) max_rows = std::clamp(term_rows - 10, min_rows, max_rows);
  int max_cols = scaled(wide_term ? 44 : 40);
  if (term_cols > 0) {
    const int avail = term_cols - 58;
    max_cols = std::min(max_cols, avail >= 12 ? avail : std::max(1, term_cols / 3));
  }
  int rows = max_rows, cols = std::min(scaled(17), max_cols);
  if (video_w > 0 && video_h > 0) {
    const double aspect = double(video_w) / double(video_h);
    double raw_cols = double(rows * 2) * aspect;
    if (raw_cols > double(max_cols)) {
      rows = std::clamp(int(std::lround(double(max_cols) / (2.0 * aspect))), min_rows, max_rows);
      raw_cols = double(rows * 2) * aspect;
    }
    cols = std::clamp(int(std::lround(raw_cols)), std::min({16, scaled(16), max_cols}), max_cols);
  }
  return {rows, cols};
}

void project_latent_rgb(const float* z0, int video_h, int video_w, std::uint8_t* rgb_out) {
  const std::size_t hw = std::size_t(video_h) * std::size_t(video_w);
  for (std::size_t idx = 0; idx < hw; ++idx) {
    for (int rgb = 0; rgb < 3; ++rgb) {
      float v = k_latent_to_rgb_bias[rgb];
      for (int c = 0; c < 24; ++c) v += k_latent_to_rgb[rgb][c] * z0[std::size_t(c) * hw + idx];
      rgb_out[idx * 3 + rgb] = static_cast<std::uint8_t>(std::clamp(v, 0.0f, 255.0f) + 0.5f);
    }
  }
}

void resize_rgb(const std::uint8_t* src, int src_w, int src_h, std::uint8_t* dst, int dst_w, int dst_h) {
  if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
  for (int dy = 0; dy < dst_h; ++dy) {
    const float fy = std::clamp((float(dy) + 0.5f) * float(src_h) / float(dst_h) - 0.5f, 0.0f, float(src_h - 1));
    const int y0 = int(std::floor(fy)), y1 = std::min(y0 + 1, src_h - 1);
    const float wy = fy - float(y0);
    for (int dx = 0; dx < dst_w; ++dx) {
      const float fx = std::clamp((float(dx) + 0.5f) * float(src_w) / float(dst_w) - 0.5f, 0.0f, float(src_w - 1));
      const int x0 = int(std::floor(fx)), x1 = std::min(x0 + 1, src_w - 1);
      const float wx = fx - float(x0);
      const auto* p00 = src + (std::size_t(y0) * src_w + x0) * 3;
      const auto* p01 = src + (std::size_t(y0) * src_w + x1) * 3;
      const auto* p10 = src + (std::size_t(y1) * src_w + x0) * 3;
      const auto* p11 = src + (std::size_t(y1) * src_w + x1) * 3;
      auto* out = dst + (std::size_t(dy) * dst_w + dx) * 3;
      for (int c = 0; c < 3; ++c) {
        const float top = float(p00[c]) * (1.0f - wx) + float(p01[c]) * wx;
        const float bot = float(p10[c]) * (1.0f - wx) + float(p11[c]) * wx;
        out[c] = static_cast<std::uint8_t>(std::clamp(top * (1.0f - wy) + bot * wy, 0.0f, 255.0f) + 0.5f);
      }
    }
  }
}

void downsample_rgb_box(const std::uint8_t* src, int src_w, int src_h, std::uint8_t* dst, int dst_w, int dst_h) {
  if (!src || !dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
  if (src_w < dst_w || src_h < dst_h) { resize_rgb(src, src_w, src_h, dst, dst_w, dst_h); return; }
  const auto& lut = srgb_to_linear_lut();
  const double sx = double(src_w) / double(dst_w), sy = double(src_h) / double(dst_h);
  for (int dy = 0; dy < dst_h; ++dy) {
    const double y0 = double(dy) * sy, y1 = double(dy + 1) * sy;
    const int iy0 = std::max(0, int(std::floor(y0))), iy1 = std::min(src_h, int(std::ceil(y1)));
    for (int dx = 0; dx < dst_w; ++dx) {
      const double x0 = double(dx) * sx, x1 = double(dx + 1) * sx;
      const int ix0 = std::max(0, int(std::floor(x0))), ix1 = std::min(src_w, int(std::ceil(x1)));
      double ar = 0.0, ag = 0.0, ab = 0.0, ws = 0.0;
      for (int y = iy0; y < iy1; ++y) {
        const double wy = std::min(double(y + 1), y1) - std::max(double(y), y0);
        const std::uint8_t* row = src + std::size_t(y) * std::size_t(src_w) * 3;
        double rr = 0.0, rg = 0.0, rb = 0.0, rw = 0.0;
        for (int x = ix0; x < ix1; ++x) {
          const double wx = std::min(double(x + 1), x1) - std::max(double(x), x0);
          const std::uint8_t* px = row + std::size_t(x) * 3;
          rr += wx * lut[px[0]], rg += wx * lut[px[1]], rb += wx * lut[px[2]], rw += wx;
        }
        ar += wy * rr, ag += wy * rg, ab += wy * rb, ws += wy * rw;
      }
      const double inv = ws > 0.0 ? (1.0 / ws) : 0.0;
      std::uint8_t* out = dst + (std::size_t(dy) * std::size_t(dst_w) + std::size_t(dx)) * 3;
      out[0] = linear_to_srgb_u8(float(ar * inv));
      out[1] = linear_to_srgb_u8(float(ag * inv));
      out[2] = linear_to_srgb_u8(float(ab * inv));
    }
  }
}

std::vector<std::uint8_t> make_placeholder_rgb(int w, int h) {
  std::vector<std::uint8_t> rgb(std::size_t(w) * std::size_t(h) * 3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const bool hi = ((x + y) & 1) != 0;
      const std::size_t off = (std::size_t(y) * w + x) * 3;
      rgb[off + 0] = hi ? 31 : 21, rgb[off + 1] = hi ? 27 : 18, rgb[off + 2] = hi ? 24 : 16;
    }
  return rgb;
}

bool supports_kitty_graphics(std::string_view proto, std::string_view kitty_window_id,
                             std::string_view term_program, std::string_view term,
                             std::string_view no_color, std::string_view tmux, std::string_view sty) {
  if (!no_color.empty()) return false;
  const std::string p = parse::ascii_lower(proto);
  if (p == "ansi") return false;
  if (p == "kitty") return true;
  if (!p.empty() && p != "auto") return false;
  const std::string tm = parse::ascii_lower(term);
  if (!tmux.empty() || !sty.empty() || tm.starts_with("tmux") || tm.starts_with("screen")) return false;
  if (!kitty_window_id.empty()) return true;
  const std::string tp = parse::ascii_lower(term_program);
  return tp == "ghostty" || tp == "wezterm" || tp == "kitty" || tp == "konsole" ||
         tm.find("kitty") != std::string::npos || tm.find("ghostty") != std::string::npos;
}

bool supports_kitty_graphics() {
  return supports_kitty_graphics(os::env_var("TELA_PREVIEW_PROTO"), os::env_var("KITTY_WINDOW_ID"),
                                 os::env_var("TERM_PROGRAM"), os::env_var("TERM"), os::env_var("NO_COLOR"),
                                 os::env_var("TMUX"), os::env_var("STY"));
}

std::pair<int, int> kitty_preview_size(int decoded_w, int decoded_h, float scale) {
  const int max_edge = int(std::lround(256 * scale));
  if (decoded_w <= 0 || decoded_h <= 0 || max_edge <= 0) return {0, 0};
  const int long_edge = std::max(decoded_w, decoded_h);
  if (long_edge <= max_edge) return {decoded_w, decoded_h};
  const double ratio = double(max_edge) / double(long_edge);
  return {std::max(1, int(std::lround(decoded_w * ratio))), std::max(1, int(std::lround(decoded_h * ratio)))};
}

std::string render_kitty_image(const std::uint8_t* rgb, int w, int h, int cols, int rows, std::uint32_t image_id) {
  if (!rgb || w <= 0 || h <= 0 || cols <= 0 || rows <= 0) return {};
  const std::string b64 = tela::base64::encode(rgb, std::size_t(w) * std::size_t(h) * 3);
  constexpr std::size_t k_chunk = 4096;
  std::string out;
  out.reserve(b64.size() + (b64.size() / k_chunk + 2) * 56);
  for (std::size_t off = 0; off < b64.size(); off += k_chunk) {
    const std::size_t n = std::min(k_chunk, b64.size() - off);
    const int more = (off + n < b64.size()) ? 1 : 0;
    if (off == 0) {
      out += image_id > 0
                 ? std::format("\x1b_Ga=T,f=24,i={},p=1,s={},v={},c={},r={},C=1,q=2,m={};", image_id, w, h, cols, rows,
                               more)
                 : std::format("\x1b_Ga=T,f=24,s={},v={},c={},r={},C=1,q=2,m={};", w, h, cols, rows, more);
    } else {
      out += std::format("\x1b_Gm={};", more);
    }
    out.append(b64.data() + off, n);
    out += "\x1b\\";
  }
  return out;
}

void encode_halfblock_row(const std::uint8_t* rgb, int w, int y0, int y1, std::string& out) {
  const std::uint8_t *top = rgb + std::size_t(y0) * w * 3, *bot = rgb + std::size_t(y1) * w * 3;
  for (int x = 0; x < w; ++x) {
    const int i = x * 3;
    out += std::format("\x1b[38;2;{};{};{}m\x1b[48;2;{};{};{}m\xe2\x96\x80",
                       top[i], top[i + 1], top[i + 2], bot[i], bot[i + 1], bot[i + 2]);
  }
  out += pal::reset;
}

std::vector<std::uint8_t> sfumato_levels(float fraction, int width) {
  std::vector<std::uint8_t> lv(std::size_t(std::max(0, width)), 0);
  const float f = std::clamp(fraction, 0.0f, 1.0f);
  if (width <= 0 || f <= 0.0001f) return lv;
  if (f >= 0.9999f) { std::fill(lv.begin(), lv.end(), std::uint8_t(4)); return lv; }
  const float lead = f * float(width);
  for (int i = 0; i < width; ++i) {
    const float d = lead - float(i) - 0.5f;
    lv[i] = d > 1.5f ? 4 : d > 0.5f ? 3 : d > -0.5f ? 2 : d > -1.5f ? 1 : 0;
  }
  return lv;
}

std::vector<std::uint8_t> sfumato_encode_levels(int width, double elapsed_s) {
  std::vector<std::uint8_t> lv(std::size_t(std::max(0, width)), 0);
  if (width <= 0) return lv;
  const double span = double(std::max(1, width - 1));
  const double phase = std::fmod(std::max(0.0, elapsed_s) * 10.0, 2.0 * span);
  const double center = (phase <= span) ? phase : (2.0 * span - phase);
  for (int i = 0; i < width; ++i) {
    const double d = std::abs(double(i) - center);
    lv[i] = d < 1.2 ? 4 : d < 2.4 ? 3 : d < 3.6 ? 2 : d < 4.8 ? 1 : 0;
  }
  return lv;
}

std::string sfumato_glyphs(const std::vector<std::uint8_t>& levels) {
  std::string out;
  out.reserve(levels.size() * 3);
  for (std::uint8_t lv : levels) out += k_sfumato_glyphs[std::min<std::size_t>(lv, 4)];
  return out;
}

std::string sfumato_bar_from_levels(const std::vector<std::uint8_t>& levels) {
  static constexpr std::array<std::string_view, 5> k_tones = {
      pal::smoke700, pal::smoke600, pal::smoke500, pal::smoke300, pal::bone100,
  };
  std::string out;
  out.reserve(levels.size() * 24 + 8);
  int prev = -1;
  for (std::uint8_t raw : levels) {
    const int lv = std::min<int>(raw, 4);
    if (lv != prev) { out += k_tones[lv]; prev = lv; }
    out += k_sfumato_glyphs[lv];
  }
  return out + std::string(pal::reset);
}

std::string sfumato_bar(float fraction, int width) { return sfumato_bar_from_levels(sfumato_levels(fraction, width)); }

double effective_tops(int packed_rows, double step_ms, bool is_dense_step, float spark_topk) {
  if (packed_rows <= 0 || step_ms <= 0.0) return 0.0;
  const double ratio = double(packed_rows) / 30310.0;
  const double attn_frac = is_dense_step ? 1.0 : std::clamp(0.04 + double(spark_topk), 0.05, 1.0);
  return (1168.0 * ratio + 1317.0 * ratio * ratio * attn_frac) / (step_ms / 1000.0);
}

float weighted_step_fraction(int step, int steps, int block, int blocks, bool is_spark) {
  if (steps <= 0) return 0.0f;
  const double blk_f = std::clamp(double(block) / double(std::max(1, blocks)), 0.0, 1.0);
  double total = 0.0, done = 0.0;
  for (int st = 0; st < steps; ++st) {
    const double wt = (is_spark && st < 2) ? 1.5 : 1.0;
    total += wt;
    if (st < step) done += wt;
    else if (st == step) done += wt * blk_f;
  }
  return float(std::clamp(done / std::max(1e-6, total), 0.0, 1.0));
}

std::string clip_ansi(std::string_view text, int max_cols) {
  if (max_cols <= 0) return {};
  std::string out;
  out.reserve(text.size() + 8);
  int cols = 0;
  bool clipped = false;
  for (std::size_t i = 0; i < text.size();) {
    if (text[i] == '\x1b' && i + 1 < text.size() && text[i + 1] == '[') {
      const std::size_t start = i;
      i += 2;
      while (i < text.size() && !(text[i] >= '@' && text[i] <= '~')) ++i;
      if (i < text.size()) ++i;
      out.append(text.substr(start, i - start));
      continue;
    }
    const unsigned char lead = static_cast<unsigned char>(text[i]);
    std::size_t len = (lead & 0xE0) == 0xC0 ? 2 : (lead & 0xF0) == 0xE0 ? 3 : (lead & 0xF8) == 0xF0 ? 4 : 1;
    len = std::min(len, text.size() - i);
    if (cols >= max_cols) { clipped = true; break; }
    out.append(text.substr(i, len));
    i += len, ++cols;
  }
  if (clipped) out += pal::reset;
  return out;
}

std::string format_calibrate_line(int block, int blocks, double elapsed_s, std::string_view label,
                                  bool is_colour, int width) {
  const bool is_load = label.starts_with("load:");
  if (is_load) label.remove_prefix(5);
  const std::string_view verb = is_load ? std::string_view("loading  ") : std::string_view("calibrate");
  const int total = std::max(1, blocks), done = std::clamp(block, 0, total);
  const float frac = float(done) / float(total);
  const std::string eta = (done > 0 && done < total && elapsed_s > 0.05)
                              ? std::format(" / ~{:.0f} s", std::max(elapsed_s, elapsed_s / double(frac)))
                              : std::string{};
  const std::string_view suffix =
      !label.empty() ? label : (!is_load && done >= total ? std::string_view("cached") : std::string_view{});
  if (!is_colour) {
    return std::format(".:=# {}  {}/{} blocks | {:.1f} s{}{}{}", verb, done, total, elapsed_s, eta,
                       suffix.empty() ? "" : " | ", suffix);
  }
  std::string out = std::format("{} {}{}{}  {}   {}{}/{}{} {}blocks{} {}\xc2\xb7{} {}{:.1f} s{}{}{}{}",
                                pal::sfumato_mark, pal::bone100, verb, pal::reset, sfumato_bar(frac, width),
                                pal::bone100, done, total, pal::reset, pal::smoke500, pal::reset, pal::smoke600,
                                pal::reset, pal::bone100, elapsed_s, pal::reset, pal::smoke500, eta, pal::reset);
  if (!suffix.empty()) out += std::format(" {}\xc2\xb7{} {}{}{}", pal::smoke600, pal::reset, pal::smoke300, suffix, pal::reset);
  return out;
}

std::array<std::string, 5> format_hud_lines(const HudSnapshot& s) {
  const std::string sep = std::format(" {}\xc2\xb7{} ", pal::smoke600, pal::reset);
  const double mp = (s.width > 0 && s.height > 0) ? (double(s.width) * double(s.height) / (1024.0 * 1024.0)) : 0.0;
  std::string line1 = std::format("{} {}tela{}  {}{:.2f} MP{}{}{}f{}{}{} (sm_{}){}{}{}{}",
                                  pal::sfumato_mark, pal::bone_bold, pal::reset, pal::smoke300, mp, sep, pal::smoke300,
                                  s.frames, sep, pal::smoke300, s.gpu_name, s.cc, sep, pal::smoke300, s.quant, pal::reset);

  std::string stage_lbl, bar, timing = std::format("{}{:5.1f} s{}", pal::bone100, s.elapsed_s, pal::reset);
  if (s.phase == HudPhase::calibrate) {
    const int total = std::max(1, s.blocks), done = std::clamp(s.block, 0, total);
    const float frac = float(done) / float(total);
    stage_lbl = "calibrate";
    bar = sfumato_bar(frac, 24);
    const std::string eta = (done > 0 && done < total && s.stage_elapsed_s > 0.05)
                                ? std::format(" / ~{:.0f} s", std::max(s.stage_elapsed_s, s.stage_elapsed_s / double(frac)))
                                : std::string{};
    timing = std::format("{}{}/{}{} {}{:.1f} s{}{}", pal::bone100, done, total, pal::reset, pal::smoke500,
                         s.stage_elapsed_s, eta, pal::reset);
  } else if (s.phase == HudPhase::encode) {
    stage_lbl = "encode", bar = sfumato_bar_from_levels(sfumato_encode_levels(24, s.stage_elapsed_s));
  } else if (s.phase == HudPhase::sample) {
    const int nst = std::max(1, s.steps);
    stage_lbl = std::format("step {}/{}", std::clamp(s.step + 1, 1, nst), nst);
    const float raw_frac = weighted_step_fraction(s.step, s.steps, s.block, s.blocks, s.is_spark);
    bar = sfumato_bar(std::clamp(raw_frac, 0.0f, s.has_decode ? 0.92f : 1.0f), 24);
    if (raw_frac >= 0.05f && s.stage_elapsed_s > 0.1) {
      const double dit_est = s.stage_elapsed_s / double(raw_frac);
      const double enc_s = s.encode_ms >= 0.0 ? s.encode_ms / 1000.0 : 0.0;
      const double eta_s = std::max(s.elapsed_s, enc_s + dit_est + (s.has_decode ? std::max(1.0, dit_est * 0.06) : 0.0));
      timing += std::format(" {}/ ~{:.0f} s{}", pal::smoke500, eta_s, pal::reset);
    }
  } else if (s.phase == HudPhase::decode) {
    stage_lbl = "decode", bar = sfumato_bar(0.90f + 0.07f * (1.0f - std::exp(-float(s.stage_elapsed_s) / 1.5f)), 24);
  } else {
    const int nst = std::max(1, s.steps);
    stage_lbl = std::format("done {}/{}", nst, nst), bar = sfumato_bar(1.0f, 24);
  }
  std::string line2 = std::format("{}{:<10}{} {}   {}", pal::bone100, stage_lbl, pal::reset, bar, timing);

  constexpr double k_gib = 1024.0 * 1024.0 * 1024.0;
  const double cap_gb = double(s.vram_budget_bytes > 0 ? s.vram_budget_bytes : s.vram_total_bytes) / k_gib;
  const std::string ring = s.resident_blocks >= s.total_blocks
                               ? "ring idle"
                               : (s.last_step_ms > 0.0 && s.stream_bytes > 0
                                      ? std::format("ring {:.1f} GB/s", (double(s.stream_bytes) / 1e9) / (s.last_step_ms / 1000.0))
                                      : "ring active");
  std::string line3 = std::format("{}{:<10}{} {}{:.1f} / {:.1f} GiB{}{}{}/{} res{}{}{}{}",
                                  pal::smoke500, "vram", pal::reset, pal::bone100, double(s.vram_used_bytes) / k_gib, cap_gb,
                                  sep, pal::smoke300, s.resident_blocks, s.total_blocks, sep, pal::smoke500, ring, pal::reset);

  const bool active_dense = !s.is_spark || (s.phase == HudPhase::sample && s.step < 2);
  const double tops = (s.step_tflops > 0.0 && s.last_step_ms > 0.0)
                          ? (s.step_tflops / (s.last_step_ms / 1000.0))
                          : effective_tops(s.packed_rows, s.last_step_ms,
                                           !s.is_spark || (s.last_step_idx >= 0 && s.last_step_idx < 2),
                                           s.spark_topk);
  std::string line4 = std::format("{}{:<10}{} {}{}{}{}{}{}{}{}{}", pal::smoke500, "compute", pal::reset, pal::bone100,
                                  active_dense ? "dense" : std::format("spark {:.0f}%", s.spark_topk * 100.0f), sep,
                                  pal::smoke300, s.last_step_ms > 0.0 ? std::format("{:.1f} s/step", s.last_step_ms / 1000.0) : "-- s/step",
                                  sep, pal::bone100, tops > 0.0 ? std::format("{:.0f} TOPS", tops) : "-- TOPS", pal::reset);

  auto fmt_stage = [](double ms) -> std::string { return ms >= 0.0 ? std::format("{:.1f} s", ms / 1000.0) : "--"; };
  const double live_dit_ms = (s.phase == HudPhase::sample) ? s.stage_elapsed_s * 1000.0 : s.dit_ms;
  std::string line5 = std::format("{}{} {}{}  {}(enc {} \xc2\xb7 dit {} \xc2\xb7 dec {}){}",
                                  pal::bone100, (s.phase == HudPhase::done) ? "\xe2\x9c\x93" : "\xe2\x86\x92",
                                  s.output_name, pal::reset, pal::smoke500,
                                  fmt_stage(s.encode_ms), fmt_stage(live_dit_ms), fmt_stage(s.decode_ms), pal::reset);
  return {std::move(line1), std::move(line2), std::move(line3), std::move(line4), std::move(line5)};
}

std::string format_hud(const HudSnapshot& s, const std::uint8_t* preview_rgb,
                       int preview_rows, int preview_cols, int term_cols, bool is_redraw) {
  const auto right = format_hud_lines(s);
  const int top_pad = std::max(0, (preview_rows - 9) / 2);
  const int max_right = term_cols > 0 ? std::max(0, term_cols - preview_cols - 2) : 0;
  std::string out;
  out.reserve(std::size_t(preview_rows) * (std::size_t(preview_cols) * 42 + 128));
  out += is_redraw ? std::format("\x1b[{}A\r", preview_rows) : std::string("\x1b[?25l");
  for (int r = 0; r < preview_rows; ++r) {
    encode_halfblock_row(preview_rgb, preview_cols, r * 2, r * 2 + 1, out);
    const int rel = r - top_pad;
    if (rel >= 0 && rel < 9 && (rel % 2 == 0) && (term_cols <= 0 || max_right > 0)) {
      out += "  ";
      out += (term_cols > 0) ? clip_ansi(right[rel / 2], max_right) : right[rel / 2];
    }
    out += "\x1b[K\n";
  }
  return out;
}

void install_cli_signal_handlers() {
  g_hud_tty_fd.store(os::is_tty(k_stderr_fd) ? k_stderr_fd : -1, std::memory_order_release);
#ifdef _WIN32
  ::SetConsoleCtrlHandler(win_ctrl_handler, TRUE);
#else
  struct sigaction sa {};
  sa.sa_handler = hud_signal_handler;
  sigemptyset(&sa.sa_mask);
  ::sigaction(SIGINT, &sa, nullptr);
  ::sigaction(SIGTERM, &sa, nullptr);
#endif
  g_cli_signals_installed.store(true, std::memory_order_release);
}

void PreviewHud::set_output_name(std::string output_name) {
  std::lock_guard<std::mutex> lock(mu_);
  snap_.output_name = output_name.empty() ? "out.mp4" : std::move(output_name);
}

HudSnapshot PreviewHud::snapshot() const {
  std::lock_guard<std::mutex> lock(mu_);
  return snap_;
}

bool PreviewHud::has_decoded_preview() const {
  std::lock_guard<std::mutex> lock(mu_);
  return has_decoded_rgb_;
}

PreviewHud::PreviewHud(std::string output_name, float scale) : scale_(scale) {
  snap_.output_name = output_name.empty() ? "out.mp4" : std::move(output_name);
  render_t0_ = stage_t0_ = last_step_t_ = Clock::now();
  kitty_enabled_ = supports_kitty_graphics();
  preview_rgb_ = make_placeholder_rgb(grid_.px_w(), grid_.px_h());
  saved_stderr_fd_ = TELA_DUP(k_stderr_fd);
  if (saved_stderr_fd_ >= 0) {
    query_term_size(saved_stderr_fd_, term_cols_, term_rows_);
    if (const int tty_dup = TELA_DUP(saved_stderr_fd_); tty_dup >= 0) {
      tty_ = TELA_FDOPEN(tty_dup, "wb");
      if (tty_) std::setvbuf(tty_, nullptr, _IONBF, 0);
      else TELA_CLOSE(tty_dup);
    }
    install_signal_handlers(os::is_tty(saved_stderr_fd_) ? saved_stderr_fd_ : -1);
    if (const int devnull = TELA_OPEN_NULL(); devnull >= 0) {
      std::fflush(stderr);
      TELA_DUP2(devnull, k_stderr_fd);
      TELA_CLOSE(devnull);
    }
  }
  log_sink_ = std::make_unique<ScopedLogSink>([this](LogLevel level, std::string_view tag, std::string_view msg) {
    if (level == LogLevel::info) return;
    std::string line;
    if (level == LogLevel::warn) {
      line = "tela: warning: ";
      if (!tag.empty()) {
        line.append(tag);
        line += ": ";
      }
    }
    line.append(msg);
    if (line.empty() || line.back() != '\n') line += '\n';
    std::lock_guard<std::mutex> lk(log_mu_);
    if (buffered_logs_.size() < k_max_buffered_logs) buffered_logs_.push_back(std::move(line));
    else ++dropped_logs_;
  });
  std::string boot = std::format("{} {}loading{}    {}starting\xe2\x80\xa6{}", pal::sfumato_mark, pal::bone100, pal::reset,
                                 pal::smoke500, pal::reset);
  if (term_cols_ > 0) boot = clip_ansi(boot, term_cols_);
  write_tty("\r" + boot + "\x1b[K");
  has_cal_line_ = true;
}

PreviewHud::~PreviewHud() {
  try { finish(); } catch (...) {}
  if (stream_device_ >= 0) {
    gpu::NothrowDeviceGuard dg(stream_device_);
    slot_dma_done_ = {};
  }
}

void PreviewHud::callback(void* ctx, const tela_progress_event* event) {
  if (ctx && event) static_cast<PreviewHud*>(ctx)->on_event(*event);
}

void PreviewHud::sync_stream() {
  std::optional<gpu::NothrowDeviceGuard> dg;
  if (stream_device_ >= 0) dg.emplace(stream_device_);
  for (std::size_t i = 0; i < slot_dma_done_.size(); ++i) {
    if (slot_dma_pending_[i]) {
      slot_dma_done_[i].sync_nothrow();
      slot_dma_pending_[i] = false;
    }
  }
  if (has_stream_work_) {
    gpu::sync_download(static_cast<cudaStream_t>(last_stream_));
    has_stream_work_ = false;
  }
}

void PreviewHud::clear_cal_line() {
  bool had = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    had = std::exchange(has_cal_line_, false);
  }
  if (had) write_tty("\r\x1b[K");
}

void PreviewHud::reset_grid_locked(int video_w, int video_h) {
  grid_ = fit_preview_grid(video_w, video_h, term_cols_, term_rows_, scale_);
  ++grid_gen_;
  has_grid_ = true, has_decoded_rgb_ = false;
  decoded_preview_rgb_.clear(), kitty_apc_.clear(), preview_frames_.clear(), preview_kitty_frames_.clear();
  pending_raw_rgb_.clear(), pending_raw_count_ = 0, raw_frames_dirty_ = false;
  anim_period_ms_ = 220;
  anim_idx_ = 0;
  preview_rgb_ = make_placeholder_rgb(grid_.px_w(), grid_.px_h());
}

void PreviewHud::ensure_buffers(int video_h, int video_w, int num_frames) {
  if (video_h <= 0 || video_w <= 0 || num_frames <= 0) return;
  const std::size_t floats = std::size_t(num_frames) * 24u * std::size_t(video_h) * std::size_t(video_w);
  if (floats <= pinned_floats_) return;
  const std::size_t need_bytes = floats * sizeof(float);
  const std::size_t avail_bytes = os::host_mem_info().effective_available_bytes();
  if (avail_bytes > 0 && need_bytes * 2 > avail_bytes / 4) return;
  sync_stream();
  std::lock_guard<std::mutex> lock(mu_);
  active_buf_ = -1;
  latent_dirty_ = false;
  slot_busy_ = {false, false};
  for (auto& buf : pinned_z0_) {
    buf.reset();
    buf = std::make_unique<Pinned>(need_bytes);
  }
  pinned_floats_ = floats;
}

void PreviewHud::refresh_vram() {
  std::size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    std::lock_guard<std::mutex> lock(mu_);
    snap_.vram_used_bytes = total_b >= free_b ? total_b - free_b : 0;
    snap_.vram_total_bytes = total_b;
  }
}

void PreviewHud::start_worker() {
  std::lock_guard<std::mutex> lock(mu_);
  if (running_) return;
  running_ = true;
  worker_ = std::thread([this] { worker_loop(); });
}

void PreviewHud::stop_worker() {
  { std::lock_guard<std::mutex> lock(mu_); if (!running_) return; running_ = false; }
  cv_.notify_all();
  if (worker_.joinable()) worker_.join();
}

void PreviewHud::write_tty(std::string_view data) {
  if (data.empty()) return;
  std::lock_guard<std::mutex> lock(tty_mu_);
  const std::size_t n = std::fwrite(data.data(), 1, data.size(), tty_ ? tty_ : stderr);
  (void)n;
}

void PreviewHud::restore_terminal() {
  if (has_cal_line_ && !has_drawn_) {
    if (snap_.blocks > 0 && snap_.block >= snap_.blocks) write_tty("\n"), has_cal_line_ = false;
    else clear_cal_line();
  }
  if (has_drawn_) write_tty("\x1b[?25h");

  if (saved_stderr_fd_ >= 0) { std::fflush(stderr); TELA_DUP2(saved_stderr_fd_, k_stderr_fd); }
  restore_signal_handlers();
  if (tty_) { std::fclose(tty_); tty_ = nullptr; }
  if (saved_stderr_fd_ >= 0) { TELA_CLOSE(saved_stderr_fd_); saved_stderr_fd_ = -1; }

  log_sink_.reset();

  std::vector<std::string> lines;
  std::size_t dropped = 0;
  {
    std::lock_guard<std::mutex> lk(log_mu_);
    lines.swap(buffered_logs_);
    dropped = std::exchange(dropped_logs_, 0);
  }
  for (const std::string& ln : lines) write_stderr_locked(ln);
  if (dropped > 0)
    write_stderr_locked(std::format("tela: warning: {} log line(s) dropped during preview HUD\n", dropped));
}

void PreviewHud::finish() {
  if (is_finished_.exchange(true, std::memory_order_acq_rel)) return;
  sync_stream();
  stop_worker();
  restore_terminal();
}

void PreviewHud::on_block_host(const BlockTick& t) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!running_ || snap_.phase != HudPhase::sample) return;
    snap_.step = t.step, snap_.steps = t.steps, snap_.block = t.block, snap_.blocks = t.blocks, dirty_ = true;
  }
  cv_.notify_one();
}

void PreviewHud::on_step_ready_host(const StepReady& r) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (r.buf_idx >= 0 && r.buf_idx < 2 && r.seq == slot_seq_[std::size_t(r.buf_idx)]) {
      slot_busy_[std::size_t(r.buf_idx)] = false;
      active_buf_ = r.buf_idx;
      has_latent_ = latent_dirty_ = true;
      has_decoded_rgb_ = false;
      latent_h_ = r.video_h;
      latent_w_ = r.video_w;
      latent_frames_ = r.num_frames;
    }
    snap_.step = snap_.last_step_idx = r.step, snap_.block = snap_.blocks;
    const auto now = Clock::now();
    if (r.step_ms > 0.0) {
      snap_.last_step_ms = r.step_ms;
    } else {
      const double dt_ms = std::chrono::duration<double, std::milli>(now - last_step_t_).count();
      if (dt_ms > 0.0) snap_.last_step_ms = dt_ms;
    }
    last_step_t_ = now;
    if (r.steps > 0) snap_.steps = r.steps;
    if (r.dit_ms >= 0.0) snap_.dit_ms = r.dit_ms;
    if (r.step_tflops > 0.0) snap_.step_tflops = r.step_tflops;
    dirty_ = true;
  }
  cv_.notify_one();
}

void PreviewHud::apply_common_locked(const tela_progress_event& ev) {
  if (ev.gpu_name) snap_.gpu_name = ev.gpu_name;
  if (ev.quant) snap_.quant = ev.quant;
  snap_.cc = ev.cc, snap_.frames = ev.frames, snap_.width = ev.width, snap_.height = ev.height;
  if (ev.steps > 0) snap_.steps = ev.steps;
  if (ev.blocks > 0) snap_.blocks = ev.blocks;
  snap_.resident_blocks = ev.resident_blocks;
  if (ev.total_blocks > 0) snap_.total_blocks = ev.total_blocks;
  snap_.is_spark = ev.is_spark != 0, snap_.spark_topk = ev.spark_topk, snap_.vram_budget_bytes = ev.vram_budget;
  if (ev.packed_rows > 0) snap_.packed_rows = ev.packed_rows;
  if (ev.stream_bytes > 0) snap_.stream_bytes = ev.stream_bytes;
  if (ev.encode_ms >= 0.0) snap_.encode_ms = ev.encode_ms;
  if (ev.dit_ms >= 0.0) snap_.dit_ms = ev.dit_ms;
  if (ev.decode_ms >= 0.0) snap_.decode_ms = ev.decode_ms;
  if (ev.step_tflops > 0.0) snap_.step_tflops = ev.step_tflops;
}

void PreviewHud::on_calibrate(const tela_progress_event& ev) {
  std::string line;
  {
    std::lock_guard<std::mutex> lock(mu_);
    apply_common_locked(ev);
    snap_.phase = HudPhase::calibrate, snap_.block = ev.block;
    if (ev.blocks > 0) snap_.blocks = ev.blocks;
    snap_.calibrate_label = ev.label ? ev.label : "";
    snap_.stage_elapsed_s = ev.stage_ms > 0.0 ? ev.stage_ms / 1000.0 : elapsed_sec(render_t0_);
    line = format_calibrate_line(snap_.block, snap_.blocks, snap_.stage_elapsed_s, snap_.calibrate_label, true, 24);
    if (term_cols_ > 0) line = clip_ansi(line, term_cols_);
    has_cal_line_ = true;
  }
  write_tty("\r" + line + "\x1b[K");
}

void PreviewHud::on_stage_start(const tela_progress_event& ev, bool is_encode) {
  clear_cal_line();
  if (!is_encode && (ev.latent_channels == 0 || ev.latent_channels == 24)) ensure_buffers(ev.video_h, ev.video_w);
  refresh_vram();
  {
    std::lock_guard<std::mutex> lock(mu_);
    apply_common_locked(ev);
    snap_.phase = is_encode ? HudPhase::encode : HudPhase::sample;
    snap_.step = snap_.block = 0;
    if (is_encode || !running_) {
      snap_.has_decode = is_encode;
      reset_grid_locked(ev.video_w > 0 ? ev.video_w : ev.width, ev.video_h > 0 ? ev.video_h : ev.height);
      render_t0_ = Clock::now();
    }
    stage_t0_ = last_step_t_ = Clock::now(), dirty_ = true;
  }
  start_worker();
  cv_.notify_one();
}

void PreviewHud::on_step_x0(const tela_progress_event& ev) {
  auto update_timing_locked = [&] {
    snap_.step = snap_.last_step_idx = ev.step;
    snap_.block = snap_.blocks;
    const auto now = Clock::now();
    if (ev.stage_ms > 0.0) {
      snap_.last_step_ms = ev.stage_ms;
    } else {
      const double dt_ms = std::chrono::duration<double, std::milli>(now - last_step_t_).count();
      if (dt_ms > 0.0) snap_.last_step_ms = dt_ms;
    }
    last_step_t_ = now;
    if (ev.steps > 0) snap_.steps = ev.steps;
    if (ev.dit_ms >= 0.0) snap_.dit_ms = ev.dit_ms;
    if (ev.step_tflops > 0.0) snap_.step_tflops = ev.step_tflops;
    dirty_ = true;
  };

  if (ev.decoded_rgb && ev.decoded_w > 0 && ev.decoded_h > 0) {
    const std::uint8_t* multi_rgb = nullptr;
    int multi_count = 0, multi_w = 0, multi_h = 0;
    float multi_fps = 0.f;
    if (engine_ && tela_get_preview_frames(engine_, &multi_rgb, &multi_count, &multi_w, &multi_h, &multi_fps) == 0 &&
        multi_rgb && multi_count > 1 && multi_w > 0 && multi_h > 0) {
      const int max_hud_frames = std::min(multi_count, 16);
      const std::size_t src_stride = std::size_t(multi_w) * std::size_t(multi_h) * 3;
      const double clip_s = (multi_fps > 0.f) ? double(multi_count) / double(multi_fps) : 1.0;
      const int period_ms = std::clamp(int(std::lround((clip_s / double(max_hud_frames)) * 1000.0)), 42, 220);
      std::vector<std::uint8_t> staged(std::size_t(max_hud_frames) * src_stride);
      for (int i = 0; i < max_hud_frames; ++i) {
        const int src_i = int(std::lround(double(i) * double(multi_count - 1) / double(max_hud_frames - 1)));
        const std::uint8_t* src = multi_rgb + std::size_t(std::clamp(src_i, 0, multi_count - 1)) * src_stride;
        std::memcpy(staged.data() + std::size_t(i) * src_stride, src, src_stride);
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (!has_grid_) reset_grid_locked(multi_w, multi_h);
        pending_raw_rgb_ = std::move(staged);
        pending_raw_count_ = max_hud_frames;
        pending_raw_w_ = multi_w;
        pending_raw_h_ = multi_h;
        pending_raw_period_ms_ = period_ms;
        raw_frames_dirty_ = true;
        latent_dirty_ = false;
        has_decoded_rgb_ = false;
        update_timing_locked();
      }
      cv_.notify_one();
      return;
    }
    PreviewGrid g;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (!has_grid_) reset_grid_locked(ev.decoded_w, ev.decoded_h);
      g = grid_;
    }
    std::vector<std::uint8_t> sharp(std::size_t(g.px_w()) * std::size_t(g.px_h()) * 3);
    downsample_rgb_box(ev.decoded_rgb, ev.decoded_w, ev.decoded_h, sharp.data(), g.px_w(), g.px_h());
    std::string apc;
    if (kitty_enabled_)
      apc = build_kitty_preview_apc(ev.decoded_rgb, ev.decoded_w, ev.decoded_h, g, scale_, k_hud_kitty_image_id);
    {
      std::lock_guard<std::mutex> lock(mu_);
      decoded_preview_rgb_ = std::move(sharp);
      if (!apc.empty()) kitty_apc_ = std::move(apc);
      raw_frames_dirty_ = false;
      latent_dirty_ = false;
      has_decoded_rgb_ = true;
      update_timing_locked();
    }
    cv_.notify_one();
    return;
  }

  const bool is_24ch = (ev.latent_channels == 0 || ev.latent_channels == 24);
  if (is_24ch && ev.denoised && ev.video_h > 0 && ev.video_w > 0 && ev.video_t > 0) {
    const std::vector<int> kfs = select_keyframe_indices(ev.video_t);
    const int nframes = int(kfs.size());
    ensure_buffers(ev.video_h, ev.video_w, nframes);
    const std::size_t hw = std::size_t(ev.video_h) * std::size_t(ev.video_w), frame_floats = 24u * hw;
    const int wi = next_write_buf_;
    if (slot_dma_pending_[std::size_t(wi)]) {
      slot_dma_done_[std::size_t(wi)].sync();
      slot_dma_pending_[std::size_t(wi)] = false;
    }
    float* dst = nullptr;
    std::size_t cap_floats = 0;
    std::uint64_t seq = 0;
    {
      std::lock_guard<std::mutex> lock(mu_);
      dst = pinned_ptr(wi);
      cap_floats = pinned_floats_;
      if (dst && cap_floats >= std::size_t(nframes) * frame_floats) {
        if (active_buf_ == wi) {
          active_buf_ = -1;
          latent_dirty_ = false;
        }
        slot_busy_[std::size_t(wi)] = true;
        seq = ++next_slot_seq_;
        slot_seq_[std::size_t(wi)] = seq;
      }
    }
    if (dst && cap_floats >= std::size_t(nframes) * frame_floats) {
      ScopeGuard release_busy([&] {
        std::lock_guard<std::mutex> lock(mu_);
        if (slot_seq_[std::size_t(wi)] == seq) slot_busy_[std::size_t(wi)] = false;
      });
      next_write_buf_ = 1 - wi;
      const StepReady ready{this, wi, ev.step, ev.steps, nframes, ev.video_h, ev.video_w,
                            ev.stage_ms, ev.dit_ms, ev.step_tflops, seq};
      if (ev.is_device) {
        if (stream_device_ < 0 && cudaGetDevice(&stream_device_) != cudaSuccess) {
          (void)cudaGetLastError();
          stream_device_ = -1;
        }
        if (!slot_dma_done_[std::size_t(wi)]) slot_dma_done_[std::size_t(wi)] = gpu::Event::create();
        const std::size_t hw_bytes = hw * sizeof(float);
        auto stream = static_cast<cudaStream_t>(ev.cuda_stream);
        for (int fi = 0; fi < nframes; ++fi) {
          CUDA_CHECK(cudaMemcpy2DAsync(dst + std::size_t(fi) * frame_floats, hw_bytes,
                                       ev.denoised + std::size_t(kfs[std::size_t(fi)]) * hw,
                                       std::size_t(ev.video_t) * hw_bytes, hw_bytes, 24,
                                       cudaMemcpyDeviceToHost, stream));
        }
        last_stream_ = ev.cuda_stream, has_stream_work_ = true;
        launch_host_event<StepReady, &PreviewHud::on_step_ready_host>(stream, ready);
        slot_dma_done_[std::size_t(wi)].record(stream);
        slot_dma_pending_[std::size_t(wi)] = true;
        release_busy.dismiss();
      } else {
        const std::size_t stride = std::size_t(ev.video_t) * hw;
        for (int fi = 0; fi < nframes; ++fi)
          for (int c = 0; c < 24; ++c)
            std::memcpy(dst + std::size_t(fi) * frame_floats + std::size_t(c) * hw,
                        ev.denoised + std::size_t(c) * stride + std::size_t(kfs[std::size_t(fi)]) * hw,
                        hw * sizeof(float));
        release_busy.dismiss();
        on_step_ready_host(ready);
      }
      return;
    }
  }

  {
    std::lock_guard<std::mutex> lock(mu_);
    update_timing_locked();
  }
  cv_.notify_one();
}

void PreviewHud::on_decode_done(const tela_progress_event& ev) {
  PreviewGrid g;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!has_grid_ && ev.decoded_w > 0 && ev.decoded_h > 0) reset_grid_locked(ev.decoded_w, ev.decoded_h);
    g = grid_;
  }
  std::vector<std::uint8_t> sharp;
  std::string apc;
  if (ev.decoded_rgb && ev.decoded_w > 0 && ev.decoded_h > 0) {
    sharp.resize(std::size_t(g.px_w()) * std::size_t(g.px_h()) * 3);
    downsample_rgb_box(ev.decoded_rgb, ev.decoded_w, ev.decoded_h, sharp.data(), g.px_w(), g.px_h());
    if (kitty_enabled_)
      apc = build_kitty_preview_apc(ev.decoded_rgb, ev.decoded_w, ev.decoded_h, g, scale_, k_hud_kitty_image_id);
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    snap_.decode_ms = ev.decode_ms, dirty_ = true;
    if (!sharp.empty()) { decoded_preview_rgb_ = std::move(sharp); has_decoded_rgb_ = true; }
    if (!apc.empty()) kitty_apc_ = std::move(apc);
  }
  cv_.notify_one();
}

void PreviewHud::on_done(const tela_progress_event& ev) {
  if (is_finished_.exchange(true, std::memory_order_acq_rel)) return;
  sync_stream();
  stop_worker();
  {
    std::lock_guard<std::mutex> lock(mu_);
    apply_common_locked(ev);
    if (!has_grid_ && ev.decoded_w > 0 && ev.decoded_h > 0) reset_grid_locked(ev.decoded_w, ev.decoded_h);
    snap_.phase = HudPhase::done;
    snap_.elapsed_s = snap_.stage_elapsed_s = ev.stage_ms > 0.0 ? ev.stage_ms / 1000.0 : elapsed_sec(render_t0_);
    const std::size_t exp = std::size_t(grid_.px_w()) * std::size_t(grid_.px_h()) * 3;
    if (has_decoded_rgb_ && decoded_preview_rgb_.size() == exp) {
      preview_rgb_ = decoded_preview_rgb_;
    } else if (ev.decoded_rgb && ev.decoded_w > 0 && ev.decoded_h > 0) {
      preview_rgb_.resize(exp);
      downsample_rgb_box(ev.decoded_rgb, ev.decoded_w, ev.decoded_h, preview_rgb_.data(), grid_.px_w(), grid_.px_h());
      has_decoded_rgb_ = true;
    } else if (has_latent_ && latent_dirty_ && active_buf_ >= 0 && !slot_busy_[std::size_t(active_buf_)] &&
               pinned_ptr(active_buf_)) {
      std::vector<std::uint8_t> done_rgb(std::size_t(latent_h_) * std::size_t(latent_w_) * 3);
      project_latent_rgb(pinned_ptr(active_buf_), latent_h_, latent_w_, done_rgb.data());
      preview_rgb_.resize(exp);
      resize_rgb(done_rgb.data(), latent_w_, latent_h_, preview_rgb_.data(), grid_.px_w(), grid_.px_h());
      latent_dirty_ = false;
    } else if (!preview_frames_.empty()) {
      preview_rgb_ = preview_frames_[0];
    }
    if (kitty_enabled_ && kitty_apc_.empty() && ev.decoded_rgb && ev.decoded_w > 0 && ev.decoded_h > 0)
      kitty_apc_ = build_kitty_preview_apc(ev.decoded_rgb, ev.decoded_w, ev.decoded_h, grid_, scale_, k_hud_kitty_image_id);
    write_tty(format_hud(snap_, preview_rgb_.data(), grid_.rows, grid_.cols, term_cols_, has_drawn_));
    if (kitty_enabled_ && !kitty_apc_.empty()) write_tty(std::format("\x1b[{}A\r{}\x1b[{}B\r", grid_.rows, kitty_apc_, grid_.rows));
    has_drawn_ = true;
  }
  restore_terminal();
}

void PreviewHud::on_event(const tela_progress_event& ev) {
  if (is_finished_.load(std::memory_order_acquire)) return;
  switch (ev.stage) {
    case TELA_STAGE_CALIBRATE: on_calibrate(ev); break;
    case TELA_STAGE_ENCODE_START: on_stage_start(ev, true); break;
    case TELA_STAGE_SAMPLE_START: on_stage_start(ev, false); break;
    case TELA_STAGE_ENCODE_DONE: {
      { std::lock_guard<std::mutex> lock(mu_); snap_.encode_ms = ev.encode_ms; dirty_ = true; }
      cv_.notify_one();
      break;
    }
    case TELA_STAGE_BLOCK: {
      int steps = ev.steps, blocks = ev.blocks;
      if (steps <= 0 || blocks <= 0) {
        std::lock_guard<std::mutex> lock(mu_);
        if (steps <= 0) steps = snap_.steps;
        if (blocks <= 0) blocks = snap_.blocks;
      }
      const BlockTick tick{this, ev.step, steps, ev.block, blocks};
      if (!ev.cuda_stream) {
        on_block_host(tick);
        break;
      }
      if (stream_device_ < 0 && cudaGetDevice(&stream_device_) != cudaSuccess) {
        (void)cudaGetLastError();
        stream_device_ = -1;
      }
      if (has_stream_work_ && last_stream_ != ev.cuda_stream) sync_stream();
      last_stream_ = ev.cuda_stream, has_stream_work_ = true;
      launch_host_event<BlockTick, &PreviewHud::on_block_host>(static_cast<cudaStream_t>(ev.cuda_stream), tick);
      break;
    }
    case TELA_STAGE_STEP_X0: on_step_x0(ev); break;
    case TELA_STAGE_DECODE_START: {
      refresh_vram();
      {
        std::lock_guard<std::mutex> lock(mu_);
        snap_.phase = HudPhase::decode, stage_t0_ = Clock::now(), dirty_ = true;
        if (ev.dit_ms >= 0.0) snap_.dit_ms = ev.dit_ms;
      }
      cv_.notify_one();
      break;
    }
    case TELA_STAGE_DECODE_DONE: on_decode_done(ev); break;
    case TELA_STAGE_DONE: on_done(ev); break;
  }
}

void PreviewHud::worker_loop() {
  std::vector<float> local_z0;
  std::vector<std::uint8_t> full_rgb, frame_rgb;
  {
    std::lock_guard<std::mutex> lock(mu_);
    last_anim_t_ = Clock::now();
  }
  while (true) {
    HudSnapshot snap;
    PreviewGrid g;
    std::uint64_t ggen = 0;
    bool need_project = false, need_raw_encode = false, is_redraw = false, clear_kitty = false;
    int lh = 0, lw = 0, lframes = 0, raw_count = 0, raw_w = 0, raw_h = 0, raw_period = 220;
    std::vector<std::uint8_t> local_raw;
    std::string kitty_frame;
    {
      std::unique_lock<std::mutex> lock(mu_);
      const auto wait_ms = std::chrono::milliseconds(std::min(80, anim_period_ms_));
      cv_.wait_for(lock, wait_ms, [&] { return !running_ || dirty_ || raw_frames_dirty_; });
      if (!running_) break;
      const bool anim_tick =
          !has_decoded_rgb_ && preview_frames_.size() > 1 &&
          (Clock::now() - last_anim_t_ >= std::chrono::milliseconds(anim_period_ms_));
      const bool periodic = (snap_.phase == HudPhase::encode || snap_.phase == HudPhase::decode);
      if (!dirty_ && !raw_frames_dirty_ && !periodic && !anim_tick) continue;
      dirty_ = false, snap = snap_, g = grid_, ggen = grid_gen_, is_redraw = has_drawn_;
      snap.elapsed_s = elapsed_sec(render_t0_), snap.stage_elapsed_s = elapsed_sec(stage_t0_);
      if (has_decoded_rgb_ && !decoded_preview_rgb_.empty()) {
        frame_rgb = decoded_preview_rgb_;
        if (kitty_enabled_ && !kitty_apc_.empty()) kitty_frame = kitty_apc_;
      } else if (raw_frames_dirty_ && pending_raw_count_ > 0 && pending_raw_w_ > 0 && pending_raw_h_ > 0) {
        local_raw = std::move(pending_raw_rgb_);
        raw_count = pending_raw_count_, raw_w = pending_raw_w_, raw_h = pending_raw_h_;
        raw_period = pending_raw_period_ms_, pending_raw_count_ = 0, raw_frames_dirty_ = false;
        need_raw_encode = true;
      } else if (has_latent_ && latent_dirty_ && active_buf_ >= 0 && !slot_busy_[std::size_t(active_buf_)] &&
                 pinned_ptr(active_buf_) && latent_frames_ > 0) {
        const std::size_t floats = std::size_t(latent_frames_) * 24u * std::size_t(latent_h_) * std::size_t(latent_w_);
        local_z0.resize(floats);
        std::memcpy(local_z0.data(), pinned_ptr(active_buf_), floats * sizeof(float));
        lh = latent_h_, lw = latent_w_, lframes = latent_frames_, latent_dirty_ = false, need_project = true;
      } else if (!preview_frames_.empty()) {
        if (anim_tick && preview_frames_.size() > 1) {
          anim_idx_ = (anim_idx_ + 1) % preview_frames_.size();
          last_anim_t_ = Clock::now();
        }
        if (anim_idx_ >= preview_frames_.size()) anim_idx_ = 0;
        frame_rgb = preview_frames_[anim_idx_];
        if (kitty_enabled_ && anim_idx_ < preview_kitty_frames_.size())
          kitty_frame = preview_kitty_frames_[anim_idx_];
      } else {
        frame_rgb = preview_rgb_;
      }
    }
    if (need_raw_encode) {
      const std::size_t src_stride = std::size_t(raw_w) * std::size_t(raw_h) * 3;
      const std::size_t dst_bytes = std::size_t(g.px_w()) * std::size_t(g.px_h()) * 3;
      std::vector<std::vector<std::uint8_t>> frames(static_cast<std::size_t>(raw_count));
      std::vector<std::string> kitty_frames;
      if (kitty_enabled_) kitty_frames.resize(static_cast<std::size_t>(raw_count));
      for (int i = 0; i < raw_count; ++i) {
        const std::uint8_t* src = local_raw.data() + std::size_t(i) * src_stride;
        frames[std::size_t(i)].resize(dst_bytes);
        downsample_rgb_box(src, raw_w, raw_h, frames[std::size_t(i)].data(), g.px_w(), g.px_h());
        if (kitty_enabled_)
          kitty_frames[std::size_t(i)] =
              build_kitty_preview_apc(src, raw_w, raw_h, g, scale_, k_hud_kitty_image_id);
      }
      std::lock_guard<std::mutex> lock(mu_);
      if (grid_gen_ == ggen) {
        preview_frames_ = std::move(frames);
        preview_kitty_frames_ = std::move(kitty_frames);
        anim_period_ms_ = raw_period;
        if (anim_idx_ >= preview_frames_.size()) anim_idx_ = 0;
        last_anim_t_ = Clock::now();
        frame_rgb = preview_frames_[anim_idx_];
        if (kitty_enabled_ && anim_idx_ < preview_kitty_frames_.size())
          kitty_frame = preview_kitty_frames_[anim_idx_];
      } else {
        g = grid_;
        frame_rgb = preview_rgb_;
      }
    } else if (need_project) {
      const std::size_t ffloats = 24u * std::size_t(lh) * std::size_t(lw);
      const std::size_t px_bytes = std::size_t(g.px_w()) * std::size_t(g.px_h()) * 3;
      full_rgb.resize(std::size_t(lh) * std::size_t(lw) * 3);
      std::vector<std::vector<std::uint8_t>> projected(static_cast<std::size_t>(lframes));
      for (int fi = 0; fi < lframes; ++fi) {
        project_latent_rgb(local_z0.data() + std::size_t(fi) * ffloats, lh, lw, full_rgb.data());
        projected[std::size_t(fi)].resize(px_bytes);
        resize_rgb(full_rgb.data(), lw, lh, projected[std::size_t(fi)].data(), g.px_w(), g.px_h());
      }
      std::lock_guard<std::mutex> lock(mu_);
      if (grid_gen_ == ggen) {
        preview_frames_ = std::move(projected);
        preview_kitty_frames_.clear();
        anim_period_ms_ = 220;
        clear_kitty = kitty_drawn_;
        kitty_drawn_ = false;
        if (anim_idx_ >= preview_frames_.size()) anim_idx_ = 0;
        last_anim_t_ = Clock::now();
        frame_rgb = preview_frames_[anim_idx_];
      } else {
        g = grid_;
        frame_rgb = preview_rgb_;
      }
    }
    if (clear_kitty) write_tty(std::format("\x1b_Ga=d,d=I,i={},q=2;\x1b\\", k_hud_kitty_image_id));
    write_tty(format_hud(snap, frame_rgb.data(), g.rows, g.cols, term_cols_, is_redraw));
    if (!kitty_frame.empty()) {
      write_tty(std::format("\x1b[{}A\r{}\x1b[{}B\r", g.rows, kitty_frame, g.rows));
      std::lock_guard<std::mutex> lock(mu_);
      kitty_drawn_ = true;
    }
    {
      std::lock_guard<std::mutex> lock(mu_);
      has_drawn_ = true;
    }
  }
}

}
