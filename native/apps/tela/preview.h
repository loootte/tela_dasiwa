#pragma once

#include "core/base64.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/ring.h"
#include "tela/engine.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace tela::cli {

inline constexpr float k_latent_to_rgb[3][24] = {
    {-1.835213f, -3.177103f, +52.738117f, +19.085371f, +12.508756f, +15.373006f, +3.237653f, +4.915442f,
     +0.801089f, +27.720369f, -8.543862f, -5.024215f, +1.531772f, -1.665910f, -0.918495f, +0.659245f,
     -1.217809f, -6.498866f, -2.112811f, +8.887897f, -0.429358f, -2.619431f, -1.846158f, -0.011538f},
    {-18.840019f, +7.827467f, +38.744621f, +4.201261f, +20.023781f, +12.462806f, +1.490300f, +4.719649f,
     -0.107990f, +16.038593f, -6.264716f, -1.815752f, +0.693487f, +0.059705f, +0.736981f, -0.545434f,
     -0.192732f, -4.962089f, -1.655858f, +5.800905f, -0.073903f, -4.411370f, +0.367511f, +0.352521f},
    {-19.955292f, -1.122087f, +28.098228f, -25.810837f, -1.179084f, -0.111628f, -0.177404f, -0.554823f,
     -0.187241f, +12.384982f, -0.355648f, +3.636992f, +3.052049f, -0.943235f, +1.910877f, -1.737679f,
     +0.455490f, -1.625906f, -2.284287f, +4.641186f, +1.770336f, -4.545582f, +1.884891f, +0.421952f},
};
inline constexpr float k_latent_to_rgb_bias[3] = {+145.880188f, +138.969955f, +130.376190f};
inline constexpr int k_max_preview_frames = 8;
inline constexpr std::array<std::string_view, 5> k_sfumato_glyphs = {"\xc2\xb7", "\xe2\x96\x91", "\xe2\x96\x92", "\xe2\x96\x93", "\xe2\x96\x88"};

struct PreviewGrid {
  int rows = 15, cols = 17;
  int px_h() const { return rows * 2; }
  int px_w() const { return cols; }
};

enum class HudPhase : std::uint8_t { calibrate, encode, sample, decode, done };

struct HudSnapshot {
  HudPhase phase = HudPhase::encode;
  std::string calibrate_label, output_name = "out.mp4", gpu_name = "GPU", quant = "INT8";
  int cc = 0, frames = 0, width = 0, height = 0;
  int step = 0, steps = 6, block = 0, blocks = 50, packed_rows = 0, resident_blocks = 50, total_blocks = 50;
  bool is_spark = true, has_decode = true;
  float spark_topk = 0.2f;
  std::size_t vram_used_bytes = 0, vram_total_bytes = 0, vram_budget_bytes = 0, stream_bytes = 0;
  double elapsed_s = 0.0, stage_elapsed_s = 0.0, last_step_ms = 0.0, step_tflops = 0.0;
  int last_step_idx = -1;
  double encode_ms = -1.0, dit_ms = -1.0, decode_ms = -1.0;
};

bool is_preview_enabled(int mode, bool is_tty, const char* term);
bool is_preview_enabled(int mode, int fd);
std::vector<int> select_keyframe_indices(int video_t, int max_frames = k_max_preview_frames);
PreviewGrid fit_preview_grid(int video_w, int video_h, int term_cols = 0, int term_rows = 0, float scale = 1.0f);
void project_latent_rgb(const float* z0, int video_h, int video_w, std::uint8_t* rgb_out);
void resize_rgb(const std::uint8_t* src, int src_w, int src_h, std::uint8_t* dst, int dst_w, int dst_h);
void downsample_rgb_box(const std::uint8_t* src, int src_w, int src_h, std::uint8_t* dst, int dst_w, int dst_h);
std::vector<std::uint8_t> make_placeholder_rgb(int w, int h);
inline std::string base64_encode(const std::uint8_t* data, std::size_t len) {
  return (!data || len == 0) ? std::string{} : tela::base64::encode(data, len);
}
bool supports_kitty_graphics(std::string_view proto, std::string_view kitty_window_id, std::string_view term_program,
                             std::string_view term, std::string_view no_color,
                             std::string_view tmux = {}, std::string_view sty = {});
bool supports_kitty_graphics();
std::pair<int, int> kitty_preview_size(int decoded_w, int decoded_h, float scale = 1.0f);
std::string render_kitty_image(const std::uint8_t* rgb, int w, int h, int cols, int rows, std::uint32_t image_id = 0);
void encode_halfblock_row(const std::uint8_t* rgb, int w, int y0, int y1, std::string& out);
std::vector<std::uint8_t> sfumato_levels(float fraction, int width = 24);
std::vector<std::uint8_t> sfumato_encode_levels(int width, double elapsed_s);
std::string sfumato_glyphs(const std::vector<std::uint8_t>& levels);
std::string sfumato_bar_from_levels(const std::vector<std::uint8_t>& levels);
std::string sfumato_bar(float fraction, int width = 24);
double effective_tops(int packed_rows, double step_ms, bool is_dense_step = false, float spark_topk = 0.2f);
float weighted_step_fraction(int step, int steps, int block, int blocks, bool is_spark);
std::string clip_ansi(std::string_view text, int max_cols);
std::string format_calibrate_line(int block, int blocks, double elapsed_s, std::string_view label = {},
                                  bool is_colour = true, int width = 24);
std::array<std::string, 5> format_hud_lines(const HudSnapshot& s);
std::string format_hud(const HudSnapshot& s, const std::uint8_t* preview_rgb,
                       int preview_rows, int preview_cols, int term_cols = 0, bool is_redraw = false);
void install_cli_signal_handlers();

class PreviewHud {
 public:
  explicit PreviewHud(std::string output_name, float scale = 1.0f);
  ~PreviewHud();
  PreviewHud(const PreviewHud&) = delete;
  PreviewHud& operator=(const PreviewHud&) = delete;

  void set_output_name(std::string output_name);
  void set_engine(tela_engine* engine) noexcept { engine_ = engine; }
  void finish();
  HudSnapshot snapshot() const;
  bool has_decoded_preview() const;
  static void callback(void* ctx, const tela_progress_event* event);

 private:
  struct BlockTick { PreviewHud* hud; int step, steps, block, blocks; };
  struct StepReady {
    PreviewHud* hud;
    int buf_idx, step, steps, num_frames, video_h, video_w;
    double step_ms, dit_ms, step_tflops;
    std::uint64_t seq;
  };

  void on_event(const tela_progress_event& ev);
  void apply_common_locked(const tela_progress_event& ev);
  void on_calibrate(const tela_progress_event& ev);
  void on_stage_start(const tela_progress_event& ev, bool is_encode);
  void on_step_x0(const tela_progress_event& ev);
  void on_decode_done(const tela_progress_event& ev);
  void on_done(const tela_progress_event& ev);
  void on_block_host(const BlockTick& tick);
  void on_step_ready_host(const StepReady& ready);
  void sync_stream();
  void clear_cal_line();
  void reset_grid_locked(int video_w, int video_h);
  void ensure_buffers(int video_h, int video_w, int num_frames = k_max_preview_frames);
  float* pinned_ptr(int idx) const {
    if (idx < 0 || idx >= 2) return nullptr;
    const auto& buf = pinned_z0_[std::size_t(idx)];
    return buf ? reinterpret_cast<float*>(buf->data()) : nullptr;
  }
  void refresh_vram();
  void start_worker();
  void stop_worker();
  void worker_loop();
  void write_tty(std::string_view data);
  void restore_terminal();

  mutable std::mutex mu_;
  mutable std::mutex tty_mu_;
  std::condition_variable cv_;
  std::thread worker_;
  std::atomic<bool> is_finished_{false};
  bool running_ = false, dirty_ = false, has_drawn_ = false, has_cal_line_ = false;
  int saved_stderr_fd_ = -1, term_cols_ = 80, term_rows_ = 0;
  std::FILE* tty_ = nullptr;
  bool has_grid_ = false, has_stream_work_ = false;
  void* last_stream_ = nullptr;
  int stream_device_ = -1;

  HudSnapshot snap_;
  const float scale_;
  PreviewGrid grid_;
  std::uint64_t grid_gen_ = 0;
  std::chrono::steady_clock::time_point render_t0_{}, stage_t0_{}, last_anim_t_{}, last_step_t_{};

  std::array<std::unique_ptr<Pinned>, 2> pinned_z0_;
  std::array<gpu::Event, 2> slot_dma_done_;
  std::array<bool, 2> slot_dma_pending_{false, false};
  std::array<bool, 2> slot_busy_{false, false};
  std::array<std::uint64_t, 2> slot_seq_{0, 0};
  std::uint64_t next_slot_seq_ = 0;
  std::size_t pinned_floats_ = 0;
  int active_buf_ = -1, next_write_buf_ = 0, latent_h_ = 0, latent_w_ = 0, latent_frames_ = 0;
  bool has_latent_ = false, latent_dirty_ = false, has_decoded_rgb_ = false, kitty_enabled_ = false;

  std::vector<std::uint8_t> preview_rgb_, decoded_preview_rgb_;
  std::string kitty_apc_;
  std::vector<std::vector<std::uint8_t>> preview_frames_;
  std::vector<std::string> preview_kitty_frames_;
  std::vector<std::uint8_t> pending_raw_rgb_;
  int pending_raw_count_ = 0, pending_raw_w_ = 0, pending_raw_h_ = 0, pending_raw_period_ms_ = 220;
  bool raw_frames_dirty_ = false, kitty_drawn_ = false;
  int anim_period_ms_ = 220;
  std::size_t anim_idx_ = 0;
  tela_engine* engine_ = nullptr;

  static constexpr std::size_t k_max_buffered_logs = 256;
  std::mutex log_mu_;
  std::vector<std::string> buffered_logs_;
  std::size_t dropped_logs_ = 0;
  std::unique_ptr<ScopedLogSink> log_sink_;
};

}
