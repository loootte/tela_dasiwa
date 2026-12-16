#pragma once

#include "core/parse.h"
#include "engine/inpaint.h"
#include "engine/options.h"
#include "gpu/profile.h"
#include "lora/lora.h"
#include "models/h3/codecopsd.h"
#include "models/h3/refmod.h"
#include "models/h3/stages.h"
#include "models/qwen3vl/qwen3vl.h"
#include "plan/plan.h"

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace tela::model {

inline constexpr std::string_view k_text_nvfp4_awq_file = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors";
inline constexpr std::string_view k_text_nvfp4_file = "qwen3vl_32b_minimax_h3_nvfp4.safetensors";
inline constexpr std::string_view k_text_w4a8_file = "qwen3vl_32b_minimax_h3_int4.safetensors";
inline constexpr std::string_view k_text_int8_file = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
inline constexpr std::string_view k_text_bf16_file = "qwen3vl_32b_minimax_h3_bf16.safetensors";
inline constexpr std::string_view k_vae_fp16_file = "minimax_h3_video_vae_fp16.safetensors";
inline constexpr std::string_view k_vae_int8_file = "minimax_h3_video_vae_int8_convrot.safetensors";
inline constexpr std::string_view k_ostris_image_vae_file = "ostris_h3_image_vae_fp16.safetensors";
inline constexpr std::string_view k_minimax_image_vae_file = "minimax_h3_image_vae_fp16.safetensors";
inline constexpr std::string_view k_taeh3_int8_file = "taeh3_decoder_int8.safetensors";
inline constexpr std::string_view k_taeh3_file = "taeh3.safetensors";
inline constexpr std::string_view k_taeh3_url =
    "https://huggingface.co/sfumato-ai/TAEH3/resolve/main/taeh3_decoder_int8.safetensors";

inline constexpr dial::Schema k_h3_dial_schema{
    .hidden = hidden, .model_family = k_dial_family, .shift_names = k_dial_shift_names, .bias_names = k_dial_bias_names};

struct LatentUpscalerSpec {
  std::filesystem::path checkpoint;
  enum class Mode : std::uint8_t { upscale_only, split, refine };
  Mode mode = Mode::upscale_only;
  int stage1_steps = 0;
  int stage2_steps = 0;
  float split_sigma = 0.f;
  float denoise = 0.f;
  float scale = 2.0f;
  int width = 0, height = 0;
  bool active() const noexcept { return !checkpoint.empty(); }
  bool operator==(const LatentUpscalerSpec&) const = default;
};

using LatentUpscaleMode = LatentUpscalerSpec::Mode;

struct Options : engine::Options {
  Options() {
    text_encoder = k_text_int8_file;
    sampler_name = "lcm";
  }

  std::filesystem::path video_vae = k_vae_fp16_file;
  std::filesystem::path video_vae_decode = k_vae_int8_file;
  std::filesystem::path image_vae = "auto";
  std::filesystem::path audio_vae = "minimax_h3_audio_vae_fp32.safetensors";
  std::vector<refmod::Spec> refmods;
  std::vector<float> dial_condition_bias;
  std::string dial_bias_key;
  bool force_host_refiner = false;
  bool is_vae_encode_int8 = true;
  vae::DecodePrecision vae_decode_precision = vae::DecodePrecision::int8;
  text_encoder::WeightPrecision text_precision = text_encoder::WeightPrecision::int8;
  int window_frames = 0;
  int window_overlap = 0;
  bool is_window_rope_global = false;
  engine::WindowBlend window_blend{};
  std::filesystem::path dwd_adapter;
  LatentUpscalerSpec latent_upscaler;
  int stop_after_step = 0;
  std::filesystem::path plato_key;
  std::filesystem::path first_frame;
  std::filesystem::path last_frame;
  std::vector<engine::GuideClipSpec> guide_clips;
  std::filesystem::path canvas;
  std::filesystem::path dub;
  engine::MaskSpec mask;
  bool has_explicit_audio_mode = false;
  bool has_explicit_knots = false;
  bool has_explicit_video_vae = false;
  bool has_explicit_video_vae_decode = false;
  bool has_explicit_vae_decode_precision = false;
  bool has_explicit_image_vae = false;
  bool has_explicit_text_precision = false;
  std::optional<float> av_lambda;
  std::uint64_t keep_int8_blocks_mask = 0;
  plan::Settings attention;
  engine::PackSettings pack;
  engine::CodecOpsdSettings codec_opsd;
};

std::filesystem::path find_default_checkpoint(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4 = false);
inline std::filesystem::path find_default_checkpoint(const std::filesystem::path& models_dir, bool prefer_nvfp4 = false) {
  if (models_dir.empty()) return {};
  const parse::ModelRoot root{models_dir, "explicit"};
  return find_default_checkpoint(std::span(&root, 1), prefer_nvfp4);
}

std::filesystem::path find_default_text_encoder(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4 = false);
inline std::filesystem::path find_default_text_encoder(const std::filesystem::path& models_dir, bool prefer_nvfp4 = false) {
  if (models_dir.empty()) return k_text_int8_file;
  const parse::ModelRoot root{models_dir, "explicit"};
  return find_default_text_encoder(std::span(&root, 1), prefer_nvfp4);
}

text_encoder::WeightPrecision resolve_text_precision(const Options& options, bool has_fp4);
void resolve_text_encoder(Options& opts, std::span<const parse::ModelRoot> roots, bool has_fp4, bool emit_log = true);

std::filesystem::path find_default_image_vae(std::span<const parse::ModelRoot> roots);
inline std::filesystem::path find_default_image_vae(const std::filesystem::path& models_dir) {
  if (models_dir.empty()) return {};
  const parse::ModelRoot root{models_dir, "explicit"};
  return find_default_image_vae(std::span(&root, 1));
}

class AsyncPreviewFetch {
 public:
  AsyncPreviewFetch() = default;
  ~AsyncPreviewFetch() noexcept { reset(); }
  AsyncPreviewFetch(const AsyncPreviewFetch&) = delete;
  AsyncPreviewFetch& operator=(const AsyncPreviewFetch&) = delete;
  AsyncPreviewFetch(AsyncPreviewFetch&&) = delete;
  AsyncPreviewFetch& operator=(AsyncPreviewFetch&&) = delete;

  template <class Fn>
  void start(Fn&& fn) {
    reset();
    stop_.store(false, std::memory_order_release);
    state_.store(State::pending, std::memory_order_release);
    try {
      worker_ = std::thread([this, task = std::forward<Fn>(fn)]() mutable {
        try {
          result_ = task(stop_);
          state_.store(result_.empty() ? State::failed : State::ready, std::memory_order_release);
        } catch (const std::exception& err) {
          try {
            error_ = err.what();
          } catch (...) {}
          state_.store(State::failed, std::memory_order_release);
        } catch (...) {
          try {
            error_ = "unknown error";
          } catch (...) {}
          state_.store(State::failed, std::memory_order_release);
        }
      });
    } catch (...) {
      state_.store(State::idle, std::memory_order_release);
      throw;
    }
  }

  bool is_active() const noexcept { return state_.load(std::memory_order_acquire) != State::idle; }
  bool is_done() const noexcept {
    const State s = state_.load(std::memory_order_acquire);
    return s == State::ready || s == State::failed;
  }

  bool try_take(std::filesystem::path& out_path, std::string* out_error = nullptr) {
    const State s = state_.load(std::memory_order_acquire);
    if (s != State::ready && s != State::failed) return false;
    if (worker_.joinable()) worker_.join();
    out_path = (s == State::ready) ? std::move(result_) : std::filesystem::path{};
    if (out_error) *out_error = (s == State::failed) ? std::move(error_) : std::string{};
    result_.clear();
    error_.clear();
    state_.store(State::idle, std::memory_order_release);
    return true;
  }

  void reset() noexcept {
    stop_.store(true, std::memory_order_release);
    try {
      if (worker_.joinable()) worker_.join();
    } catch (...) {}
    result_.clear();
    error_.clear();
    state_.store(State::idle, std::memory_order_release);
  }

 private:
  enum class State : std::uint8_t { idle, pending, ready, failed };
  static_assert(std::atomic<State>::is_always_lock_free);
  std::atomic<State> state_{State::idle};
  std::atomic<bool> stop_{false};
  std::filesystem::path result_;
  std::string error_;
  std::thread worker_;
};

std::filesystem::path find_default_preview_tae(std::span<const parse::ModelRoot> roots);
inline std::filesystem::path find_default_preview_tae(const std::filesystem::path& models_dir) {
  if (models_dir.empty()) return {};
  const parse::ModelRoot root{models_dir, "explicit"};
  return find_default_preview_tae(std::span(&root, 1));
}

std::span<const engine::OptionDef> option_defs() noexcept;
void check_spectral(const Options& options);
LatentUpscalerSpec parse_latent_upscaler_spec(std::string_view key, std::string_view value);
Options parse(const engine::Options& common, bool dedupe_loras = true);
Options parse(std::span<const std::string_view> pairs, Options options = {});

const char* apply_head_defaults(Options& options, const StepHead& head, bool has_audio);
std::string low_step_no_lora_warning(const Options& options, const StepHead& head);
std::filesystem::path resolve_preview_vae(const engine::PreviewVaeSpec& spec, std::span<const parse::ModelRoot> roots,
                                          bool allow_download, bool emit_log = true);
void resolve_vae_paths(Options& opts, std::span<const parse::ModelRoot> roots, bool include_image_vae,
                       bool emit_log = true, bool allow_preview_download = false);
engine::CodecPaths make_codec_paths(const Options& opts, bool refmod_only = false);

gpu::Profile pick_profile(const gpu::Facts& facts, const Options& options);

const char* quant_label(const gpu::Precision& p) noexcept;
std::filesystem::path resolve_adapter_overlay(const Options& options);
bool needs_weight_reload(bool is_ready, const Options& cur, const Options& next, const gpu::Precision& cur_precision,
                         const gpu::Precision& next_precision, const std::vector<lora::File>& cur_eff,
                         const std::vector<lora::File>& next_eff);

}
