#pragma once

#include "core/check.h"
#include "engine/inpaint.h"
#include "engine/pipeline.h"
#include "models/h3/cache.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/stages.h"
#include "models/h3/tae.h"
#include "plan/plan.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace tela::models::h3 {

using Clock = std::chrono::steady_clock;
inline double since_ms(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

struct ProgressRelay {
  tela_progress_fn fn = nullptr;
  void* ctx = nullptr;
  const std::atomic<bool>* cancel = nullptr;
  tae::Decoder* tae = nullptr;
  tae::Decoder* (*try_upgrade_tae)(void*) = nullptr;
  void* upgrade_ctx = nullptr;
  engine::PreviewFramesView* tae_view = nullptr;
  float tae_fps = 0.f;
  bool tae_allow_graph = true;
  std::size_t tae_vram_budget = 0;
  tela_progress_event base{};
  void emit(tela_stage stage, double stage_ms = 0.0) {
    if (!fn) return;
    tela_progress_event ev = base;
    ev.stage = stage, ev.stage_ms = stage_ms;
    fn(ctx, &ev);
  }
};

struct CanvasState {
  bool active = false;
  int frames = 0, width = 0, height = 0;
  engine::inpaint::CropPlan crop_plan;
  std::vector<std::uint8_t> orig_rgb, render_rgb;
  std::vector<float> orig_mask, render_mask, audio;
  engine::Canvas encoded;
};

struct TwoStagePlan {
  bool active = false;
  int target_width = 0;
  int target_height = 0;
  std::vector<float> stage1_knots;
  std::vector<float> stage2_knots;
  int stage1_stop_after_step = 0;
  float split_sigma = 0.f;
};

struct RenderState {
  tela_inputs eff{};
  std::vector<tela_video> eff_guides;
  engine::PackSettings eff_pack;
  plan::Settings eff_attn;
  model::Request request;
  engine::Geometry geometry;
  engine::WindowPlan wplan;
  engine::WindowSchedule window_schedule;
  engine::WindowPackContext wpacked;
  std::vector<model::ContextWindow> ctx_windows;
  ProgressRelay relay;
  engine::Picture first_frame_pic, last_frame_pic;
  engine::KeyframeInputs keyframes;
  std::vector<engine::Keyframe> guide_clip_keyframes;
  CanvasState canvas;
  std::vector<engine::RefModBlock> refmod_blocks;
  TwoStagePlan two_stage;
  std::optional<engine::Encoded> stage2_encoded;
  std::optional<engine::GazeSet> stage2_gazes;
  double stage2_gaze_ms = 0.0;
  bool stage2_has_guide = false;
  bool stage2_is_pcrg = false;
  std::vector<float> control_latent;
  std::string name = "render";
  double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0, keyframe_ms = 0, upscale_ms = 0;
  std::size_t dit_peak_bytes = 0;
};

bool same_file_path(const std::filesystem::path& a, const std::filesystem::path& b);
std::size_t effective_budget_bytes(const model::Model& model, int device, std::size_t vram_budget_bytes);
void release_dit_host_pins(model::Model& model, cudaStream_t stream);
void ensure_vram(model::Model& model, int device, std::size_t vram_budget_bytes, cudaStream_t stream,
                 std::size_t need_bytes, std::size_t headroom_bytes, const char* reason = "ensure_vram");

bool is_latent_canvas_path(const std::filesystem::path& path);
void check_canvas_options(const model::Options& opts);
void prepare_canvas(const model::Options& opts, const engine::PackSettings& pack, tela_inputs& eff, CanvasState& canvas,
                    engine::inpaint::CanvasMedia& cm);
void encode_canvas(const model::Options& opts, model::Model& model, engine::Codecs& codecs, const engine::Geometry& g,
                   CanvasState& canvas, cudaStream_t stream, engine::RenderResult& out);
void composite_canvas(const CanvasState& canvas, const engine::MaskSpec& mask, engine::Decoded& decoded);

enum class WeightAction : std::uint8_t { keep, rebranch, reload_same_device, reload_new_device };
enum class CodecAction : std::uint8_t { keep, reconfigure_retention, reset };

struct ConfigurePlan {
  bool first_configure = false, had_prev_branches = false;
  WeightAction weights = WeightAction::keep;
  CodecAction codecs = CodecAction::keep;
  bool reopen_plan = false, reload_ref_lora = false, reset_cache = false;
  std::filesystem::path effective_image_vae;
  bool reloads_weights() const noexcept {
    return weights == WeightAction::reload_same_device || weights == WeightAction::reload_new_device;
  }
};

struct ConfigureSnapshot {
  bool configured = false, is_ready = false, has_audio = false;
  model::HeadKind head_kind = model::HeadKind::plain;
  gpu::Precision precision{};
  const model::Options* options = nullptr;
};

ConfigurePlan plan_configure(const ConfigureSnapshot& cur, const model::Options& next,
                             const gpu::Precision& next_precision, const std::vector<lora::File>& cur_eff,
                             const std::vector<lora::File>& next_eff);

void check_inputs(const tela_inputs& in);
engine::WindowPlan plan_h3_windows(const model::Options& opts, const model::Model& model, const engine::Geometry& g,
                                   std::span<const engine::RefModBlock> refmods, const plan::Settings& attn, int steps,
                                   float cfg_scale, bool has_dwd);
void resolve_inputs(const model::Options& opts, const model::Model& model, RenderState& s);
void run_conditioning_and_pack(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               engine::Cache& cache, cudaStream_t stream, RenderState& s, engine::RenderResult& out);
void encode_guide_clips(const model::Options& opts, model::Model& model, engine::Codecs& codecs, RenderState& s,
                        cudaStream_t stream, engine::RenderResult& out);

std::pair<int, int> resolve_upscale_target_size(const model::LatentUpscalerSpec& spec, int src_w, int src_h);
engine::AudioMode stage2_audio_mode(model::LatentUpscaleMode mode, engine::AudioMode stage1_mode,
                                    bool has_audio_latent) noexcept;
void apply_split_audio_carry(model::LatentUpscaleMode mode, engine::AudioMode audio_mode, int stage1_stop_step,
                             std::vector<float>& stage1_audio_state,
                             std::vector<std::vector<float>>& stage1_step_noise_audio,
                             model::Request& stage2_req) noexcept;
void check_latent_upscaler_guards(const model::Options& parsed, const engine::Options& common);
TwoStagePlan plan_two_stage_schedule(const model::Options& opts, const model::StepHead& head);
void check_two_stage_upfront(const model::Options& opts, const model::Model& model, RenderState& s);
void pack_request_from_encoded(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               const engine::Encoded& encoded, bool has_guide, bool is_pcrg,
                               const engine::GazeSet* gazes, double gaze_ms, std::size_t eff_budget_bytes,
                               cudaStream_t stream, RenderState& s, engine::RenderResult& out);
bool run_latent_upscale_handoff(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                model::Result& stage1_res, cudaStream_t stream, RenderState& s,
                                engine::RenderResult& out);

}
