#include "models/h3/dit_spectral.h"

#include "core/check.h"
#include "core/log.h"
#include "core/parse.h"
#include "models/common/sampler.h"
#include "models/h3/dit_graph.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/kernels/dit_embed.h"
#include "models/common/spectral_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tela::model::coarse {

using spectral::Config;
using spectral::GrowthDecision;
using spectral::Mode;
using spectral::RingStats;
using spectral::Stage;
using spectral::align_timestep;
using spectral::choose_next_size;
using spectral::effective_ratio;
using spectral::kappa;
using spectral::parse_schedule;
using spectral::ring_capacity;
using spectral::size_for_side;
namespace kernels = spectral::kernels;

namespace {

constexpr float k_min_start_sigma = 0.999f;
constexpr float k_max_observed_sigma = 0.90f;
constexpr float k_auto_min_scale = 0.65f;

[[noreturn]] void reject(const std::string& what) { throw parse::ValidationError("spectral: " + what, "spectral"); }

std::pair<int, int> online_start(const RunPlan& plan) {
  const float scale = plan.config.min_scale > 0.f ? plan.config.min_scale : k_auto_min_scale;
  const int full_side = std::min(plan.full_h, plan.full_w);
  return size_for_side(int(std::lround(scale * full_side)), plan.full_h, plan.full_w);
}

std::pair<int, int> fixed_size_at(const RunPlan& plan, int step) {
  std::pair<int, int> size{plan.stages.front().h, plan.stages.front().w};
  for (const Stage& stage : plan.stages)
    if (stage.step <= step) size = {stage.h, stage.w};
  return size;
}

}

void check_shape(const spectral::Config& config, int video_t, int video_h, int video_w, int steps) {
  const int max_dim = kernels::k_max_spectral_dim;
  if (video_t <= 0 || video_h < patch || video_w < patch || video_h % patch || video_w % patch || video_h > max_dim || video_w > max_dim)
    reject("the video latent " + std::to_string(video_h) + "x" + std::to_string(video_w) + " must be even and at most " +
           std::to_string(max_dim));
  if (ring_capacity(video_h, video_w) > kernels::k_max_spectral_rings) reject("the video latent has too many frequency rings");
  if (config.mode == Mode::fixed) parse_schedule(config.schedule_spec, video_h, video_w, steps);
}

void check_request(const Request& request) {
  if (!request.spectral.active()) return;
  if (!request.mask_video.empty()) reject("is incompatible with a video mask (inpainting)");
  if (request.diff_diffusion) reject("is incompatible with diff-diffusion");
  if (!request.extra_layouts.empty()) reject("is incompatible with windowed mode");
  if (request.layout_no_kf.rows > 0) reject("is incompatible with keyframe-until");
  if (!request.control_latent.empty()) reject("is incompatible with --controlnet");
  if (request.sigmas.size() < 2) reject("needs at least one denoise step");
  if (request.sigmas.front() < k_min_start_sigma)
    reject("needs a pure-noise start (the first sigma is " + std::to_string(request.sigmas.front()) +
           "); it is incompatible with partial-noise starts");
  if (request.stop_after_step > 0) reject("is incompatible with an early stop (--stop-after-step)");
  if (!request.guidance.is_default()) reject("is incompatible with --guidance / --slg");
  if (!supports_spectral_trace(request.sampler))
    reject("needs a supported single-stage sampler (lcm, euler, piflow, res_multistep or dpmpp_2m)");
  check_shape(request.spectral, request.video_t, request.video_h, request.video_w, int(request.sigmas.size()) - 1);
}

RunPlan make_run_plan(const Request& request) {
  check_request(request);
  RunPlan plan;
  plan.config = request.spectral;
  plan.sigmas = request.sigmas;
  plan.full_h = request.video_h, plan.full_w = request.video_w;
  plan.steps = int(request.sigmas.size()) - 1;
  plan.channels = latent_channels, plan.frames = request.video_t;
  if (plan.config.mode == Mode::fixed) plan.stages = parse_schedule(plan.config.schedule_spec, plan.full_h, plan.full_w, plan.steps);
  return plan;
}

std::pair<int, int> initial_size(const RunPlan& plan) {
  if (plan.steps <= 1) return {plan.full_h, plan.full_w};
  return plan.config.mode == Mode::fixed ? fixed_size_at(plan, 0) : online_start(plan);
}

std::pair<int, int> next_size(const RunPlan& plan, int step, float t_cur, int cur_h, int cur_w,
                              const RingStats* stats) {
  const int next = step + 1;
  const std::pair<int, int> full{plan.full_h, plan.full_w};
  if (next >= plan.steps - 1) return full;
  if (plan.config.mode == Mode::fixed) {
    const auto [h, w] = fixed_size_at(plan, next);
    return {std::max(h, cur_h), std::max(w, cur_w)};
  }
  const GrowthDecision d = choose_next_size(stats, double(t_cur), double(plan.sigmas[std::size_t(next) + 1]),
                                            double(plan.config.delta), cur_h, cur_w, plan.full_h, plan.full_w,
                                            plan.channels, plan.frames);
  return {d.next_h, d.next_w};
}

Footprint footprint(const Request& request) {
  if (!request.spectral.active()) return {};
  check_request(request);
  return {latent_channels * request.video_t, request.video_h, request.video_w};
}

plan::Settings stage_attention(const Request& request, const plan::Settings& planned) {
  plan::Settings out = planned;
  if (!request.spectral.active() || out.variant != plan::Variant::spark) return out;
  const bool is_dense_only = plan::scratch_bytes(out, request.layout.plan, heads) == 0 ||
                             (request.has_cfg() && plan::scratch_bytes(out, request.layout_uncond.plan, heads) == 0);
  if (is_dense_only) out.variant = plan::Variant::dense;
  return out;
}

Trace::Trace(Model& model, const Request& request, const plan::Settings& attention, std::span<const Branch> branches,
             cudaStream_t stream)
    : model_(&model), request_(&request), attention_(attention) {
  if (!request.spectral.active()) return;
  Run run;
  run.schedule = make_run_plan(request);
  run.slices = run.schedule.channels * run.schedule.frames;
  run.video_sigma = request.sigmas.front();
  run.video_sigmas = request.sigmas;
  std::tie(run.h, run.w) = initial_size(run.schedule);
  if (run.h == run.schedule.full_h && run.w == run.schedule.full_w) return;

  const Buffers& b = model.buffers;
  kernels::init_coarse(b.latents.noise, b.spectral_eps, b.x, b.spectral_scratch, run.slices, run.schedule.full_h,
                       run.schedule.full_w, run.h, run.w, stream);
  for (const Branch& branch : branches) lanes_.push_back({branch, {}, {}});
  run_ = std::move(run);
  bind_size(stream);
}

void Trace::bind_size(cudaStream_t stream) {
  for (Lane& lane : lanes_) {
    lane.layout = layout::resize_video(*lane.branch.full, run_->h, run_->w);
    detail::rebind_layout(*model_, attention_, lane.layout, lane.branch.rope, *lane.branch.resources,
                          lane.branch.plan_state, stream);
  }
  model_->buffers.qkv_stats_valid.fill(false);
  if (model_->graph_cache) model_->graph_cache->clear();
}

void Trace::upload_modulation(const Lane& lane, int step, bool is_main, cudaStream_t stream) const {
  using detail::upload;
  const Buffers& b = model_->buffers;
  const Branch& slot = lane.branch;
  const Modulation mod = assign_modulation(*slot.request, lane.view, diff_threshold_for_step(*slot.request, step));
  if (int(mod.ranges.size()) > slot.range_count || int(mod.timesteps.size()) > b.timesteps)
    throw std::runtime_error("spectral: a resized layout needs more modulation slots than were planned");
  std::vector<norm::Range> ranges(std::size_t(slot.range_count));
  std::copy(mod.ranges.begin(), mod.ranges.end(), ranges.begin());
  upload(slot.ranges + std::size_t(step) * slot.range_count, ranges, stream);
  if (slot.row_mod) {
    std::vector<std::int32_t> row_mod(std::size_t(slot.row_mod_stride), 0);
    std::copy(mod.row_mod.begin(), mod.row_mod.begin() + std::min(mod.row_mod.size(), row_mod.size()), row_mod.begin());
    upload(slot.row_mod + std::size_t(step) * slot.row_mod_stride, row_mod, stream);
  }
  if (!is_main) return;
  std::vector<float> t(std::size_t(b.timesteps), 0.f);
  std::copy(mod.timesteps.begin(), mod.timesteps.end(), t.begin());
  float* t_dev = b.curve_t + std::size_t(step) * b.timesteps;
  upload(t_dev, t, stream);
  embed::sample_curve(model_->weights.curve_table, t_dev, b.timesteps,
                      b.curve + std::size_t(step) * b.timesteps * curve_dim, stream);
  if (b.video_head_t) {
    std::vector<std::int32_t> head_t(std::size_t(b.video_head_stride), mod.video_t);
    if (!mod.video_head_t.empty()) std::copy(mod.video_head_t.begin(), mod.video_head_t.end(), head_t.begin());
    upload(b.video_head_t + std::size_t(step) * b.video_head_stride, head_t, stream);
  }
  if (b.audio_head_t) {
    std::vector<std::int32_t> head_t(std::size_t(b.audio_head_stride), mod.audio_t);
    if (!mod.audio_head_t.empty()) std::copy(mod.audio_head_t.begin(), mod.audio_head_t.end(), head_t.begin());
    upload(b.audio_head_t + std::size_t(step) * b.audio_head_stride, head_t, stream);
  }
}

void Trace::refresh(int step, cudaStream_t stream) {
  if (!run_) return;
  const float next = request_->sigmas[std::size_t(step) + 1];
  for (std::size_t i = 0; i < lanes_.size(); ++i) {
    Lane& lane = lanes_[i];
    lane.view = {&lane.layout, run_->h, run_->w, {run_->video_sigma, request_->sigmas[std::size_t(step)], next, next}};
    upload_modulation(lane, step, i == 0, stream);
  }
}

void Trace::combine_cfg(const float* uncond, float cfg_scale, cudaStream_t stream) const {
  const Latents& latents = model_->buffers.latents;
  float* cond = model_->buffers.denoised;
  if (!run_) {
    steps::cfg_combine(cond, uncond, cfg_scale, latents.floats, stream);
    return;
  }
  steps::cfg_combine(cond, uncond, cfg_scale, floats_at(run_->h, run_->w), stream);
  steps::cfg_combine(cond + latents.video_floats, uncond + latents.video_floats, cfg_scale,
                     latents.floats - latents.video_floats, stream);
}

RingStats Trace::observe_rings(cudaStream_t stream) const {
  const Buffers& b = model_->buffers;
  const int rings = std::min(b.ring_capacity, kernels::k_max_spectral_rings);
  kernels::ring_stats(b.x, b.denoised, b.ring_cross, b.ring_power, b.ring_counts, rings, b.spectral_scratch,
                      run_->slices, run_->h, run_->w, stream);
  std::vector<double> cross(std::size_t(rings), 0.0);
  std::vector<double> power(std::size_t(rings), 0.0);
  std::vector<int> counts(std::size_t(rings), 0);
  CUDA_CHECK(cudaMemcpyAsync(cross.data(), b.ring_cross, cross.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(power.data(), b.ring_power, power.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(counts.data(), b.ring_counts, counts.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  for (std::size_t ring = 0; ring < counts.size(); ++ring) {
    const double samples = double(counts[ring]) * run_->slices;
    cross[ring] = samples > 0.0 ? cross[ring] / samples : 0.0;
    power[ring] = samples > 0.0 ? power[ring] / samples : 0.0;
  }
  return {std::move(cross), std::move(power), std::move(counts)};
}

void Trace::step_video(int step, const detail::StepHistory& hist, const float* step_noise, cudaStream_t stream) const {
  const Buffers& b = model_->buffers;
  const Request& request = *request_;
  const Run& run = *run_;
  std::vector<float> sub(run.video_sigmas.begin() + run.hist_reset, run.video_sigmas.end());
  const int rel = step - run.hist_reset;
  sub[std::size_t(rel)] = run.video_sigma;
  const StepCoeffs video_c = step_coeffs(request.sampler, sub, rel, request.shift_video);
  const float* video_eps = nullptr;
  if (video_c.c_eps != 0.f) {
    if (step_noise == nullptr) throw std::runtime_error("spectral: the sampler needs step noise but none was staged");
    video_eps = fit_noise(step_noise, run.h, run.w, b.x_in, stream);
  }
  steps::linear(b.x, b.denoised, hist.d1(rel), hist.d2(rel), video_eps, floats_at(run.h, run.w), video_c, stream);
}

void Trace::step_audio(int step, const detail::StepHistory& hist, const float* step_noise, cudaStream_t stream) const {
  const Buffers& b = model_->buffers;
  const Request& request = *request_;
  const std::size_t audio_floats = b.latents.floats - b.latents.video_floats;
  if (audio_floats == 0) return;
  const auto at_audio = [&](const float* p) { return p ? p + b.latents.video_floats : nullptr; };
  const StepCoeffs audio_c = step_coeffs(request.sampler, request.sigmas, step, request.shift_video);
  const float* audio_eps = audio_c.c_eps != 0.f ? at_audio(step_noise) : nullptr;
  steps::linear(b.x + b.latents.video_floats, b.denoised + b.latents.video_floats, at_audio(hist.d1(step)),
                at_audio(hist.d2(step)), audio_eps, audio_floats, audio_c, stream);
}

const float* Trace::fit_noise(const float* full_noise, int h, int w, float* coarse_out, cudaStream_t stream) const {
  const Buffers& b = model_->buffers;
  const RunPlan& schedule = run_->schedule;
  if (h == schedule.full_h && w == schedule.full_w) return full_noise;
  kernels::init_coarse(full_noise, nullptr, coarse_out, b.spectral_scratch, run_->slices, schedule.full_h,
                       schedule.full_w, h, w, stream);
  return coarse_out;
}

void Trace::grow(int step, std::pair<int, int> next, cudaStream_t stream) {
  const Buffers& b = model_->buffers;
  Run& run = *run_;
  const float t_next = request_->sigmas[std::size_t(step) + 1];
  const double ratio = effective_ratio(run.h, run.w, next.first, next.second);
  const float scale = float(kappa(t_next, ratio));
  const float t_aligned = float(align_timestep(t_next, ratio));
  kernels::expand_and_align(b.x, b.spectral_eps, b.x_in, b.spectral_scratch, run.slices, run.schedule.full_h,
                            run.schedule.full_w, run.h, run.w, next.first, next.second, t_next, scale, stream);
  CUDA_CHECK(cudaMemcpyAsync(b.x, b.x_in, floats_at(next.first, next.second) * sizeof(float), cudaMemcpyDeviceToDevice,
                             stream));
  log("spectral", std::format("step={} {}x{}->{}x{} r={:.3f} tv={:.4f}->{:.4f} ta={:.4f}", step, run.h, run.w, next.first,
                              next.second, ratio, run.video_sigma, t_aligned, t_next));
  run.h = next.first, run.w = next.second;
  run.video_sigma = t_aligned;
  run.video_sigmas[std::size_t(step) + 1] = t_aligned;
  run.hist_reset = step + 1;
}

void Trace::grow_lcm(int step, std::pair<int, int> next, const float* step_noise, cudaStream_t stream) {
  const Buffers& b = model_->buffers;
  Run& run = *run_;
  const float t_next = request_->sigmas[std::size_t(step) + 1];
  const double ratio = effective_ratio(run.h, run.w, next.first, next.second);
  kernels::expand_and_align(b.denoised, b.spectral_eps, b.x, b.spectral_scratch, run.slices, run.schedule.full_h,
                            run.schedule.full_w, run.h, run.w, next.first, next.second, 0.f, float(ratio), stream);
  if (t_next > 0.f) {
    if (step_noise == nullptr) throw std::runtime_error("spectral: the sampler needs step noise but none was staged");
    const float* eps = fit_noise(step_noise, next.first, next.second, b.x_in, stream);
    steps::linear(b.x, nullptr, nullptr, nullptr, eps, floats_at(next.first, next.second),
                  {1.f - t_next, 0.f, 0.f, 0.f, t_next}, stream);
  }
  log("spectral", std::format("step={} {}x{}->{}x{} r={:.3f} lcm tv={:.4f}->{:.4f} ta={:.4f}", step, run.h, run.w, next.first,
                              next.second, ratio, run.video_sigma, t_next, t_next));
  run.h = next.first, run.w = next.second;
  run.video_sigma = t_next;
  run.video_sigmas[std::size_t(step) + 1] = t_next;
  run.hist_reset = step + 1;
}

void Trace::advance(int step, detail::StepHistory& hist, const float* step_noise, cudaStream_t stream) {
  Run& run = *run_;
  const int steps = int(request_->sigmas.size()) - 1;
  std::pair<int, int> next{run.h, run.w};
  const bool at_full = run.h == run.schedule.full_h && run.w == run.schedule.full_w;
  if (!at_full && step + 1 < steps) {
    const bool online = run.schedule.config.mode == Mode::online && step + 2 < steps;
    const bool observed = online && is_posterior_mean_sampler(request_->sampler) && run.video_sigma <= k_max_observed_sigma;
    const RingStats stats = observed ? observe_rings(stream) : RingStats{};
    next = next_size(run.schedule, step, run.video_sigma, run.h, run.w, observed ? &stats : nullptr);
  }
  const bool grows = next.first != run.h || next.second != run.w;
  step_audio(step, hist, step_noise, stream);
  if (grows && request_->sampler == model::Sampler::lcm) {
    grow_lcm(step, next, step_noise, stream);
    bind_size(stream);
    return;
  }
  step_video(step, hist, step_noise, stream);
  if (step + 1 < steps && history_count(request_->sampler) > 0)
    hist.push(model_->buffers.denoised, model_->buffers.latents.floats, stream);
  if (grows) {
    grow(step, next, stream);
    bind_size(stream);
  } else if (step + 1 < steps) {
    run.video_sigma = request_->sigmas[std::size_t(step) + 1];
  }
}

}
