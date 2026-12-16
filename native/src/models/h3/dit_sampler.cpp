#include "models/h3/dit_sampler_internal.h"
#include "models/h3/controlnet.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/ring.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/chunked.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"
#include "models/h3/dit_graph.h"
#include "models/h3/dit_spectral.h"
#include "models/common/spectral_kernels.h"
#include "models/h3/kernels/dit_embed.h"
#include "plan/cache.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace tela::model {

namespace detail {

int text_rows(const Request& request) { return int(request.text.size() / text_dim); }

bool is_all(const std::vector<float>& values, float value) {
  return std::all_of(values.begin(), values.end(), [&](float v) { return v == value; });
}

void init_text_tables(Model& model, int n_text, cudaStream_t stream) {
  Buffers& b = model.buffers;
  CUDA_CHECK(cudaMemsetAsync(b.positions, 0, std::size_t(n_text) * 3 * sizeof(double), stream));
  embed::build_rope(b.positions, n_text, model.weights.inv_freq, b.text_rope, stream);
  std::vector<std::int32_t> order(std::size_t(heads) * n_text);
  for (int head = 0; head < heads; ++head)
    std::iota(order.begin() + std::size_t(head) * n_text, order.begin() + std::size_t(head + 1) * n_text, 0);
  upload(b.text_order, order, stream);
  upload(b.text_range, std::vector<norm::Range>{{0, n_text, 0}}, stream);
}

void mask_input_at(const Request& request, const Latents& latents, const EvalPoint& eval, const float* x, float* x_in,
                   cudaStream_t stream) {
  float audio_factor = 1.f;
  if (latents.mask != nullptr && request.audio_scale != 1.f) {
    const float sigma_v = std::max(eval.sigma, 1e-6f);
    audio_factor = (sigma_v / shift_sigma(sigma_v, request.shift_video, request.shift_audio)) / request.audio_scale;
  }
  steps::mask_input(x, latents.noise, latents.clean, latents.mask, x_in, latents.video_floats, latents.floats,
                    request.visual_aug, audio_factor, stream, diff_threshold_for_step(request, eval.step, false));
}

void init_render_tables(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream) {
  const layout::Layout& layout = request.active_layout(request.sigmas.front());
  const std::vector<EvalPoint> evals = eval_schedule(request.sampler, request.sigmas);
  const int eval_count = int(evals.size());
  Buffers& b = model.buffers;

  upload(b.positions, layout.positions, stream);
  embed::build_rope(b.positions, layout.rows, model.weights.inv_freq, b.rope, stream);
  init_text_tables(model, text_rows(request), stream);

  std::vector<float> t(std::size_t(eval_count) * b.timesteps, 0.f);
  std::vector<norm::Range> ranges(std::size_t(eval_count) * b.range_count);
  std::vector<std::int32_t> row_mod(b.row_mod ? std::size_t(eval_count) * b.row_mod_stride : 0, 0);
  std::vector<std::int32_t> video_head_t(b.video_head_t ? std::size_t(eval_count) * b.video_head_stride : 0, 0);
  std::vector<std::int32_t> audio_head_t(b.audio_head_t ? std::size_t(eval_count) * b.audio_head_stride : 0, 0);
  for (int idx = 0; idx < eval_count; ++idx) {
    const EvalPoint& ev = evals[std::size_t(idx)];
    const Modulation mod = assign_modulation(request, ev.sigma, diff_threshold_for_step(request, ev.step));
    std::copy(mod.timesteps.begin(), mod.timesteps.end(), t.begin() + std::size_t(idx) * b.timesteps);
    std::copy(mod.ranges.begin(), mod.ranges.end(), ranges.begin() + std::size_t(idx) * b.range_count);
    if (b.row_mod)
      std::copy(mod.row_mod.begin(), mod.row_mod.end(), row_mod.begin() + std::size_t(idx) * b.row_mod_stride);
    if (b.video_head_t) {
      auto dst = video_head_t.begin() + std::size_t(idx) * b.video_head_stride;
      if (!mod.video_head_t.empty()) std::copy(mod.video_head_t.begin(), mod.video_head_t.end(), dst);
      else std::fill_n(dst, b.video_head_stride, mod.video_t);
    }
    if (b.audio_head_t) {
      auto dst = audio_head_t.begin() + std::size_t(idx) * b.audio_head_stride;
      if (!mod.audio_head_t.empty()) std::copy(mod.audio_head_t.begin(), mod.audio_head_t.end(), dst);
      else std::fill_n(dst, b.audio_head_stride, mod.audio_t);
    }
  }
  upload(b.curve_t, t, stream);
  embed::sample_curve(model.weights.curve_table, b.curve_t, int(t.size()), b.curve, stream);
  upload(b.ranges, ranges, stream);
  if (b.row_mod) upload(b.row_mod, row_mod, stream);
  if (b.video_head_t) upload(b.video_head_t, video_head_t, stream);
  if (b.audio_head_t) upload(b.audio_head_t, audio_head_t, stream);
  CUDA_CHECK(cudaMemsetAsync(b.zeros, 0, hidden * sizeof(float), stream));
  upload(b.ones, std::vector<float>(hidden, 1.f), stream);
  if (b.dial_shift) {
    if (request.dial_shift.empty()) {
      CUDA_CHECK(cudaMemsetAsync(b.dial_shift, 0, hidden * sizeof(float), stream));
    } else {
      if (request.dial_shift.size() != std::size_t(hidden))
        throw std::runtime_error("dial_shift has " + std::to_string(request.dial_shift.size()) +
                                 " values, expected " + std::to_string(hidden));
      upload(b.dial_shift, request.dial_shift, stream);
    }
  }
  plan::begin(attention, layout.plan, k_plan_dims, model.plan, b.plan_state, stream);
  plan::record_ref_cache_perf(attention, layout.plan, eval_count, model.plan);
}

void rebind_layout(Model& model, const plan::Settings& attention, const layout::Layout& lay, __nv_bfloat16* rope,
                   plan::Resources& res, void* state, cudaStream_t stream) {
  Buffers& b = model.buffers;
  upload(b.positions, lay.positions, stream);
  embed::build_rope(b.positions, lay.rows, model.weights.inv_freq, rope, stream);
  plan::release_caches(res);
  plan::begin(attention, lay.plan, k_plan_dims, res, state, stream);
}

}

namespace {

float sigma_at(const Request& request, int index) {
  if (index < 0 || std::size_t(index) >= request.sigmas.size())
    throw std::runtime_error("sampler: no sigma " + std::to_string(index) + " (the request has " +
                             std::to_string(request.sigmas.size()) + ")");
  return request.sigmas[index];
}

template <class Fn>
auto max_over_layouts(const Request& r, bool include_uncond, Fn&& fn) {
  auto best = fn(r.layout);
  if (r.layout_no_kf.rows > 0) best = std::max(best, fn(r.layout_no_kf));
  for (const layout::Layout& extra : r.extra_layouts)
    if (extra.rows > 0) best = std::max(best, fn(extra));
  if (include_uncond) {
    best = std::max(best, fn(r.layout_uncond));
    if (r.layout_uncond_no_kf.rows > 0) best = std::max(best, fn(r.layout_uncond_no_kf));
  }
  return best;
}

plan::Settings apply_skip_reuse(const plan::Settings& attention, bool skip_reuse) {
  if (!skip_reuse) return attention;
  plan::Settings out = attention;
  out.ref_cache = plan::RefCache::off;
  out.ref_cache_mask = 0;
  out.reuse_blocks = 0;
  out.reuse_adaptive = false;
  if (out.step_cache == plan::StepCache::reuse) out.step_cache = plan::StepCache::off;
  return out;
}

struct StepNoiseStage {
  std::unique_ptr<Pinned> pinned;
  std::array<float*, 2> slots{};
  std::array<gpu::Event, 2> done{};
  std::array<bool, 2> busy{false, false};

  void init(std::size_t floats) {
    if (floats == 0) return;
    const std::size_t stride = round_up(floats, std::size_t(64));
    pinned = try_pin(2 * stride * sizeof(float), os::host_pin_headroom_bytes());
    if (!pinned || !pinned->is_pinned()) {
      pinned.reset();
      return;
    }
    done = {gpu::Event::create(), gpu::Event::create()};
    float* base = reinterpret_cast<float*>(pinned->data());
    slots[0] = base;
    slots[1] = base + stride;
  }

  ~StepNoiseStage() noexcept {
    if (!pinned) return;
    for (int i = 0; i < 2; ++i) {
      if (busy[i]) gpu::drain_teardown(done[i]);
    }
  }
};

void stage_step_noise(const Request& request, const Latents& latents, int step, cudaStream_t stream,
                      StepNoiseStage* stage = nullptr) {
  if (latents.step_noise == nullptr)
    throw std::runtime_error("step_sampler: step noise device buffer is missing");
  if (step < 0 || std::size_t(step) >= request.step_noise_video.size())
    throw std::runtime_error("step_sampler: step " + std::to_string(step) + " has no step noise (the request has " +
                             std::to_string(request.step_noise_video.size()) + ")");
  const std::vector<float>& nv = request.step_noise_video[step];
  if (nv.size() != latents.video_floats)
    throw std::runtime_error("step_sampler: step_noise_video[" + std::to_string(step) + "] size mismatch");
  const std::size_t audio_floats = latents.floats - latents.video_floats;
  if (audio_floats > 0 &&
      (std::size_t(step) >= request.step_noise_audio.size() || request.step_noise_audio[step].size() != audio_floats))
    throw std::runtime_error("step_sampler: step_noise_audio[" + std::to_string(step) + "] size mismatch");
  if (stage && stage->pinned) {
    const int slot = step & 1;
    if (stage->busy[slot]) gpu::sync_stage(stage->done[slot]);
    float* dst = stage->slots[slot];
    std::memcpy(dst, nv.data(), latents.video_floats * sizeof(float));
    if (audio_floats > 0)
      std::memcpy(dst + latents.video_floats, request.step_noise_audio[step].data(), audio_floats * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(latents.step_noise, dst, latents.floats * sizeof(float), cudaMemcpyHostToDevice, stream));
    stage->done[slot].record(stream);
    stage->busy[slot] = true;
    return;
  }
  detail::upload(latents.step_noise, nv, stream);
  if (audio_floats > 0)
    detail::upload(latents.step_noise + latents.video_floats, request.step_noise_audio[step], stream);
}

void step_sampler_staged(const Request& request, const Latents& latents, int step, const float* denoised,
                         const float* prev, const float* prev2, float* x, cudaStream_t stream,
                         StepNoiseStage* stage) {
  const StepCoeffs c = step_coeffs(request.sampler, request.sigmas, step, request.shift_video);
  const float* step_eps = nullptr;
  if (c.c_eps != 0.f) {
    stage_step_noise(request, latents, step, stream, stage);
    step_eps = latents.step_noise;
  }
  steps::linear(x, denoised, prev, prev2, step_eps, latents.floats, c, stream);
}

enum Phase : int { setup, refiner, inputs, attention_in, attend, attention_out, mlp, head };

class Slots {
 public:
  template <class T>
  void add(T*& pointer, std::size_t count, Phase first, Phase last) {
    if (count == 0) {
      pointer = nullptr;
      return;
    }
    slots_.push_back({count * sizeof(std::conditional_t<std::is_void_v<T>, std::byte, T>), first, last});
    targets_.push_back([&pointer](std::byte* at) { pointer = static_cast<T*>(static_cast<void*>(at)); });
  }
  std::size_t peak() const { return arena::pack_slots(slots_).peak; }
  void place_into(Arena& arena, std::size_t floor) const {
    const Placement placement = arena::pack_slots(slots_);
    arena.resize(std::max(placement.peak, floor));
    for (std::size_t i = 0; i < slots_.size(); ++i) targets_[i](arena.at(placement.offsets[i]));
  }

 private:
  std::vector<Slot> slots_;
  std::vector<std::function<void(std::byte*)>> targets_;
};

int video_segment_rows(const layout::Layout& layout) {
  const auto it = std::find_if(layout.segments.begin(), layout.segments.end(),
                               [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
  return it != layout.segments.end() ? (it->end - it->begin) : 0;
}

int audio_segment_rows(const layout::Layout& layout) {
  const auto it = std::find_if(layout.segments.begin(), layout.segments.end(),
                               [](const layout::Segment& s) { return s.kind == layout::Kind::audio; });
  return it != layout.segments.end() ? (it->end - it->begin) : 0;
}

std::size_t dwd_capture_bytes(const layout::Layout& layout, bool enabled) {
  if (!enabled) return 0;
  const int v_rows = video_segment_rows(layout);
  if (v_rows <= 0) return 0;
  Bump dm = Bump::measure();
  dm.alloc<__nv_bfloat16>(std::size_t(v_rows) * hidden, 256);
  dm.alloc<float>(curve_dim, 256);
  return dm.bytes();
}

struct TimerEvents {
  gpu::Event begin = gpu::Event::create(0);
  gpu::Event end = gpu::Event::create(0);

  template <class Fn>
  double elapsed_ms(cudaStream_t stream, Fn&& work) const {
    begin.record(stream);
    work();
    end.record(stream);
    gpu::sync_diagnostic(end);
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    return double(ms);
  }
};

struct CfgGraphGuard {
  Model& model;
  bool active = false;
  CfgGraphGuard(Model& m, bool a) noexcept : model(m), active(a) {}
  ~CfgGraphGuard() noexcept {
    if (active && model.graph_cache) model.graph_cache->evict_branch(1);
  }
  CfgGraphGuard(const CfgGraphGuard&) = delete;
  CfgGraphGuard& operator=(const CfgGraphGuard&) = delete;
};

struct CfgState {
  Arena arena;
  plan::Resources plan;
  bool plan_open = false;
  float* denoised = nullptr;
  __nv_bfloat16* text = nullptr;
  __nv_bfloat16* rope = nullptr;
  norm::Range* ranges = nullptr;
  std::int32_t* row_mod = nullptr;
  void* plan_state = nullptr;
  int range_count = 0;
  int row_mod_stride = 0;
  Request req;

  ~CfgState() {
    if (plan_open) plan::close(plan);
  }
};

constexpr int k_slg_qkv_branch = 2;
static_assert(k_slg_qkv_branch < k_qkv_branches, "the SLG pass needs its own qkv_stats slot");

struct QkvBranchGuard {
  Buffers& buffers;
  int prev;
  QkvBranchGuard(Buffers& b, int branch) noexcept : buffers(b), prev(b.qkv_cfg_branch) { buffers.qkv_cfg_branch = branch; }
  ~QkvBranchGuard() noexcept { buffers.qkv_cfg_branch = prev; }
  QkvBranchGuard(const QkvBranchGuard&) = delete;
  QkvBranchGuard& operator=(const QkvBranchGuard&) = delete;
};

struct CfgSwapGuard {
  Model& model;
  CfgState& cfg;
  void swap_all() const noexcept {
    Buffers& b = model.buffers;
    std::swap(b.text, cfg.text);
    std::swap(b.rope, cfg.rope);
    std::swap(b.ranges, cfg.ranges);
    std::swap(b.range_count, cfg.range_count);
    std::swap(b.row_mod, cfg.row_mod);
    std::swap(b.row_mod_stride, cfg.row_mod_stride);
    std::swap(b.plan_state, cfg.plan_state);
    std::swap(model.plan, cfg.plan);
  }
  CfgSwapGuard(Model& m, CfgState& c) noexcept : model(m), cfg(c) {
    swap_all();
    model.buffers.qkv_cfg_branch = 1;
  }
  ~CfgSwapGuard() noexcept {
    model.buffers.qkv_cfg_branch = 0;
    swap_all();
  }
};

void carve_cfg_arena(Bump& b, CfgState& cfg, std::size_t floats, int text_u, int u_rows, int steps,
                     std::size_t plan_state_bytes) {
  cfg.denoised = b.alloc<float>(floats, 256);
  cfg.text = b.alloc<__nv_bfloat16>(std::size_t(text_u) * hidden, 256);
  cfg.rope = b.alloc<__nv_bfloat16>(std::size_t(u_rows) * 3 * rope_freqs * 4, 256);
  cfg.ranges = b.alloc<norm::Range>(std::size_t(steps) * cfg.range_count, 256);
  cfg.row_mod = cfg.row_mod_stride > 0 ? b.alloc<std::int32_t>(std::size_t(steps) * cfg.row_mod_stride, 256) : nullptr;
  cfg.plan_state = b.alloc<std::byte>(plan_state_bytes, 256);
}

std::size_t measure_cfg_arena(const Request& u_req, const plan::Settings& attention,
                              std::span<const EvalPoint> evals, int text_u, std::size_t floats, int& range_count_out,
                              int& row_mod_stride_out, std::size_t& state_bytes_out) {
  range_count_out = 0;
  bool use_row_mod = false;
  for (const EvalPoint& ev : evals) {
    const Modulation mod = assign_modulation(u_req, ev.sigma, diff_threshold_for_step(u_req, ev.step));
    range_count_out = std::max(range_count_out, int(mod.ranges.size()));
    use_row_mod = use_row_mod || mod.use_row_mod;
  }
  state_bytes_out = max_over_layouts(u_req, false, [&](const layout::Layout& l) { return plan::state_bytes(attention, l.plan, k_plan_dims); });
  const int u_rows = std::max(u_req.layout.rows, u_req.layout_no_kf.rows);
  row_mod_stride_out = use_row_mod ? u_rows : 0;
  CfgState probe;
  probe.range_count = range_count_out;
  probe.row_mod_stride = row_mod_stride_out;
  Bump cm = Bump::measure();
  carve_cfg_arena(cm, probe, floats, text_u, u_rows, int(evals.size()), state_bytes_out);
  return cm.bytes();
}

std::size_t cfg_vram_bytes(const Request& request, const plan::Settings& attention,
                           std::span<const EvalPoint> evals, std::size_t floats) {
  if (!request.has_cfg()) return 0;
  Request u_req = request;
  u_req.layout = request.layout_uncond;
  u_req.layout_no_kf = request.layout_uncond_no_kf;
  int range_count = 0, row_mod_stride = 0;
  std::size_t u_state = 0;
  const std::size_t arena_b =
      measure_cfg_arena(u_req, attention, evals, int(request.text_uncond.size() / text_dim), floats, range_count,
                        row_mod_stride, u_state);
  const std::size_t u_reblock_stage = max_over_layouts(u_req, false, [&](const layout::Layout& lay) {
    return (attention.variant == plan::Variant::spark && plan::scratch_bytes(attention, lay.plan, heads) > 0)
               ? std::size_t(heads) * plan::spark::sparse_rows(lay.plan) * sizeof(std::int32_t)
               : std::size_t(0);
  });
  return arena_b + u_reblock_stage;
}

void prepare_cfg_state(Model& model, const Request& request, const plan::Settings& attention,
                       std::span<const EvalPoint> evals, int text_u, std::size_t floats, CfgState& cfg,
                       cudaStream_t stream) {
  using detail::upload;
  const int eval_count = int(evals.size());
  cfg.req = request;
  cfg.req.layout = request.layout_uncond;
  cfg.req.layout_no_kf = request.layout_uncond_no_kf;
  cfg.req.text = request.text_uncond;
  const layout::Layout& u_layout = cfg.req.active_layout(request.sigmas.front());

  std::size_t u_plan_state_bytes = 0;
  cfg.arena.resize(measure_cfg_arena(cfg.req, attention, evals, text_u, floats, cfg.range_count, cfg.row_mod_stride,
                                     u_plan_state_bytes));
  Bump ca = Bump::over(cfg.arena.at(0), cfg.arena.capacity());
  carve_cfg_arena(ca, cfg, floats, text_u, std::max(cfg.req.layout.rows, cfg.req.layout_no_kf.rows), eval_count,
                  u_plan_state_bytes);

  upload(model.buffers.positions, u_layout.positions, stream);
  embed::build_rope(model.buffers.positions, u_layout.rows, model.weights.inv_freq, cfg.rope, stream);
  std::vector<norm::Range> u_ranges(std::size_t(eval_count) * cfg.range_count);
  std::vector<std::int32_t> u_row_mod(cfg.row_mod ? std::size_t(eval_count) * cfg.row_mod_stride : 0, 0);
  for (int idx = 0; idx < eval_count; ++idx) {
    const EvalPoint& ev = evals[std::size_t(idx)];
    const Modulation mod = assign_modulation(cfg.req, ev.sigma, diff_threshold_for_step(cfg.req, ev.step));
    std::copy(mod.ranges.begin(), mod.ranges.end(), u_ranges.begin() + std::size_t(idx) * cfg.range_count);
    if (cfg.row_mod)
      std::copy(mod.row_mod.begin(), mod.row_mod.end(), u_row_mod.begin() + std::size_t(idx) * cfg.row_mod_stride);
  }
  upload(cfg.ranges, u_ranges, stream);
  if (cfg.row_mod) upload(cfg.row_mod, u_row_mod, stream);
  cfg.plan = plan::open(attention);
  cfg.plan_open = true;
  plan::begin(attention, u_layout.plan, k_plan_dims, cfg.plan, cfg.plan_state, stream);
}

void upload_request_inputs(Model& model, const Request& request, cudaStream_t stream) {
  using detail::upload;
  Buffers& b = model.buffers;
  const Latents& latents = b.latents;
  const std::size_t video_floats = latents.video_floats, floats = latents.floats;
  auto upload_va = [&](float* dst, const std::vector<float>& v, const std::vector<float>& a) {
    upload(dst, v, stream);
    if (floats > video_floats) upload(dst + video_floats, a, stream);
  };
  upload_va(b.x, request.video, request.audio);
  upload_va(latents.noise, request.noise_video, request.noise_audio);
  upload_va(latents.clean, request.clean_video, request.clean_audio);
  if (latents.mask != nullptr) {
    upload_va(latents.mask,
              request.mask_video.empty() ? std::vector<float>(video_floats, 1.f) : request.mask_video,
              request.mask_audio.empty() ? std::vector<float>(floats - video_floats, 1.f) : request.mask_audio);
  }
  upload(b.text_states, request.text, stream);
  upload(b.cond_video, request.cond_video, stream);
  upload(b.cond_audio, request.cond_audio, stream);
  if (b.control_latent != nullptr) upload(b.control_latent, request.control_latent, stream);
}

struct StepCacheRunner {
  bool use_tea = false, use_taylor = false, active = false, cache_audio = false, video_locked = false;
  float* prev_dev = nullptr;
  float* prev2_dev = nullptr;
  double* sums_dev = nullptr;
  double h_sums[4] = {};
  std::size_t video_floats = 0, audio_floats = 0, active_floats = 0;
  bool have_prev = false, have_prev2 = false, have_metric = false, pending_metric = false;
  int consec_skips = 0;
  float last_rel_l1 = std::numeric_limits<float>::infinity();
  float last_audio_rel_l1 = 0.f;

  void init(const Model& model, const Request& request, const plan::Settings& attention) {
    use_tea = attention.step_cache == plan::StepCache::tea;
    use_taylor = attention.step_cache == plan::StepCache::taylor;
    active = use_tea || use_taylor;
    if (!active) return;

    video_floats = model.buffers.latents.video_floats;
    const std::size_t total_floats = model.buffers.latents.floats;
    audio_floats = total_floats - video_floats;
    prev_dev = model.plan.step_cache.prev_denoised;
    prev2_dev = use_taylor ? model.plan.step_cache.prev2_denoised : nullptr;
    if (!prev_dev || model.plan.step_cache.video_floats != video_floats)
      throw std::runtime_error("sampler: step_cache device buffer was not prepared");
    if (use_taylor && !prev2_dev)
      throw std::runtime_error("sampler: taylor prev2 device buffer was not prepared");

    sums_dev = reinterpret_cast<double*>(prev_dev + round_up(total_floats, std::size_t(2)));
    cache_audio = !detail::is_audio_forced(request) && audio_floats > 0;
    video_locked = detail::is_video_locked(request);
    active_floats = cache_audio ? total_floats : video_floats;
  }

  bool should_skip(const plan::Settings& attention, int step, int steps) const {
    return active && plan::should_skip_step(attention, step, steps, last_rel_l1, have_metric, have_prev2,
                                            consec_skips, last_audio_rel_l1, cache_audio);
  }

  void run_cached_step(const plan::Settings& attention, const Request& request, Buffers& b, detail::StepHistory& hist,
                       int step, int steps, StepNoiseStage* noise_stage, cudaStream_t stream) {
    if (use_tea) {
      CUDA_CHECK(cudaMemcpyAsync(b.denoised, prev_dev, active_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else {
      plan::forecast_x0_gpu(prev_dev, prev2_dev, b.denoised, active_floats, attention.taylor_alpha, stream);
    }
    mask_output(request, b.latents, step, b.denoised, stream);
    step_sampler_staged(request, b.latents, step, b.denoised, hist.d1(step), hist.d2(step), b.x, stream, noise_stage);
    if (step + 1 < steps) hist.push(b.denoised, b.latents.floats, stream);
    ++consec_skips;
  }

  void snapshot(const Buffers& b, cudaStream_t stream) {
    if (!active) return;
    if (have_prev) {
      const bool audio_only_cache = video_locked && cache_audio;
      if (!audio_only_cache)
        plan::rel_l1_accum_gpu(b.denoised, prev_dev, video_floats, sums_dev, stream);
      if (cache_audio)
        plan::rel_l1_accum_gpu(b.denoised + video_floats, prev_dev + video_floats, audio_floats, sums_dev + 2, stream);
      if (audio_only_cache)
        CUDA_CHECK(cudaMemcpyAsync(h_sums + 2, sums_dev + 2, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
      else
        CUDA_CHECK(cudaMemcpyAsync(h_sums, sums_dev, (cache_audio ? 4 : 2) * sizeof(double), cudaMemcpyDeviceToHost, stream));
      pending_metric = true;
      if (use_taylor) {
        std::swap(prev_dev, prev2_dev);
        have_prev2 = true;
      }
    } else {
      have_prev = true;
    }
    CUDA_CHECK(cudaMemcpyAsync(prev_dev, b.denoised, active_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }

  void finish_snapshot() {
    if (!pending_metric) return;
    if (!(video_locked && cache_audio)) last_rel_l1 = float(h_sums[0] / (h_sums[1] + 1e-8));
    if (cache_audio) {
      last_audio_rel_l1 = float(h_sums[2] / (h_sums[3] + 1e-8));
      if (video_locked) last_rel_l1 = last_audio_rel_l1;
    }
    have_metric = true;
    pending_metric = false;
  }

  void log_step(const plan::Settings& attention, int step, int steps, bool skip, double ms) const {
    if (!active) return;
    if (skip) {
      log("step_cache",
          use_tea ? std::format("step={}/{} mode=tea action=skip rel_l1={:.4f} thresh={:.4f} ms={:.2f}",
                                step, steps, last_rel_l1, attention.tea_threshold, ms)
                  : std::format("step={}/{} mode=taylor action=forecast alpha={:.3f} ms={:.2f}",
                                step, steps, attention.taylor_alpha, ms));
    } else if (have_metric && step + 1 < steps) {
      log("step_cache",
          std::format("step={}/{} mode={} action=compute v_l1={:.4f} a_l1={:.4f} thresh={:.4f} ms={:.1f}",
                      step, steps, use_tea ? "tea" : "taylor", last_rel_l1, last_audio_rel_l1,
                      attention.tea_threshold, ms));
    }
  }
};

void run_dwd_head(Model& model, const Request& request, const DwdCapture& capture, CfgState& cfg, Result& result,
                  cudaStream_t stream) {
  if (model.graph_cache) model.graph_cache->clear();
  cfg.arena.release();
  model.arena.release();
  const std::size_t dwd_need =
      SolH3DWDHead::working_set_bytes(request.dwd_adapter, request.video_t, request.video_h, request.video_w);
  int dev = model.heap.device();
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); dev = 0; }
  const std::size_t usable = vram::usable_bytes_or_fallback(dev, 0, model.vram_budget);
  if (usable < vram::sat_add(dwd_need, std::size_t(256) << 20)) {
    if (model.is_oneshot) {
      if (stream) gpu::sync_setup(stream);
      model.graph_cache.reset();
      plan::release_caches(model.plan);
      model.branch_heap.release();
      model.heap.release();
      model.controlnet.reset();
    } else {
      bool parked = false;
      if (model.heap.used() > 0 && !model.heap.is_parked()) { model.heap.park(stream, HostPin::unpinned); parked = true; }
      if (model.branch_heap.used() > 0 && !model.branch_heap.is_parked()) { model.branch_heap.park(stream, HostPin::unpinned); parked = true; }
      if (model.controlnet && model.controlnet->heap.used() > 0 && !model.controlnet->heap.is_parked()) {
        model.controlnet->heap.park(stream, HostPin::unpinned);
        parked = true;
      }
      if (parked) {
        model.heap_parks.fetch_add(1, std::memory_order_relaxed);
        perf::state().record_heap_park("dwd_vram");
      }
    }
  }
  const std::unique_ptr<SolH3DWDHead> head = SolH3DWDHead::load(request.dwd_adapter, stream);
  DwdOutput dwd = head->decode(capture.video_h, capture.t_emb, request.video_t, request.video_h, request.video_w,
                               model.arena, stream);
  result.dwd_frames = std::move(dwd.frames);
  result.dwd_frame_count = dwd.frame_count;
  result.dwd_width = dwd.width;
  result.dwd_height = dwd.height;
}

struct DitShape {
  int rows = 0, text = 0, ref_rows = 0, max_sparse_rows = 0;
  int steps = 1, timesteps = 4, range_count = 0, step_ranges_cap = 0, hist = 1, video_head_rows = 0, audio_head_rows = 0;
  std::size_t floats = 0, video_floats = 0, audio_floats = 0, cond_video = 0, cond_audio = 0;
  bool has_mask = false, has_step_noise = false, has_dyn_layout = false, use_row_mod = false, has_cfg = false;
  coarse::Footprint spectral;
};

struct ModeMetrics {
  std::size_t slot_bytes = 0, ring_bytes = 0, max_hdr_bytes = 0, max_qkv_bytes = 0;
};

constexpr const char* k_ring_names[] = {"none", "block", "linear_2slot"};
constexpr double k_pcie_gbps = 24.0;

ModeMetrics compute_mode_metrics(const Weights& w, const H3Mode& mode) {
  ModeMetrics m;
  for (int i = 0; i < block_count; ++i) {
    const BlockSpan& sp = w.block_span[i];
    m.max_hdr_bytes = std::max(m.max_hdr_bytes, sp.header_bytes);
    m.max_qkv_bytes = std::max(m.max_qkv_bytes, sp.linear_bytes[0]);
    if (mode.ring_mode == RingMode::linear_2slot) {
      for (int j = 0; j < 4; ++j) {
        std::size_t pj = (j == 0 ? round_up(sp.header_bytes, std::size_t(256)) : 0) +
                         round_up(sp.linear_bytes[j], std::size_t(256));
        if (mode.stream_branch && sp.branch_bytes[j] > 0) pj += round_up(sp.branch_bytes[j], std::size_t(256));
        m.slot_bytes = std::max(m.slot_bytes, pj);
      }
    } else {
      std::size_t b_sz = round_up(w.block_bytes[i], std::size_t(256));
      if (mode.stream_branch && w.branch_block_bytes[i] > 0) b_sz += round_up(w.branch_block_bytes[i], std::size_t(256));
      m.slot_bytes = std::max(m.slot_bytes, b_sz);
    }
  }
  m.ring_bytes = 2 * m.slot_bytes;
  return m;
}

bool model_has_block_branch(const Weights& w) noexcept {
  return std::any_of(w.branch_block_bytes.begin(), w.branch_block_bytes.end(), [](std::size_t b) { return b > 0; });
}

std::vector<H3Mode> build_h3_modes(const Model& model, int rows, const plan::Settings& attention,
                                   bool has_block_branch, bool record_notes) {
  const bool fused_quant = linear::is_quantized(model.profile.precision.weights);
  const int l2_default = fused_quant ? plan::resolve_qkv_chunk(attention, rows, model.profile.facts.l2) : 0;
  const bool auto_qkv = attention.qkv_chunk < 0;

  auto can_head_group = [&](int g) -> bool {
    if (!fused_quant || g <= 1 || (heads % g) != 0) return false;
    if (model.ref_lora != nullptr) {
      if (record_notes) perf::state().note("head_groups_capped", "ref_branch");
      return false;
    }
    const int g_dim = (heads / g) * head_dim;
    std::vector<lora::Factors> tmp;
    for (int i = 0; i < block_count; ++i) {
      const auto br = model.weights.blocks[i].branch[0];
      if (br.empty()) continue;
      for (int p = 0; p < 3; ++p)
        if (!lora::try_slice_factors(br, p * heads * head_dim, g_dim, tmp)) {
          if (record_notes) perf::state().note("head_groups_capped", "unslicable_lokr");
          return false;
        }
    }
    return true;
  };

  std::vector<H3Mode> modes;
  modes.reserve(6);
  auto add = [&](int qkv, int g, bool sb, bool sr, RingMode rm) {
    modes.push_back({qkv, g, sb, sr, rm});
  };
  add(l2_default, 1, false, false, RingMode::block);
  const int q2k = fused_quant ? (auto_qkv ? std::min(rows, 2048) : l2_default) : 0;
  const int q1k = fused_quant ? (auto_qkv ? std::min(rows, 1024) : l2_default) : 0;
  const int q_base = q2k > 0 ? q2k : l2_default;
  if (fused_quant && auto_qkv && q2k > 0 && q2k != l2_default) add(q2k, 1, false, false, RingMode::block);
  if (has_block_branch) add(q_base, 1, true, false, RingMode::block);
  add(q_base, 1, has_block_branch, false, RingMode::linear_2slot);
  if (fused_quant) {
    if (q2k > 0 && can_head_group(2)) add(q2k, 2, has_block_branch, true, RingMode::linear_2slot);
    if (q1k > 0 && can_head_group(4)) add(q1k, 4, has_block_branch, true, RingMode::linear_2slot);
  } else {
    add(0, 1, has_block_branch, true, RingMode::linear_2slot);
  }
  return modes;
}

void fill_vmm_spans(std::size_t used, std::size_t non_block, const std::array<std::size_t, block_count>& off,
                    std::array<std::size_t, block_count>& out) noexcept {
  out.fill(0);
  if (used <= non_block) return;
  for (int i = 0; i < block_count; ++i) {
    const std::size_t end = (i + 1 < block_count) ? off[i + 1] : used;
    out[i] = end > off[i] ? end - off[i] : 0;
  }
}

DitShape make_dit_shape(const Request& request, std::span<const EvalPoint> evals) {
  if (request.video_h % 2 || request.video_w % 2)
    throw std::runtime_error("request: the video latent's h and w must be even");
  DitShape s;
  s.spectral = coarse::footprint(request);
  s.has_cfg = request.has_cfg();
  s.rows = max_over_layouts(request, s.has_cfg, [](const layout::Layout& l) { return l.rows; });
  s.text = s.has_cfg ? std::max(detail::text_rows(request), int(request.text_uncond.size() / text_dim))
                     : detail::text_rows(request);
  s.steps = int(evals.size());
  s.video_floats = request.video.size();
  s.audio_floats = request.audio.size();
  s.floats = s.video_floats + s.audio_floats;
  s.cond_video = request.cond_video.size();
  s.cond_audio = request.cond_audio.size();
  s.has_mask = !request.mask_audio.empty() || !request.mask_video.empty();
  s.has_step_noise = noise_count(request.sampler, request.sigmas) > 0;
  s.has_dyn_layout = request.layout_no_kf.rows > 0;
  s.hist = std::max(history_count(request.sampler), stage_count(request.sampler) - 1);
  s.timesteps = request.min_timesteps;
  s.range_count = request.min_ranges;
  s.use_row_mod = request.force_row_mod;
  bool has_video_head_t = request.force_video_head_t;
  bool has_audio_head_t = request.force_audio_head_t;
  for (const EvalPoint& ev : evals) {
    const Modulation mod = assign_modulation(request, ev.sigma, diff_threshold_for_step(request, ev.step));
    s.timesteps = std::max(s.timesteps, int(mod.timesteps.size()));
    s.range_count = std::max(s.range_count, int(mod.ranges.size()));
    s.use_row_mod = s.use_row_mod || mod.use_row_mod;
    has_video_head_t = has_video_head_t || !mod.video_head_t.empty();
    has_audio_head_t = has_audio_head_t || !mod.audio_head_t.empty();
  }
  if (s.spectral.active()) s.timesteps = std::max(s.timesteps + 2, coarse::k_min_timesteps);
  s.step_ranges_cap = s.range_count;
  if (s.has_cfg) {
    Request u_req = request;
    u_req.layout = request.layout_uncond;
    u_req.layout_no_kf = request.layout_uncond_no_kf;
    for (const EvalPoint& ev : evals) {
      const Modulation u_mod = assign_modulation(u_req, ev.sigma, diff_threshold_for_step(u_req, ev.step));
      s.step_ranges_cap = std::max(s.step_ranges_cap, int(u_mod.ranges.size()));
      s.use_row_mod = s.use_row_mod || u_mod.use_row_mod;
    }
  }
  if (has_video_head_t) s.video_head_rows = video_segment_rows(request.layout);
  if (has_audio_head_t) s.audio_head_rows = audio_segment_rows(request.layout);
  s.ref_rows = std::max(0, max_over_layouts(request, s.has_cfg, [](const layout::Layout& l) {
                          return l.ref_video_end - l.ref_video_begin;
                        }));
  s.max_sparse_rows = max_over_layouts(request, s.has_cfg, [](const layout::Layout& l) {
    return plan::spark::sparse_rows(l.plan);
  });
  return s;
}

void layout_dit_slots(const Model& model, const DitShape& s, const Request* request, const plan::Settings& attention,
                      const H3Mode& mode, Buffers& b, plan::StepCacheState& step_cache, Slots& slots) {
  const plan::Settings mode_attn = apply_skip_reuse(attention, mode.skip_reuse);
  const detail::DitScratchBytes sc =
      detail::measure_dit_scratch(model, s.rows, s.text, s.ref_rows, mode_attn, s.max_sparse_rows, mode);

  const int inner = heads * head_dim;
  const bool has_control = request != nullptr && !request->control_latent.empty();
  b = {};
  b.timesteps = s.timesteps;
  b.range_count = s.range_count;
  b.step_ranges_cap = s.step_ranges_cap;
  b.swiglu_chunk = sc.swiglu_chunk;
  b.swiglu_quant = sc.swiglu_quant;
  b.qkv_chunk = sc.qkv_chunk;
  b.head_groups = sc.head_groups;
  b.ring_mode = mode.ring_mode;
  b.branch_streamed = mode.stream_branch;
  b.skip_reuse = mode.skip_reuse;
  b.attn_scratch_bytes = sc.attn_scratch;
  b.out_scratch_bytes = has_control ? std::max(sc.out_scratch, controlnet::scratch_bytes(model, s.rows)) : sc.out_scratch;
  b.mlp_scratch_bytes = sc.mlp_scratch;
  b.attn_ws_bytes = sc.attn_ws;
  b.latents.video_floats = s.video_floats;
  b.latents.floats = s.floats;

  slots.add(b.latents.noise, s.floats, setup, head);
  slots.add(b.latents.clean, s.floats, setup, head);
  slots.add(b.latents.mask, s.has_mask ? s.floats : 0, setup, head);
  slots.add(b.latents.step_noise, s.has_step_noise ? s.floats : 0, setup, head);
  slots.add(b.text_states, std::size_t(s.text) * text_dim, setup, inputs);
  slots.add(b.cond_video, s.cond_video, setup, head);
  slots.add(b.cond_audio, s.cond_audio, setup, head);
  slots.add(b.positions, std::size_t(s.rows) * 3, setup, s.has_dyn_layout || s.spectral.active() ? head : setup);
  slots.add(b.curve_t, std::size_t(s.steps) * s.timesteps, setup, s.spectral.active() ? head : setup);
  slots.add(b.x, s.floats, setup, head);
  slots.add(b.x_in, s.floats, setup, head);
  slots.add(b.denoised, s.floats, setup, head);
  slots.add(b.res_prev, s.hist >= 1 ? s.floats : 0, setup, head);
  slots.add(b.res_prev2, s.hist >= 2 ? s.floats : 0, setup, head);
  slots.add(b.text, std::size_t(s.text) * hidden, setup, head);
  slots.add(b.rope, std::size_t(s.rows) * 3 * rope_freqs * 4, setup, head);
  slots.add(b.curve, std::size_t(s.steps) * s.timesteps * curve_dim, setup, head);
  slots.add(b.ranges, std::size_t(s.steps) * s.range_count, setup, head);
  slots.add(b.step_curve, std::size_t(s.timesteps) * curve_dim, setup, head);
  slots.add(b.step_ranges, std::size_t(s.step_ranges_cap), setup, head);
  if (s.use_row_mod) {
    b.row_mod_stride = s.rows;
    slots.add(b.row_mod, std::size_t(s.steps) * s.rows, setup, head);
    slots.add(b.step_row_mod, std::size_t(s.rows), setup, head);
  }
  if (s.video_head_rows > 0) {
    b.video_head_stride = s.video_head_rows;
    slots.add(b.video_head_t, std::size_t(s.steps) * s.video_head_rows, setup, head);
  }
  if (s.audio_head_rows > 0) {
    b.audio_head_stride = s.audio_head_rows;
    slots.add(b.audio_head_t, std::size_t(s.steps) * s.audio_head_rows, setup, head);
  }
  if (request) {
    slots.add(b.plan_state,
              max_over_layouts(*request, false, [&](const layout::Layout& l) { return plan::state_bytes(mode_attn, l.plan, k_plan_dims); }),
              setup, head);
  }
  slots.add(b.text_rope, std::size_t(s.text) * 3 * rope_freqs * 4, setup, head);
  slots.add(b.text_order, std::size_t(heads) * s.text, setup, head);
  slots.add(b.text_range, 1, setup, head);
  slots.add(b.zeros, hidden, setup, head);
  slots.add(b.ones, hidden, setup, head);
  slots.add(b.dial_shift, hidden, setup, head);
  if (b.qkv_chunk > 0) {
    const int stat_blocks = block_count + (has_control ? max_control_blocks : 0);
    slots.add(b.qkv_stats, std::size_t(stat_blocks * k_qkv_branches) * attn::chunked::stats_floats_per_slot(heads),
              setup, head);
    slots.add(b.qkv_v_peak_next, std::size_t(heads) * attn::head_dim, attention_in, attend);
  }

  if (s.spectral.active()) {
    b.ring_capacity = spectral::ring_capacity(s.spectral.full_h, s.spectral.full_w);
    slots.add(b.spectral_eps, s.video_floats, setup, head);
    slots.add(b.spectral_scratch, spectral::kernels::scratch_bytes(s.spectral.slices, s.spectral.full_h, s.spectral.full_w), refiner, refiner);
    slots.add(b.ring_cross, std::size_t(b.ring_capacity), setup, head);
    slots.add(b.ring_power, std::size_t(b.ring_capacity), setup, head);
    slots.add(b.ring_counts, std::size_t(b.ring_capacity), setup, head);
  }

  step_cache = {};
  if (mode_attn.step_cache == plan::StepCache::tea || mode_attn.step_cache == plan::StepCache::taylor) {
    slots.add(step_cache.prev_denoised, round_up(s.floats, std::size_t(2)) + 8, setup, head);
    if (mode_attn.step_cache == plan::StepCache::taylor) slots.add(step_cache.prev2_denoised, s.floats, setup, head);
    step_cache.video_floats = s.video_floats;
  }
  if (model.refiner_pinned != nullptr) {
    b.refiner_stage_bytes =
        round_up(detail::refiner_stage_layout(model.weights).bytes_for(s.text), std::size_t(256)) + sc.refiner_work;
    slots.add(b.refiner_stage, b.refiner_stage_bytes, refiner, refiner);
  }

  slots.add(b.h, std::size_t(s.rows) * hidden, inputs, head);
  slots.add(b.control_latent, has_control ? s.video_floats : 0, setup, head);
  slots.add(b.control_c, has_control ? std::size_t(s.rows) * hidden : 0, inputs, head);
  slots.add(b.video_rows, s.video_floats, inputs, inputs);
  slots.add(b.audio_rows, s.audio_floats, inputs, inputs);
  slots.add(b.adaln, std::size_t(s.timesteps) * modalities * 6 * hidden, attention_in, mlp);
  if (request) {
    slots.add(b.plan_scratch,
              max_over_layouts(*request, s.has_cfg, [&](const layout::Layout& l) { return plan::scratch_bytes(mode_attn, l.plan, heads); }),
              attention_in, attend);
  }
  slots.add(b.attn, std::size_t(s.rows) * inner, attend, attention_out);
  slots.add(b.y, std::size_t(sc.needs_full_y ? s.rows : s.text) * hidden, attention_out, mlp);
  slots.add(b.attn_scratch, std::max<std::size_t>(b.attn_scratch_bytes, 256), inputs, attend);
  slots.add(b.out_scratch, std::max<std::size_t>(b.out_scratch_bytes, 256), attention_out, attention_out);
  slots.add(b.mlp_scratch, std::max<std::size_t>(b.mlp_scratch_bytes, 256), mlp, mlp);
  slots.add(b.ref_branch_scratch, model.ref_lora ? model.ref_lora->scratch_bytes(s.ref_rows) : 0, attention_in, mlp);
  if (mode.ring_mode == RingMode::linear_2slot) {
    if (const std::size_t hdr = compute_mode_metrics(model.weights, mode).max_hdr_bytes; hdr > 0)
      slots.add(b.block_hdr_stage, hdr, attention_in, mlp);
  }
  slots.add(b.head_adaln, std::size_t(s.timesteps) * 2 * hidden, head, head);
  slots.add(b.head_rows, std::max(s.video_floats, s.audio_floats), head, head);
  if (model.weights.head.is_dynamic()) {
    slots.add(b.head_scratch.dyn_w, model.weights.head.dyn_weight_elems(), head, head);
    slots.add(b.head_scratch.dyn_b, model.weights.head.dyn_bias_elems(), head, head);
    b.head_scratch.scratch_bytes = model.weights.head.scratch_bytes();
    slots.add(b.head_scratch.scratch, b.head_scratch.scratch_bytes, head, head);
  }
}

double mode_extra_ms(const H3Mode& mode, const plan::Settings& attention, double block_compute_ms) noexcept {
  const double step_ms = double(block_count) * block_compute_ms;
  double extra = mode.head_groups == 4 ? 0.04 * step_ms
                 : mode.head_groups == 2 ? 0.015 * step_ms
                 : mode.qkv_chunk > 0 ? 0.005 * step_ms : 0.0;
  if (mode.stream_branch) extra += 0.002 * step_ms;
  if (mode.skip_reuse &&
      (attention.reuse_blocks > 0 || attention.step_cache == plan::StepCache::reuse ||
       attention.ref_cache != plan::RefCache::off))
    extra += 0.15 * step_ms;
  return extra;
}

void append_copies(std::vector<Copy>& dst, std::vector<Copy> src, std::size_t dst_offset) {
  for (Copy& c : src) { c.offset += dst_offset; dst.push_back(c); }
}

struct DitPlanPick {
  vram::Pick picked;
  std::vector<H3Mode> modes;
  std::vector<vram::Option> opts;
  std::vector<std::size_t> extra_vram;
  std::size_t budget = 0;
  bool has_blocks = false, has_block_branch = false;
};

template <class ExtraVramFn>
DitPlanPick eval_dit_modes(const Model& model, const DitShape& shape, const Request* request,
                           const plan::Settings& attention, bool record_notes, ExtraVramFn&& extra_vram_fn) {
  const Weights& w = model.weights;
  DitPlanPick out;
  out.has_block_branch = model_has_block_branch(w);
  out.has_blocks = model.heap.used() > w.non_block_bytes;
  out.modes = build_h3_modes(model, shape.rows, attention, out.has_block_branch, record_notes);

  std::array<std::size_t, block_count> block_vmm{}, branch_vmm{};
  fill_vmm_spans(model.heap.used(), w.non_block_bytes, w.block_offset, block_vmm);
  if (out.has_block_branch)
    fill_vmm_spans(model.branch_heap.used(), w.branch_non_block_bytes, w.branch_block_offset, branch_vmm);

  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  const std::size_t control_mapped = controlnet::mapped_bytes(model);
  const std::size_t control_fixed = controlnet::used_bytes(model);
  out.budget = vram::usable_bytes(device,
                                  model.arena.capacity() + model.heap.mapped() + model.branch_heap.mapped() + control_mapped,
                                  model.vram_budget, control_fixed);
  const double blk_ms = std::max(0.5, (double(std::max(shape.rows, 1)) / 30000.0) *
                                          (128.0 / double(std::max(1, model.profile.facts.sms))) * 8.0);
  out.opts.reserve(out.modes.size());
  out.extra_vram.reserve(out.modes.size());
  for (const H3Mode& mode : out.modes) {
    const ModeMetrics mm = compute_mode_metrics(w, mode);
    Buffers tmp_buf;
    plan::StepCacheState tmp_sc;
    Slots tmp_slots;
    layout_dit_slots(model, shape, request, attention, mode, tmp_buf, tmp_sc, tmp_slots);
    const std::size_t extra = extra_vram_fn(apply_skip_reuse(attention, mode.skip_reuse));
    out.extra_vram.push_back(extra);
    vram::Option o{
        .fixed_bytes = w.non_block_bytes +
                       (mode.stream_branch && out.has_block_branch ? w.branch_non_block_bytes : model.branch_heap.used()) +
                       extra,
        .workspace_bytes = tmp_slots.peak(),
        .ring_bytes = out.has_blocks ? mm.ring_bytes : 0,
        .extra_block_bytes = (out.has_blocks && mode.stream_branch && out.has_block_branch)
                                 ? std::span<const std::size_t>(branch_vmm)
                                 : std::span<const std::size_t>{},
        .extra_ms = mode_extra_ms(mode, attention, blk_ms),
        .non_overlap_ms = mode.ring_mode == RingMode::linear_2slot
                              ? std::clamp(double(mm.max_qkv_bytes) / (k_pcie_gbps * 1e6), 0.5, 4.0) : 0.0,
        .allow_graph = !mode.stream_branch,
    };
    out.opts.push_back(o);
  }
  const std::span<const std::size_t> block_span =
      out.has_blocks ? std::span<const std::size_t>(block_vmm) : std::span<const std::size_t>{};
  out.picked = vram::pick(out.budget, block_span, out.opts, k_pcie_gbps, blk_ms);
  return out;
}

void prepare_dit_plan(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
                      cudaStream_t stream) {
  const Weights& w = model.weights;
  const std::vector<EvalPoint> evals = eval_schedule(request.sampler, request.sigmas);
  const DitShape shape = make_dit_shape(request, evals);
  const DitPlanPick plan = eval_dit_modes(model, shape, &request, attention, true, [&](const plan::Settings& ma) {
    return cfg_vram_bytes(request, ma, evals, shape.floats) +
           dwd_capture_bytes(request.layout, !request.dwd_adapter.empty()) +
           guidance::workspace_bytes(request.guidance, shape.floats, shape.has_cfg);
  });

  int chosen_idx = plan.picked.index;
  int resident = plan.has_blocks ? plan.picked.resident_blocks : block_count;
  if (chosen_idx < 0) {
    chosen_idx = 0;
    std::size_t best_peak = std::numeric_limits<std::size_t>::max();
    for (std::size_t i = 0; i < plan.opts.size(); ++i) {
      const std::size_t pk = plan.opts[i].fixed_bytes + plan.opts[i].workspace_bytes + plan.opts[i].ring_bytes;
      if (pk < best_peak) { best_peak = pk; chosen_idx = int(i); }
    }
    resident = plan.has_blocks ? 0 : block_count;
    warn("dit_stream",
         std::format("tight VRAM even at resident=0 (peak_mib={:.1f} usable_mib={:.1f})",
                     double(best_peak) / (1024.0 * 1024.0), double(plan.budget) / (1024.0 * 1024.0)));
  }

  const bool streaming = plan.has_blocks && resident < block_count;
  H3Mode chosen = plan.modes[std::size_t(chosen_idx)];
  if (!streaming) { chosen.ring_mode = RingMode::none; chosen.stream_branch = false; }

  const auto prev_shape = std::tuple{model.buffers.qkv_chunk, model.buffers.head_groups,
                                     model.buffers.ring_mode, model.buffers.branch_streamed};
  Slots final_slots;
  layout_dit_slots(model, shape, &request, attention, chosen, model.buffers, model.plan.step_cache, final_slots);

  std::size_t floor_bytes = 0, slot_bytes = 0;
  if (streaming) {
    slot_bytes = compute_mode_metrics(w, chosen).slot_bytes;
    final_slots.add(model.buffers.stream_ring, 2 * slot_bytes, attention_in, mlp);
  } else if (chosen_idx == 0 && stage_bytes > final_slots.peak() &&
             model.heap.used() + model.branch_heap.used() + plan.extra_vram[0] + stage_bytes <= plan.budget) {
    floor_bytes = stage_bytes;
  }

  const std::size_t heap_used = model.heap.used(), branch_used = model.branch_heap.used();
  const std::size_t keep_bytes = streaming ? (resident > 0 ? w.block_offset[resident] : w.non_block_bytes) : heap_used;
  const std::size_t branch_keep = (streaming && chosen.stream_branch && plan.has_block_branch)
                                      ? (resident > 0 ? w.branch_block_offset[resident] : w.branch_non_block_bytes)
                                      : branch_used;
  auto changed = [](const Heap& h, std::size_t keep, std::size_t used) {
    return (keep == used) ? (h.mapped() < used) : (h.mapped() != keep);
  };
  const bool heap_changed = changed(model.heap, keep_bytes, heap_used);
  const bool branch_changed = changed(model.branch_heap, branch_keep, branch_used);
  const auto cur_shape = std::tuple{model.buffers.qkv_chunk, model.buffers.head_groups,
                                    model.buffers.ring_mode, model.buffers.branch_streamed};
  if (model.graph_cache &&
      (heap_changed || branch_changed || model.arena.capacity() != std::max(final_slots.peak(), floor_bytes) ||
       prev_shape != cur_shape))
    model.graph_cache->clear();

  if (heap_changed || branch_changed) {
    model.arena.release();
    if (heap_changed && heap_used > 0) model.heap.set_resident(keep_bytes, stream, HostPin::unpinned);
    if (branch_changed && branch_used > 0) model.branch_heap.set_resident(branch_keep, stream, HostPin::unpinned);
    gpu::sync_setup(stream);
  }
  if (heap_used > 0) model.heap.pin_host_tail(keep_bytes);
  if (branch_used > 0) model.branch_heap.pin_host_tail(branch_keep);
  final_slots.place_into(model.arena, floor_bytes);

  model.resident_blocks = resident;
  model.branch_resident_blocks = (streaming && chosen.stream_branch && plan.has_block_branch) ? resident : block_count;
  model.stream_pieces = {};
  if (streaming) {
    model.stream_pieces.slot_bytes = slot_bytes;
    const int n_streamed = block_count - resident;
    if (chosen.ring_mode == RingMode::linear_2slot) {
      model.stream_pieces.copies.reserve(std::size_t(n_streamed) * 4);
      for (int blk = resident; blk < block_count; ++blk) {
        const BlockSpan& sp = w.block_span[blk];
        for (int j = 0; j < 4; ++j) {
          std::vector<Copy> pj;
          const std::size_t lin_off = j == 0 ? round_up(sp.header_bytes, std::size_t(256)) : 0;
          if (j == 0) append_copies(pj, model.heap.host_copies(w.block_offset[blk], sp.header_bytes), 0);
          append_copies(pj, model.heap.host_copies(w.block_offset[blk] + sp.linear_offset[j], sp.linear_bytes[j]), lin_off);
          if (chosen.stream_branch && sp.branch_bytes[j] > 0) {
            append_copies(pj, model.branch_heap.host_copies(w.branch_block_offset[blk] + sp.branch_offset[j], sp.branch_bytes[j]),
                          round_up(lin_off + sp.linear_bytes[j], std::size_t(256)));
          }
          model.stream_pieces.copies.push_back(std::move(pj));
        }
      }
    } else {
      model.stream_pieces.copies.reserve(std::size_t(n_streamed));
      for (int blk = resident; blk < block_count; ++blk) {
        std::vector<Copy> pb = model.heap.host_copies(w.block_offset[blk], w.block_bytes[blk]);
        if (chosen.stream_branch && w.branch_block_bytes[blk] > 0)
          append_copies(pb, model.branch_heap.host_copies(w.branch_block_offset[blk], w.branch_block_bytes[blk]),
                        round_up(w.block_bytes[blk], std::size_t(256)));
        model.stream_pieces.copies.push_back(std::move(pb));
      }
    }
    log("dit_stream",
        std::format("resident={}/{} streamed={} ring={} ring_mib={:.1f} arena_mib={:.1f} heap_mib={:.1f} branch_mib={:.1f}",
                    resident, block_count, n_streamed, k_ring_names[int(chosen.ring_mode)],
                    double(2 * slot_bytes) / (1024.0 * 1024.0), double(model.arena.capacity()) / (1024.0 * 1024.0),
                    double(model.heap.mapped()) / (1024.0 * 1024.0),
                    double(model.branch_heap.mapped()) / (1024.0 * 1024.0)));
  }

  const std::size_t peak_mib =
      (keep_bytes + branch_keep + controlnet::mapped_bytes(model) + model.arena.capacity() +
       plan.extra_vram[std::size_t(chosen_idx)] + vram::k_ctx_overhead_bytes) >> 20;
  perf::state().set_field(
      "vram_plan",
      std::format("resident={}/{},ring={},qkv_chunk={},head_groups={},branch_stream={},peak_mib={}",
                  resident, block_count, k_ring_names[int(model.buffers.ring_mode)], model.buffers.qkv_chunk,
                  model.buffers.head_groups, model.buffers.branch_streamed ? "on" : "off", peak_mib));
}

void run_denoise_loop(Model& model, const Request& request, const plan::Settings& planned_attention,
                      std::span<const EvalPoint> evals, bool has_cfg, bool has_dwd, CfgState& cfg, Arena& dwd_cap_arena,
                      DwdCapture& dwd_capture, Result& result, const TimerEvents& timer, cudaStream_t stream) {
  const plan::Settings attention = coarse::stage_attention(request, planned_attention);
  if (has_dwd && has_cfg)
    throw std::runtime_error("dwd_adapter: --dwd-adapter does not support CFG (--cfg > 1.0); use --cfg 1.0 or omit --dwd-adapter");
  if (has_dwd && model.weights.adaln_unpruned)
    throw std::runtime_error(
        "dwd_adapter: --dwd-adapter requires a pruned H3 checkpoint; use a pruned checkpoint or convert via `tela quantize`");
  Buffers& b = model.buffers;
  b.video_locked = detail::is_video_locked(request);
  const int steps = int(request.sigmas.size()) - 1;
  const bool early_stop = request.stop_after_step > 0;
  if (early_stop && request.stop_after_step >= steps)
    throw std::runtime_error("sampler: stop_after_step must be in [1, steps - 1]");
  const int run_steps = early_stop ? request.stop_after_step : steps;
  const int eval_count = int(evals.size());
  int run_eval_count = 0;
  for (int s = 0; s < run_steps; ++s) run_eval_count += has_substep(request.sampler, request.sigmas, s) ? 2 : 1;
  const int dwd_video_rows = video_segment_rows(request.layout);
  const std::size_t floats = b.latents.floats;

  StepCacheRunner cache;
  cache.init(model, request, attention);
  detail::StepHistory hist{b.res_prev, b.res_prev2};
  StepNoiseStage noise_stage;
  if (b.latents.step_noise != nullptr && noise_count(request.sampler, request.sigmas) > 0) noise_stage.init(floats);

  Arena guidance_arena;
  guidance::Workspace guidance_ws{};
  float* guidance_saved_cond = nullptr;
  float* guidance_slg_out = nullptr;
  std::vector<guidance::StreamLayout> guidance_streams;
  if (!request.guidance.is_default()) {
    const std::size_t v_floats = b.latents.video_floats;
    const std::size_t a_floats = floats - v_floats;
    if (v_floats > 0)
      guidance_streams.push_back(
          {0, v_floats, latent_channels, std::size_t(request.video_t) * request.video_h * request.video_w});
    if (a_floats > 0)
      guidance_streams.push_back(
          {v_floats, a_floats, audio_in, std::size_t(audio_streams) * std::size_t(request.audio_t)});
    const bool need_saved = request.guidance.cfg_norm_strength > 0.f || request.guidance.has_slg();
    const bool need_mom = request.guidance.mode == CfgMode::apg && request.guidance.apg_momentum != 0.f;
    const bool need_slg_buf = request.guidance.has_slg() && !has_cfg;
    const std::size_t gbytes = guidance::workspace_bytes(request.guidance, floats, has_cfg);
    guidance_arena.resize(gbytes);
    Bump gb = Bump::over(guidance_arena.at(0), guidance_arena.capacity());
    guidance_ws.scratch = gb.alloc<double>(guidance::k_scratch_doubles, 256);
    if (need_saved) guidance_saved_cond = gb.alloc<float>(floats, 256);
    if (need_mom) guidance_ws.apg_momentum = gb.alloc<float>(floats, 256);
    if (need_slg_buf) guidance_slg_out = gb.alloc<float>(floats, 256);
  }
  const coarse::Branch main_branch{&request, &request.layout, b.rope, &model.plan, b.plan_state,
                                     b.ranges, b.range_count, b.row_mod, b.row_mod_stride};
  const coarse::Branch uncond_branch{&cfg.req, &request.layout_uncond, cfg.rope, &cfg.plan, cfg.plan_state,
                                       cfg.ranges, cfg.range_count, cfg.row_mod, cfg.row_mod_stride};
  const std::array<coarse::Branch, 2> branches{main_branch, uncond_branch};
  coarse::Trace trace(model, request, attention,
                        std::span<const coarse::Branch>(branches.data(), has_cfg ? 2 : 1), stream);

  bool prev_no_kf = request.use_no_kf_layout(evals[0].sigma);
  auto eval_model = [&](int eval_idx, const EvalPoint& ev, const float* x_src, bool allow_dwd) {
    trace.refresh(ev.step, stream);
    const bool cur_no_kf = request.use_no_kf_layout(ev.sigma);
    if (cur_no_kf != prev_no_kf) {
      auto rebind = [&](const layout::Layout& lay, __nv_bfloat16* rope, plan::Resources& res, void* state) {
        detail::rebind_layout(model, attention, lay, rope, res, state, stream);
      };
      if (has_cfg && cfg.req.layout_no_kf.rows > 0)
        rebind(cfg.req.active_layout(ev.sigma), cfg.rope, cfg.plan, cfg.plan_state);
      rebind(request.active_layout(ev.sigma), b.rope, model.plan, b.plan_state);
      b.qkv_stats_valid.fill(false);
      prev_no_kf = cur_no_kf;
    }
    detail::mask_input_at(request, b.latents, ev, x_src, b.x_in, stream);
    const DwdCapture* cap_ptr = nullptr;
    if (allow_dwd && has_dwd && dwd_video_rows > 0) {
      dwd_cap_arena.resize(dwd_capture_bytes(request.layout, true));
      Bump da = Bump::over(dwd_cap_arena.at(0), dwd_cap_arena.capacity());
      dwd_capture.video_h = da.alloc<__nv_bfloat16>(std::size_t(dwd_video_rows) * hidden, 256);
      dwd_capture.t_emb = da.alloc<float>(curve_dim, 256);
      cap_ptr = &dwd_capture;
    }
    evaluate_with_capture(model, request, eval_idx, eval_count, ev, attention, b.x_in, b.denoised, cap_ptr, stream, 0,
                          trace.view(0));
    const bool slg_now = request.guidance.slg_active(ev.sigma, request.shift_video);
    if (has_cfg) {
      {
        CfgSwapGuard guard(model, cfg);
        evaluate_with_capture(model, cfg.req, eval_idx, eval_count, ev, attention, b.x_in, cfg.denoised, nullptr, stream,
                              0, trace.view(1));
      }
      if (request.guidance.needs_cfg()) {
        float* save_dst = (request.guidance.cfg_norm_strength > 0.f || slg_now) ? guidance_saved_cond : nullptr;
        guidance::apply_cfg_pipeline(request.guidance, b.x_in, b.denoised, cfg.denoised, save_dst,
                                     request.cfg_scale, eval_idx == 0, guidance_streams, guidance_ws, stream);
      } else {
        if (guidance_saved_cond && slg_now)
          CUDA_CHECK(cudaMemcpyAsync(guidance_saved_cond, b.denoised, floats * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream));
        trace.combine_cfg(cfg.denoised, request.cfg_scale, stream);
      }
    } else if (guidance_saved_cond && slg_now) {
      CUDA_CHECK(cudaMemcpyAsync(guidance_saved_cond, b.denoised, floats * sizeof(float), cudaMemcpyDeviceToDevice,
                                 stream));
    }
    if (slg_now) {
      float* slg_dst = has_cfg ? cfg.denoised : guidance_slg_out;
      plan::Settings slg_attn = apply_skip_reuse(attention, true);
      slg_attn.reblock_reuse = false;
      const QkvBranchGuard branch_guard(b, k_slg_qkv_branch);
      evaluate_with_capture(model, request, eval_idx, eval_count, ev, slg_attn, b.x_in, slg_dst, nullptr, stream,
                            request.guidance.slg_block_mask);
      for (const guidance::StreamLayout& st : guidance_streams) {
        guidance::slg_combine(guidance_saved_cond, slg_dst, b.denoised, request.guidance.slg_scale,
                              request.guidance.slg_rescale, st.offset, st.count, guidance_ws.scratch, stream);
      }
    }
    mask_output(request, b.latents, ev.step, b.denoised, stream);
  };

  auto run_one_step = [&](int step, int eval_idx, bool sub, bool skip) {
    if (skip) {
      cache.run_cached_step(attention, request, b, hist, step, steps, &noise_stage, stream);
      return;
    }
    const bool stop_here = early_stop && (step == run_steps - 1);
    eval_model(eval_idx, evals[std::size_t(eval_idx)], b.x, !stop_here && !sub && step == steps - 1);
    if (sub) {
      CUDA_CHECK(cudaMemcpyAsync(b.res_prev, b.denoised, floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      const StepCoeffs sc = substep_coeffs(request.sampler, request.sigmas, step);
      steps::linear(b.denoised, b.x, nullptr, nullptr, nullptr, floats, {sc.w0, sc.c_x, 0.f, 0.f, 0.f}, stream);
      eval_model(eval_idx + 1, evals[std::size_t(eval_idx + 1)], b.denoised, !stop_here && step == steps - 1);
      step_sampler_staged(request, b.latents, step, b.denoised, b.res_prev, nullptr, b.x, stream, &noise_stage);
    } else if (trace.active()) {
      const float* step_noise = nullptr;
      if (request.sampler == Sampler::lcm && request.sigmas[std::size_t(step) + 1] > 0.f) {
        stage_step_noise(request, b.latents, step, stream, &noise_stage);
        step_noise = b.latents.step_noise;
      }
      trace.advance(step, hist, step_noise, stream);
    } else {
      if (!stop_here && step + 1 < run_steps) cache.snapshot(b, stream);
      step_sampler_staged(request, b.latents, step, b.denoised, hist.d1(step), hist.d2(step), b.x, stream, &noise_stage);
      if (!stop_here && step + 1 < run_steps && history_count(request.sampler) > 0) hist.push(b.denoised, floats, stream);
    }
    cache.consec_skips = 0;
  };

  const bool defer_sync = run_steps > 1 && !cache.active && !trace.active() && request.layout_no_kf.rows == 0 && !gpu::is_paced();
  if (defer_sync) {
    std::vector<gpu::Event> step_start, step_end;
    step_start.reserve(std::size_t(run_steps));
    step_end.reserve(std::size_t(run_steps));
    for (int i = 0; i < run_steps; ++i) {
      step_start.push_back(gpu::Event::create(0));
      step_end.push_back(gpu::Event::create(0));
    }
    int eval_idx = 0;
    for (int step = 0; step < run_steps; ++step) {
      perf::Range nvtx_step("dit_step");
      const bool sub = has_substep(request.sampler, request.sigmas, step);
      step_start[std::size_t(step)].record(stream);
      run_one_step(step, eval_idx, sub, false);
      step_end[std::size_t(step)].record(stream);
      const int done_eval = eval_idx + (sub ? 1 : 0);
      eval_idx += sub ? 2 : 1;
      if (model.progress && model.progress->on_step_x0) {
        model.progress->on_step_x0(model.progress->ctx, done_eval, run_eval_count, b.denoised, true,
                                   request.video_t, request.video_h, request.video_w, 0.0, stream);
      }
    }
    gpu::sync_diagnostic(step_end[std::size_t(run_steps - 1)]);
    result.step_ms.reserve(std::size_t(run_steps));
    for (int step = 0; step < run_steps; ++step) {
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, step_start[std::size_t(step)], step_end[std::size_t(step)]));
      result.step_ms.push_back(double(ms));
    }
    return;
  }

  int eval_idx = 0;
  for (int step = 0; step < run_steps; ++step) {
    perf::Range nvtx_step("dit_step");
    const bool sub = has_substep(request.sampler, request.sigmas, step);
    const bool skip = (step + 1 < run_steps) && cache.should_skip(attention, step, steps);
    const int eval_h = trace.video_h(request), eval_w = trace.video_w(request);
    result.step_ms.push_back(timer.elapsed_ms(stream, [&] { run_one_step(step, eval_idx, sub, skip); }));
    const int done_eval = eval_idx + (sub ? 1 : 0);
    eval_idx += sub ? 2 : 1;
    cache.finish_snapshot();
    if (model.progress && model.progress->on_step_x0) {
      model.progress->on_step_x0(model.progress->ctx, done_eval, run_eval_count, b.denoised, true,
                                 request.video_t, eval_h, eval_w, result.step_ms.back(), stream);
    }
    cache.log_step(attention, step, steps, skip, result.step_ms.back());
  }
}

}

plan::Settings effective_step_attention(const Request& request, const plan::Settings& attention, bool log_disable) {
  plan::Settings out = attention;
  const bool spectral_on = request.spectral.active();
  if (request.layout_no_kf.rows > 0 || spectral_on) {
    const bool drop_step_cache = out.step_cache == plan::StepCache::reuse ||
                                 (spectral_on && (out.step_cache == plan::StepCache::tea || out.step_cache == plan::StepCache::taylor));
    const bool dropped = out.ref_cache != plan::RefCache::off || out.reuse_blocks > 0 || drop_step_cache;
    out.ref_cache = plan::RefCache::off;
    out.ref_cache_mask = 0;
    out.reuse_blocks = 0;
    out.reuse_adaptive = false;
    if (drop_step_cache) out.step_cache = plan::StepCache::off;
    if (log_disable && dropped)
      perf::state().note("dynamic_layout_cache_disable", spectral_on ? "spectral_trace disables ref_cache and reuse" : "keyframe_until disables ref_cache and reuse");
  }
  if (stage_count(request.sampler) > 1 &&
      (out.step_cache == plan::StepCache::tea || out.step_cache == plan::StepCache::taylor)) {
    out.step_cache = plan::StepCache::off;
    if (log_disable) {
      perf::state().note("step_cache_off", "res_2s 2-stage RK disables tea/taylor step-cache");
    }
  }
  return out;
}

void mask_input(const Request& request, const Latents& latents, int step, const float* x, float* x_in,
                cudaStream_t stream) {
  const float sigma = sigma_at(request, step);
  const float sigma_next = request.sigmas[std::min(step + 1, int(request.sigmas.size()) - 1)];
  detail::mask_input_at(request, latents, {step, 0, sigma, sigma_next}, x, x_in, stream);
}

void mask_output(const Latents& latents, float* denoised, cudaStream_t stream) {
  steps::mask_output(latents.clean, latents.mask, denoised, latents.floats, stream);
}

void mask_output(const Request& request, const Latents& latents, int step, float* denoised, cudaStream_t stream) {
  steps::mask_output(latents.clean, latents.mask, denoised, latents.floats, stream,
                     diff_threshold_for_step(request, step, true), latents.video_floats);
}

void step_sampler(const Request& request, const Latents& latents, int step, const float* denoised, const float* prev,
                  const float* prev2, float* x, cudaStream_t stream) {
  step_sampler_staged(request, latents, step, denoised, prev, prev2, x, stream, nullptr);
}

FitEstimate estimate_fit(const Model& model, int rows, int text, int ref_rows, int max_sparse_rows,
                         std::size_t floats, int steps, const plan::Settings& attention, bool has_cfg, bool has_dwd,
                         bool has_control, std::size_t guidance_bytes) {
  const DitShape shape{.rows = rows, .text = std::max(1, text), .ref_rows = ref_rows,
                       .max_sparse_rows = max_sparse_rows, .steps = std::max(1, steps),
                       .timesteps = 4, .hist = 1, .floats = floats, .video_floats = floats, .has_mask = true};
  const DitPlanPick r = eval_dit_modes(model, shape, nullptr, attention, false, [&](const plan::Settings& ma) {
    std::size_t extra = has_dwd ? std::size_t(rows) * hidden * sizeof(__nv_bfloat16) : 0;
    if (has_cfg)
      extra += floats * sizeof(float) + std::size_t(shape.text) * hidden * sizeof(__nv_bfloat16) +
               std::size_t(rows) * 3 * rope_freqs * 4 * sizeof(__nv_bfloat16);
    if (ma.reuse_blocks > 0 || ma.step_cache == plan::StepCache::reuse)
      extra += std::size_t(rows) * heads * head_dim * sizeof(__nv_bfloat16);
    if (has_control) extra += controlnet::buffer_bytes(rows, floats);
    return extra + guidance_bytes;
  });
  return {r.picked.index >= 0, r.picked.peak_bytes + vram::k_ctx_overhead_bytes};
}

void prepare(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
             cudaStream_t stream) {
  const plan::Settings eff_attn = effective_step_attention(request, attention, false);
  controlnet::prepare(model, request, eff_attn, stream);
  prepare_dit_plan(model, request, eff_attn, stage_bytes, stream);
}

Result render(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream) {
  const plan::Settings eff_attn = apply_skip_reuse(effective_step_attention(request, attention, true),
                                                   model.buffers.skip_reuse);
  const int text = detail::text_rows(request);
  const std::vector<EvalPoint> evals = eval_schedule(request.sampler, request.sigmas);
  const bool has_cfg = request.has_cfg();
  const int text_u = has_cfg ? int(request.text_uncond.size() / text_dim) : 0;
  const bool has_dwd = !request.dwd_adapter.empty() && request.stop_after_step == 0;

  CfgState cfg;
  CfgGraphGuard cfg_graph_guard{model, has_cfg};
  Buffers& b = model.buffers;
  b.qkv_stats_valid.fill(false);
  b.qkv_cfg_branch = 0;
  upload_request_inputs(model, request, stream);
  detail::init_render_tables(model, request, eff_attn, stream);
  if (has_cfg) prepare_cfg_state(model, request, eff_attn, evals, text_u, b.latents.floats, cfg, stream);

  const std::size_t video_floats = b.latents.video_floats, floats = b.latents.floats;
  Result result;
  TimerEvents timer;
  result.refiner_ms = timer.elapsed_ms(stream, [&] {
    run_refiner(model, b.text_states, text, b.text, stream);
    if (has_cfg) {
      if (text_u != text) detail::init_text_tables(model, text_u, stream);
      CUDA_CHECK(cudaMemcpyAsync(b.text_states, request.text_uncond.data(),
                                 request.text_uncond.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      run_refiner(model, b.text_states, text_u, cfg.text, stream, false);
    }
  });

  Arena dwd_cap_arena;
  DwdCapture dwd_capture{};
  run_denoise_loop(model, request, eff_attn, evals, has_cfg, has_dwd, cfg, dwd_cap_arena, dwd_capture, result, timer,
                   stream);

  const float* out_src = (request.stop_after_step > 0) ? b.denoised : b.x;
  result.video.resize(video_floats);
  result.audio.resize(floats - video_floats);
  if (request.stop_after_step > 0 && floats > video_floats) result.audio_state.resize(floats - video_floats);
  {
    gpu::StreamSyncGuard d2h_guard{stream};
    CUDA_CHECK(cudaMemcpyAsync(result.video.data(), out_src, video_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
    if (!result.audio.empty())
      CUDA_CHECK(cudaMemcpyAsync(result.audio.data(), out_src + video_floats, result.audio.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    if (!result.audio_state.empty())
      CUDA_CHECK(cudaMemcpyAsync(result.audio_state.data(), b.x + video_floats, result.audio_state.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    plan::sync(model.plan);
    if (model.ref_lora) model.ref_lora->sync();
    gpu::sync_download(stream);
    d2h_guard.dismiss();
  }

  if (has_dwd && dwd_capture.video_h != nullptr)
    run_dwd_head(model, request, dwd_capture, cfg, result, stream);
  return result;
}

}
