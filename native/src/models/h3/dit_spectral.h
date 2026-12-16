#pragma once

#include "models/h3/dit.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace tela::model::detail {
struct StepHistory;
}

namespace tela::model::coarse {

inline constexpr int k_min_timesteps = 4;

struct RunPlan {
  spectral::Config config;
  std::vector<spectral::Stage> stages;
  std::vector<float> sigmas;
  int full_h = 0, full_w = 0, steps = 0, channels = 0, frames = 0;
};

void check_shape(const spectral::Config& config, int video_t, int video_h, int video_w, int steps);
void check_request(const Request& request);
RunPlan make_run_plan(const Request& request);
std::pair<int, int> initial_size(const RunPlan& plan);
std::pair<int, int> next_size(const RunPlan& plan, int step, float t_cur, int cur_h, int cur_w,
                              const spectral::RingStats* stats);
struct Footprint {
  int slices = 0, full_h = 0, full_w = 0;
  bool active() const noexcept { return slices > 0; }
};

Footprint footprint(const Request& request);
plan::Settings stage_attention(const Request& request, const plan::Settings& planned);

struct Branch {
  const Request* request = nullptr;
  const layout::Layout* full = nullptr;
  __nv_bfloat16* rope = nullptr;
  plan::Resources* resources = nullptr;
  void* plan_state = nullptr;
  norm::Range* ranges = nullptr;
  int range_count = 0;
  std::int32_t* row_mod = nullptr;
  int row_mod_stride = 0;
};

class Trace {
 public:
  Trace() = default;
  Trace(Model& model, const Request& request, const plan::Settings& attention, std::span<const Branch> branches,
        cudaStream_t stream);
  Trace(const Trace&) = delete;
  Trace& operator=(const Trace&) = delete;

  bool active() const noexcept { return run_.has_value(); }
  int video_h(const Request& request) const noexcept { return run_ ? run_->h : request.video_h; }
  int video_w(const Request& request) const noexcept { return run_ ? run_->w : request.video_w; }
  const StepView* view(std::size_t branch) const noexcept { return run_ ? &lanes_[branch].view : nullptr; }

  void refresh(int step, cudaStream_t stream);
  void combine_cfg(const float* uncond, float cfg_scale, cudaStream_t stream) const;
  void advance(int step, detail::StepHistory& hist, const float* step_noise, cudaStream_t stream);

 private:
  struct Lane {
    Branch branch;
    layout::Layout layout;
    StepView view;
  };
  struct Run {
    RunPlan schedule;
    int h = 0, w = 0, hist_reset = 0, slices = 0;
    float video_sigma = 0.f;
    std::vector<float> video_sigmas;
  };

  std::size_t floats_at(int rows_h, int rows_w) const noexcept { return std::size_t(run_->slices) * rows_h * rows_w; }
  void bind_size(cudaStream_t stream);
  void upload_modulation(const Lane& lane, int step, bool is_main, cudaStream_t stream) const;
  spectral::RingStats observe_rings(cudaStream_t stream) const;
  void step_video(int step, const detail::StepHistory& hist, const float* step_noise, cudaStream_t stream) const;
  void step_audio(int step, const detail::StepHistory& hist, const float* step_noise, cudaStream_t stream) const;
  const float* fit_noise(const float* full_noise, int h, int w, float* coarse_out, cudaStream_t stream) const;
  void grow(int step, std::pair<int, int> next, cudaStream_t stream);
  void grow_lcm(int step, std::pair<int, int> next, const float* step_noise, cudaStream_t stream);

  Model* model_ = nullptr;
  const Request* request_ = nullptr;
  plan::Settings attention_;
  std::vector<Lane> lanes_;
  std::optional<Run> run_;
};

}
