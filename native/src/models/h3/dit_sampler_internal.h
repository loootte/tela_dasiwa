#pragma once

#include "core/check.h"
#include "core/math.h"
#include "models/h3/dit_sampler.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace tela::model::detail {

struct RefinerStageLayout {
  std::size_t n1_bytes = 0;
  std::size_t qk_bytes = 0;
  std::size_t norm_bytes = 0;
  std::size_t max_lin_bytes = 0;
  std::size_t max_mlp_pair_bytes = 0;

  std::size_t bytes_for(int text_rows) const noexcept {
    return norm_bytes + (text_rows > mlp_rows ? max_mlp_pair_bytes : max_lin_bytes);
  }
};

inline RefinerStageLayout refiner_stage_layout(const Weights& w) noexcept {
  RefinerStageLayout out;
  out.n1_bytes = round_up(std::size_t(hidden) * sizeof(__nv_bfloat16), std::size_t(256));
  out.qk_bytes = round_up(std::size_t(head_dim) * sizeof(__nv_bfloat16), std::size_t(256));
  out.norm_bytes = 2 * out.n1_bytes + 2 * out.qk_bytes;
  if (w.condition.rows > 0 && w.condition.cols > 0)
    out.max_lin_bytes = std::max(out.max_lin_bytes,
                                 linear::weight_bytes(linear::Format::bf16, w.condition.rows, w.condition.cols));
  for (const RefinerBlock& block : w.refiner) {
    const std::size_t fc1 = round_up(linear::weight_bytes(linear::Format::bf16, block.fc1.rows, block.fc1.cols), std::size_t(256));
    const std::size_t fc2 = round_up(linear::weight_bytes(linear::Format::bf16, block.fc2.rows, block.fc2.cols), std::size_t(256));
    out.max_mlp_pair_bytes = std::max(out.max_mlp_pair_bytes, fc1 + fc2);
    for (const linear::Weight* lw : {&block.qkv, &block.out, &block.fc1, &block.fc2})
      out.max_lin_bytes = std::max(out.max_lin_bytes, linear::weight_bytes(linear::Format::bf16, lw->rows, lw->cols));
  }
  return out;
}

struct DitScratchBytes {
  std::size_t attn_scratch = 0;
  std::size_t out_scratch = 0;
  std::size_t mlp_scratch = 0;
  std::size_t attn_ws = 0;
  std::size_t refiner_work = 0;
  int swiglu_chunk = mlp_rows;
  bool swiglu_quant = true;
  int qkv_chunk = 0;
  int head_groups = 1;
  bool needs_full_y = false;
};

DitScratchBytes measure_dit_scratch(const Model& model, int rows, int text, int ref_rows,
                                    const plan::Settings& attention, int max_sparse_rows,
                                    const H3Mode& mode = {});

int text_rows(const Request& request);
bool is_all(const std::vector<float>& values, float value);

inline bool is_audio_forced(const Request& request) noexcept {
  return !request.mask_audio.empty() && is_all(request.mask_audio, 0.f);
}

inline bool is_video_locked(const Request& request) noexcept {
  return !request.mask_video.empty() && is_all(request.mask_video, 0.f);
}

inline bool has_partial_audio_mask(const Request& request, std::size_t expected_floats) noexcept {
  return expected_floats > 0 && request.mask_audio.size() >= expected_floats && !is_audio_forced(request);
}

template <class T>
void upload(T* to, const std::vector<T>& from, cudaStream_t stream) {
  if (from.empty()) return;
  CUDA_CHECK(cudaMemcpyAsync(to, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

void rebind_layout(Model& model, const plan::Settings& attention, const layout::Layout& lay, __nv_bfloat16* rope,
                   plan::Resources& res, void* state, cudaStream_t stream);

struct StepHistory {
  float* prev = nullptr;
  float* prev2 = nullptr;

  const float* d1(int step) const noexcept { return step >= 1 ? prev : nullptr; }
  const float* d2(int step) const noexcept { return step >= 2 ? prev2 : nullptr; }

  void push(const float* denoised, std::size_t floats, cudaStream_t stream) {
    if (prev == nullptr || floats == 0) return;
    if (prev2 != nullptr) std::swap(prev, prev2);
    CUDA_CHECK(cudaMemcpyAsync(prev, denoised, floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
};

void mask_input_at(const Request& request, const Latents& latents, const EvalPoint& eval, const float* x, float* x_in,
                   cudaStream_t stream);

void init_text_tables(Model& model, int n_text, cudaStream_t stream);
void init_render_tables(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream);

}
