#pragma once

#include "models/h3/dwd_head.h"
#include "models/h3/dit.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <span>
#include <vector>

namespace tela::model {

struct DwdCapture {
  __nv_bfloat16* video_h = nullptr;
  float* t_emb = nullptr;
};

void evaluate_with_capture(Model& model, const Request& request, int eval_idx, int eval_count,
                           const EvalPoint& eval, const plan::Settings& attention, const float* x_in,
                           float* denoised, const DwdCapture* capture, cudaStream_t stream,
                           std::uint64_t skip_block_mask = 0, const StepView* view_override = nullptr);

plan::Settings effective_step_attention(const Request& request, const plan::Settings& attention,
                                        bool log_disable = false);

struct PinSpan {
  int begin = 0;
  int end = 0;

  bool empty() const noexcept { return end <= begin; }
  int len() const noexcept { return end - begin; }
  bool operator==(const PinSpan&) const noexcept = default;
};

inline PinSpan carry_span(int held, int carry) noexcept {
  const int n = std::clamp(carry, 0, held);
  return {held - n, held};
}

struct ContextWindow {
  layout::Layout layout;
  std::vector<float> cond_video;
  std::vector<float> cond_audio;
  int video_begin = 0, video_len = 0;
  int audio_begin = 0, audio_len = 0;
  std::vector<float> video_weights;
  std::vector<float> audio_weights;
  std::vector<__nv_bfloat16> text;
  PinSpan pin_video;
  PinSpan pin_audio;
};

plan::Settings windowed_attention(plan::Settings attention) noexcept;

Request make_window_request(const Request& base, const ContextWindow& win);
Request make_window_request(const Request& base, std::span<const ContextWindow> windows, int seq_steps);

Result render_windowed(Model& model, const Request& base, std::span<const ContextWindow> windows,
                       const plan::Settings& attention, cudaStream_t stream, int seq_steps);

}
