#pragma once

#include "core/perf.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/asym_w4a8.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"
#include "nn/ctx.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace tela::nn {

inline constexpr perf::OffReason k_off_bf16{"bf16", false}, k_off_branch_lora{"branch_lora", false},
    k_off_hessian_capture{"hessian_capture", false}, k_off_post_input{"post_input", false},
    k_off_small_l2{"small_l2", false}, k_off_mode{"mode", false}, k_off_group_rank{"group_rank", false},
    k_off_cc_lt_80{"cc<80", false}, k_off_small_smem{"small_smem", false}, k_off_format{"format", false};
inline constexpr perf::OffReason k_off_norm_unsupported{"norm", true}, k_off_shape_unsupported{"shape", true},
    k_off_mixed_format{"mixed_format", true};

struct LinearHooks {
  int tap_slot = 0;
  PostChunkFn post = nullptr;
  void* post_ctx = nullptr;
  int post_begin = 0;
  int post_end = 0;
  bool post_needs_input = false;
};

struct Linear {
  linear::Weight w{};
  linear::Format format = linear::Format::bf16;
  linear::Path path = linear::Path::base;
  std::span<const lora::Factors> branch{};
  int chunk_rows = 4096;

  constexpr int out_features() const noexcept { return w.rows; }
  constexpr int in_features() const noexcept { return w.cols; }
  constexpr bool has_branch() const noexcept { return !branch.empty(); }

  Tensor<__nv_bfloat16> operator()(Ctx& c, Tensor<const __nv_bfloat16> x,
                                   const LinearHooks& hooks = {}) const {
    auto y = c.alloc<__nv_bfloat16>(x.rows, out_features());
    forward(c, x, y, hooks);
    return y;
  }
  void forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y,
               const LinearHooks& hooks = {}) const;

  Tensor<__nv_bfloat16> operator()(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h,
                                   const LinearHooks& hooks = {}) const {
    auto y = c.alloc<__nv_bfloat16>(h.rows, out_features());
    forward(c, norm, h, y, hooks);
    return y;
  }
  void forward(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, Tensor<__nv_bfloat16> y,
               const LinearHooks& hooks = {}) const;

  void forward_slice(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, int r0, int n,
                     Tensor<__nv_bfloat16> y, const LinearHooks& hooks = {}) const;

  void add_to(Ctx& c, Tensor<const __nv_bfloat16> x, const Gate& gate,
              const LinearHooks& hooks = {}) const;

  CodedTensor quantize(Ctx& c, Tensor<const __nv_bfloat16> x,
                       linear::Input input = linear::Input::plain) const;
  CodedTensor quantize_norm(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, int r0, int n,
                            int tap_slot = 0) const;
  void forward_coded(Ctx& c, const CodedTensor& x, Tensor<__nv_bfloat16> y) const;
};

static_assert(std::is_trivially_copyable_v<Linear>);

inline void dense_gemm(Ctx& c, const linear::DenseGemm& args) {
  if (!c.is_measuring()) linear::dense_gemm(args, c.stream);
}

namespace detail {
enum class NormMode : std::uint8_t { none, rms, ada };
enum class OutMode : std::uint8_t { write_y, add_h, add_gate };

struct PreparedInput {
  linear::Coded coded{};
  Tensor<const __nv_bfloat16> plain{};
};

std::size_t coded_bytes_for(linear::Format format, linear::Path path, linear::Input input, int rows,
                            int cols, const linear::Weight& w);
bool is_fused_int4_qnorm(linear::Format format, linear::Path path, const linear::Weight& w) noexcept;
bool can_emit_qnorm(linear::Format format, linear::Path path, const linear::Weight& w) noexcept;
bool needs_qnorm_tmp(linear::Format format, linear::Path path, const linear::Weight& w) noexcept;
linear::Coded run_quantize_norm(linear::Format format, linear::Path path, const AdaNorm& norm,
                                Tensor<__nv_bfloat16> h, int r0, int n, const linear::Weight& w,
                                void* ws_mem, __nv_bfloat16* norm_tmp, cudaStream_t stream);
void emit_post(PostChunkFn fn, void* post_ctx, int post_begin, int post_end, int r0, int n,
               Tensor<__nv_bfloat16> out_chunk, const Gate* chunk_gate,
               Tensor<const __nv_bfloat16> in_chunk, linear::Input in_kind, cudaStream_t stream);
PreparedInput prep_linear_in(const Linear& lin, Ctx& c, NormMode norm_mode,
                             const RmsNorm<__nv_bfloat16>* rms, const AdaNorm* ada,
                             Tensor<const __nv_bfloat16> x_in, Tensor<__nv_bfloat16> h_mut,
                             int local, int global_r0, int n, bool fuse_qnorm,
                             Tensor<__nv_bfloat16> norm_tmp, Workspace ws, int tap_slot);
void finish_linear_out(const Linear& lin, Ctx& c, OutMode out_mode, const linear::Coded& coded,
                       Tensor<const __nv_bfloat16> plain, linear::Input in_kind, Workspace br_ws,
                       Tensor<__nv_bfloat16> y_out, Tensor<__nv_bfloat16> h_out,
                       const Gate* gate_out, Tensor<__nv_bfloat16> y_tmp, bool fuse_gate,
                       PostChunkFn post, void* post_ctx, int post_begin, int post_end, int local,
                       int global_r0, int n, void* cb4_scratch, std::size_t cb4_scratch_bytes);

inline std::size_t cb4_scratch_bytes(const Linear& lin, linear::int8_cb4::Epilogue epilogue) {
  if (lin.format != linear::Format::int8_cb4 || lin.w.rows <= 0 || lin.w.cols <= 0) return 0;
  if (epilogue == linear::int8_cb4::Epilogue::plain && lin.w.asym == linear::AsymMode::fused &&
      (lin.w.cols % 128) == 0)
    return 0;
  return linear::int8_cb4::scratch_bytes(lin.w.rows, lin.w.cols, epilogue);
}
}

}
