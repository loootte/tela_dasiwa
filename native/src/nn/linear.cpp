#include "nn/linear.h"

#include "core/math.h"
#include "core/perf.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"

#include <algorithm>
#include <stdexcept>

namespace tela::nn {
namespace {

struct LinearCall {
  detail::NormMode norm_mode = detail::NormMode::none;
  const AdaNorm* ada = nullptr;
  Tensor<const __nv_bfloat16> x_in{};
  Tensor<__nv_bfloat16> h_mut{};
  detail::OutMode out_mode = detail::OutMode::write_y;
  Tensor<__nv_bfloat16> y_out{};
  const Gate* gate_out = nullptr;
  int r0_base = 0;
  int total_rows = 0;
};

int effective_chunk(int rows, int chunk_rows) noexcept {
  return (chunk_rows > 0 && chunk_rows < rows) ? chunk_rows : rows;
}

void exec(const Linear& lin, Ctx& c, const LinearCall& call, const LinearHooks& hooks) {
  if (call.total_rows <= 0 || lin.in_features() <= 0) return;
  const bool fuse_qnorm = call.norm_mode == detail::NormMode::ada && call.ada->can_fuse_quant() &&
                          linear::is_quantized(lin.format) &&
                          (!lin.has_branch() || detail::can_emit_qnorm(lin.format, lin.path, lin.w)) &&
                          !c.tap.active() && !(hooks.post && hooks.post_needs_input);
  const bool emit_norm = fuse_qnorm && lin.has_branch();
  const bool need_norm_tmp =
      call.norm_mode == detail::NormMode::ada &&
      (!fuse_qnorm || emit_norm || detail::needs_qnorm_tmp(lin.format, lin.path, lin.w));
  const bool fuse_gate = (call.out_mode == detail::OutMode::add_gate) &&
                         linear::is_quantized(lin.format) && call.gate_out->is_ranged();
  const bool need_y_tmp = call.out_mode == detail::OutMode::add_gate && !fuse_gate;
  const int step = effective_chunk(call.total_rows, lin.chunk_rows);

  for (int local = 0; local < call.total_rows; local += step) {
    auto tmp = c.scope();
    const int n = std::min(step, call.total_rows - local);
    const int global_r0 = call.r0_base + local;
    auto norm_tmp = need_norm_tmp ? c.alloc<__nv_bfloat16>(n, lin.in_features()) : Tensor<__nv_bfloat16>{};
    auto ws = c.alloc_ws(detail::coded_bytes_for(lin.format, lin.path, linear::Input::plain, n,
                                                 lin.in_features(), lin.w));
    auto y_tmp = need_y_tmp ? c.alloc<__nv_bfloat16>(n, lin.out_features()) : Tensor<__nv_bfloat16>{};
    auto br_ws = lin.has_branch()
                     ? c.alloc_ws(lora::branch_scratch_bytes(lin.branch, n, lin.in_features(), linear::Input::plain,
                                                             fuse_gate, lin.out_features()))
                     : Workspace{};
    auto cb4 = c.alloc_ws(detail::cb4_scratch_bytes(
        lin, fuse_gate ? linear::int8_cb4::Epilogue::gate : linear::int8_cb4::Epilogue::plain));
    if (c.is_measuring()) continue;
    const auto in = detail::prep_linear_in(lin, c, call.norm_mode, nullptr, call.ada, call.x_in,
                                           call.h_mut, local, global_r0, n, fuse_qnorm, norm_tmp, ws,
                                           hooks.tap_slot);
    detail::finish_linear_out(lin, c, call.out_mode, in.coded, in.plain, linear::Input::plain, br_ws,
                              call.y_out, {}, call.gate_out, y_tmp, fuse_gate, hooks.post,
                              hooks.post_ctx, hooks.post_begin, hooks.post_end, local, global_r0, n, cb4.data,
                              cb4.bytes);
  }
}

}

namespace detail {

std::size_t coded_bytes_for(linear::Format format, linear::Path path, linear::Input input, int rows,
                            int cols, const linear::Weight& w) {
  if (rows <= 0 || cols <= 0) return 0;
  if (format == linear::Format::int4) {
    const int grp = (w.group_size == 256 || w.group_size == 128 || w.group_size == 64) ? w.group_size : 64;
    return path == linear::Path::w4a8 ? linear::w4a8::coded_bytes(input, rows, cols, w.rank, grp)
                                      : linear::int4::coded_bytes(input, rows, cols, w.rank, grp);
  }
  if (format == linear::Format::nvfp4)
    return linear::nvfp4::coded_bytes(input, rows, cols, path, w.rank);
  return linear::coded_bytes(format, input, rows, cols, path);
}

bool is_fused_int4_qnorm(linear::Format format, linear::Path path, const linear::Weight& w) noexcept {
  if (format != linear::Format::int4 || w.lora_down == nullptr) return false;
  return (w.group_size == 256 && w.rank == 32) ||
         (path != linear::Path::w4a8 && w.group_size == 128 && w.rank == 64);
}

bool is_fused_nvfp4_qnorm(linear::Format format, linear::Path path, const linear::Weight& w) noexcept {
  return format == linear::Format::nvfp4 && path != linear::Path::w4a8 && w.rank == 32 && w.lora_down != nullptr &&
         (w.cols % 256) == 0 && w.cols <= 5376;
}

bool can_emit_qnorm(linear::Format format, linear::Path path, const linear::Weight& w) noexcept {
  return is_fused_int4_qnorm(format, path, w) || format == linear::Format::nvfp4;
}

bool needs_qnorm_tmp(linear::Format format, linear::Path path, const linear::Weight& w) noexcept {
  return (format == linear::Format::int4 && !is_fused_int4_qnorm(format, path, w)) ||
         (format == linear::Format::nvfp4 && w.rank > 0 && !is_fused_nvfp4_qnorm(format, path, w));
}

linear::Coded run_quantize_norm(linear::Format format, linear::Path path, const AdaNorm& norm,
                                Tensor<__nv_bfloat16> h, int r0, int n, const linear::Weight& w,
                                void* ws_mem, __nv_bfloat16* norm_tmp, cudaStream_t stream) {
  const linear::Norm raw = norm.raw();
  if (is_fused_int4_qnorm(format, path, w)) {
    return path == linear::Path::w4a8
               ? linear::w4a8::quantize_norm(raw, h.data, r0, n, h.cols, w, ws_mem, norm_tmp, stream)
               : linear::int4::quantize_norm(raw, h.data, r0, n, h.cols, w, ws_mem, norm_tmp, stream);
  }
  return linear::quantize_norm(format, path, raw, h.data, r0, n, h.cols, ws_mem, stream, &w, norm_tmp);
}

void emit_post(PostChunkFn fn, void* post_ctx, int post_begin, int post_end, int r0, int n,
               Tensor<__nv_bfloat16> out_chunk, const Gate* chunk_gate,
               Tensor<const __nv_bfloat16> in_chunk, linear::Input in_kind, cudaStream_t stream) {
  if (!fn) return;
  const int lo = std::max(post_begin, r0);
  const int hi = std::min(post_end, r0 + n);
  if (hi <= lo) return;
  const int off = lo - r0;
  const int len = hi - lo;
  const Tensor<__nv_bfloat16> clipped_out = out_chunk.empty() ? Tensor<__nv_bfloat16>{} : out_chunk.slice(off, len);
  const Tensor<const __nv_bfloat16> clipped_in =
      in_chunk.empty() ? Tensor<const __nv_bfloat16>{} : in_chunk.slice(off, len);
  if (chunk_gate) {
    const Gate g = chunk_gate->slice(off, len);
    fn(post_ctx, lo, clipped_out, &g, clipped_in, in_kind, stream);
  } else {
    fn(post_ctx, lo, clipped_out, nullptr, clipped_in, in_kind, stream);
  }
}

PreparedInput prep_linear_in(const Linear& lin, Ctx& c, NormMode norm_mode,
                             const RmsNorm<__nv_bfloat16>* rms, const AdaNorm* ada,
                             Tensor<const __nv_bfloat16> x_in, Tensor<__nv_bfloat16> h_mut,
                             int local, int global_r0, int n, bool fuse_qnorm,
                             Tensor<__nv_bfloat16> norm_tmp, Workspace ws, int tap_slot) {
  if (norm_mode == NormMode::ada) {
    if (c.record_perf) {
      const perf::OffReason reason = !linear::is_quantized(lin.format) ? k_off_bf16
                                     : !ada->can_fuse_quant()          ? k_off_norm_unsupported
                                     : c.tap.active()                  ? k_off_hessian_capture
                                     : lin.has_branch()                ? k_off_branch_lora
                                                                       : k_off_post_input;
      perf::state().record_fusion("quant_norm", fuse_qnorm, reason);
    }
    if (fuse_qnorm) {
      const bool emit_plain = lin.has_branch() && can_emit_qnorm(lin.format, lin.path, lin.w);
      return {run_quantize_norm(lin.format, lin.path, *ada, h_mut, global_r0, n, lin.w, ws.data,
                                norm_tmp.data, c.stream),
              emit_plain ? Tensor<const __nv_bfloat16>(norm_tmp) : Tensor<const __nv_bfloat16>{}};
    }
    ada_norm_chunk(c, *ada, h_mut, global_r0, n, norm_tmp);
  } else if (norm_mode == NormMode::rms) {
    rms->forward(c, x_in.slice(local, n), norm_tmp);
  }
  const Tensor<const __nv_bfloat16> plain =
      (norm_mode == NormMode::none) ? x_in.slice(local, n) : Tensor<const __nv_bfloat16>(norm_tmp);
  if (c.tap.active()) c.tap.emit(tap_slot, plain, global_r0, c.stream);
  return {linear::quantize(lin.format, lin.path, linear::Input::plain, plain.data, n,
                           lin.in_features(), ws.data, c.stream, &lin.w),
          plain};
}

void finish_linear_out(const Linear& lin, Ctx& c, OutMode out_mode, const linear::Coded& coded,
                       Tensor<const __nv_bfloat16> plain, linear::Input in_kind, Workspace br_ws,
                       Tensor<__nv_bfloat16> y_out, Tensor<__nv_bfloat16> h_out,
                       const Gate* gate_out, Tensor<__nv_bfloat16> y_tmp, bool fuse_gate,
                       PostChunkFn post, void* post_ctx, int post_begin, int post_end, int local,
                       int global_r0, int n, void* cb4_scratch, std::size_t cb4_scratch_bytes) {
  auto run_branch = [&](Tensor<__nv_bfloat16> dst, const Gate* cg) {
    if (!lin.has_branch()) return;
    if (!plain.has_data())
      throw std::invalid_argument("Linear: branch LoRA requires CodedTensor::plain");
    if (cg)
      lora::branch_gate(lin.branch, in_kind, plain.data, n, lin.in_features(), cg->raw(), br_ws.data, c.stream,
                        lin.out_features());
    else
      lora::branch(lin.branch, in_kind, plain.data, n, lin.in_features(), dst.data, br_ws.data, c.stream,
                   lin.out_features());
  };
  if (out_mode == OutMode::add_gate) {
    const Gate cg = gate_out->slice(local, n);
    if (fuse_gate) {
      linear::multiply_gate(lin.format, lin.path, coded, lin.w, cg.raw(), c.stream, cb4_scratch, cb4_scratch_bytes);
      run_branch({}, &cg);
    } else {
      linear::multiply(lin.format, lin.path, coded, lin.w, y_tmp.data, c.stream, cb4_scratch, cb4_scratch_bytes);
      run_branch(y_tmp, nullptr);
      add_gated(c, cg, y_tmp);
    }
    emit_post(post, post_ctx, post_begin, post_end, global_r0, n, {}, &cg, plain, in_kind, c.stream);
    return;
  }
  if (out_mode == OutMode::add_h && lin.format == linear::Format::bf16 && !lin.has_branch() && post == nullptr) {
    linear::bf16::multiply_add(coded, lin.w, h_out.slice(global_r0, n).data, c.stream);
    return;
  }
  Tensor<__nv_bfloat16> dst = (out_mode == OutMode::write_y) ? y_out.slice(local, n) : y_tmp;
  linear::multiply(lin.format, lin.path, coded, lin.w, dst.data, c.stream, cb4_scratch, cb4_scratch_bytes);
  run_branch(dst, nullptr);
  emit_post(post, post_ctx, post_begin, post_end, global_r0, n, dst, nullptr, plain, in_kind, c.stream);
  if (out_mode == OutMode::add_h) add_inplace(c, h_out.slice(global_r0, n), y_tmp);
}

}

linear::Coded CodedTensor::view() const noexcept {
  return {.codes = codes, .scale = scale, .rows = rows, .cols = cols, .group_scale = group_scale,
          .lora_t = lora_t, .scale_stride = scale_stride, .rank = rank, .group_size = group_size,
          .block_scale = block_scale, .hadamard = hadamard};
}

CodedTensor CodedTensor::at(linear::Format fmt, linear::Path p, void* mem, int r, int c, int group,
                            int rnk, int had) {
  CodedTensor out{};
  out.format = fmt;
  out.path = p;
  out.rows = r;
  out.cols = c;
  out.rank = rnk;
  out.hadamard = had;
  auto* base = static_cast<std::uint8_t*>(mem);
  out.codes = base;
  if (fmt == linear::Format::bf16) {
    if (base) out.plain = {reinterpret_cast<const __nv_bfloat16*>(base), r, c};
  } else if (fmt == linear::Format::int8 || fmt == linear::Format::int8_cb4) {
    if (base) out.scale = reinterpret_cast<float*>(base + round_up(std::size_t(r) * c, std::size_t(256)));
  } else if (fmt == linear::Format::int4) {
    const int grp = (group == 256 || group == 128) ? group : 64;
    const int stride = round_up(r, 8);
    const std::size_t code_bytes = std::size_t(r) * (p == linear::Path::w4a8 ? std::size_t(c) : std::size_t(c / 2));
    std::size_t off = round_up(code_bytes, std::size_t(128));
    out.group_scale = base ? reinterpret_cast<__half*>(base + off) : nullptr;
    off = round_up(off + std::size_t(c / grp) * stride * sizeof(__half), std::size_t(128));
    out.lora_t = (base && rnk > 0) ? reinterpret_cast<__nv_bfloat16*>(base + off) : nullptr;
    out.scale_stride = stride;
    out.group_size = grp;
  } else if (fmt == linear::Format::nvfp4) {
    const bool is_a8 = (p == linear::Path::w4a8);
    const int s_stride = is_a8 ? linear::nvfp4::mxfp8_scale_stride(r) : linear::nvfp4::scale_row_stride(r);
    const std::size_t code_bytes = round_up(std::size_t(r) * (is_a8 ? c : c / 2), std::size_t(256));
    const std::size_t scale_bytes = round_up(std::size_t(linear::nvfp4::scale_k64_count(c)) * s_stride *
                                                 (is_a8 ? sizeof(std::uint16_t) : sizeof(std::uint32_t)),
                                             std::size_t(256));
    const std::size_t row_s2_bytes = is_a8 ? 0 : round_up(std::size_t(r) * sizeof(float), std::size_t(256));
    out.block_scale = base ? (base + code_bytes) : nullptr;
    out.scale = (!is_a8 && base) ? reinterpret_cast<float*>(base + code_bytes + scale_bytes) : nullptr;
    out.lora_t = (rnk > 0 && base) ? reinterpret_cast<__nv_bfloat16*>(base + code_bytes + scale_bytes + row_s2_bytes)
                                   : nullptr;
    out.scale_stride = s_stride;
    out.group_size = is_a8 ? linear::nvfp4::k_mxfp8_block : linear::nvfp4::k_block_elems;
  }
  return out;
}

CodedTensor CodedTensor::slice(int r0, int n) const {
  if (r0 < 0 || n < 0 || r0 > rows || n > rows - r0) [[unlikely]]
    detail::throw_oob("CodedTensor::slice", r0, n, rows);
  if (format == linear::Format::nvfp4)
    detail::throw_bad_slice("CodedTensor::slice: nvfp4 packed block scales cannot be row-sliced");
  if (format == linear::Format::int4 && n > 0 && (r0 % 8) != 0)
    detail::throw_bad_slice("CodedTensor::slice: int4/w4a8 row offset must be a multiple of 8");
  CodedTensor out = *this;
  out.rows = n;
  if (!plain.empty()) out.plain = plain.slice(r0, n);
  if (codes == nullptr || n == 0) {
    out.codes = nullptr;
    out.scale = nullptr;
    out.group_scale = nullptr;
    out.lora_t = nullptr;
    return out;
  }
  if (format == linear::Format::bf16) {
    out.codes = static_cast<__nv_bfloat16*>(codes) + std::size_t(r0) * cols;
  } else if (format == linear::Format::int8 || format == linear::Format::int8_cb4) {
    out.codes = static_cast<std::int8_t*>(codes) + std::size_t(r0) * cols;
    out.scale = scale ? (scale + r0) : nullptr;
  } else {
    out.codes = static_cast<std::uint8_t*>(codes) +
                std::size_t(r0) * (path == linear::Path::w4a8 ? std::size_t(cols) : std::size_t(cols / 2));
    out.group_scale = group_scale ? (group_scale + r0) : nullptr;
    out.lora_t = (lora_t && rank > 0) ? (lora_t + std::size_t(r0) * rank) : nullptr;
  }
  return out;
}

void Linear::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y,
                     const LinearHooks& hooks) const {
  if (x.rows != y.rows || x.cols != in_features() || y.cols != out_features())
    throw std::invalid_argument("Linear::forward: shape mismatch");
  exec(*this, c, {.x_in = x, .y_out = y, .total_rows = x.rows}, hooks);
}

void Linear::forward(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, Tensor<__nv_bfloat16> y,
                     const LinearHooks& hooks) const {
  forward_slice(c, norm, h, 0, h.rows, y, hooks);
}

void Linear::forward_slice(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, int r0_base,
                           int total_n, Tensor<__nv_bfloat16> y, const LinearHooks& hooks) const {
  if (r0_base < 0 || total_n < 0 || r0_base > h.rows || total_n > h.rows - r0_base ||
      y.rows != total_n || h.cols != in_features() || y.cols != out_features())
    throw std::invalid_argument("Linear::forward_slice: shape or range mismatch");
  exec(*this, c,
       {.norm_mode = detail::NormMode::ada, .ada = &norm, .h_mut = h, .y_out = y,
        .r0_base = r0_base, .total_rows = total_n},
       hooks);
}

void Linear::add_to(Ctx& c, Tensor<const __nv_bfloat16> x, const Gate& gate,
                    const LinearHooks& hooks) const {
  if (x.cols != in_features() || gate.h.cols != out_features() || gate.begin < 0 ||
      gate.begin > gate.h.rows || x.rows > gate.h.rows - gate.begin)
    throw std::invalid_argument("Linear::add_to(Gate): shape or range mismatch");
  exec(*this, c,
       {.x_in = x, .out_mode = detail::OutMode::add_gate, .gate_out = &gate,
        .r0_base = gate.begin, .total_rows = x.rows},
       hooks);
}

namespace {

CodedTensor wrap_coded(const Linear& lin, const linear::Coded& raw, Tensor<const __nv_bfloat16> plain,
                       linear::Input kind) {
  return {.codes = const_cast<void*>(raw.codes), .scale = const_cast<float*>(raw.scale),
          .group_scale = const_cast<__half*>(raw.group_scale), .lora_t = const_cast<__nv_bfloat16*>(raw.lora_t),
          .block_scale = const_cast<std::uint8_t*>(raw.block_scale), .format = lin.format, .path = lin.path,
          .rows = raw.rows, .cols = raw.cols, .scale_stride = raw.scale_stride, .group_size = raw.group_size,
          .rank = raw.rank, .hadamard = raw.hadamard, .plain = plain, .plain_kind = kind};
}

CodedTensor measure_coded(const Linear& lin, int rows, int cols, Tensor<const __nv_bfloat16> plain,
                          linear::Input kind) {
  const int grp = (lin.w.group_size == 256 || lin.w.group_size == 128 || lin.w.group_size == 64) ? lin.w.group_size : 64;
  CodedTensor ct = CodedTensor::at(lin.format, lin.path, nullptr, rows, cols, grp, lin.w.rank, lin.w.hadamard);
  ct.plain = plain;
  ct.plain_kind = kind;
  return ct;
}

}

CodedTensor Linear::quantize(Ctx& c, Tensor<const __nv_bfloat16> x, linear::Input input) const {
  const int cols = (input == linear::Input::swiglu) ? (x.cols / 2) : x.cols;
  if (input == linear::Input::swiglu && (x.cols % 2 != 0))
    throw std::invalid_argument("Linear::quantize: swiglu input cols must be even");
  auto ws = c.alloc_ws(detail::coded_bytes_for(format, path, input, x.rows, cols, w));
  if (x.empty() || c.is_measuring()) {
    CodedTensor ct = measure_coded(*this, x.rows, cols, x, input);
    if (format == linear::Format::bf16 && input == linear::Input::plain)
      ct.codes = const_cast<__nv_bfloat16*>(x.data);
    return ct;
  }
  return wrap_coded(*this, linear::quantize(format, path, input, x.data, x.rows, cols, ws.data, c.stream, &w), x, input);
}

CodedTensor Linear::quantize_norm(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, int r0, int n,
                                  int tap_slot) const {
  if (r0 < 0 || n < 0 || r0 > h.rows || n > h.rows - r0 || h.cols != in_features())
    throw std::invalid_argument("Linear::quantize_norm: shape or range mismatch");
  const bool fuse_qnorm = norm.can_fuse_quant() && linear::is_quantized(format) &&
                          (!has_branch() || detail::can_emit_qnorm(format, path, w)) && !c.tap.active();
  const bool need_norm_tmp = !fuse_qnorm || has_branch() || detail::needs_qnorm_tmp(format, path, w);
  auto norm_tmp = need_norm_tmp ? c.alloc<__nv_bfloat16>(n, in_features()) : Tensor<__nv_bfloat16>{};
  auto ws = c.alloc_ws(detail::coded_bytes_for(format, path, linear::Input::plain, n, in_features(), w));
  if (n == 0 || c.is_measuring())
    return measure_coded(*this, n, in_features(),
                         need_norm_tmp ? Tensor<const __nv_bfloat16>(norm_tmp) : Tensor<const __nv_bfloat16>{},
                         linear::Input::plain);
  const auto in = detail::prep_linear_in(*this, c, detail::NormMode::ada, nullptr, &norm, {}, h, 0, r0, n,
                                         fuse_qnorm, norm_tmp, ws, tap_slot);
  return wrap_coded(*this, in.coded, in.plain, linear::Input::plain);
}

void Linear::forward_coded(Ctx& c, const CodedTensor& x, Tensor<__nv_bfloat16> y) const {
  if (x.rows != y.rows || x.cols != in_features() || y.cols != out_features() ||
      x.format != format || x.path != path)
    throw std::invalid_argument("Linear::forward_coded: shape or format mismatch");
  if (x.rows <= 0) return;
  auto tmp = c.scope();
  auto br_ws = has_branch()
                   ? c.alloc_ws(lora::branch_scratch_bytes(branch, x.rows, x.cols, x.plain_kind, false, out_features()))
                   : Workspace{};
  auto cb4 = c.alloc_ws(detail::cb4_scratch_bytes(*this, linear::int8_cb4::Epilogue::plain));
  if (c.is_measuring()) return;
  detail::finish_linear_out(*this, c, detail::OutMode::write_y, x.view(), x.plain, x.plain_kind,
                            br_ws, y, {}, nullptr, {}, false, nullptr, nullptr, 0, 0, 0, 0, x.rows, cb4.data,
                            cb4.bytes);
}

}
