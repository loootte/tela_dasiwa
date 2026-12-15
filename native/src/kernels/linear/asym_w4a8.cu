#include "kernels/linear/asym_w4a8.h"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <stdexcept>
#include <string>

namespace tela::linear::int8_cb4 {
namespace {

struct Blob {
  void* ptr = nullptr;
  std::size_t bytes = 0;
};

Blob g_blob;

bool capturing(cudaStream_t stream) {
  if (!stream) return false;
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  if (cudaStreamGetCaptureInfo(stream, &status, nullptr) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return status == cudaStreamCaptureStatusActive;
}

struct Parts {
  std::int8_t* codes = nullptr;
  float* scales = nullptr;
  __nv_bfloat16* bias = nullptr;
  __nv_bfloat16* ytmp = nullptr;
};

Parts split_workspace(std::size_t code_elems, std::size_t scale_rows, std::size_t ytmp_elems) {
  auto* p = static_cast<std::byte*>(g_blob.ptr);
  Parts out;
  out.codes = reinterpret_cast<std::int8_t*>(p);
  p += round_up(code_elems, std::size_t(256));
  out.scales = reinterpret_cast<float*>(p);
  p += round_up(scale_rows * sizeof(float), std::size_t(256));
  out.bias = reinterpret_cast<__nv_bfloat16*>(p);
  p += round_up(scale_rows * sizeof(__nv_bfloat16), std::size_t(256));
  out.ytmp = reinterpret_cast<__nv_bfloat16*>(p);
  const auto used = static_cast<std::size_t>(p - static_cast<std::byte*>(g_blob.ptr)) +
                    round_up(ytmp_elems * sizeof(__nv_bfloat16), std::size_t(256));
  if (used > g_blob.bytes)
    throw std::runtime_error("int8_cb4 workspace is too small for this layer");
  return out;
}

void ensure_workspace(cudaStream_t stream, std::size_t bytes) {
  if (g_blob.bytes >= bytes) return;
  if (capturing(stream))
    throw std::runtime_error(
        "int8_cb4 decode workspace is smaller than this layer during CUDA graph capture; reserve it at load");
  if (g_blob.ptr) {
    CUDA_CHECK(cudaFree(g_blob.ptr));
    g_blob.ptr = nullptr;
    g_blob.bytes = 0;
  }
  if (bytes == 0) return;
  CUDA_CHECK(cudaMalloc(&g_blob.ptr, bytes));
  g_blob.bytes = bytes;
}

__global__ void decode_kernel(const std::uint8_t* __restrict__ packed, const std::uint8_t* __restrict__ s_rel,
                              const std::int8_t* __restrict__ lut, std::int8_t* __restrict__ dst, int n0, int count,
                              int cols) {
  const int packed_cols = cols >> 1;
  const int groups = cols >> 4;
  const int total = count * packed_cols;
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < total; i += blockDim.x * gridDim.x) {
    const int row = i / packed_cols;
    const int byte_col = i - row * packed_cols;
    const int src = n0 + row;
    const std::uint8_t byte = packed[static_cast<std::size_t>(src) * packed_cols + byte_col];
    const int k = byte_col << 1;
    const std::uint8_t scale = s_rel[static_cast<std::size_t>(src) * groups + (k >> 4)];
    const std::int8_t* lut_row = lut + static_cast<int>(scale) * 16;
    std::int8_t* out = dst + static_cast<std::size_t>(row) * cols + k;
    out[0] = lut_row[byte & 0x0Fu];
    out[1] = lut_row[(byte >> 4) & 0x0Fu];
  }
}

__global__ void scatter_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int rows,
                               int cols, int dst_ld, int dst_col) {
  const int n = rows * cols;
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += blockDim.x * gridDim.x) {
    const int r = i / cols;
    const int c = i - r * cols;
    dst[static_cast<std::size_t>(r) * dst_ld + dst_col + c] = src[i];
  }
}

__global__ void pack_pair_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ dst,
                                 const __nv_bfloat16* __restrict__ bias_a, const __nv_bfloat16* __restrict__ bias_b,
                                 __nv_bfloat16* __restrict__ bias_dst, int n, int has_bias) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  dst[i] = a[i];
  dst[n + i] = b[i];
  if (has_bias) {
    bias_dst[i] = bias_a[i];
    bias_dst[n + i] = bias_b[i];
  }
}

void launch_decode(const Weight& w, int n0, int count, std::int8_t* dst, cudaStream_t stream) {
  if (count <= 0) return;
  const int bytes = count * (w.cols / 2);
  const int threads = 256;
  const int blocks = std::min(2048, std::max(1, tela::div_up(bytes, threads)));
  decode_kernel<<<blocks, threads, 0, stream>>>(static_cast<const std::uint8_t*>(w.codes), w.block_scale, w.codebook_lut,
                                                 dst, n0, count, w.cols);
  CUDA_CHECK(cudaGetLastError());
}

void launch_scatter(const __nv_bfloat16* src, __nv_bfloat16* dst, int rows, int cols, int dst_ld, int dst_col,
                    cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  const int n = rows * cols;
  const int threads = 256;
  const int blocks = std::min(2048, std::max(1, tela::div_up(n, threads)));
  scatter_kernel<<<blocks, threads, 0, stream>>>(src, dst, rows, cols, dst_ld, dst_col);
  CUDA_CHECK(cudaGetLastError());
}

Coded slice_m(const Coded& x, int m0, int rows) {
  Coded out = x;
  out.rows = rows;
  if (x.codes) out.codes = static_cast<const std::int8_t*>(x.codes) + static_cast<std::size_t>(m0) * x.cols;
  if (x.scale) out.scale = x.scale + m0;
  return out;
}

Weight int8_view(std::int8_t* codes, const float* scale, const __nv_bfloat16* bias, int rows, int cols) {
  Weight w;
  w.codes = codes;
  w.scale = const_cast<float*>(scale);
  w.bias = bias;
  w.rows = rows;
  w.cols = cols;
  return w;
}

void check_packed(const Coded& x, const Weight& w, const char* what) {
  if (x.cols != w.cols)
    throw std::runtime_error(std::string(what) + ": activations have " + std::to_string(x.cols) +
                             " columns, the weight " + std::to_string(w.cols));
  if (!w.codes || !w.block_scale || !w.scale || !w.codebook_lut)
    throw std::invalid_argument(std::string(what) + ": packed weight is missing codes, s_rel, s_channel, or LUT");
  if (w.cols <= 0 || (w.cols % 16) != 0)
    throw std::invalid_argument(std::string(what) + ": K must be a positive multiple of 16");
}

void multiply_chunked(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  check_packed(x, w, "int8_cb4 multiply");
  if (x.rows == 0) return;
  const int nc = chunk_of(w.rows);
  const int mc_cap = k_m_chunk;
  ensure_workspace(stream, scratch_bytes(w.rows, w.cols, Epilogue::plain));
  const Parts ws = split_workspace(static_cast<std::size_t>(nc) * w.cols, 0, static_cast<std::size_t>(mc_cap) * nc);
  for (int m0 = 0; m0 < x.rows; m0 += mc_cap) {
    const int mc = std::min(mc_cap, x.rows - m0);
    const Coded xs = slice_m(x, m0, mc);
    for (int n0 = 0; n0 < w.rows; n0 += nc) {
      const int n = std::min(nc, w.rows - n0);
      launch_decode(w, n0, n, ws.codes, stream);
      const Weight w8 = int8_view(ws.codes, w.scale + n0, w.bias ? w.bias + n0 : nullptr, n, w.cols);
      int8::multiply(xs, w8, ws.ytmp, stream);
      launch_scatter(ws.ytmp, y + static_cast<std::size_t>(m0) * w.rows, mc, n, w.rows, n0, stream);
    }
  }
}

void multiply_swiglu_chunked(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  check_packed(x, w, "int8_cb4 multiply_swiglu");
  if (w.rows % 2 != 0) throw std::invalid_argument("int8_cb4 multiply_swiglu: weight rows must be even");
  if (x.rows == 0) return;
  const int half = w.rows / 2;
  const int hc = chunk_of(half);
  if (hc <= 0 || (hc * 2) % 256 != 0)
    throw std::invalid_argument("int8_cb4 multiply_swiglu: hidden width must be a multiple of 128");
  ensure_workspace(stream, scratch_bytes(w.rows, w.cols, Epilogue::swiglu));
  const Parts ws = split_workspace(static_cast<std::size_t>(hc) * 2 * w.cols, static_cast<std::size_t>(hc) * 2,
                                   static_cast<std::size_t>(k_m_chunk) * hc);
  for (int m0 = 0; m0 < x.rows; m0 += k_m_chunk) {
    const int mc = std::min(k_m_chunk, x.rows - m0);
    const Coded xs = slice_m(x, m0, mc);
    for (int c0 = 0; c0 < half; c0 += hc) {
      const int c = std::min(hc, half - c0);
      if ((c * 2) % 256 != 0)
        throw std::invalid_argument("int8_cb4 multiply_swiglu: chunk is not a multiple of 128");
      launch_decode(w, c0, c, ws.codes, stream);
      launch_decode(w, half + c0, c, ws.codes + static_cast<std::size_t>(c) * w.cols, stream);
      const int has_bias = w.bias ? 1 : 0;
      const int blocks = std::max(1, tela::div_up(c, 256));
      pack_pair_kernel<<<blocks, 256, 0, stream>>>(w.scale + c0, w.scale + half + c0, ws.scales,
                                                   has_bias ? w.bias + c0 : nullptr, has_bias ? w.bias + half + c0 : nullptr,
                                                   ws.bias, c, has_bias);
      CUDA_CHECK(cudaGetLastError());
      const Weight w8 = int8_view(ws.codes, ws.scales, has_bias ? ws.bias : nullptr, c * 2, w.cols);
      int8::multiply_swiglu(xs, w8, ws.ytmp, stream);
      launch_scatter(ws.ytmp, y + static_cast<std::size_t>(m0) * half, mc, c, half, c0, stream);
    }
  }
}

void reserve_workspace(std::size_t bytes) { ensure_workspace(nullptr, bytes); }

void release_workspace() noexcept {
  if (g_blob.ptr) cudaFree(g_blob.ptr);
  g_blob.ptr = nullptr;
  g_blob.bytes = 0;
}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  multiply_chunked(x, w, y, stream);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  check_packed(x, w, "int8_cb4 multiply_gate");
  if (x.rows == 0) return;
  ensure_workspace(stream, scratch_bytes(w.rows, w.cols, Epilogue::gate));
  const Parts ws = split_workspace(static_cast<std::size_t>(w.rows) * w.cols, 0, 0);
  launch_decode(w, 0, w.rows, ws.codes, stream);
  const Weight w8 = int8_view(ws.codes, w.scale, w.bias, w.rows, w.cols);
  int8::multiply_gate(x, w8, gate, stream);
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  multiply_swiglu_chunked(x, w, y, stream);
}

}
