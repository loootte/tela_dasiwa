#include "kernels/linear/asym_w4a8.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/asym_w4a8_common.cuh"
#include "kernels/linear/w4a8_signmag_common.cuh"

#include <algorithm>
#include <cuda_bf16.h>
#include <stdexcept>
#include <string>

namespace tela::linear::int8_cb4 {
namespace {

using namespace tela::kernels;

constexpr int k_tn = 128;
constexpr int k_bk = 128;
constexpr int k_nt = 256;
constexpr int k_wstride = 80;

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

struct GemmParams {
  const std::int8_t* q_a;
  const float* row_scale;
  const std::uint8_t* packed;
  const std::uint8_t* group_scale;
  const float* channel_scale;
  const std::int8_t* lut;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  int m;
  int n;
  int k;
};

template <int k_tm>
__global__ void __launch_bounds__(k_nt, 2) cb4_gemm_kernel(const GemmParams g) {
  constexpr int k_mt = k_tm / 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 2;
  const int c = lane & 3;

  const int m0 = static_cast<int>(blockIdx.y) * k_tm;
  const int n0 = static_cast<int>(blockIdx.x) * k_tn;
  if (m0 >= g.m || n0 >= g.n) return;

  __shared__ __align__(16) std::int8_t lut[256 * 16];
  __shared__ __align__(128) std::uint8_t a_smem[2][k_tm * k_bk];
  __shared__ __align__(128) std::uint8_t w_smem[2][k_tn * k_wstride];

  *reinterpret_cast<uint4*>(lut + tid * 16) =
      *reinterpret_cast<const uint4*>(g.lut + static_cast<std::size_t>(tid) * 16);

  const int n_ks = g.k / k_bk;
  const int code_row_bytes = g.k >> 1;
  const int gs_row_bytes = g.k >> 4;
  const std::uint32_t a_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
  const int a_ch = tid & 7;
  const int a_r0 = tid >> 3;
  const int w_r0 = tid >> 2;
  const int w_ch = tid & 3;

  auto load_stage = [&](int stage, int ks) {
    const std::uint32_t a_base = smem_addr(a_smem[stage]);
    std::uint8_t* w_slot = w_smem[stage];
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
      const int r = a_r0 + 32 * i;
      const int gr = m0 + r;
      const int safe_r = gr < g.m ? gr : (g.m - 1);
      const std::uint32_t dst = a_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, a_ch));
      cp_async16(dst, g.q_a + static_cast<std::size_t>(safe_r) * g.k + ks * k_bk + a_ch * 16, gr < g.m ? 16 : 0);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = w_r0 + 64 * i;
      const int gn = n0 + r;
      const int safe_n = gn < g.n ? gn : (g.n - 1);
      cp_async16(w_slot + r * k_wstride + w_ch * 16,
                 g.packed + static_cast<std::size_t>(safe_n) * code_row_bytes + ks * 64 + w_ch * 16,
                 gn < g.n ? 16 : 0);
    }
    if (tid < k_tn) {
      std::uint8_t* gs_dst = w_slot + tid * k_wstride + 64;
      if (n0 + tid < g.n) {
        cp_async8(gs_dst, g.group_scale + static_cast<std::size_t>(n0 + tid) * gs_row_bytes + ks * 8);
      } else {
        *reinterpret_cast<uint2*>(gs_dst) = make_uint2(0u, 0u);
      }
    }
  };

  std::int32_t iacc[k_mt][2][4];
#pragma unroll
  for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) iacc[mt][nt][0] = iacc[mt][nt][1] = iacc[mt][nt][2] = iacc[mt][nt][3] = 0;
  }

  load_stage(0, 0);
  cp_async_commit();

#pragma unroll 1
  for (int ks = 0; ks < n_ks; ++ks) {
    const int cur = ks & 1;
    if (ks + 1 < n_ks) {
      load_stage(cur ^ 1, ks + 1);
      cp_async_commit();
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const std::uint32_t a_stage = smem_addr(a_smem[cur]);
    const std::uint8_t* w_stage = w_smem[cur];
    const std::uint8_t* wr0 = w_stage + (warp * 16 + grp) * k_wstride;
    const std::uint8_t* wr1 = w_stage + (warp * 16 + 8 + grp) * k_wstride;

#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int base = ((kk & 1) * 32) + c * 4;
      const int hi = kk >= 2 ? 64 : 0;
      const std::uint32_t b00 = lut_k4(wr0, lut, base + hi);
      const std::uint32_t b01 = lut_k4(wr0, lut, base + 16 + hi);
      const std::uint32_t b10 = lut_k4(wr1, lut, base + hi);
      const std::uint32_t b11 = lut_k4(wr1, lut, base + 16 + hi);
      const std::uint32_t a_kk = a_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
        std::uint32_t a_frag[4];
        ldmatrix_x4(a_frag, a_kk + static_cast<std::uint32_t>(mt * 16 * k_bk));
        mma_m16n8k32_s8(iacc[mt][0], a_frag, b00, b01);
        mma_m16n8k32_s8(iacc[mt][1], a_frag, b10, b11);
      }
    }
    if (ks + 1 < n_ks) __syncthreads();
  }

  float cs[2][2];
  float bcs[2][2];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
    cs[nt][0] = col0 < g.n ? __ldg(g.channel_scale + col0) : 0.f;
    cs[nt][1] = col0 + 1 < g.n ? __ldg(g.channel_scale + col0 + 1) : 0.f;
    if (g.bias) {
      bcs[nt][0] = col0 < g.n ? __bfloat162float(__ldg(g.bias + col0)) : 0.f;
      bcs[nt][1] = col0 + 1 < g.n ? __bfloat162float(__ldg(g.bias + col0 + 1)) : 0.f;
    } else {
      bcs[nt][0] = bcs[nt][1] = 0.f;
    }
  }

  const bool u32_ok = ((g.n & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.y) & 3u) == 0u);
#pragma unroll
  for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = m0 + mt * 16 + grp + half * 8;
      if (row >= g.m) continue;
      const float rs = __ldg(g.row_scale + row);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
        if (col0 >= g.n) continue;
        float acc0 = 0.f, acc1 = 0.f;
        const float2 v = w4a8_signmag::dequant_pair<false>(iacc[mt][nt][2 * half], iacc[mt][nt][2 * half + 1], rs,
                                                           cs[nt][0], cs[nt][1], acc0, acc1);
        const float y0 = v.x + bcs[nt][0];
        const float y1 = v.y + bcs[nt][1];
        w4a8_signmag::store_bf16_pair(g.y + static_cast<std::size_t>(row) * g.n + col0, col0, g.n, y0, y1, u32_ok);
      }
    }
  }
}

bool fused_ok(const Weight& w) {
  return runtime() == Runtime::fused && device_cc() >= 80 && w.cols > 0 && (w.cols % 128) == 0 && w.codes &&
         w.block_scale && w.scale && w.codebook_lut;
}

void multiply_fused(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  check_packed(x, w, "int8_cb4 fused multiply");
  if (x.rows == 0) return;
  if (!x.codes || !x.scale) throw std::invalid_argument("int8_cb4 fused multiply: null activation");
  const GemmParams g{static_cast<const std::int8_t*>(x.codes),
                     x.scale,
                     static_cast<const std::uint8_t*>(w.codes),
                     w.block_scale,
                     w.scale,
                     w.codebook_lut,
                     w.bias,
                     y,
                     x.rows,
                     w.rows,
                     w.cols};
  const unsigned grid_x = static_cast<unsigned>(tela::div_up(g.n, k_tn));
  const int tm = g.m <= 32 ? 32 : 64;
  const unsigned grid_y = static_cast<unsigned>(tela::div_up(g.m, tm));
  if (grid_y > 65535u) throw std::invalid_argument("int8_cb4 fused multiply: M tile grid exceeds 65535");
  const dim3 grid(grid_x, grid_y);
  if (tm == 32) cb4_gemm_kernel<32><<<grid, k_nt, 0, stream>>>(g);
  else cb4_gemm_kernel<64><<<grid, k_nt, 0, stream>>>(g);
  CUDA_CHECK(cudaGetLastError());
}

void note_fused_fallback() {
  static bool once = false;
  if (once) return;
  once = true;
  log("dit", "asym_w4a8 fused GEMM fell back to chunked INT8 (phase 2a) for a layer that is not sm_80+ or K%128");
}

}

void reserve_workspace(std::size_t bytes) { ensure_workspace(nullptr, bytes); }

void release_workspace() noexcept {
  if (g_blob.ptr) cudaFree(g_blob.ptr);
  g_blob.ptr = nullptr;
  g_blob.bytes = 0;
}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (fused_ok(w)) return multiply_fused(x, w, y, stream);
  if (runtime() == Runtime::fused) note_fused_fallback();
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
