#include "models/h3/kernels/tae.cuh"

#include "core/check.h"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::tae::kernels {
namespace {

constexpr int k_threads = 256;

inline int grid_for(std::size_t n) { return int((n + k_threads - 1) / k_threads); }

inline int pow2_shift(int n) noexcept {
  const unsigned u = static_cast<unsigned>(n);
  return (n > 0 && std::has_single_bit(u)) ? std::countr_zero(u) : -1;
}

__device__ __forceinline__ uint4 relu_uint4(uint4 v) {
  const __half2 zero = __float2half2_rn(0.f);
  __half2* h2 = reinterpret_cast<__half2*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) h2[i] = __hmax2(h2[i], zero);
  return v;
}

__global__ __launch_bounds__(k_threads) void clamp_pad_latent_kernel(const float* __restrict__ denoised, int video_t,
                                                                     int t_begin, int h, int w,
                                                                     uint4* __restrict__ dst) {
  const int hp = h + 2, wp = w + 2;
  const int ox = int(blockIdx.x * blockDim.x + threadIdx.x);
  const int oy = int(blockIdx.y * blockDim.y + threadIdx.y);
  const int b = int(blockIdx.z);
  if (ox >= wp || oy >= hp) return;
  const std::size_t px = (std::size_t(b) * hp + oy) * wp + ox;
  uint4* out = dst + px * 3;
  if (ox == 0 || ox == wp - 1 || oy == 0 || oy == hp - 1) {
    const uint4 zero{0u, 0u, 0u, 0u};
    out[0] = zero, out[1] = zero, out[2] = zero;
    return;
  }
  const int ix = ox - 1, iy = oy - 1, t = t_begin + b;
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t base = std::size_t(t) * hw + std::size_t(iy) * w + ix;
  const std::size_t c_stride = std::size_t(video_t) * hw;
  auto pack_pair = [&](int c0) -> unsigned {
    const float v0 = denoised[std::size_t(c0) * c_stride + base];
    const float v1 = denoised[std::size_t(c0 + 1) * c_stride + base];
    const __half2 h2 = __halves2half2(__float2half(tanhf(v0 / 3.f) * 3.f), __float2half(tanhf(v1 / 3.f) * 3.f));
    return *reinterpret_cast<const unsigned*>(&h2);
  };
  out[0] = make_uint4(pack_pair(0), pack_pair(2), pack_pair(4), pack_pair(6));
  out[1] = make_uint4(pack_pair(8), pack_pair(10), pack_pair(12), pack_pair(14));
  out[2] = make_uint4(pack_pair(16), pack_pair(18), pack_pair(20), pack_pair(22));
}

__global__ __launch_bounds__(k_threads) void pad_concat_mem_kernel(const uint4* __restrict__ x,
                                                                   const uint4* __restrict__ past_carry, int h, int w,
                                                                   int c_vec, int c2_shift, uint4* __restrict__ dst) {
  const int hp = h + 2, wp = w + 2, c2_vec = c_vec * 2;
  const unsigned lin = blockIdx.x * k_threads + threadIdx.x;
  if (lin >= unsigned(wp) * unsigned(c2_vec)) return;
  const int oy = int(blockIdx.y), b = int(blockIdx.z);
  const int ox = c2_shift >= 0 ? int(lin >> c2_shift) : int(lin / unsigned(c2_vec));
  const int v = c2_shift >= 0 ? int(lin & ((1u << c2_shift) - 1u)) : int(lin % unsigned(c2_vec));
  const std::size_t idx = (std::size_t(b) * hp + oy) * (std::size_t(wp) * c2_vec) + lin;
  if (ox == 0 || ox == wp - 1 || oy == 0 || oy == hp - 1) {
    dst[idx] = uint4{0u, 0u, 0u, 0u};
    return;
  }
  const std::size_t hw_px = std::size_t(oy - 1) * w + (ox - 1);
  const std::size_t frame_vecs = std::size_t(h) * w * c_vec;
  if (v < c_vec) {
    dst[idx] = x[std::size_t(b) * frame_vecs + hw_px * c_vec + v];
  } else {
    const int v2 = v - c_vec;
    if (b > 0) dst[idx] = x[std::size_t(b - 1) * frame_vecs + hw_px * c_vec + v2];
    else if (past_carry) dst[idx] = past_carry[hw_px * c_vec + v2];
    else dst[idx] = uint4{0u, 0u, 0u, 0u};
  }
}

template <bool ApplyRelu>
__global__ __launch_bounds__(k_threads) void pad_nhwc_kernel(const uint4* __restrict__ x, int h, int w, int c_vec,
                                                             int c_shift, uint4* __restrict__ dst) {
  const int hp = h + 2, wp = w + 2;
  const unsigned lin = blockIdx.x * k_threads + threadIdx.x;
  if (lin >= unsigned(wp) * unsigned(c_vec)) return;
  const int oy = int(blockIdx.y), b = int(blockIdx.z);
  const int ox = c_shift >= 0 ? int(lin >> c_shift) : int(lin / unsigned(c_vec));
  const int v = c_shift >= 0 ? int(lin & ((1u << c_shift) - 1u)) : int(lin % unsigned(c_vec));
  const std::size_t idx = (std::size_t(b) * hp + oy) * (std::size_t(wp) * c_vec) + lin;
  if (ox == 0 || ox == wp - 1 || oy == 0 || oy == hp - 1) {
    dst[idx] = uint4{0u, 0u, 0u, 0u};
    return;
  }
  const uint4 val = x[((std::size_t(b) * h + (oy - 1)) * w + (ox - 1)) * c_vec + v];
  if constexpr (ApplyRelu) dst[idx] = relu_uint4(val);
  else dst[idx] = val;
}

__global__ __launch_bounds__(k_threads) void relu_inplace_kernel(uint4* __restrict__ x, std::size_t vecs) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= vecs) return;
  x[idx] = relu_uint4(x[idx]);
}

__global__ __launch_bounds__(k_threads) void upsample2x_pad_tgrow_kernel(const uint4* __restrict__ x, int h, int w,
                                                                         int c_vec, int c_shift, int t_stride,
                                                                         uint4* __restrict__ dst) {
  const int hp = h * 2 + 2, wp = w * 2 + 2;
  const unsigned lin = blockIdx.x * k_threads + threadIdx.x;
  if (lin >= unsigned(wp) * unsigned(c_vec)) return;
  const int oy = int(blockIdx.y), ob = int(blockIdx.z);
  const int ox = c_shift >= 0 ? int(lin >> c_shift) : int(lin / unsigned(c_vec));
  const int v = c_shift >= 0 ? int(lin & ((1u << c_shift) - 1u)) : int(lin % unsigned(c_vec));
  const std::size_t idx = (std::size_t(ob) * hp + oy) * (std::size_t(wp) * c_vec) + lin;
  if (ox == 0 || ox == wp - 1 || oy == 0 || oy == hp - 1) {
    dst[idx] = uint4{0u, 0u, 0u, 0u};
    return;
  }
  const int ib = t_stride == 2 ? (ob >> 1) : ob;
  const int sub = t_stride == 2 ? (ob & 1) : 0;
  const int iy = (oy - 1) >> 1, ix = (ox - 1) >> 1;
  const int src_c_vec = c_vec * t_stride;
  dst[idx] = x[((std::size_t(ib) * h + iy) * w + ix) * src_c_vec + sub * c_vec + v];
}

__global__ __launch_bounds__(k_threads) void upsample2x_pad_gather_kernel(const uint4* __restrict__ x,
                                                                          const int* __restrict__ raw_indices, int h,
                                                                          int w, int c_vec, int c_shift, int t_stride,
                                                                          uint4* __restrict__ dst) {
  const int hp = h * 2 + 2, wp = w * 2 + 2;
  const unsigned lin = blockIdx.x * k_threads + threadIdx.x;
  if (lin >= unsigned(wp) * unsigned(c_vec)) return;
  const int oy = int(blockIdx.y), k = int(blockIdx.z);
  const int ox = c_shift >= 0 ? int(lin >> c_shift) : int(lin / unsigned(c_vec));
  const int v = c_shift >= 0 ? int(lin & ((1u << c_shift) - 1u)) : int(lin % unsigned(c_vec));
  const std::size_t idx = (std::size_t(k) * hp + oy) * (std::size_t(wp) * c_vec) + lin;
  if (ox == 0 || ox == wp - 1 || oy == 0 || oy == hp - 1) {
    dst[idx] = uint4{0u, 0u, 0u, 0u};
    return;
  }
  const int raw = raw_indices[k];
  const int ib = t_stride == 2 ? (raw >> 1) : raw;
  const int sub = t_stride == 2 ? (raw & 1) : 0;
  const int iy = (oy - 1) >> 1, ix = (ox - 1) >> 1;
  const int src_c_vec = c_vec * t_stride;
  dst[idx] = x[((std::size_t(ib) * h + iy) * w + ix) * src_c_vec + sub * c_vec + v];
}

__device__ __forceinline__ std::uint8_t clamp_u8(__half h) {
  const float v = fminf(1.f, fmaxf(0.f, __half2float(h)));
  return static_cast<std::uint8_t>(v * 255.f + 0.5f);
}

__global__ __launch_bounds__(k_threads) void pixel_shuffle2x_rgb24_kernel(const uint4* __restrict__ x, int h, int w,
                                                                          std::uint8_t* __restrict__ rgb) {
  __shared__ alignas(16) std::uint8_t s_row0[k_threads * 6];
  __shared__ alignas(16) std::uint8_t s_row1[k_threads * 6];
  const int bx = int(blockIdx.x) * k_threads;
  const int iy = int(blockIdx.y), b = int(blockIdx.z);
  const int tid = int(threadIdx.x);
  const int rem = w - bx;
  const int tile_w = rem < k_threads ? rem : k_threads;
  if (tid < tile_w) {
    const std::size_t cell = (std::size_t(b) * h + iy) * w + (bx + tid);
    uint4 packed[2] = {x[cell * 2], x[cell * 2 + 1]};
    const __half* ch = reinterpret_cast<const __half*>(packed);
    std::uint8_t* r0 = s_row0 + tid * 6;
    std::uint8_t* r1 = s_row1 + tid * 6;
    r0[0] = clamp_u8(ch[0]), r0[1] = clamp_u8(ch[4]), r0[2] = clamp_u8(ch[8]);
    r0[3] = clamp_u8(ch[1]), r0[4] = clamp_u8(ch[5]), r0[5] = clamp_u8(ch[9]);
    r1[0] = clamp_u8(ch[2]), r1[1] = clamp_u8(ch[6]), r1[2] = clamp_u8(ch[10]);
    r1[3] = clamp_u8(ch[3]), r1[4] = clamp_u8(ch[7]), r1[5] = clamp_u8(ch[11]);
  }
  __syncthreads();
  const int oh = h * 2, ow = w * 2;
  const std::size_t tile_bytes = std::size_t(tile_w) * 6;
  std::uint8_t* frame_rgb = rgb + std::size_t(b) * oh * ow * 3;
  std::uint8_t* g_row0 = frame_rgb + (std::size_t(iy * 2) * ow + std::size_t(bx) * 2) * 3;
  std::uint8_t* g_row1 = frame_rgb + (std::size_t(iy * 2 + 1) * ow + std::size_t(bx) * 2) * 3;
  const std::uintptr_t align_bits =
      tile_bytes | reinterpret_cast<std::uintptr_t>(g_row0) | reinterpret_cast<std::uintptr_t>(g_row1);
  if ((align_bits & 15u) == 0) {
    const int vecs = int(tile_bytes >> 4);
    if (tid < vecs) {
      reinterpret_cast<uint4*>(g_row0)[tid] = reinterpret_cast<const uint4*>(s_row0)[tid];
      reinterpret_cast<uint4*>(g_row1)[tid] = reinterpret_cast<const uint4*>(s_row1)[tid];
    }
  } else {
    for (std::size_t i = std::size_t(tid); i < tile_bytes; i += k_threads) {
      g_row0[i] = s_row0[i];
      g_row1[i] = s_row1[i];
    }
  }
}

}

void clamp_pad_latent(const float* denoised, int video_t, int t_begin, int batch_t, int h, int w, __half* dst_padded,
                      cudaStream_t stream) {
  TELA_CHECK(denoised && dst_padded && video_t > 0 && t_begin >= 0 && batch_t > 0 && t_begin + batch_t <= video_t &&
                 h > 0 && w > 0 && batch_t <= 65535,
             "tae::clamp_pad_latent: invalid arguments");
  const dim3 block(32, 8, 1);
  const dim3 grid(unsigned((w + 2 + 31) / 32), unsigned((h + 2 + 7) / 8), unsigned(batch_t));
  clamp_pad_latent_kernel<<<grid, block, 0, stream>>>(denoised, video_t, t_begin, h, w,
                                                      reinterpret_cast<uint4*>(dst_padded));
  CUDA_CHECK(cudaGetLastError());
}

void pad_concat_mem(const __half* x, const __half* past_carry, int batch_t, int h, int w, int c, __half* dst_padded,
                    cudaStream_t stream) {
  TELA_CHECK(x && dst_padded && batch_t > 0 && h > 0 && w > 0 && c > 0 && (c % 8) == 0 && h + 2 <= 65535 &&
                 batch_t <= 65535,
             "tae::pad_concat_mem: invalid arguments");
  const int c_vec = c / 8, c2_vec = c_vec * 2;
  const dim3 grid(unsigned(grid_for(std::size_t(w + 2) * c2_vec)), unsigned(h + 2), unsigned(batch_t));
  pad_concat_mem_kernel<<<grid, k_threads, 0, stream>>>(reinterpret_cast<const uint4*>(x),
                                                        reinterpret_cast<const uint4*>(past_carry), h, w, c_vec,
                                                        pow2_shift(c2_vec), reinterpret_cast<uint4*>(dst_padded));
  CUDA_CHECK(cudaGetLastError());
}

void pad_nhwc(const __half* x, int batch_t, int h, int w, int c, bool apply_relu, __half* dst_padded,
              cudaStream_t stream) {
  TELA_CHECK(x && dst_padded && batch_t > 0 && h > 0 && w > 0 && c > 0 && (c % 8) == 0 && h + 2 <= 65535 &&
                 batch_t <= 65535,
             "tae::pad_nhwc: invalid arguments");
  const int c_vec = c / 8, c_shift = pow2_shift(c_vec);
  const dim3 grid(unsigned(grid_for(std::size_t(w + 2) * c_vec)), unsigned(h + 2), unsigned(batch_t));
  if (apply_relu)
    pad_nhwc_kernel<true><<<grid, k_threads, 0, stream>>>(reinterpret_cast<const uint4*>(x), h, w, c_vec, c_shift,
                                                          reinterpret_cast<uint4*>(dst_padded));
  else
    pad_nhwc_kernel<false><<<grid, k_threads, 0, stream>>>(reinterpret_cast<const uint4*>(x), h, w, c_vec, c_shift,
                                                           reinterpret_cast<uint4*>(dst_padded));
  CUDA_CHECK(cudaGetLastError());
}

void relu_inplace(__half* x, std::size_t elems, cudaStream_t stream) {
  TELA_CHECK(x && (elems % 8) == 0, "tae::relu_inplace: invalid pointer or alignment");
  if (elems == 0) return;
  const std::size_t vecs = elems / 8;
  relu_inplace_kernel<<<grid_for(vecs), k_threads, 0, stream>>>(reinterpret_cast<uint4*>(x), vecs);
  CUDA_CHECK(cudaGetLastError());
}

void upsample2x_pad_tgrow(const __half* x, int batch_t, int h, int w, int c, int t_stride, __half* dst_padded,
                          cudaStream_t stream) {
  const int out_t = batch_t * t_stride;
  TELA_CHECK(x && dst_padded && batch_t > 0 && h > 0 && w > 0 && c > 0 && (c % 8) == 0 &&
                 (t_stride == 1 || t_stride == 2) && h * 2 + 2 <= 65535 && out_t <= 65535,
             "tae::upsample2x_pad_tgrow: invalid arguments");
  const int c_vec = c / 8, c_shift = pow2_shift(c_vec);
  const dim3 grid(unsigned(grid_for(std::size_t(w * 2 + 2) * c_vec)), unsigned(h * 2 + 2), unsigned(out_t));
  upsample2x_pad_tgrow_kernel<<<grid, k_threads, 0, stream>>>(reinterpret_cast<const uint4*>(x), h, w, c_vec, c_shift,
                                                              t_stride, reinterpret_cast<uint4*>(dst_padded));
  CUDA_CHECK(cudaGetLastError());
}

void upsample2x_pad_gather(const __half* x, const int* raw_indices, int n_keep, int h, int w, int c, int t_stride,
                           __half* dst_padded, cudaStream_t stream) {
  TELA_CHECK(x && raw_indices && dst_padded && n_keep > 0 && h > 0 && w > 0 && c > 0 && (c % 8) == 0 &&
                 (t_stride == 1 || t_stride == 2) && h * 2 + 2 <= 65535 && n_keep <= 65535,
             "tae::upsample2x_pad_gather: invalid arguments");
  const int c_vec = c / 8, c_shift = pow2_shift(c_vec);
  const dim3 grid(unsigned(grid_for(std::size_t(w * 2 + 2) * c_vec)), unsigned(h * 2 + 2), unsigned(n_keep));
  upsample2x_pad_gather_kernel<<<grid, k_threads, 0, stream>>>(reinterpret_cast<const uint4*>(x), raw_indices, h, w,
                                                               c_vec, c_shift, t_stride,
                                                               reinterpret_cast<uint4*>(dst_padded));
  CUDA_CHECK(cudaGetLastError());
}

void pixel_shuffle2x_rgb24(const __half* x_padded16, int batch_t, int h, int w, std::uint8_t* rgb_out,
                           cudaStream_t stream) {
  TELA_CHECK(x_padded16 && rgb_out && batch_t > 0 && h > 0 && w > 0 && h <= 65535 && batch_t <= 65535,
             "tae::pixel_shuffle2x_rgb24: invalid arguments");
  const dim3 grid{static_cast<unsigned>(grid_for(std::size_t(w))), static_cast<unsigned>(h),
                  static_cast<unsigned>(batch_t)};
  pixel_shuffle2x_rgb24_kernel<<<grid, k_threads, 0, stream>>>(reinterpret_cast<const uint4*>(x_padded16), h, w,
                                                               rgb_out);
  CUDA_CHECK(cudaGetLastError());
}

}
