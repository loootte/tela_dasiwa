#include "models/common/spectral_kernels.h"

#include "core/check.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace tela::spectral::kernels {
namespace {

constexpr int k_block = 512;
static_assert(k_block >= k_max_spectral_dim, "one thread per line element");

struct LineGeometry {
  int n;
  int in_step;
  int in_line;
  std::size_t in_slice;
  int out_step;
  int out_line;
  std::size_t out_slice;
};

struct DctLayout {
  float* width_forward;
  float* width_inverse;
  float* height_forward;
  float* height_inverse;
  float* plane_a;
  float* plane_b;
};

struct RingLayout {
  float* width_cos;
  float* width_sin;
  float* height_cos;
  float* height_sin;
  float* planes[4];
};

void require(bool is_ok, const char* message) {
  if (!is_ok) throw std::runtime_error(std::string("spectral: ") + message);
}

void require_slices(int slices) { require(slices > 0 && slices <= k_max_spectral_slices, "slices out of range"); }

void require_dims(int h, int w) {
  require(h >= 2 && h <= k_max_spectral_dim && w >= 2 && w <= k_max_spectral_dim, "plane size out of range");
}

bool disjoint(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) noexcept {
  if (a_bytes == 0 || b_bytes == 0) return true;
  const auto a0 = reinterpret_cast<std::uintptr_t>(a), b0 = reinterpret_cast<std::uintptr_t>(b);
  return a0 + a_bytes <= b0 || b0 + b_bytes <= a0;
}

struct Region {
  const void* ptr;
  std::size_t bytes;
};

bool all_disjoint(std::initializer_list<Region> regions) noexcept {
  for (auto a = regions.begin(); a != regions.end(); ++a)
    for (auto b = a + 1; b != regions.end(); ++b)
      if (!disjoint(a->ptr, a->bytes, b->ptr, b->bytes)) return false;
  return true;
}

std::size_t squared(int n) noexcept { return std::size_t(n) * std::size_t(n); }

std::size_t plane_floats(int slices, int h, int w) noexcept { return std::size_t(slices) * h * w; }

std::size_t dct_floats(int slices, int full_h, int full_w) noexcept {
  return 2 * (squared(full_h) + squared(full_w)) + 2 * plane_floats(slices, full_h, full_w);
}

std::size_t ring_floats(int slices, int h, int w) noexcept {
  return 2 * std::size_t(h + w) + 4 * plane_floats(slices, h, w);
}

DctLayout dct_layout(void* scratch, int slices, int full_h, int full_w) noexcept {
  float* cursor = static_cast<float*>(scratch);
  DctLayout layout{};
  layout.width_forward = cursor;
  layout.width_inverse = layout.width_forward + squared(full_w);
  layout.height_forward = layout.width_inverse + squared(full_w);
  layout.height_inverse = layout.height_forward + squared(full_h);
  layout.plane_a = layout.height_inverse + squared(full_h);
  layout.plane_b = layout.plane_a + plane_floats(slices, full_h, full_w);
  return layout;
}

RingLayout ring_layout(void* scratch, int slices, int h, int w) noexcept {
  RingLayout layout{};
  layout.width_cos = static_cast<float*>(scratch);
  layout.width_sin = layout.width_cos + w;
  layout.height_cos = layout.width_sin + w;
  layout.height_sin = layout.height_cos + h;
  float* plane = layout.height_sin + h;
  for (float*& slot : layout.planes) {
    slot = plane;
    plane += plane_floats(slices, h, w);
  }
  return layout;
}

__global__ void build_basis_kernel(float* __restrict__ basis, int n, bool inverse) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * n) return;
  const int row = i / n, col = i % n;
  const int freq = inverse ? row : col;
  const int pos = inverse ? col : row;
  const long long phase = (2ll * pos + 1) * freq % (4ll * n);
  const double alpha = freq == 0 ? sqrt(1.0 / n) : sqrt(2.0 / n);
  basis[i] = float(alpha * cospi(double(phase) / (2.0 * n)));
}

__global__ void build_twiddle_kernel(float* __restrict__ cos_out, float* __restrict__ sin_out, int n) {
  const int i = threadIdx.x;
  if (i >= n) return;
  cos_out[i] = float(cospi(2.0 * i / n));
  sin_out[i] = float(sinpi(2.0 * i / n));
}

__global__ void __launch_bounds__(k_block)
    line_pass_kernel(const float* __restrict__ src, float* __restrict__ dst, const float* __restrict__ basis,
                     const LineGeometry g) {
  __shared__ float line[k_max_spectral_dim];
  const int t = threadIdx.x;
  const float* in = src + std::size_t(blockIdx.y) * g.in_slice + std::size_t(blockIdx.x) * g.in_line;
  float* out = dst + std::size_t(blockIdx.y) * g.out_slice + std::size_t(blockIdx.x) * g.out_line;
  if (t < g.n) line[t] = in[std::size_t(t) * g.in_step];
  __syncthreads();
  if (t >= g.n) return;
  float acc = 0.f;
  for (int i = 0; i < g.n; ++i) acc = fmaf(basis[i * g.n + t], line[i], acc);
  out[std::size_t(t) * g.out_step] = acc;
}

__global__ void compose_kernel(const float* __restrict__ coef, const float* __restrict__ eps,
                               float* __restrict__ grid, int h_cur, int w_cur, int h_next, int w_next, int full_h,
                               int full_w, float scale_kappa, float scale_tilde, std::size_t total) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int x = int(i % w_next);
  const int y = int(i / w_next % h_next);
  const std::size_t s = i / (std::size_t(w_next) * h_next);
  if (y < h_cur && x < w_cur)
    grid[i] = scale_kappa * coef[(s * h_cur + y) * w_cur + x];
  else
    grid[i] = scale_tilde == 0.f ? 0.f : scale_tilde * eps[(s * full_h + y) * full_w + x];
}

__global__ void __launch_bounds__(k_block)
    ring_width_kernel(const float* __restrict__ x_t, const float* __restrict__ x0, const float* __restrict__ cos_w,
                      const float* __restrict__ sin_w, float* __restrict__ t_re, float* __restrict__ t_im,
                      float* __restrict__ z_re, float* __restrict__ z_im, int h, int w, double scale) {
  __shared__ float line_t[k_max_spectral_dim];
  __shared__ float line_z[k_max_spectral_dim];
  const int t = threadIdx.x;
  const std::size_t base = (std::size_t(blockIdx.y) * h + blockIdx.x) * w;
  if (t < w) {
    line_t[t] = x_t[base + t];
    line_z[t] = x0[base + t];
  }
  __syncthreads();
  if (t >= w) return;
  double tr = 0.0, ti = 0.0, zr = 0.0, zi = 0.0;
  for (int n = 0; n < w; ++n) {
    const int m = t * n % w;
    const double c = cos_w[m], s = sin_w[m];
    tr += line_t[n] * c;
    ti -= line_t[n] * s;
    zr += line_z[n] * c;
    zi -= line_z[n] * s;
  }
  t_re[base + t] = float(tr * scale);
  t_im[base + t] = float(ti * scale);
  z_re[base + t] = float(zr * scale);
  z_im[base + t] = float(zi * scale);
}

__global__ void __launch_bounds__(k_block)
    ring_height_kernel(const float* __restrict__ t_re, const float* __restrict__ t_im, const float* __restrict__ z_re,
                       const float* __restrict__ z_im, const float* __restrict__ cos_h,
                       const float* __restrict__ sin_h, double* __restrict__ ring_cross_re,
                       double* __restrict__ ring_x0_pow, int* __restrict__ ring_counts, int max_rings, int h, int w) {
  __shared__ float column[4][k_max_spectral_dim];
  __shared__ float twiddle_cos[k_max_spectral_dim];
  __shared__ float twiddle_sin[k_max_spectral_dim];
  __shared__ double ring_cross[k_max_spectral_rings];
  __shared__ double ring_pow[k_max_spectral_rings];
  __shared__ int ring_hits[k_max_spectral_rings];
  const int t = threadIdx.x;
  const int x = blockIdx.x;
  for (int r = t; r < k_max_spectral_rings; r += k_block) {
    ring_cross[r] = 0.0;
    ring_pow[r] = 0.0;
    ring_hits[r] = 0;
  }
  for (int y = t; y < h; y += k_block) {
    const std::size_t index = (std::size_t(blockIdx.y) * h + y) * w + x;
    column[0][y] = t_re[index];
    column[1][y] = t_im[index];
    column[2][y] = z_re[index];
    column[3][y] = z_im[index];
    twiddle_cos[y] = cos_h[y];
    twiddle_sin[y] = sin_h[y];
  }
  __syncthreads();
  if (t < h) {
    double tr = 0.0, ti = 0.0, zr = 0.0, zi = 0.0;
    for (int y = 0; y < h; ++y) {
      const int m = t * y % h;
      const double c = twiddle_cos[m], s = twiddle_sin[m];
      tr += column[0][y] * c + column[1][y] * s;
      ti += column[1][y] * c - column[0][y] * s;
      zr += column[2][y] * c + column[3][y] * s;
      zi += column[3][y] * c - column[2][y] * s;
    }
    const int fy = t < (h + 1) / 2 ? t : t - h;
    const int fx = x < (w + 1) / 2 ? x : x - w;
    const int ring = int(llrint(sqrt(double(fy * fy + fx * fx))));
    if (ring < max_rings) {
      atomicAdd(&ring_cross[ring], tr * zr + ti * zi);
      atomicAdd(&ring_pow[ring], zr * zr + zi * zi);
      atomicAdd(&ring_hits[ring], 1);
    }
  }
  __syncthreads();
  for (int r = t; r < max_rings; r += k_block) {
    if (ring_hits[r] == 0) continue;
    atomicAdd(&ring_cross_re[r], ring_cross[r]);
    atomicAdd(&ring_x0_pow[r], ring_pow[r]);
    if (blockIdx.y == 0) atomicAdd(&ring_counts[r], ring_hits[r]);
  }
}

void build_basis(float* basis, int n, bool inverse, cudaStream_t stream) {
  build_basis_kernel<<<int((squared(n) + k_block - 1) / k_block), k_block, 0, stream>>>(basis, n, inverse);
  CUDA_CHECK(cudaGetLastError());
}

void build_twiddle(float* cos_out, float* sin_out, int n, cudaStream_t stream) {
  build_twiddle_kernel<<<1, k_block, 0, stream>>>(cos_out, sin_out, n);
  CUDA_CHECK(cudaGetLastError());
}

void line_pass(const float* src, float* dst, const float* basis, const LineGeometry& geometry, int lines,
               int slices, cudaStream_t stream) {
  line_pass_kernel<<<dim3(lines, slices), k_block, 0, stream>>>(src, dst, basis, geometry);
  CUDA_CHECK(cudaGetLastError());
}

LineGeometry along_width(int n, int in_ld, std::size_t in_slice, int out_ld, std::size_t out_slice) noexcept {
  return {n, 1, in_ld, in_slice, 1, out_ld, out_slice};
}

LineGeometry along_height(int n, int in_ld, std::size_t in_slice, int out_ld, std::size_t out_slice) noexcept {
  return {n, in_ld, 1, in_slice, out_ld, 1, out_slice};
}

void forward_dct(const float* src, float* tmp, float* dst, const float* width_basis, const float* height_basis,
                 int slices, int h, int w, cudaStream_t stream) {
  const std::size_t slice = std::size_t(h) * w;
  line_pass(src, tmp, width_basis, along_width(w, w, slice, w, slice), h, slices, stream);
  line_pass(tmp, dst, height_basis, along_height(h, w, slice, w, slice), w, slices, stream);
}

void inverse_dct(const float* src, int src_ld, std::size_t src_slice, float* tmp, float* dst,
                 const float* width_basis, const float* height_basis, int slices, int h, int w,
                 cudaStream_t stream) {
  const std::size_t slice = std::size_t(h) * w;
  line_pass(src, tmp, width_basis, along_width(w, src_ld, src_slice, w, slice), h, slices, stream);
  line_pass(tmp, dst, height_basis, along_height(h, w, slice, w, slice), w, slices, stream);
}

}

std::size_t scratch_bytes(int slices, int full_h, int full_w) noexcept {
  return std::max(dct_floats(slices, full_h, full_w), ring_floats(slices, full_h, full_w)) * sizeof(float);
}

void init_coarse(const float* full_noise, float* eps_dct, float* coarse_out, void* scratch, int slices, int full_h,
                 int full_w, int h0, int w0, cudaStream_t stream) {
  require(full_noise && coarse_out && scratch, "init_coarse: null pointer");
  require_slices(slices);
  require_dims(full_h, full_w);
  require_dims(h0, w0);
  require(h0 <= full_h && w0 <= full_w, "init_coarse: crop larger than the full size");
  const std::size_t full_bytes = plane_floats(slices, full_h, full_w) * sizeof(float);
  const std::size_t coarse_bytes = plane_floats(slices, h0, w0) * sizeof(float);
  const std::size_t eps_bytes = eps_dct ? full_bytes : 0;
  require(all_disjoint({{full_noise, full_bytes}, {eps_dct, eps_bytes}, {coarse_out, coarse_bytes},
                        {scratch, scratch_bytes(slices, full_h, full_w)}}),
          "init_coarse: buffers overlap");
  const DctLayout layout = dct_layout(scratch, slices, full_h, full_w);
  build_basis(layout.width_forward, full_w, false, stream);
  build_basis(layout.height_forward, full_h, false, stream);
  build_basis(layout.width_inverse, w0, true, stream);
  build_basis(layout.height_inverse, h0, true, stream);
  float* spectrum = eps_dct ? eps_dct : layout.plane_b;
  forward_dct(full_noise, layout.plane_a, spectrum, layout.width_forward, layout.height_forward, slices, full_h,
              full_w, stream);
  inverse_dct(spectrum, full_w, std::size_t(full_h) * full_w, layout.plane_a, coarse_out, layout.width_inverse,
              layout.height_inverse, slices, h0, w0, stream);
}

void expand_and_align(const float* x_cur, const float* eps_dct, float* x_next, void* scratch, int slices,
                      int full_h, int full_w, int h_cur, int w_cur, int h_next, int w_next, float t_transition,
                      float scale_kappa, cudaStream_t stream) {
  require(x_cur && eps_dct && x_next && scratch, "expand_and_align: null pointer");
  require_slices(slices);
  require_dims(full_h, full_w);
  require_dims(h_cur, w_cur);
  require_dims(h_next, w_next);
  require(h_cur <= h_next && w_cur <= w_next && h_next <= full_h && w_next <= full_w,
          "expand_and_align: sizes must satisfy cur <= next <= full");
  const std::size_t cur_bytes = plane_floats(slices, h_cur, w_cur) * sizeof(float);
  const std::size_t next_bytes = plane_floats(slices, h_next, w_next) * sizeof(float);
  const std::size_t full_bytes = plane_floats(slices, full_h, full_w) * sizeof(float);
  require(all_disjoint({{x_next, next_bytes}, {x_cur, cur_bytes}, {eps_dct, full_bytes},
                        {scratch, scratch_bytes(slices, full_h, full_w)}}),
          "expand_and_align: x_next or the scratch overlaps an input");
  const DctLayout layout = dct_layout(scratch, slices, full_h, full_w);
  build_basis(layout.width_forward, w_cur, false, stream);
  build_basis(layout.height_forward, h_cur, false, stream);
  build_basis(layout.width_inverse, w_next, true, stream);
  build_basis(layout.height_inverse, h_next, true, stream);
  forward_dct(x_cur, layout.plane_a, layout.plane_b, layout.width_forward, layout.height_forward, slices, h_cur,
              w_cur, stream);
  const std::size_t total = plane_floats(slices, h_next, w_next);
  compose_kernel<<<int((total + k_block - 1) / k_block), k_block, 0, stream>>>(
      layout.plane_b, eps_dct, layout.plane_a, h_cur, w_cur, h_next, w_next, full_h, full_w, scale_kappa,
      t_transition * scale_kappa, total);
  CUDA_CHECK(cudaGetLastError());
  inverse_dct(layout.plane_a, w_next, std::size_t(h_next) * w_next, layout.plane_b, x_next, layout.width_inverse,
              layout.height_inverse, slices, h_next, w_next, stream);
}

void ring_stats(const float* x_t, const float* x0_hat, double* ring_cross_re, double* ring_x0_pow,
                int* ring_counts, int max_rings, void* scratch, int slices, int h, int w, cudaStream_t stream) {
  require(x_t && x0_hat && ring_cross_re && ring_x0_pow && ring_counts && scratch, "ring_stats: null pointer");
  require_slices(slices);
  require_dims(h, w);
  require(max_rings > 0 && max_rings <= k_max_spectral_rings, "ring_stats: max_rings out of range");
  const std::size_t ring_bytes = std::size_t(max_rings) * sizeof(double);
  require(all_disjoint({{x_t, plane_floats(slices, h, w) * sizeof(float)}, {x0_hat, plane_floats(slices, h, w) * sizeof(float)},
                        {scratch, ring_floats(slices, h, w) * sizeof(float)}, {ring_cross_re, ring_bytes},
                        {ring_x0_pow, ring_bytes}, {ring_counts, std::size_t(max_rings) * sizeof(int)}}),
          "ring_stats: inputs, outputs and scratch must not overlap");
  const RingLayout layout = ring_layout(scratch, slices, h, w);
  CUDA_CHECK(cudaMemsetAsync(ring_cross_re, 0, std::size_t(max_rings) * sizeof(double), stream));
  CUDA_CHECK(cudaMemsetAsync(ring_x0_pow, 0, std::size_t(max_rings) * sizeof(double), stream));
  CUDA_CHECK(cudaMemsetAsync(ring_counts, 0, std::size_t(max_rings) * sizeof(int), stream));
  build_twiddle(layout.width_cos, layout.width_sin, w, stream);
  build_twiddle(layout.height_cos, layout.height_sin, h, stream);
  const double scale = 1.0 / std::sqrt(double(h) * double(w));
  ring_width_kernel<<<dim3(h, slices), k_block, 0, stream>>>(x_t, x0_hat, layout.width_cos, layout.width_sin,
                                                             layout.planes[0], layout.planes[1], layout.planes[2],
                                                             layout.planes[3], h, w, scale);
  CUDA_CHECK(cudaGetLastError());
  ring_height_kernel<<<dim3(w, slices), k_block, 0, stream>>>(
      layout.planes[0], layout.planes[1], layout.planes[2], layout.planes[3], layout.height_cos, layout.height_sin,
      ring_cross_re, ring_x0_pow, ring_counts, max_rings, h, w);
  CUDA_CHECK(cudaGetLastError());
}

}
