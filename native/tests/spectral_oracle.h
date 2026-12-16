#pragma once

#include "models/common/spectral.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::spectral::oracle {

constexpr double k_pi = std::numbers::pi;

[[noreturn]] inline void throw_oracle(const std::string& message) { throw std::runtime_error("spectral oracle: " + message); }

inline void require_dims(bool pointers_ok, int slices, int h, int w) {
  if (!pointers_ok || slices <= 0 || h <= 0 || w <= 0) throw_oracle("invalid plane arguments");
}

inline std::vector<double> dct_basis(int n) {
  std::vector<double> basis(std::size_t(n) * n);
  for (int k = 0; k < n; ++k) {
    const double alpha = std::sqrt((k == 0 ? 1.0 : 2.0) / n);
    for (int i = 0; i < n; ++i) basis[std::size_t(k) * n + i] = alpha * std::cos(k_pi * (i + 0.5) * k / n);
  }
  return basis;
}

inline double coefficient(const std::vector<double>& basis, int n, int k, int i, bool inverse) {
  return inverse ? basis[std::size_t(i) * n + k] : basis[std::size_t(k) * n + i];
}

inline void transform_plane(std::vector<double>& plane, int h, int w, bool inverse) {
  const std::vector<double> basis_w = dct_basis(w), basis_h = dct_basis(h);
  std::vector<double> rows(plane.size());
  for (int y = 0; y < h; ++y)
    for (int k = 0; k < w; ++k) {
      double sum = 0.0;
      for (int i = 0; i < w; ++i) sum += coefficient(basis_w, w, k, i, inverse) * plane[std::size_t(y) * w + i];
      rows[std::size_t(y) * w + k] = sum;
    }
  for (int x = 0; x < w; ++x)
    for (int k = 0; k < h; ++k) {
      double sum = 0.0;
      for (int i = 0; i < h; ++i) sum += coefficient(basis_h, h, k, i, inverse) * rows[std::size_t(i) * w + x];
      plane[std::size_t(k) * w + x] = sum;
    }
}

inline std::vector<double> load_plane(const float* src, std::size_t count) { return std::vector<double>(src, src + count); }

inline void store_plane(const std::vector<double>& plane, float* dst) {
  for (std::size_t i = 0; i < plane.size(); ++i) dst[i] = float(plane[i]);
}

inline void dct_slices(const float* src, float* dst, int slices, int h, int w, bool inverse) {
  require_dims(src && dst, slices, h, w);
  const std::size_t count = std::size_t(h) * w;
  for (int s = 0; s < slices; ++s) {
    std::vector<double> plane = load_plane(src + s * count, count);
    transform_plane(plane, h, w, inverse);
    store_plane(plane, dst + s * count);
  }
}
inline std::vector<double> twiddle(int n, bool is_sin) {
  std::vector<double> table(n);
  for (int i = 0; i < n; ++i) table[i] = is_sin ? std::sin(2.0 * k_pi * i / n) : std::cos(2.0 * k_pi * i / n);
  return table;
}

struct Spectrum {
  std::vector<double> re;
  std::vector<double> im;
};

inline Spectrum dft_plane(const float* x, int h, int w) {
  const std::vector<double> cw = twiddle(w, false), sw = twiddle(w, true), ch = twiddle(h, false), sh = twiddle(h, true);
  Spectrum rows{std::vector<double>(std::size_t(h) * w), std::vector<double>(std::size_t(h) * w)};
  for (int y = 0; y < h; ++y)
    for (int k = 0; k < w; ++k) {
      double re = 0.0, im = 0.0;
      for (int n = 0; n < w; ++n) {
        const int idx = int((std::int64_t(k) * n) % w);
        re += x[std::size_t(y) * w + n] * cw[idx];
        im -= x[std::size_t(y) * w + n] * sw[idx];
      }
      rows.re[std::size_t(y) * w + k] = re;
      rows.im[std::size_t(y) * w + k] = im;
    }
  Spectrum out{std::vector<double>(rows.re.size()), std::vector<double>(rows.re.size())};
  const double scale = 1.0 / std::sqrt(double(h) * w);
  for (int xk = 0; xk < w; ++xk)
    for (int k = 0; k < h; ++k) {
      double re = 0.0, im = 0.0;
      for (int n = 0; n < h; ++n) {
        const int idx = int((std::int64_t(k) * n) % h);
        const double a = rows.re[std::size_t(n) * w + xk], b = rows.im[std::size_t(n) * w + xk];
        re += a * ch[idx] + b * sh[idx];
        im += b * ch[idx] - a * sh[idx];
      }
      out.re[std::size_t(k) * w + xk] = re * scale;
      out.im[std::size_t(k) * w + xk] = im * scale;
    }
  return out;
}

inline int ring_of(int y, int x, int h, int w) {
  const int fy = (y < (h + 1) / 2) ? y : y - h;
  const int fx = (x < (w + 1) / 2) ? x : x - w;
  return int(std::lround(std::hypot(double(fy), double(fx))));
}

inline void dct2d_ortho(const float* src, float* dst, int slices, int h, int w) {
  dct_slices(src, dst, slices, h, w, false);
}

inline void idct2d_ortho(const float* src, float* dst, int slices, int h, int w) {
  dct_slices(src, dst, slices, h, w, true);
}

inline void init_coarse(const float* full_noise, float* eps_dct_out, float* coarse_out, int slices, int full_h,
                     int full_w, int h0, int w0) {
  require_dims(full_noise && eps_dct_out && coarse_out, slices, full_h, full_w);
  if (h0 <= 0 || w0 <= 0 || h0 > full_h || w0 > full_w) throw_oracle("init_coarse: crop outside the full size");
  const std::size_t full_count = std::size_t(full_h) * full_w, coarse_count = std::size_t(h0) * w0;
  for (int s = 0; s < slices; ++s) {
    std::vector<double> plane = load_plane(full_noise + s * full_count, full_count);
    transform_plane(plane, full_h, full_w, false);
    store_plane(plane, eps_dct_out + s * full_count);
    std::vector<double> crop(coarse_count);
    for (int y = 0; y < h0; ++y)
      for (int x = 0; x < w0; ++x) crop[std::size_t(y) * w0 + x] = plane[std::size_t(y) * full_w + x];
    transform_plane(crop, h0, w0, true);
    store_plane(crop, coarse_out + s * coarse_count);
  }
}

inline void expand_and_align(const float* x_cur, const float* eps_dct, float* x_next, int slices, int full_h,
                          int full_w, int h_cur, int w_cur, int h_next, int w_next, float t_transition) {
  require_dims(x_cur && eps_dct && x_next, slices, full_h, full_w);
  if (h_cur <= 0 || w_cur <= 0 || h_next < h_cur || w_next < w_cur || h_next > full_h || w_next > full_w)
    throw_oracle("expand_and_align: sizes must satisfy 0 < cur <= next <= full");
  const double r = effective_ratio(h_cur, w_cur, h_next, w_next);
  const double scale_low = kappa(t_transition, r), scale_high = t_transition * scale_low;
  const std::size_t cur_count = std::size_t(h_cur) * w_cur, next_count = std::size_t(h_next) * w_next;
  const std::size_t full_count = std::size_t(full_h) * full_w;
  for (int s = 0; s < slices; ++s) {
    std::vector<double> low = load_plane(x_cur + s * cur_count, cur_count);
    transform_plane(low, h_cur, w_cur, false);
    const float* eps_slice = eps_dct + s * full_count;
    std::vector<double> grid(next_count);
    for (int y = 0; y < h_next; ++y)
      for (int x = 0; x < w_next; ++x) {
        const bool in_low = y < h_cur && x < w_cur;
        grid[std::size_t(y) * w_next + x] =
            in_low ? scale_low * low[std::size_t(y) * w_cur + x] : scale_high * eps_slice[std::size_t(y) * full_w + x];
      }
    transform_plane(grid, h_next, w_next, true);
    store_plane(grid, x_next + s * next_count);
  }
}

inline RingStats ring_stats(const float* x_t, const float* x0_hat, int slices, int h, int w) {
  require_dims(x_t && x0_hat, slices, h, w);
  int max_ring = 0;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) max_ring = std::max(max_ring, ring_of(y, x, h, w));
  RingStats stats{std::vector<double>(max_ring + 1), std::vector<double>(max_ring + 1), std::vector<int>(max_ring + 1)};
  const std::size_t count = std::size_t(h) * w;
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) ++stats.counts[ring_of(y, x, h, w)];
  for (int s = 0; s < slices; ++s) {
    const Spectrum xt = dft_plane(x_t + s * count, h, w), x0 = dft_plane(x0_hat + s * count, h, w);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const std::size_t i = std::size_t(y) * w + x;
        const int ring = ring_of(y, x, h, w);
        stats.cross_re[ring] += xt.re[i] * x0.re[i] + xt.im[i] * x0.im[i];
        stats.x0_power[ring] += x0.re[i] * x0.re[i] + x0.im[i] * x0.im[i];
      }
  }
  for (int ring = 0; ring <= max_ring; ++ring) {
    if (stats.counts[ring] == 0) continue;
    const double samples = double(stats.counts[ring]) * slices;
    stats.cross_re[ring] /= samples;
    stats.x0_power[ring] /= samples;
  }
  return stats;
}

}
