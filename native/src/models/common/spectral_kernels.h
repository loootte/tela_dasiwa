#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>

namespace tela::spectral::kernels {

inline constexpr int k_max_spectral_dim = 512;
inline constexpr int k_max_spectral_rings = 384;
inline constexpr int k_max_spectral_slices = 65535;

std::size_t scratch_bytes(int slices, int full_h, int full_w) noexcept;

void init_coarse(const float* full_noise, float* eps_dct, float* coarse_out, void* scratch, int slices, int full_h,
                 int full_w, int h0, int w0, cudaStream_t stream);

void expand_and_align(const float* x_cur, const float* eps_dct, float* x_next, void* scratch, int slices,
                      int full_h, int full_w, int h_cur, int w_cur, int h_next, int w_next, float t_transition,
                      float scale_kappa, cudaStream_t stream);

void ring_stats(const float* x_t, const float* x0_hat, double* ring_cross_re, double* ring_x0_pow,
                int* ring_counts, int max_rings, void* scratch, int slices, int h, int w, cudaStream_t stream);

}
