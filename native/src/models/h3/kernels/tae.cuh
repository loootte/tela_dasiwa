#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::tae::kernels {

void clamp_pad_latent(const float* denoised, int video_t, int t_begin, int batch_t, int h, int w, __half* dst_padded,
                      cudaStream_t stream);

void pad_concat_mem(const __half* x, const __half* past_carry, int batch_t, int h, int w, int c, __half* dst_padded,
                    cudaStream_t stream);

void pad_nhwc(const __half* x, int batch_t, int h, int w, int c, bool apply_relu, __half* dst_padded,
              cudaStream_t stream);

void relu_inplace(__half* x, std::size_t elems, cudaStream_t stream);

void upsample2x_pad_tgrow(const __half* x, int batch_t, int h, int w, int c, int t_stride, __half* dst_padded,
                          cudaStream_t stream);

void upsample2x_pad_gather(const __half* x, const int* raw_indices, int n_keep, int h, int w, int c, int t_stride,
                           __half* dst_padded, cudaStream_t stream);

void pixel_shuffle2x_rgb24(const __half* x_padded16, int batch_t, int h, int w, std::uint8_t* rgb_out,
                           cudaStream_t stream);

}
