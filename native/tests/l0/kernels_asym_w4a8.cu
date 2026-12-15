#include "check.h"
#include "kernels/common/launch.cuh"
#include "kernels/linear/asym_w4a8.h"
#include "kernels/linear/asym_w4a8_ref.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using tela::linear::int8_cb4::Runtime;

float bf(const __nv_bfloat16 v) { return __bfloat162float(v); }

std::vector<float> reference(const std::vector<std::int8_t>& x, const std::vector<float>& x_scale,
                             const std::vector<std::int8_t>& w, const std::vector<float>& w_scale, int m, int n,
                             int k) {
  std::vector<float> y(static_cast<std::size_t>(m * n));
  for (int row = 0; row < m; ++row) {
    for (int col = 0; col < n; ++col) {
      std::int32_t acc = 0;
      for (int c = 0; c < k; ++c)
        acc += static_cast<std::int32_t>(x[static_cast<std::size_t>(row) * k + c]) *
               static_cast<std::int32_t>(w[static_cast<std::size_t>(col) * k + c]);
      y[static_cast<std::size_t>(row) * n + col] = static_cast<float>(acc) * x_scale[row] * w_scale[col];
    }
  }
  return y;
}

void check_close(const std::vector<__nv_bfloat16>& got, const std::vector<float>& ref, const char* tag) {
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double g = bf(got[i]);
    const double r = static_cast<double>(__bfloat162float(__float2bfloat16_rn(ref[i])));
    worst = std::max(worst, std::fabs(g - r));
  }
  std::printf("  [PASS] %s max_abs=%.6f\n", tag, worst);
  require(worst < 2e-2, std::string(tag) + " disagrees with the phase-1 INT8 reference");
}

void run_case(Runtime mode, int m, int n, int k, const char* tag) {
  require(k % 128 == 0 && n > 0 && m > 0, "shape");
  tela::linear::int8_cb4::set_runtime(mode);
  float codebook[16];
  for (int c = 0; c < 16; ++c) codebook[c] = (static_cast<float>(c) - 7.5f) * 0.08f;
  std::vector<std::uint8_t> packed(static_cast<std::size_t>(n * (k / 2)));
  std::vector<std::uint8_t> rel(static_cast<std::size_t>(n * (k / 16)));
  std::vector<float> channel(static_cast<std::size_t>(n));
  std::vector<std::int8_t> x(static_cast<std::size_t>(m * k));
  std::vector<float> x_scale(static_cast<std::size_t>(m));
  Rng rng(0xA5A5u + static_cast<std::uint64_t>(m * 131u + n * 17u + k));
  for (std::size_t i = 0; i < packed.size(); ++i) packed[i] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
  for (std::size_t i = 0; i < rel.size(); ++i) rel[i] = static_cast<std::uint8_t>(0x20 + (rng.next() % 48u));
  for (int i = 0; i < n; ++i) channel[i] = static_cast<float>(0.01 + 0.002 * (i % 7));
  for (int i = 0; i < m; ++i) x_scale[i] = static_cast<float>(0.02 + 0.001 * i);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = static_cast<std::int8_t>(static_cast<int>(rng.next() % 31u) - 15);

  tela::linear::asym_w4a8::ref::View view{packed.data(), codebook, channel.data(), rel.data(), nullptr, n, k, 16};
  std::vector<std::int8_t> w_i8(static_cast<std::size_t>(n * k));
  std::vector<float> w_scale(static_cast<std::size_t>(n));
  tela::linear::asym_w4a8::ref::grouped_int8(view, w_i8.data(), w_scale.data());
  const std::vector<float> ref = reference(x, x_scale, w_i8, w_scale, m, n, k);

  const std::size_t bytes = tela::linear::weight_bytes(tela::linear::Format::int8_cb4, n, k);
  DeviceBuf<std::byte> mem(bytes);
  tela::linear::Weight weight = tela::linear::int8_cb4::place(mem.ptr, n, k);
  CUDA_CHECK(cudaMemcpy(weight.codes, packed.data(), packed.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(const_cast<std::uint8_t*>(weight.block_scale), rel.data(), rel.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(weight.scale, channel.data(), channel.size() * sizeof(float), cudaMemcpyHostToDevice));
  std::vector<std::int8_t> lut(256 * 16);
  tela::linear::asym_w4a8::ref::build_lut(codebook, lut.data());
  CUDA_CHECK(cudaMemcpy(const_cast<std::int8_t*>(weight.codebook_lut), lut.data(), lut.size(), cudaMemcpyHostToDevice));

  DeviceBuf<std::int8_t> dx(x);
  DeviceBuf<float> ds(x_scale);
  DeviceBuf<__nv_bfloat16> dy(static_cast<std::size_t>(m * n));
  tela::linear::Coded coded{dx.ptr, ds.ptr, m, k};
  tela::linear::int8_cb4::reserve_workspace(tela::linear::int8_cb4::scratch_bytes(n, k, tela::linear::int8_cb4::Epilogue::plain));
  tela::linear::int8_cb4::multiply(coded, weight, dy.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  check_close(dy.download(), ref, tag);
}

}

int main() {
  return test_gpu::run("kernels_asym_w4a8", [] {
    run_case(Runtime::chunk, 1, 128, 128, "2a M=1");
    run_case(Runtime::chunk, 7, 256, 256, "2a M=7");
    run_case(Runtime::chunk, 33, 384, 256, "2a partial tile");
    if (tela::kernels::device_cc() >= 80) {
      run_case(Runtime::fused, 1, 128, 128, "2b M=1");
      run_case(Runtime::fused, 7, 256, 256, "2b M=7");
      run_case(Runtime::fused, 40, 384, 256, "2b partial tile");
    }
    tela::linear::int8_cb4::set_runtime(Runtime::int8);
    tela::linear::int8_cb4::release_workspace();
  });
}
