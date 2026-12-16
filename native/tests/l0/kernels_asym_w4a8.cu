#include "check.h"
#include "asym_w4a8_oracle.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/linear/asym_w4a8.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using check::error_of;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using tela::linear::AsymMode;

int biased_bf16(std::uint16_t u) {
  if (u & 0x8000u) return static_cast<int>(static_cast<std::uint16_t>(static_cast<std::uint16_t>(~u) + 1u));
  return static_cast<int>(u | 0x8000u);
}

int bf16_ulps(__nv_bfloat16 got, float ref) {
  const __nv_bfloat16 href = __float2bfloat16(ref);
  std::uint16_t a = 0, b = 0;
  std::memcpy(&a, &got, sizeof(a));
  std::memcpy(&b, &href, sizeof(b));
  return std::abs(biased_bf16(a) - biased_bf16(b));
}

int max_ulps(const std::vector<__nv_bfloat16>& got, const std::vector<__nv_bfloat16>& ref) {
  int worst = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) worst = std::max(worst, bf16_ulps(got[i], __bfloat162float(ref[i])));
  return worst;
}

tela::linear::Weight place_int8(void* mem, int rows, int cols, const __nv_bfloat16* bias) {
  tela::linear::Weight w;
  w.codes = mem;
  w.scale = reinterpret_cast<float*>(static_cast<std::byte*>(mem) + tela::round_up(std::size_t(rows) * cols, std::size_t(256)));
  w.bias = bias;
  w.rows = rows;
  w.cols = cols;
  return w;
}

struct Packed {
  std::vector<std::uint8_t> codes;
  std::vector<std::uint8_t> rel;
  std::vector<float> channel;
  std::vector<std::int8_t> decoded;
  std::vector<float> decoded_scale;
  std::vector<std::int8_t> lut;
  float codebook[16]{};
};

Packed make_packed(int n, int k, Rng& rng, bool saturate) {
  Packed p;
  for (int c = 0; c < 16; ++c) p.codebook[c] = saturate ? ((c < 8) ? -200.f : 200.f) : (static_cast<float>(c) - 7.5f) * 0.08f;
  p.codes.resize(static_cast<std::size_t>(n) * (k / 2));
  p.rel.resize(static_cast<std::size_t>(n) * (k / 16));
  p.channel.resize(static_cast<std::size_t>(n));
  for (std::size_t i = 0; i < p.codes.size(); ++i) p.codes[i] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
  for (std::size_t i = 0; i < p.rel.size(); ++i) p.rel[i] = saturate ? std::uint8_t{0x38} : static_cast<std::uint8_t>(0x20 + (rng.next() % 48u));
  for (int i = 0; i < n; ++i) p.channel[i] = saturate ? 1e-4f : static_cast<float>(0.01 + 0.002 * (i % 7));
  tela::test::asym_w4a8::View view{p.codes.data(), p.codebook, p.channel.data(), p.rel.data(), nullptr, n, k, 16};
  p.decoded.resize(static_cast<std::size_t>(n) * k);
  p.decoded_scale.resize(static_cast<std::size_t>(n));
  tela::test::asym_w4a8::grouped_int8(view, p.decoded.data(), p.decoded_scale.data());
  p.lut.resize(256 * 16);
  tela::test::asym_w4a8::build_lut(p.codebook, p.lut.data());
  return p;
}

struct DeviceWeight {
  DeviceBuf<std::byte> mem;
  tela::linear::Weight weight;
};

DeviceWeight upload_packed(const Packed& p, int n, int k, AsymMode mode) {
  DeviceWeight out{DeviceBuf<std::byte>(tela::linear::weight_bytes(tela::linear::Format::int8_cb4, n, k)), {}};
  out.weight = tela::linear::int8_cb4::place(out.mem.ptr, n, k);
  out.weight.asym = mode;
  CUDA_CHECK(cudaMemcpy(out.weight.codes, p.codes.data(), p.codes.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(const_cast<std::uint8_t*>(out.weight.block_scale), p.rel.data(), p.rel.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(out.weight.scale, p.channel.data(), p.channel.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(const_cast<std::int8_t*>(out.weight.codebook_lut), p.lut.data(), p.lut.size(), cudaMemcpyHostToDevice));
  return out;
}

DeviceWeight upload_int8(const Packed& p, int n, int k, const __nv_bfloat16* bias) {
  DeviceWeight out{DeviceBuf<std::byte>(tela::linear::weight_bytes(tela::linear::Format::int8, n, k)), {}};
  out.weight = place_int8(out.mem.ptr, n, k, bias);
  CUDA_CHECK(cudaMemcpy(out.weight.codes, p.decoded.data(), p.decoded.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(out.weight.scale, p.decoded_scale.data(), p.decoded_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
  return out;
}

void check_ulps(const std::vector<__nv_bfloat16>& got, const std::vector<__nv_bfloat16>& ref, int limit, const char* tag) {
  const int worst = max_ulps(got, ref);
  require(worst <= limit, std::string(tag) + " bf16 ulps " + std::to_string(worst) + " exceeds " + std::to_string(limit));
}

void run_multiply(AsymMode mode, int m, int n, int k, bool saturate, const std::vector<float>* bias, const char* tag,
                  int ulp_limit) {
  std::fprintf(stderr, "kernels_asym_w4a8 %s\n", tag);
  std::fflush(stderr);
  require(k % 128 == 0 && n > 0 && m > 0, "shape");
  Rng rng(0xA5A5u + static_cast<std::uint64_t>(m * 131u + n * 17u + k + (saturate ? 9u : 0u)));
  const Packed packed = make_packed(n, k, rng, saturate);
  std::vector<std::int8_t> x(static_cast<std::size_t>(m) * k);
  std::vector<float> x_scale(static_cast<std::size_t>(m));
  for (int i = 0; i < m; ++i) x_scale[i] = saturate ? 1e-4f : static_cast<float>(0.02 + 0.001 * (i % 17));
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = saturate ? static_cast<std::int8_t>((i & 1u) ? 127 : -127)
                    : static_cast<std::int8_t>(static_cast<int>(rng.next() % 31u) - 15);

  DeviceWeight packed_w = upload_packed(packed, n, k, mode);
  DeviceBuf<__nv_bfloat16> bias_dev(bias ? bias->size() : 0);
  if (bias) {
    std::vector<__nv_bfloat16> bias_h(bias->size());
    for (std::size_t i = 0; i < bias->size(); ++i) bias_h[i] = __float2bfloat16((*bias)[i]);
    bias_dev.upload(bias_h);
    packed_w.weight.bias = bias_dev.ptr;
  }
  DeviceWeight int8_w = upload_int8(packed, n, k, packed_w.weight.bias);
  DeviceBuf<std::int8_t> dx(x);
  DeviceBuf<float> ds(x_scale);
  DeviceBuf<__nv_bfloat16> got(static_cast<std::size_t>(m) * n);
  DeviceBuf<__nv_bfloat16> ref(static_cast<std::size_t>(m) * n);
  const std::size_t scratch_n = tela::linear::int8_cb4::scratch_bytes(n, k, tela::linear::int8_cb4::Epilogue::plain);
  DeviceBuf<std::byte> scratch(scratch_n);
  tela::linear::Coded coded{dx.ptr, ds.ptr, m, k};
  tela::linear::int8_cb4::multiply(coded, packed_w.weight, got.ptr, 0, scratch.ptr, scratch.count);
  tela::linear::int8::multiply(coded, int8_w.weight, ref.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  check_ulps(got.download(), ref.download(), ulp_limit, tag);
}

void test_gate_swiglu_and_slice() {
  constexpr int m = 4;
  constexpr int k = 128;
  Rng rng(0xC4u);
  Packed gate_p = make_packed(128, k, rng, false);
  DeviceWeight gate_w = upload_packed(gate_p, 128, k, AsymMode::chunk);
  DeviceWeight gate_i8 = upload_int8(gate_p, 128, k, nullptr);
  std::vector<std::int8_t> x(static_cast<std::size_t>(m) * k, 3);
  std::vector<float> xs(m, 0.02f);
  DeviceBuf<std::int8_t> dx(x);
  DeviceBuf<float> ds(xs);
  tela::linear::Coded coded{dx.ptr, ds.ptr, m, k};
  std::vector<float> table(128, 0.5f);
  std::vector<__nv_bfloat16> h0(static_cast<std::size_t>(m) * 128, __float2bfloat16(0.25f));
  DeviceBuf<float> table_dev(table);
  DeviceBuf<__nv_bfloat16> h_cb4(h0);
  DeviceBuf<__nv_bfloat16> h_int8(h0);
  const tela::linear::Gate g_cb4{h_cb4.ptr, table_dev.ptr, 128, nullptr, 0, 0, nullptr};
  const tela::linear::Gate g_int8{h_int8.ptr, table_dev.ptr, 128, nullptr, 0, 0, nullptr};
  DeviceBuf<std::byte> scratch(tela::linear::int8_cb4::scratch_bytes(128, k, tela::linear::int8_cb4::Epilogue::gate));
  tela::linear::int8_cb4::multiply_gate(coded, gate_w.weight, g_cb4, 0, scratch.ptr, scratch.count);
  tela::linear::int8::multiply_gate(coded, gate_i8.weight, g_int8, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  check_ulps(h_cb4.download(), h_int8.download(), 0, "multiply_gate");

  constexpr int hidden = 256;
  Packed sw = make_packed(hidden, k, rng, false);
  DeviceWeight sw_w = upload_packed(sw, hidden, k, AsymMode::chunk);
  DeviceWeight sw_i8 = upload_int8(sw, hidden, k, nullptr);
  DeviceBuf<__nv_bfloat16> y_cb4(static_cast<std::size_t>(m) * (hidden / 2));
  DeviceBuf<__nv_bfloat16> y_int8(static_cast<std::size_t>(m) * (hidden / 2));
  DeviceBuf<std::byte> sw_scratch(tela::linear::int8_cb4::scratch_bytes(hidden, k, tela::linear::int8_cb4::Epilogue::swiglu));
  tela::linear::int8_cb4::multiply_swiglu(coded, sw_w.weight, y_cb4.ptr, 0, sw_scratch.ptr, sw_scratch.count);
  tela::linear::int8::multiply_swiglu(coded, sw_i8.weight, y_int8.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  check_ulps(y_cb4.download(), y_int8.download(), 0, "multiply_swiglu");

  DeviceWeight wide = upload_packed(make_packed(256, k, rng, false), 256, k, AsymMode::fused);
  const tela::linear::Weight slice = tela::linear::slice_rows(wide.weight, tela::linear::Format::int8_cb4, 128, 128);
  require(slice.rows == 128 && slice.cols == k && slice.asym == AsymMode::fused, "slice keeps the mode");
  require(slice.codebook_lut == wide.weight.codebook_lut, "LUT is shared across the row slice");
  require(static_cast<const std::byte*>(slice.codes) > static_cast<const std::byte*>(wide.weight.codes), "codes move with the row");
  require(slice.block_scale > wide.weight.block_scale, "s_rel moves with the row");
  tela::linear::Weight bad = sw_w.weight;
  bad.codes = static_cast<std::byte*>(bad.codes) + 1;
  require(!error_of([&] { tela::linear::int8_cb4::multiply(coded, bad, y_cb4.ptr, 0, sw_scratch.ptr, sw_scratch.count); }).empty(),
          "misaligned codes are rejected");
  require(!error_of([&] { tela::linear::int8_cb4::multiply(coded, sw_w.weight, y_cb4.ptr, 0, nullptr, 0); }).empty(),
          "chunked multiply rejects a null scratch");
  DeviceBuf<std::byte> short_scratch(16);
  require(!error_of([&] {
            tela::linear::int8_cb4::multiply(coded, sw_w.weight, y_cb4.ptr, 0, short_scratch.ptr, short_scratch.count);
          }).empty(),
          "chunked multiply rejects a scratch shorter than the caller reserved");
}

void test_graph_replay(AsymMode mode, const char* tag) {
  std::fprintf(stderr, "kernels_asym_w4a8 %s\n", tag);
  std::fflush(stderr);
  constexpr int m = 7;
  constexpr int n = 128;
  constexpr int k = 128;
  Rng rng(mode == AsymMode::fused ? 0x6Du : 0x6Cu);
  const Packed packed = make_packed(n, k, rng, false);
  DeviceWeight w = upload_packed(packed, n, k, mode);
  std::vector<std::int8_t> x(static_cast<std::size_t>(m) * k, 4);
  std::vector<float> xs(m, 0.03f);
  DeviceBuf<std::int8_t> dx(x);
  DeviceBuf<float> ds(xs);
  DeviceBuf<__nv_bfloat16> y(static_cast<std::size_t>(m) * n);
  const std::size_t scratch_n =
      mode == AsymMode::fused ? 0 : tela::linear::int8_cb4::scratch_bytes(n, k, tela::linear::int8_cb4::Epilogue::plain);
  DeviceBuf<std::byte> scratch(scratch_n);
  tela::linear::Coded coded{dx.ptr, ds.ptr, m, k};
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  tela::linear::int8_cb4::multiply(coded, w.weight, y.ptr, stream, scratch.ptr, scratch.count);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::vector<__nv_bfloat16> eager = y.download();
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  tela::linear::int8_cb4::multiply(coded, w.weight, y.ptr, stream, scratch.ptr, scratch.count);
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  y.zero(stream);
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check_ulps(y.download(), eager, 0, tag);
  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaStreamDestroy(stream));
}

}

int main() {
  return test_gpu::run("kernels_asym_w4a8", [] {
    // Chunked decode feeds the same INT8 GEMM as the reference, so the BF16 values match to 0 ULP.
    // Fused dequantizes the int32 product with a separate FP32 scale multiply and bias add, while
    // the INT8 GEMM epilogue rounds that product inside its own store. That is a different BF16
    // rounding of the same integer result, so fused allows 2 ULPs.
    run_multiply(AsymMode::chunk, 1, 128, 128, false, nullptr, "chunk M=1", 0);
    run_multiply(AsymMode::chunk, 7, 256, 256, false, nullptr, "chunk M=7", 0);
    run_multiply(AsymMode::chunk, 33, 384, 256, false, nullptr, "chunk partial tile", 0);
    run_multiply(AsymMode::chunk, 4097, 128, 128, false, nullptr, "chunk M>4096", 0);
    run_multiply(AsymMode::chunk, 2, 12288, 4096, false, nullptr, "chunk H3 N=12288 K=4096", 0);
    run_multiply(AsymMode::chunk, 2, 16384, 4096, false, nullptr, "chunk H3 N=16384 K=4096", 0);
    run_multiply(AsymMode::chunk, 3, 128, 128, true, nullptr, "chunk +/-127", 0);
    const std::vector<float> bias(128, 0.25f);
    run_multiply(AsymMode::chunk, 5, 128, 128, false, &bias, "chunk bias", 0);
    if (tela::kernels::device_cc() >= 80) {
      run_multiply(AsymMode::fused, 1, 128, 128, false, nullptr, "fused M=1", 2);
      run_multiply(AsymMode::fused, 7, 256, 256, false, nullptr, "fused M=7", 2);
      run_multiply(AsymMode::fused, 40, 384, 256, false, nullptr, "fused partial tile", 2);
      run_multiply(AsymMode::fused, 65, 128, 128, false, nullptr, "fused second M tile", 2);
      run_multiply(AsymMode::fused, 2, 12288, 4096, false, nullptr, "fused H3 N=12288 K=4096", 2);
      run_multiply(AsymMode::fused, 2, 16384, 4096, false, nullptr, "fused H3 N=16384 K=4096", 2);
      run_multiply(AsymMode::fused, 3, 128, 128, true, nullptr, "fused +/-127", 2);
      const std::vector<float> fused_bias(16384, 0.25f);
      run_multiply(AsymMode::fused, 2, 16384, 4096, false, &fused_bias, "fused H3 bias", 2);
      run_multiply(AsymMode::fused, 5, 128, 128, false, &bias, "fused bias", 2);
    }
    test_gate_swiglu_and_slice();
    test_graph_replay(AsymMode::chunk, "cuda graph replay chunk");
    if (tela::kernels::device_cc() >= 80) test_graph_replay(AsymMode::fused, "cuda graph replay fused");
  });
}
