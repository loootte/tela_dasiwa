#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/perf.h"
#include "gpu/profile.h"
#include "int8_oracle.h"
#include "kernels/linear/asym_w4a8.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "nvfp4_oracle.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int4DeviceWeight;
using test_gpu::Int4HostWeight;
using test_gpu::Rng;
using test_gpu::sz;

constexpr std::uint64_t k_default_fuzz_seed = 0x7E1AF02201ULL;
constexpr std::size_t k_blas_ws_bytes = std::size_t{16} << 20;

std::uint64_t resolve_fuzz_seed() {
  const std::string env = os::env_var("TELA_FUZZ_SEED");
  if (env.empty()) return k_default_fuzz_seed;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(env.c_str(), &end, 0);
  if (end == env.c_str() || *end != '\0' || parsed == 0) return k_default_fuzz_seed;
  return static_cast<std::uint64_t>(parsed);
}

enum class FuzzKind : std::uint8_t { bf16, int8, w4a8, int4, fp8, nvfp4, nvfp4a8 };

const char* kind_name(FuzzKind k) {
  switch (k) {
    case FuzzKind::bf16: return "bf16";
    case FuzzKind::int8: return "int8";
    case FuzzKind::w4a8: return "w4a8";
    case FuzzKind::int4: return "int4";
    case FuzzKind::fp8: return "fp8";
    case FuzzKind::nvfp4: return "nvfp4";
    case FuzzKind::nvfp4a8: return "nvfp4a8";
  }
  return "unknown";
}

std::vector<__nv_bfloat16> make_snapped_sparse_bf16(Rng& rng, int m, int cols) {
  std::vector<__nv_bfloat16> x(sz(m, cols), __float2bfloat16_rn(0.0f));
  for (__nv_bfloat16& v : x) {
    if ((rng.next() % 4u) == 0u) {
      const int q = static_cast<int>(rng.next() % 17u) - 8;
      v = __float2bfloat16_rn(static_cast<float>(q) * 0.25f);
    }
  }
  return x;
}

void check_out(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref, double rel_bar, double abs_bar,
               const std::string& label) {
  const double mabs = test_gpu::max_abs(got, ref);
  const double rl2 = test_gpu::rel_l2(got, ref, true);
  require(std::isfinite(mabs) && std::isfinite(rl2), label + ": non-finite output");
  require(rl2 <= rel_bar || mabs <= abs_bar,
          label + ": rel_l2=" + std::to_string(rl2) + " max_abs=" + std::to_string(mabs));
}

void fuzz_bf16_case(Rng& rng, int m, int n, int k, cudaStream_t stream, const std::string& label) {
  const auto x_h = make_snapped_sparse_bf16(rng, m, k);
  const auto w_h = make_snapped_sparse_bf16(rng, n, k);
  const auto ref = test_gpu::gemm_ref_f64(x_h.data(), w_h.data(), m, n, k);
  require(test_gpu::rms(ref) > 0.05, label + ": degenerate reference rms");

  const DeviceBuf<__nv_bfloat16> x_d(x_h), w_d(w_h);
  DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
  y_d.poison_nan(stream);
  const linear::Weight w{.codes = w_d.ptr, .rows = n, .cols = k};
  const linear::Coded c = linear::bf16::quantize(linear::Input::plain, x_d.ptr, m, k, nullptr, stream);
  linear::bf16::multiply(c, w, y_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check_out(y_d.download(stream), ref, 0.015, 0.015, label);
}

void fuzz_int8_case(Rng& rng, int m, int n, int k, cudaStream_t stream, const std::string& label) {
  std::vector<std::int8_t> codes(sz(n, k), 0);
  std::vector<float> row_scales(sz(n), 0.0f);
  for (int r = 0; r < n; ++r) {
    row_scales[sz(r)] = static_cast<float>(0.015625 * (1 + static_cast<int>(rng.next() % 4u)));
    for (int col = 0; col < k; ++col) {
      if ((rng.next() % 5u) == 0u) {
        codes[sz(r, k) + sz(col)] = static_cast<std::int8_t>(static_cast<int>(rng.next() % 17u) - 8);
      }
    }
  }
  const auto x_h = make_snapped_sparse_bf16(rng, m, k);
  std::vector<double> ref(sz(m, n), 0.0);
  for (int mi = 0; mi < m; ++mi) {
    const auto x_rot = oracle::rotate(test_gpu::to_f64(x_h.data() + sz(mi, k), sz(k)));
    for (int ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      const std::int8_t* wrow = codes.data() + sz(ni, k);
      for (int col = 0; col < k; ++col) acc += x_rot[sz(col)] * static_cast<double>(wrow[col]);
      ref[sz(mi, n) + sz(ni)] = acc * static_cast<double>(row_scales[sz(ni)]);
    }
  }
  require(test_gpu::rms(ref) > 0.05, label + ": degenerate reference rms");

  const DeviceBuf<std::int8_t> w_codes(codes);
  const DeviceBuf<float> w_scales(row_scales);
  const DeviceBuf<__nv_bfloat16> x_d(x_h);
  DeviceBuf<std::uint8_t> coded_mem(linear::int8::coded_bytes(linear::Input::plain, m, k));
  DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
  coded_mem.poison(0xFF, stream);
  y_d.poison_nan(stream);

  const linear::Weight w{.codes = w_codes.ptr, .scale = w_scales.ptr, .rows = n, .cols = k};
  const linear::Coded c = linear::int8::quantize(linear::Input::plain, x_d.ptr, m, k, coded_mem.ptr, stream);
  linear::int8::multiply(c, w, y_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check_out(y_d.download(stream), ref, 0.025, 0.02, label);
}

void fuzz_int4_case(Rng& rng, linear::Path path, int m, int n, int k, int trial, cudaStream_t stream,
                    const std::string& label) {
  constexpr std::array<int, 3> k_grps = {64, 128, 256};
  const int grp = k_grps[static_cast<std::size_t>(trial) % k_grps.size()];
  const int rank = (trial & 1) ? 32 : 0;
  const bool with_bias = (trial & 2) != 0;

  const Int4HostWeight hw = test_gpu::make_int4_weight(rng, n, k, rank, grp, with_bias, false, 0.02, 0.04, 0.08, 0.25);
  const Int4DeviceWeight dw(hw);
  const auto x_h = make_snapped_sparse_bf16(rng, m, k);

  std::vector<double> ref(sz(m, n), 0.0);
  for (int mi = 0; mi < m; ++mi) {
    const auto row_ref = test_gpu::oracle_row_int4(x_h.data() + sz(mi, k), hw, path);
    std::copy(row_ref.begin(), row_ref.end(), ref.begin() + static_cast<std::ptrdiff_t>(sz(mi, n)));
  }
  require(test_gpu::rms(ref) > 0.05, label + ": degenerate reference rms");

  const DeviceBuf<__nv_bfloat16> x_d(x_h);
  DeviceBuf<std::uint8_t> coded_mem(test_gpu::int4_coded_bytes(path, m, k, rank, grp));
  DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
  coded_mem.poison(0xFF, stream);
  y_d.poison_nan(stream);

  const linear::Coded c =
      linear::quantize(linear::Format::int4, path, linear::Input::plain, x_d.ptr, m, k, coded_mem.ptr, stream, &dw.view);
  linear::multiply(linear::Format::int4, path, c, dw.view, y_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check_out(y_d.download(stream), ref, 0.015, 0.02, label);
}

void fuzz_fp8_case(Rng& rng, int m, int n, int k, DeviceBuf<std::uint8_t>& ws, cudaStream_t stream,
                   const std::string& label) {
  std::vector<std::uint8_t> x_h(sz(m, k), 0u);
  std::vector<std::uint8_t> w_h(sz(n, k), 0u);
  for (std::uint8_t& c : x_h) {
    if ((rng.next() % 4u) == 0u) {
      const float v = static_cast<float>(static_cast<int>(rng.next() % 11u) - 5) * 0.5f;
      c = linear::nvfp4::encode_e4m3(v);
    }
  }
  for (std::uint8_t& c : w_h) {
    if ((rng.next() % 5u) == 0u) {
      const float v = static_cast<float>(static_cast<int>(rng.next() % 9u) - 4) * 0.5f;
      c = linear::nvfp4::encode_e4m3(v);
    }
  }
  std::vector<double> ref(sz(m, n), 0.0);
  for (int mi = 0; mi < m; ++mi) {
    for (int ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      const std::size_t xo = sz(mi, k), wo = sz(ni, k);
      for (int col = 0; col < k; ++col) {
        acc += static_cast<double>(linear::nvfp4::decode_e4m3(x_h[xo + sz(col)])) *
               static_cast<double>(linear::nvfp4::decode_e4m3(w_h[wo + sz(col)]));
      }
      ref[sz(mi, n) + sz(ni)] = acc;
    }
  }
  require(test_gpu::rms(ref) > 0.05, label + ": degenerate reference rms");

  const DeviceBuf<std::uint8_t> x_d(x_h), w_d(w_h);
  DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
  ws.poison(0xFF, stream);
  y_d.poison_nan(stream);
  const bool ok = linear::try_dense_gemm(linear::DenseGemm{.w = w_d.ptr,
                                                           .x = x_d.ptr,
                                                           .y = y_d.ptr,
                                                           .m = m,
                                                           .n = n,
                                                           .k = k,
                                                           .ab_type = CUDA_R_8F_E4M3,
                                                           .cd_type = CUDA_R_16BF,
                                                           .compute = CUBLAS_COMPUTE_32F,
                                                           .min_align = 16,
                                                           .workspace = ws.ptr,
                                                           .workspace_bytes = ws.bytes()},
                                         stream);
  require(ok, label + ": cuBLASLt FP8 found no algorithm");
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check_out(y_d.download(stream), ref, 0.03, 0.03, label);
}

void fuzz_nvfp4_case(Rng& rng, linear::Path path, int m, int n, int k, int trial, cudaStream_t stream,
                     const std::string& label) {
  const int hadamard = (trial & 1) ? 16 : 0;
  std::vector<float> w_f32(sz(n, k), 0.0f);
  for (float& v : w_f32) {
    if ((rng.next() % 4u) == 0u) v = static_cast<float>(static_cast<int>(rng.next() % 13u) - 6) * 0.125f;
  }
  std::vector<std::uint8_t> qw(sz(n, k / 2)), sw(sz(n, k / 16));
  float sw2 = 1.0f;
  linear::nvfp4::quantize_host(w_f32.data(), n, k, qw.data(), sw.data(), &sw2, hadamard == 16, true);

  DeviceBuf<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
  const linear::Weight w = linear::nvfp4::place_weight(w_mem.ptr, n, k, hadamard);
  const DeviceBuf<float> w_f32_d(w_f32);
  linear::nvfp4::quantize_weight(w_f32_d.ptr, w, stream, true);

  const auto x_h = make_snapped_sparse_bf16(rng, m, k);
  const auto x_f32 = test_gpu::to_f32(x_h);
  std::vector<double> ref(sz(m, n), 0.0);
  if (path == linear::Path::w4a8) {
    std::vector<std::uint8_t> qx(sz(m, k)), sx(sz(m, k / 32));
    linear::nvfp4::quantize_mxfp8_rows_host(x_f32.data(), m, k, qx.data(), sx.data(), hadamard == 16);
    linear::nvfp4::gemm_a8_reference_host(qx.data(), sx.data(), qw.data(), sw.data(), sw2, m, n, k, ref.data());
  } else {
    std::vector<std::uint8_t> qx(sz(m, k / 2)), sx(sz(m, k / 16));
    std::vector<float> sx2(sz(m));
    linear::nvfp4::quantize_rows_host(x_f32.data(), m, k, qx.data(), sx.data(), sx2.data(), hadamard == 16, true);
    linear::nvfp4::gemm_reference_host(qx.data(), sx.data(), sx2.data(), qw.data(), sw.data(), sw2, m, n, k,
                                       ref.data());
  }
  require(test_gpu::rms(ref) > 0.05, label + ": degenerate reference rms");

  const DeviceBuf<__nv_bfloat16> x_d(x_h);
  DeviceBuf<std::uint8_t> coded_mem(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k, path));
  DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
  coded_mem.poison(0xFF, stream);
  y_d.poison_nan(stream);

  const linear::Coded c =
      linear::quantize(linear::Format::nvfp4, path, linear::Input::plain, x_d.ptr, m, k, coded_mem.ptr, stream, &w);
  linear::multiply(linear::Format::nvfp4, path, c, w, y_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check_out(y_d.download(stream), ref, 0.03, 0.03, label);
}

void run_quant_fuzz(const gpu::Facts& facts, cudaStream_t stream, Rng& rng) {
  constexpr std::array<int, 12> k_m_pool = {1, 2, 3, 7, 8, 9, 15, 16, 31, 33, 65, 129};
  constexpr std::array<int, 6> k_n_pool = {16, 48, 80, 128, 192, 320};
  constexpr std::array<int, 4> k_k_pool = {256, 512, 768, 1024};

  std::vector<FuzzKind> kinds = {FuzzKind::bf16, FuzzKind::int8, FuzzKind::w4a8};
  if (facts.cc < 90) kinds.push_back(FuzzKind::int4);
  if (facts.has_fp8) kinds.push_back(FuzzKind::fp8);
  if (facts.has_fp4) {
    kinds.push_back(FuzzKind::nvfp4);
    kinds.push_back(FuzzKind::nvfp4a8);
  }

  DeviceBuf<std::uint8_t> fp8_ws(facts.has_fp8 ? k_blas_ws_bytes : 256);
  constexpr int k_trials = 40;
  for (int trial = 0; trial < k_trials; ++trial) {
    const FuzzKind kind = kinds[static_cast<std::size_t>(trial) % kinds.size()];
    const int m = k_m_pool[static_cast<std::size_t>(rng.next()) % k_m_pool.size()];
    const int n = k_n_pool[static_cast<std::size_t>(rng.next()) % k_n_pool.size()];
    const int k = k_k_pool[static_cast<std::size_t>(rng.next()) % k_k_pool.size()];
    const std::string label = std::string(kind_name(kind)) + " t=" + std::to_string(trial) +
                              " (" + std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k) + ")";
    switch (kind) {
      case FuzzKind::bf16: fuzz_bf16_case(rng, m, n, k, stream, label); break;
      case FuzzKind::int8: fuzz_int8_case(rng, m, n, k, stream, label); break;
      case FuzzKind::w4a8: fuzz_int4_case(rng, linear::Path::w4a8, m, n, k, trial, stream, label); break;
      case FuzzKind::int4: fuzz_int4_case(rng, linear::Path::base, m, n, k, trial, stream, label); break;
      case FuzzKind::fp8: fuzz_fp8_case(rng, m, n, k, fp8_ws, stream, label); break;
      case FuzzKind::nvfp4: fuzz_nvfp4_case(rng, linear::Path::base, m, n, k, trial, stream, label); break;
      case FuzzKind::nvfp4a8: fuzz_nvfp4_case(rng, linear::Path::w4a8, m, n, k, trial, stream, label); break;
    }
  }
  std::printf("PASS kernels_fuzz part A: %d snapped-grid sparse quant cases verified (paths=%zu, sm_%d)\n", k_trials,
              kinds.size(), facts.cc);
}

struct GemmShape {
  const char* tag;
  int m;
  int n;
  int k;
  bool y_f32;
  bool with_bias;
};

void run_cublaslt_sweep(const gpu::Facts& facts, cudaStream_t stream, Rng& rng) {
  constexpr std::array<GemmShape, 16> k_bf16_shapes = {{
      {"odd_m7_wide", 7, 4096, 2048, true, false},
      {"odd_m15_wide", 15, 4096, 2048, true, false},
      {"odd_m1_bias", 1, 5376, 5120, false, true},
      {"odd_m17_qkv", 17, 6144, 2304, false, false},
      {"tile_m33_fc", 33, 5376, 2048, false, true},
      {"dit_qkv_m64", 64, 5376, 5376, false, false},
      {"dit_out_m128", 128, 5376, 7168, false, false},
      {"dit_fc1_m64", 64, 14336, 5376, false, false},
      {"dit_fc2_m32", 32, 5376, 14336, false, false},
      {"cond_proj_m8", 8, 5376, 5120, false, true},
      {"vision_qkv_m196", 196, 3456, 1152, false, false},
      {"vision_mlp_m256", 256, 4304, 1152, false, false},
      {"router_m256_f32", 256, 128, 2304, true, false},
      {"skinny_m256_n256", 256, 256, 8192, false, false},
      {"tall_m256_k256", 256, 8192, 256, false, false},
      {"vae_proj_m128_f32", 128, 2048, 4096, true, false},
  }};

  DeviceBuf<std::uint8_t> ws(k_blas_ws_bytes);
  std::size_t max_x = 0, max_w = 0, max_y = 0, max_n = 0;
  for (const GemmShape& s : k_bf16_shapes) {
    max_x = std::max(max_x, sz(s.m, s.k));
    max_w = std::max(max_w, sz(s.n, s.k));
    max_y = std::max(max_y, sz(s.m, s.n));
    max_n = std::max(max_n, sz(s.n));
  }

  const auto x_bf16_h = test_gpu::rand_bf16_g4(rng, max_x, 0.25);
  const auto w_bf16_h = test_gpu::rand_bf16_g4(rng, max_w, 0.125);
  const auto bias_bf16_h = test_gpu::rand_bf16_g4(rng, max_n, 0.2);
  const DeviceBuf<__nv_bfloat16> x_bf16(x_bf16_h), w_bf16(w_bf16_h), bias_bf16(bias_bf16_h);
  DeviceBuf<__nv_bfloat16> y_bf16(max_y);
  DeviceBuf<float> y_f32(max_y);

  auto read_y_elem = [&](bool is_f32, std::size_t idx) -> float {
    if (is_f32) {
      float v = 0.0f;
      CUDA_CHECK(cudaMemcpy(&v, y_f32.ptr + idx, sizeof(float), cudaMemcpyDeviceToHost));
      return v;
    }
    __nv_bfloat16 u{};
    CUDA_CHECK(cudaMemcpy(&u, y_bf16.ptr + idx, sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    return __bfloat162float(u);
  };

  perf::state().reset();
  for (const GemmShape& s : k_bf16_shapes) {
    if (s.y_f32) y_f32.poison_nan(stream);
    else y_bf16.poison_nan(stream);
    const linear::DenseGemm g{.w = w_bf16.ptr,
                              .x = x_bf16.ptr,
                              .y = s.y_f32 ? static_cast<void*>(y_f32.ptr) : static_cast<void*>(y_bf16.ptr),
                              .bias = (!s.y_f32 && s.with_bias) ? static_cast<const void*>(bias_bf16.ptr) : nullptr,
                              .m = s.m,
                              .n = s.n,
                              .k = s.k,
                              .ab_type = CUDA_R_16BF,
                              .cd_type = s.y_f32 ? CUDA_R_32F : CUDA_R_16BF,
                              .compute = CUBLAS_COMPUTE_32F,
                              .min_align = 16,
                              .workspace = ws.ptr,
                              .workspace_bytes = ws.bytes()};
    linear::dense_gemm(g, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double tol = s.y_f32 ? 0.02 : 0.03;
    for (const std::pair<int, int> pos : {std::pair{0, 0}, std::pair{s.m - 1, s.n - 1}}) {
      const float got_v = read_y_elem(s.y_f32, sz(pos.first, s.n) + sz(pos.second));
      double ref_v = (!s.y_f32 && s.with_bias) ? check::scalar_f64(bias_bf16_h[sz(pos.second)]) : 0.0;
      const std::size_t xo = sz(pos.first, s.k), wo = sz(pos.second, s.k);
      for (int c = 0; c < s.k; ++c) {
        ref_v += check::scalar_f64(x_bf16_h[xo + sz(c)]) * check::scalar_f64(w_bf16_h[wo + sz(c)]);
      }
      require(std::isfinite(got_v), std::string(s.tag) + ": non-finite BF16 cuBLASLt output");
      require(std::fabs(static_cast<double>(got_v) - ref_v) <= tol * std::fabs(ref_v) + tol,
              std::string(s.tag) + ": BF16 cuBLASLt mismatch");
    }
  }

  constexpr std::array<GemmShape, 4> k_quant_shapes = {{
      {"q_256x2048x2048", 256, 2048, 2048, false, false},
      {"q_128x4096x2048", 128, 4096, 2048, false, false},
      {"q_64x2304x2304", 64, 2304, 2304, false, false},
      {"q_256x256x4096", 256, 256, 4096, false, false},
  }};
  std::size_t max_qx = 0, max_qw = 0, max_qy = 0;
  for (const GemmShape& s : k_quant_shapes) {
    max_qx = std::max(max_qx, sz(s.m, s.k));
    max_qw = std::max(max_qw, sz(s.n, s.k));
    max_qy = std::max(max_qy, sz(s.m, s.n));
  }

  int fp8_checked = 0;
  if (facts.has_fp8) {
    std::vector<std::uint8_t> x_fp8_h(max_qx), w_fp8_h(max_qw);
    for (std::uint8_t& c : x_fp8_h) c = linear::nvfp4::encode_e4m3(static_cast<float>(2.0 * rng.uniform() - 1.0));
    for (std::uint8_t& c : w_fp8_h) c = linear::nvfp4::encode_e4m3(static_cast<float>(rng.uniform() - 0.5));
    const DeviceBuf<std::uint8_t> x_fp8(x_fp8_h), w_fp8(w_fp8_h);
    for (const GemmShape& s : k_quant_shapes) {
      y_bf16.poison_nan(stream);
      const bool ok = linear::try_dense_gemm(linear::DenseGemm{.w = w_fp8.ptr,
                                                               .x = x_fp8.ptr,
                                                               .y = y_bf16.ptr,
                                                               .m = s.m,
                                                               .n = s.n,
                                                               .k = s.k,
                                                               .ab_type = CUDA_R_8F_E4M3,
                                                               .cd_type = CUDA_R_16BF,
                                                               .compute = CUBLAS_COMPUTE_32F,
                                                               .min_align = 16,
                                                               .workspace = ws.ptr,
                                                               .workspace_bytes = ws.bytes()},
                                             stream);
      require(ok, std::string(s.tag) + ": cuBLASLt FP8 returned false");
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (const std::pair<int, int> pos : {std::pair{0, 0}, std::pair{s.m - 1, s.n - 1}}) {
        const float got_v = read_y_elem(false, sz(pos.first, s.n) + sz(pos.second));
        double ref_v = 0.0;
        const std::size_t xo = sz(pos.first, s.k), wo = sz(pos.second, s.k);
        for (int c = 0; c < s.k; ++c) {
          ref_v += static_cast<double>(linear::nvfp4::decode_e4m3(x_fp8_h[xo + sz(c)])) *
                   static_cast<double>(linear::nvfp4::decode_e4m3(w_fp8_h[wo + sz(c)]));
        }
        require(std::isfinite(got_v), std::string(s.tag) + ": non-finite FP8 cuBLASLt output");
        require(std::fabs(static_cast<double>(got_v) - ref_v) <= 0.04 * std::fabs(ref_v) + 0.25,
                std::string(s.tag) + ": FP8 cuBLASLt mismatch");
      }
      ++fp8_checked;
    }
  }

  int int8_checked = 0;
  {
    std::vector<std::int8_t> x_i8_h(max_qx), w_i8_h(max_qw);
    for (std::int8_t& c : x_i8_h) c = static_cast<std::int8_t>(static_cast<int>(rng.next() % 17u) - 8);
    for (std::int8_t& c : w_i8_h) c = static_cast<std::int8_t>(static_cast<int>(rng.next() % 17u) - 8);
    const DeviceBuf<std::int8_t> x_i8(x_i8_h), w_i8(w_i8_h);
    DeviceBuf<std::int32_t> y_i32(max_qy);
    for (const GemmShape& s : k_quant_shapes) {
      y_i32.poison(0xFF, stream);
      const bool ok = linear::try_dense_gemm(linear::DenseGemm{.w = w_i8.ptr,
                                                               .x = x_i8.ptr,
                                                               .y = y_i32.ptr,
                                                               .m = s.m,
                                                               .n = s.n,
                                                               .k = s.k,
                                                               .ab_type = CUDA_R_8I,
                                                               .cd_type = CUDA_R_32I,
                                                               .compute = CUBLAS_COMPUTE_32I,
                                                               .min_align = 16,
                                                               .workspace = ws.ptr,
                                                               .workspace_bytes = ws.bytes()},
                                             stream);
      require(ok, std::string(s.tag) + ": cuBLASLt INT8 returned false");
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (const std::pair<int, int> pos : {std::pair{0, 0}, std::pair{s.m - 1, s.n - 1}}) {
        std::int32_t got_v = 0;
        const std::size_t idx = sz(pos.first, s.n) + sz(pos.second);
        CUDA_CHECK(cudaMemcpy(&got_v, y_i32.ptr + idx, sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        std::int32_t ref_v = 0;
        const std::size_t xo = sz(pos.first, s.k), wo = sz(pos.second, s.k);
        for (int c = 0; c < s.k; ++c) ref_v += static_cast<std::int32_t>(x_i8_h[xo + sz(c)]) * w_i8_h[wo + sz(c)];
        require(got_v == ref_v, std::string(s.tag) + ": INT8 cuBLASLt exact mismatch");
      }
      ++int8_checked;
    }
  }

  const std::size_t note_count = perf::state().snapshot().notes.size();
  const std::string warns = perf::state().format_warnings();
  require(note_count == 0 && warns.empty(), "unexpected cuBLASLt fallback warnings: " + warns);
  std::printf("PASS kernels_fuzz part B: cuBLASLt sweep (bf16=%zu, fp8=%d, int8=%d, sm_%d)\n", k_bf16_shapes.size(),
              fp8_checked, int8_checked, facts.cc);
}

struct MatrixCaps {
  bool plain = false;
  bool swiglu = false;
  bool gelu_tanh = false;
  bool hadamard16 = false;
  bool quantize_norm = false;
  bool requires_sm120_gemm = false;
  bool requires_pre_sm90 = false;
};

constexpr MatrixCaps caps_for(linear::Format fmt, linear::Path path) {
  switch (fmt) {
    case linear::Format::bf16:
      switch (path) {
        case linear::Path::base:
        case linear::Path::w4a8: return {.plain = true, .swiglu = true, .gelu_tanh = true, .quantize_norm = false};
      }
      break;
    case linear::Format::int8:
      switch (path) {
        case linear::Path::base:
        case linear::Path::w4a8: return {.plain = true, .swiglu = true, .gelu_tanh = true, .quantize_norm = true};
      }
      break;
    case linear::Format::int4:
      switch (path) {
        case linear::Path::base:
          return {.plain = true, .swiglu = true, .gelu_tanh = true, .quantize_norm = true, .requires_pre_sm90 = true};
        case linear::Path::w4a8:
          return {.plain = true, .swiglu = true, .gelu_tanh = true, .quantize_norm = true};
      }
      break;
    case linear::Format::nvfp4:
      switch (path) {
        case linear::Path::base:
        case linear::Path::w4a8:
          return {.plain = true,
                  .swiglu = true,
                  .gelu_tanh = true,
                  .hadamard16 = true,
                  .quantize_norm = true,
                  .requires_sm120_gemm = true};
      }
      break;
    case linear::Format::int8_cb4:
      switch (path) {
        case linear::Path::base:
        case linear::Path::w4a8: return {.plain = true, .swiglu = true, .gelu_tanh = true, .quantize_norm = true};
      }
      break;
  }
  return {};
}

constexpr bool supports_input(const MatrixCaps& c, linear::Input in) {
  switch (in) {
    case linear::Input::plain: return c.plain;
    case linear::Input::swiglu: return c.swiglu;
    case linear::Input::gelu_tanh: return c.gelu_tanh;
  }
  return false;
}

std::vector<__nv_bfloat16> transform_input_f64_to_bf16(linear::Input in, const std::vector<__nv_bfloat16>& raw, int m,
                                                       int k) {
  std::vector<__nv_bfloat16> out(sz(m, k));
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < k; ++c) {
      double v = 0.0;
      switch (in) {
        case linear::Input::plain:
          v = check::scalar_f64(raw[sz(r, k) + sz(c)]);
          break;
        case linear::Input::swiglu: {
          const double g = check::scalar_f64(raw[sz(r, 2 * k) + sz(c)]);
          const double u = check::scalar_f64(raw[sz(r, 2 * k) + sz(k) + sz(c)]);
          v = (g / (1.0 + std::exp(-g))) * u;
          break;
        }
        case linear::Input::gelu_tanh: {
          const double x = check::scalar_f64(raw[sz(r, k) + sz(c)]);
          constexpr double k_sqrt_2_over_pi = 0.7978845608028654;
          v = 0.5 * x * (1.0 + std::tanh(k_sqrt_2_over_pi * (x + 0.044715 * x * x * x)));
          break;
        }
      }
      out[sz(r, k) + sz(c)] = __float2bfloat16_rn(static_cast<float>(v));
    }
  }
  return out;
}

std::vector<__nv_bfloat16> norm_mod_ref_bf16(const std::vector<__nv_bfloat16>& x, const std::vector<__nv_bfloat16>& nw,
                                             const std::vector<float>& shift, const std::vector<float>& scale, int m,
                                             int k, float eps) {
  std::vector<__nv_bfloat16> out(sz(m, k));
  for (int r = 0; r < m; ++r) {
    double ssq = 0.0;
    for (int c = 0; c < k; ++c) {
      const double xv = check::scalar_f64(x[sz(r, k) + sz(c)]);
      ssq += xv * xv;
    }
    const double inv_rms = 1.0 / std::sqrt(ssq / double(k) + double(eps));
    for (int c = 0; c < k; ++c) {
      const double xv = check::scalar_f64(x[sz(r, k) + sz(c)]);
      const double wv = check::scalar_f64(nw[sz(c)]);
      const double yv = xv * inv_rms * wv * (1.0 + double(scale[sz(c)])) + double(shift[sz(c)]);
      out[sz(r, k) + sz(c)] = __float2bfloat16_rn(static_cast<float>(yv));
    }
  }
  return out;
}

void run_cartesian_matrix(const gpu::Facts& facts, cudaStream_t stream, Rng& rng) {
  constexpr std::array<std::array<int, 3>, 3> k_shapes = {{{1, 16, 256}, {7, 48, 256}, {17, 64, 512}}};
  int cells_checked = 0;
  int rejections_checked = 0;

  for (const auto& [fmt_name, fmt] : linear::format_names) {
    for (const auto& [path_name, path] : linear::path_names) {
      const MatrixCaps caps = caps_for(fmt, path);
      const std::string fp_tag = std::string(fmt_name) + "/" + std::string(path_name);
      const bool can_run_gemm =
          (!caps.requires_sm120_gemm || facts.has_fp4) && (!caps.requires_pre_sm90 || facts.cc < 90);

      for (const auto& [in_name, input] : linear::input_names) {
        const bool ok_in = supports_input(caps, input);
        for (const auto& [m, n, k] : k_shapes) {
          const int in_cols = (input == linear::Input::swiglu) ? (2 * k) : k;
          const auto x_raw = make_snapped_sparse_bf16(rng, m, in_cols);
          const DeviceBuf<__nv_bfloat16> x_d(x_raw);
          const std::string cell = fp_tag + "/" + std::string(in_name) + " (" + std::to_string(m) + "x" +
                                   std::to_string(n) + "x" + std::to_string(k) + ")";

          if (!ok_in) {
            if (fmt == linear::Format::bf16) {
              DeviceBuf<std::uint8_t> mem(std::max<std::size_t>(256, linear::coded_bytes(fmt, input, m, k, path)));
              const std::string err =
                  check::error_of([&] { (void)linear::quantize(fmt, path, input, x_d.ptr, m, k, mem.ptr, stream); });
              require(!err.empty(), cell + ": unsupported Input must throw upfront");
              ++rejections_checked;
            } else if (fmt == linear::Format::int4) {
              const Int4HostWeight hw = test_gpu::make_int4_weight(rng, n, k, 32, 256, false, false);
              const Int4DeviceWeight dw(hw);
              DeviceBuf<std::uint8_t> mem(linear::coded_bytes(fmt, input, m, k, path));
              const std::string err = check::error_of(
                  [&] { (void)linear::quantize(fmt, path, input, x_d.ptr, m, k, mem.ptr, stream, &dw.view); });
              require(!err.empty(), cell + ": unsupported Input must throw upfront");
              ++rejections_checked;
            } else if (fmt == linear::Format::nvfp4) {
              DeviceBuf<std::uint8_t> mem(linear::coded_bytes(fmt, input, m, k, path));
              const std::string err =
                  check::error_of([&] { (void)linear::quantize(fmt, path, input, x_d.ptr, m, k, mem.ptr, stream); });
              require(!err.empty(), cell + ": unsupported Input must throw upfront");
              ++rejections_checked;
            }
            continue;
          }

          const auto x_eff = transform_input_f64_to_bf16(input, x_raw, m, k);

          if (fmt == linear::Format::bf16) {
            const auto w_h = make_snapped_sparse_bf16(rng, n, k);
            const auto ref = test_gpu::gemm_ref_f64(x_eff.data(), w_h.data(), m, n, k);
            const DeviceBuf<__nv_bfloat16> w_d(w_h);
            const std::size_t cb = linear::coded_bytes(fmt, input, m, k, path);
            DeviceBuf<std::uint8_t> mem(std::max<std::size_t>(256, cb));
            DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
            y_d.poison_nan(stream);
            const linear::Weight w{.codes = w_d.ptr, .rows = n, .cols = k};
            const linear::Coded c =
                linear::quantize(fmt, path, input, x_d.ptr, m, k, cb ? mem.ptr : nullptr, stream);
            linear::multiply(fmt, path, c, w, y_d.ptr, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            check_out(y_d.download(stream), ref, 0.02, 0.02, cell);
            ++cells_checked;
          } else if (fmt == linear::Format::int8) {
            std::vector<std::int8_t> codes(sz(n, k), 0);
            std::vector<float> row_scales(sz(n), 0.0f);
            for (int r = 0; r < n; ++r) {
              row_scales[sz(r)] = static_cast<float>(0.015625 * (1 + int(rng.next() % 4u)));
              for (int col = 0; col < k; ++col)
                if ((rng.next() % 5u) == 0u) codes[sz(r, k) + sz(col)] = static_cast<std::int8_t>(int(rng.next() % 17u) - 8);
            }
            std::vector<double> ref(sz(m, n), 0.0);
            for (int mi = 0; mi < m; ++mi) {
              const auto x_rot = oracle::rotate(test_gpu::to_f64(x_eff.data() + sz(mi, k), sz(k)));
              for (int ni = 0; ni < n; ++ni) {
                double acc = 0.0;
                for (int col = 0; col < k; ++col) acc += x_rot[sz(col)] * double(codes[sz(ni, k) + sz(col)]);
                ref[sz(mi, n) + sz(ni)] = acc * double(row_scales[sz(ni)]);
              }
            }
            const DeviceBuf<std::int8_t> wc(codes);
            const DeviceBuf<float> ws(row_scales);
            DeviceBuf<std::uint8_t> mem(linear::coded_bytes(fmt, input, m, k, path));
            DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
            mem.poison(0xFF, stream);
            y_d.poison_nan(stream);
            const linear::Weight w{.codes = wc.ptr, .scale = ws.ptr, .rows = n, .cols = k};
            const linear::Coded c = linear::quantize(fmt, path, input, x_d.ptr, m, k, mem.ptr, stream);
            linear::multiply(fmt, path, c, w, y_d.ptr, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            check_out(y_d.download(stream), ref, 0.03, 0.03, cell);
            ++cells_checked;
          } else if (fmt == linear::Format::int8_cb4) {
            std::vector<std::uint8_t> packed(sz(n, k / 2));
            std::vector<std::uint8_t> rel(sz(n, k / 16), 0x38);
            std::vector<float> channel(sz(n));
            std::vector<std::int8_t> codes(sz(n, k));
            for (int r = 0; r < n; ++r) {
              channel[sz(r)] = static_cast<float>(0.015625 * (1 + int(rng.next() % 4u)));
              for (int col = 0; col < k; col += 2) {
                const int lo = int(rng.next() % 16u);
                const int hi = int(rng.next() % 16u);
                packed[sz(r, k / 2) + sz(col / 2)] = static_cast<std::uint8_t>(lo | (hi << 4));
                codes[sz(r, k) + sz(col)] = static_cast<std::int8_t>(lo - 8);
                codes[sz(r, k) + sz(col + 1)] = static_cast<std::int8_t>(hi - 8);
              }
            }
            std::vector<double> ref(sz(m, n), 0.0);
            for (int mi = 0; mi < m; ++mi) {
              const auto x_rot = oracle::rotate(test_gpu::to_f64(x_eff.data() + sz(mi, k), sz(k)));
              for (int ni = 0; ni < n; ++ni) {
                double acc = 0.0;
                for (int col = 0; col < k; ++col) acc += x_rot[sz(col)] * double(codes[sz(ni, k) + sz(col)]);
                ref[sz(mi, n) + sz(ni)] = acc * double(channel[sz(ni)]);
              }
            }
            DeviceBuf<std::byte> wmem(linear::weight_bytes(linear::Format::int8_cb4, n, k));
            linear::Weight w = linear::int8_cb4::place(wmem.ptr, n, k);
            w.asym = linear::AsymMode::chunk;
            std::vector<std::int8_t> lut(256 * 16, 0);
            for (int c = 0; c < 16; ++c) lut[0x38 * 16 + c] = static_cast<std::int8_t>(c - 8);
            CUDA_CHECK(cudaMemcpy(w.codes, packed.data(), packed.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(const_cast<std::uint8_t*>(w.block_scale), rel.data(), rel.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(w.scale, channel.data(), channel.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(const_cast<std::int8_t*>(w.codebook_lut), lut.data(), lut.size() * sizeof(std::int8_t),
                                  cudaMemcpyHostToDevice));
            DeviceBuf<std::uint8_t> mem(linear::coded_bytes(fmt, input, m, k, path));
            DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
            const std::size_t scratch_n = linear::int8_cb4::scratch_bytes(n, k, linear::int8_cb4::Epilogue::plain);
            DeviceBuf<std::byte> scratch(scratch_n);
            mem.poison(0xFF, stream);
            y_d.poison_nan(stream);
            const linear::Coded c = linear::quantize(fmt, path, input, x_d.ptr, m, k, mem.ptr, stream);
            linear::multiply(fmt, path, c, w, y_d.ptr, stream, scratch.ptr, scratch.count);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            check_out(y_d.download(stream), ref, 0.03, 0.03, cell);
            ++cells_checked;
          } else if (fmt == linear::Format::int4) {
            if (!can_run_gemm) continue;
            const Int4HostWeight hw = test_gpu::make_int4_weight(rng, n, k, 32, 256, true, false);
            const Int4DeviceWeight dw(hw);
            std::vector<double> ref(sz(m, n), 0.0);
            for (int mi = 0; mi < m; ++mi) {
              const auto row_ref = test_gpu::oracle_row_int4(x_eff.data() + sz(mi, k), hw, path);
              std::copy(row_ref.begin(), row_ref.end(), ref.begin() + static_cast<std::ptrdiff_t>(sz(mi, n)));
            }
            DeviceBuf<std::uint8_t> mem(linear::coded_bytes(fmt, input, m, k, path));
            DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
            mem.poison(0xFF, stream);
            y_d.poison_nan(stream);
            const linear::Coded c = linear::quantize(fmt, path, input, x_d.ptr, m, k, mem.ptr, stream, &dw.view);
            linear::multiply(fmt, path, c, dw.view, y_d.ptr, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            check_out(y_d.download(stream), ref, 0.025, 0.025, cell);
            ++cells_checked;
          } else if (fmt == linear::Format::nvfp4) {
            for (int had : {0, 16}) {
              DeviceBuf<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
              const linear::Weight w = linear::nvfp4::place_weight(w_mem.ptr, n, k, had);
              std::vector<float> w_f32(sz(n, k), 0.0f);
              for (float& v : w_f32)
                if ((rng.next() % 4u) == 0u) v = static_cast<float>(int(rng.next() % 13u) - 6) * 0.125f;
              const DeviceBuf<float> w_f32_d(w_f32);
              linear::nvfp4::quantize_weight(w_f32_d.ptr, w, stream, true);

              DeviceBuf<std::uint8_t> mem(linear::coded_bytes(fmt, input, m, k, path));
              DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
              mem.poison(0xFF, stream);
              y_d.poison_nan(stream);
              const linear::Coded c = linear::quantize(fmt, path, input, x_d.ptr, m, k, mem.ptr, stream, &w);
              if (can_run_gemm) {
                std::vector<std::uint8_t> qw(sz(n, k / 2)), sw(sz(n, k / 16));
                float sw2 = 1.0f;
                linear::nvfp4::quantize_host(w_f32.data(), n, k, qw.data(), sw.data(), &sw2, had == 16, true);
                const auto x_f32 = test_gpu::to_f32(x_eff);
                std::vector<double> ref(sz(m, n), 0.0);
                if (path == linear::Path::w4a8) {
                  std::vector<std::uint8_t> qx(sz(m, k)), sx(sz(m, k / 32));
                  linear::nvfp4::quantize_mxfp8_rows_host(x_f32.data(), m, k, qx.data(), sx.data(), had == 16);
                  linear::nvfp4::gemm_a8_reference_host(qx.data(), sx.data(), qw.data(), sw.data(), sw2, m, n, k,
                                                         ref.data());
                } else {
                  std::vector<std::uint8_t> qx(sz(m, k / 2)), sx(sz(m, k / 16));
                  std::vector<float> sx2(sz(m));
                  linear::nvfp4::quantize_rows_host(x_f32.data(), m, k, qx.data(), sx.data(), sx2.data(), had == 16,
                                                    true);
                  linear::nvfp4::gemm_reference_host(qx.data(), sx.data(), sx2.data(), qw.data(), sw.data(), sw2, m, n,
                                                     k, ref.data());
                }
                linear::multiply(fmt, path, c, w, y_d.ptr, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                check_out(y_d.download(stream), ref, 0.035, 0.035, cell + " h=" + std::to_string(had));
                ++cells_checked;
              } else {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const std::string err = check::error_of([&] { linear::multiply(fmt, path, c, w, y_d.ptr, stream); });
                require(!err.empty(), cell + " h=" + std::to_string(had) + ": non-sm_120 nvfp4 GEMM must throw");
                ++rejections_checked;
              }
            }
          }
        }
      }

      // quantize_norm x norm_out in {valid, nullptr} x hadamard in {0, 16}
      constexpr int m = 7, n = 48, k = 256;
      const auto x_h = make_snapped_sparse_bf16(rng, m, k);
      std::vector<__nv_bfloat16> nw_h(sz(k), __float2bfloat16_rn(1.0f));
      std::vector<float> shift_h(sz(k), 0.05f), scale_h(sz(k), 0.1f);
      const auto x_norm_ref = norm_mod_ref_bf16(x_h, nw_h, shift_h, scale_h, m, k, 1e-5f);
      const DeviceBuf<__nv_bfloat16> nw_d(nw_h);
      const DeviceBuf<float> shift_d(shift_h), scale_d(scale_h);
      const std::vector<norm::Range> ranges_h{{0, m, 0}};
      const DeviceBuf<norm::Range> ranges_d(ranges_h);
      const linear::Norm norm_cfg{.weight = nw_d.ptr,
                                  .eps = 1e-5f,
                                  .shift = shift_d.ptr,
                                  .scale = scale_d.ptr,
                                  .stride = k,
                                  .ranges = ranges_d.ptr,
                                  .count = 1};

      if (!caps.quantize_norm) {
        DeviceBuf<__nv_bfloat16> x_d(x_h);
        DeviceBuf<std::uint8_t> mem(256);
        const std::string err = check::error_of(
            [&] { (void)linear::quantize_norm(fmt, path, norm_cfg, x_d.ptr, 0, m, k, mem.ptr, stream); });
        require(!err.empty(), fp_tag + ": unsupported quantize_norm must throw upfront");
        ++rejections_checked;
      } else if (fmt == linear::Format::int8) {
        DeviceBuf<__nv_bfloat16> x_d(x_h);
        DeviceBuf<std::uint8_t> mem(linear::int8::coded_bytes(linear::Input::plain, m, k));
        const linear::Coded c = linear::quantize_norm(fmt, path, norm_cfg, x_d.ptr, 0, m, k, mem.ptr, stream);
        std::vector<std::int8_t> wc_h(sz(n, k), 1);
        std::vector<float> ws_h(sz(n), 0.03125f);
        std::vector<double> ref(sz(m, n), 0.0);
        for (int mi = 0; mi < m; ++mi) {
          const auto x_rot = oracle::rotate(test_gpu::to_f64(x_norm_ref.data() + sz(mi, k), sz(k)));
          for (int ni = 0; ni < n; ++ni) {
            double acc = 0.0;
            for (int col = 0; col < k; ++col) acc += x_rot[sz(col)] * double(wc_h[sz(ni, k) + sz(col)]);
            ref[sz(mi, n) + sz(ni)] = acc * double(ws_h[sz(ni)]);
          }
        }
        const DeviceBuf<std::int8_t> wc(wc_h);
        const DeviceBuf<float> ws(ws_h);
        DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
        y_d.poison_nan(stream);
        const linear::Weight w{.codes = wc.ptr, .scale = ws.ptr, .rows = n, .cols = k};
        linear::multiply(fmt, path, c, w, y_d.ptr, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check_out(y_d.download(stream), ref, 0.03, 0.03, fp_tag + "/quantize_norm");
        ++cells_checked;
      } else if (fmt == linear::Format::int8_cb4) {
        DeviceBuf<__nv_bfloat16> x_d(x_h);
        DeviceBuf<std::uint8_t> mem(linear::int8::coded_bytes(linear::Input::plain, m, k));
        const linear::Coded c = linear::quantize_norm(fmt, path, norm_cfg, x_d.ptr, 0, m, k, mem.ptr, stream);
        std::vector<std::uint8_t> packed(sz(n, k / 2), 0x99);
        std::vector<std::uint8_t> rel(sz(n, k / 16), 0x38);
        std::vector<float> channel(sz(n), 0.03125f);
        std::vector<std::int8_t> codes(sz(n, k), 1);
        std::vector<double> ref(sz(m, n), 0.0);
        for (int mi = 0; mi < m; ++mi) {
          const auto x_rot = oracle::rotate(test_gpu::to_f64(x_norm_ref.data() + sz(mi, k), sz(k)));
          for (int ni = 0; ni < n; ++ni) {
            double acc = 0.0;
            for (int col = 0; col < k; ++col) acc += x_rot[sz(col)] * double(codes[sz(ni, k) + sz(col)]);
            ref[sz(mi, n) + sz(ni)] = acc * double(channel[sz(ni)]);
          }
        }
        DeviceBuf<std::byte> wmem(linear::weight_bytes(linear::Format::int8_cb4, n, k));
        linear::Weight w = linear::int8_cb4::place(wmem.ptr, n, k);
        w.asym = linear::AsymMode::chunk;
        std::vector<std::int8_t> lut(256 * 16, 0);
        lut[0x38 * 16 + 9] = 1;
        CUDA_CHECK(cudaMemcpy(w.codes, packed.data(), packed.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(const_cast<std::uint8_t*>(w.block_scale), rel.data(), rel.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(w.scale, channel.data(), channel.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(const_cast<std::int8_t*>(w.codebook_lut), lut.data(), lut.size() * sizeof(std::int8_t),
                              cudaMemcpyHostToDevice));
        DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
        const std::size_t scratch_n = linear::int8_cb4::scratch_bytes(n, k, linear::int8_cb4::Epilogue::plain);
        DeviceBuf<std::byte> scratch(scratch_n);
        y_d.poison_nan(stream);
        linear::multiply(fmt, path, c, w, y_d.ptr, stream, scratch.ptr, scratch.count);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check_out(y_d.download(stream), ref, 0.03, 0.03, fp_tag + "/quantize_norm");
        ++cells_checked;
      } else if (fmt == linear::Format::int4) {
        if (can_run_gemm) {
          const Int4HostWeight hw = test_gpu::make_int4_weight(rng, n, k, 32, 256, true, false);
          const Int4DeviceWeight dw(hw);
          std::vector<double> ref(sz(m, n), 0.0);
          for (int mi = 0; mi < m; ++mi) {
            const auto row_ref = test_gpu::oracle_row_int4(x_norm_ref.data() + sz(mi, k), hw, path);
            std::copy(row_ref.begin(), row_ref.end(), ref.begin() + static_cast<std::ptrdiff_t>(sz(mi, n)));
          }
          for (bool with_out : {true, false}) {
            DeviceBuf<__nv_bfloat16> x_d(x_h), smooth_d(sz(m, k)), y_d(sz(m, n));
            DeviceBuf<std::uint8_t> mem(linear::coded_bytes(fmt, linear::Input::plain, m, k, path));
            y_d.poison_nan(stream);
            const linear::Coded c =
                (path == linear::Path::w4a8)
                    ? linear::w4a8::quantize_norm(norm_cfg, x_d.ptr, 0, m, k, dw.view, mem.ptr,
                                                  with_out ? smooth_d.ptr : nullptr, stream)
                    : linear::int4::quantize_norm(norm_cfg, x_d.ptr, 0, m, k, dw.view, mem.ptr,
                                                  with_out ? smooth_d.ptr : nullptr, stream);
            linear::multiply(fmt, path, c, dw.view, y_d.ptr, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            check_out(y_d.download(stream), ref, 0.025, 0.025,
                      fp_tag + "/quantize_norm out=" + (with_out ? "valid" : "null"));
            ++cells_checked;
          }
          // Unfused (group=64, rank=32) with null smooth_out must throw upfront instead of dereferencing nullptr.
          const Int4HostWeight hw_unf = test_gpu::make_int4_weight(rng, n, k, 32, 64, false, false);
          const Int4DeviceWeight dw_unf(hw_unf);
          DeviceBuf<__nv_bfloat16> x_d(x_h);
          DeviceBuf<std::uint8_t> mem(test_gpu::int4_coded_bytes(path, m, k, 32, 64));
          const std::string err = check::error_of([&] {
            if (path == linear::Path::w4a8)
              (void)linear::w4a8::quantize_norm(norm_cfg, x_d.ptr, 0, m, k, dw_unf.view, mem.ptr, nullptr, stream);
            else
              (void)linear::int4::quantize_norm(norm_cfg, x_d.ptr, 0, m, k, dw_unf.view, mem.ptr, nullptr, stream);
          });
          require(!err.empty(), fp_tag + ": unfused quantize_norm with null smooth_out must throw upfront");
          ++rejections_checked;
        }
      } else if (fmt == linear::Format::nvfp4) {
        for (int had : {0, 16}) {
          for (bool with_out : {true, false}) {
            DeviceBuf<__nv_bfloat16> x_d(x_h), norm_out_d(sz(m, k));
            DeviceBuf<std::uint8_t> mem(linear::coded_bytes(fmt, linear::Input::plain, m, k, path));
            DeviceBuf<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
            const linear::Weight w0 = linear::nvfp4::place_weight(w_mem.ptr, n, k, had);
            (void)linear::quantize_norm(fmt, path, norm_cfg, x_d.ptr, 0, m, k, mem.ptr, stream, &w0,
                                        with_out ? norm_out_d.ptr : nullptr);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (with_out) {
              const auto got_n = norm_out_d.download(stream);
              check_out(got_n, test_gpu::to_f64(x_norm_ref.data(), x_norm_ref.size()), 0.02, 0.02,
                        fp_tag + "/quantize_norm h=" + std::to_string(had));
            }
            ++cells_checked;
          }
          // rank=32 + norm_out=nullptr must reject on non-sm_120 and on Path::w4a8.
          DeviceBuf<__nv_bfloat16> x_d(x_h);
          DeviceBuf<std::uint8_t> w_r32_mem(linear::nvfp4::weight_bytes(n, k, false, 32));
          const linear::Weight w_r32 = linear::nvfp4::place_weight(w_r32_mem.ptr, n, k, had, false, 32);
          DeviceBuf<std::uint8_t> mem_r32(linear::nvfp4::coded_bytes(linear::Input::plain, m, k, path, 32));
          const bool expect_null_ok = facts.has_fp4 && (path == linear::Path::base);
          if (!expect_null_ok) {
            const std::string err = check::error_of([&] {
              (void)linear::nvfp4::quantize_norm(norm_cfg, x_d.ptr, 0, m, k, w_r32, mem_r32.ptr, nullptr, stream, path);
            });
            require(!err.empty(), fp_tag + " h=" + std::to_string(had) +
                                      ": nvfp4 quantize_norm rank=32 with null norm_out must reject upfront");
            ++rejections_checked;
          }
        }
        // Invalid hadamard=32 must throw upfront.
        DeviceBuf<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
        const std::string bad_had = check::error_of([&] { (void)linear::nvfp4::place_weight(w_mem.ptr, n, k, 32); });
        require(!bad_had.empty(), fp_tag + ": invalid hadamard=32 must throw upfront");
        ++rejections_checked;
      }
    }
  }

  std::printf("PASS kernels_fuzz part C: Cartesian matrix (%d verified cells, %d upfront rejections, sm_%d)\n",
              cells_checked, rejections_checked, facts.cc);
}

}  // namespace

int main() {
  const std::uint64_t seed = resolve_fuzz_seed();
  std::printf("INFO kernels_fuzz: seed=0x%016llx (override with TELA_FUZZ_SEED)\n",
              static_cast<unsigned long long>(seed));
  return test_gpu::run("kernels_fuzz", [seed] {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const gpu::Facts facts = gpu::read(dev);
    const gpu::Stream stream = gpu::Stream::create(true);
    Rng rng{seed};
    run_quant_fuzz(facts, stream.get(), rng);
    run_cublaslt_sweep(facts, stream.get(), rng);
    run_cartesian_matrix(facts, stream.get(), rng);
  });
}
