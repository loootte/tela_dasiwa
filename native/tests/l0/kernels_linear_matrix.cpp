#include "check.h"
#include "core/check.h"
#include "int8_oracle.h"
#include "kernels/linear/asym_w4a8.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "nvfp4_oracle.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int4DeviceWeight;
using test_gpu::Int4HostWeight;
using test_gpu::Rng;
using test_gpu::sz;

constexpr int k_rows = 32;
constexpr int k_cols = 256;
constexpr int k_out_rows = 128;

struct Entry {
  const char* label;
  linear::Format format;
  linear::Path path;
  int nvfp4_rank;
};

constexpr Entry k_formats[] = {
    {"int8/base", linear::Format::int8, linear::Path::base, 0},
    {"int8_cb4/base", linear::Format::int8_cb4, linear::Path::base, 0},
    {"int4/base", linear::Format::int4, linear::Path::base, 0},
    {"int4/w4a8", linear::Format::int4, linear::Path::w4a8, 0},
    {"nvfp4/base", linear::Format::nvfp4, linear::Path::base, 0},
    {"nvfp4/w4a8", linear::Format::nvfp4, linear::Path::w4a8, 0},
    {"nvfp4-r32/base", linear::Format::nvfp4, linear::Path::base, 32},
    {"nvfp4-r32/w4a8", linear::Format::nvfp4, linear::Path::w4a8, 32},
    {"bf16/base", linear::Format::bf16, linear::Path::base, 0},
};

constexpr linear::Input k_inputs[] = {
    linear::Input::plain,
    linear::Input::swiglu,
    linear::Input::gelu_tanh,
};

const char* input_name(linear::Input input) {
  switch (input) {
    case linear::Input::plain: return "plain";
    case linear::Input::swiglu: return "swiglu";
    case linear::Input::gelu_tanh: return "gelu_tanh";
  }
  return "unknown";
}

double gelu_tanh_f64(double x) {
  constexpr double k_sqrt_2_over_pi = 0.79788456080286535588;
  return 0.5 * x * (1.0 + std::tanh(k_sqrt_2_over_pi * (x + 0.044715 * x * x * x)));
}

std::vector<double> reference_act_f64(linear::Input input, const std::vector<__nv_bfloat16>& x, int rows, int cols) {
  switch (input) {
    case linear::Input::plain: return test_gpu::to_f64(x.data(), sz(rows, cols));
    case linear::Input::swiglu: return test_gpu::swiglu_host(x.data(), rows, cols);
    case linear::Input::gelu_tanh: {
      std::vector<double> out(sz(rows, cols));
      for (std::size_t i = 0; i < out.size(); ++i) out[i] = gelu_tanh_f64(test_gpu::scalar_f64(x[i]));
      return out;
    }
  }
  throw std::logic_error("unhandled linear::Input");
}

std::vector<float> to_f32_vec(const std::vector<double>& src) {
  std::vector<float> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = static_cast<float>(src[i]);
  return out;
}

std::vector<__nv_bfloat16> to_bf16_vec(const std::vector<double>& src) {
  std::vector<__nv_bfloat16> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = __float2bfloat16_rn(static_cast<float>(src[i]));
  return out;
}

struct Result {
  bool ok = false;
  bool rejected = false;
  double rel_l2 = 0.0;
  std::string detail;
};

Result verify_bf16(linear::Input input, const DeviceBuf<__nv_bfloat16>& x_dev, const std::vector<double>& act_ref) {
  const std::size_t bytes = linear::coded_bytes(linear::Format::bf16, input, k_rows, k_cols, linear::Path::base);
  DeviceBuf<std::uint8_t> mem(bytes);
  const linear::Coded coded =
      linear::quantize(linear::Format::bf16, linear::Path::base, input, x_dev.ptr, k_rows, k_cols, mem.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto got = test_gpu::download_vec<__nv_bfloat16>(coded.codes, sz(k_rows, k_cols));
  const double rel = test_gpu::rel_l2(got, act_ref, true);
  return {rel <= 1.0e-2, false, rel, "coded"};
}

Result verify_int8(linear::Input input, const DeviceBuf<__nv_bfloat16>& x_dev, const std::vector<double>& act_ref,
                   Rng& rng) {
  const std::size_t bytes = linear::coded_bytes(linear::Format::int8, input, k_rows, k_cols, linear::Path::base);
  DeviceBuf<std::uint8_t> mem(bytes);
  const linear::Coded coded =
      linear::quantize(linear::Format::int8, linear::Path::base, input, x_dev.ptr, k_rows, k_cols, mem.ptr, 0);
  const auto w_f32 = test_gpu::rand_f32(rng, sz(k_out_rows, k_cols), 0.1);
  const test_gpu::Int8DeviceWeight dw(w_f32, k_out_rows, k_cols);
  DeviceBuf<__nv_bfloat16> y_dev(sz(k_rows, k_out_rows));
  linear::multiply(linear::Format::int8, linear::Path::base, coded, dw.view, y_dev.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto qx = test_gpu::download_vec<std::int8_t>(coded.codes, sz(k_rows, k_cols));
  const auto sx = test_gpu::download_vec<float>(coded.scale, sz(k_rows));
  std::vector<double> deq_x(sz(k_rows, k_cols)), rot_ref(sz(k_rows, k_cols));
  std::vector<std::vector<double>> act_rows;
  act_rows.reserve(sz(k_rows));
  for (int r = 0; r < k_rows; ++r) {
    std::vector<double> row(act_ref.begin() + std::ptrdiff_t(sz(r, k_cols)),
                            act_ref.begin() + std::ptrdiff_t(sz(r + 1, k_cols)));
    const auto rot = oracle::rotate(row);
    for (int c = 0; c < k_cols; ++c) {
      const std::size_t idx = sz(r, k_cols) + sz(c);
      deq_x[idx] = double(qx[idx]) * double(sx[sz(r)]);
      rot_ref[idx] = rot[sz(c)];
    }
    act_rows.push_back(std::move(row));
  }
  const double rel_q = test_gpu::rel_l2(deq_x, rot_ref, true);

  const auto w_codes = test_gpu::download_vec<std::int8_t>(dw.view.codes, sz(k_out_rows, k_cols));
  const auto w_scale = test_gpu::download_vec<float>(dw.view.scale, sz(k_out_rows));
  const auto ref = oracle::products(act_rows, w_codes.data(), w_scale.data(), k_out_rows, k_cols, {});
  const double rel_y = test_gpu::rel_l2(y_dev.download(), ref.exact, true);
  const double worst = std::max(rel_q, rel_y);
  return {rel_q <= 2.0e-2 && rel_y <= 2.0e-2, false, worst, "quant+gemm"};
}

Result verify_int8_cb4(linear::Input input, const DeviceBuf<__nv_bfloat16>& x_dev, const std::vector<double>& act_ref,
                       Rng& rng) {
  const std::size_t bytes = linear::coded_bytes(linear::Format::int8_cb4, input, k_rows, k_cols, linear::Path::base);
  DeviceBuf<std::uint8_t> mem(bytes);
  const linear::Coded coded = linear::quantize(linear::Format::int8_cb4, linear::Path::base, input, x_dev.ptr, k_rows,
                                               k_cols, mem.ptr, 0);
  std::vector<std::uint8_t> packed(sz(k_out_rows, k_cols / 2));
  std::vector<std::uint8_t> rel(sz(k_out_rows, k_cols / 16), 0x38);
  std::vector<float> channel(sz(k_out_rows));
  std::vector<std::int8_t> codes(sz(k_out_rows, k_cols));
  for (int r = 0; r < k_out_rows; ++r) {
    channel[sz(r)] = static_cast<float>(0.01 + 0.001 * (rng.next() % 9u));
    for (int col = 0; col < k_cols; col += 2) {
      const int lo = int(rng.next() % 16u);
      const int hi = int(rng.next() % 16u);
      packed[sz(r, k_cols / 2) + sz(col / 2)] = static_cast<std::uint8_t>(lo | (hi << 4));
      codes[sz(r, k_cols) + sz(col)] = static_cast<std::int8_t>(lo - 8);
      codes[sz(r, k_cols) + sz(col + 1)] = static_cast<std::int8_t>(hi - 8);
    }
  }
  DeviceBuf<std::byte> wmem(linear::weight_bytes(linear::Format::int8_cb4, k_out_rows, k_cols));
  linear::Weight w = linear::int8_cb4::place(wmem.ptr, k_out_rows, k_cols);
  w.asym = linear::AsymMode::chunk;
  std::vector<std::int8_t> lut(256 * 16, 0);
  for (int c = 0; c < 16; ++c) lut[0x38 * 16 + c] = static_cast<std::int8_t>(c - 8);
  CUDA_CHECK(cudaMemcpy(w.codes, packed.data(), packed.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(const_cast<std::uint8_t*>(w.block_scale), rel.data(), rel.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(w.scale, channel.data(), channel.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(const_cast<std::int8_t*>(w.codebook_lut), lut.data(), lut.size() * sizeof(std::int8_t),
                        cudaMemcpyHostToDevice));
  const std::size_t scratch_n =
      linear::int8_cb4::scratch_bytes(k_out_rows, k_cols, linear::int8_cb4::Epilogue::plain);
  DeviceBuf<std::byte> scratch(scratch_n);
  DeviceBuf<__nv_bfloat16> y_dev(sz(k_rows, k_out_rows));
  linear::multiply(linear::Format::int8_cb4, linear::Path::base, coded, w, y_dev.ptr, 0, scratch.ptr, scratch.count);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto qx = test_gpu::download_vec<std::int8_t>(coded.codes, sz(k_rows, k_cols));
  const auto sx = test_gpu::download_vec<float>(coded.scale, sz(k_rows));
  std::vector<double> deq_x(sz(k_rows, k_cols)), rot_ref(sz(k_rows, k_cols));
  std::vector<std::vector<double>> act_rows;
  act_rows.reserve(sz(k_rows));
  for (int r = 0; r < k_rows; ++r) {
    std::vector<double> row(act_ref.begin() + std::ptrdiff_t(sz(r, k_cols)),
                            act_ref.begin() + std::ptrdiff_t(sz(r + 1, k_cols)));
    const auto rot = oracle::rotate(row);
    for (int c = 0; c < k_cols; ++c) {
      const std::size_t idx = sz(r, k_cols) + sz(c);
      deq_x[idx] = double(qx[idx]) * double(sx[sz(r)]);
      rot_ref[idx] = rot[sz(c)];
    }
    act_rows.push_back(std::move(row));
  }
  const double rel_q = test_gpu::rel_l2(deq_x, rot_ref, true);
  const auto ref = oracle::products(act_rows, codes.data(), channel.data(), k_out_rows, k_cols, {});
  const double rel_y = test_gpu::rel_l2(y_dev.download(), ref.exact, true);
  const double worst = std::max(rel_q, rel_y);
  return {rel_q <= 2.0e-2 && rel_y <= 2.0e-2, false, worst, "quant+cb4"};
}

Result verify_int4(linear::Path path, linear::Input input, const DeviceBuf<__nv_bfloat16>& x_dev,
                   const std::vector<double>& act_ref, Rng& rng) {
  const Int4HostWeight hw = test_gpu::make_int4_weight(rng, k_out_rows, k_cols, 32, 256, false);
  const Int4DeviceWeight dw(hw);
  const std::size_t bytes = linear::coded_bytes(linear::Format::int4, input, k_rows, k_cols, path);
  DeviceBuf<std::uint8_t> mem(bytes);
  const linear::Coded coded =
      linear::quantize(linear::Format::int4, path, input, x_dev.ptr, k_rows, k_cols, mem.ptr, 0, &dw.view);
  DeviceBuf<__nv_bfloat16> y_dev(sz(k_rows, k_out_rows));
  linear::multiply(linear::Format::int4, path, coded, dw.view, y_dev.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto y_got = y_dev.download();
  const auto act_bf16 = to_bf16_vec(act_ref);
  std::vector<double> y_ref(sz(k_rows, k_out_rows));
  for (int r = 0; r < k_rows; ++r) {
    const auto row_ref = test_gpu::oracle_row_int4(act_bf16.data() + sz(r, k_cols), hw, path);
    for (int c = 0; c < k_out_rows; ++c) y_ref[sz(r, k_out_rows) + sz(c)] = row_ref[sz(c)];
  }
  const double rel = test_gpu::rel_l2(y_got, y_ref, true);
  return {rel <= 1.0e-2, false, rel, "quant+gemm"};
}

Result verify_nvfp4(linear::Path path, int rank, linear::Input input, const DeviceBuf<__nv_bfloat16>& x_dev,
                    const std::vector<double>& act_ref, Rng& rng) {
  const std::size_t w_bytes = linear::nvfp4::weight_bytes(k_out_rows, k_cols, false, rank);
  DeviceBuf<std::uint8_t> w_mem(w_bytes);
  const linear::Weight w = linear::nvfp4::place_weight(w_mem.ptr, k_out_rows, k_cols, 0, false, rank);
  std::vector<__nv_bfloat16> ld_h;
  if (rank > 0) {
    ld_h = test_gpu::rand_bf16(rng, sz(rank, k_cols), 0.2);
    test_gpu::upload_vec(const_cast<__nv_bfloat16*>(w.lora_down), ld_h);
  }
  const std::size_t bytes =
      rank > 0 ? linear::nvfp4::coded_bytes(input, k_rows, k_cols, path, rank)
               : linear::coded_bytes(linear::Format::nvfp4, input, k_rows, k_cols, path);
  DeviceBuf<std::uint8_t> mem(bytes);
  const linear::Coded coded =
      rank > 0 ? linear::nvfp4::quantize(input, x_dev.ptr, k_rows, k_cols, w, mem.ptr, 0, path)
               : linear::quantize(linear::Format::nvfp4, path, input, x_dev.ptr, k_rows, k_cols, mem.ptr, 0, &w);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto act_f32 = to_f32_vec(act_ref);
  double rel_q = 0.0;
  if (path == linear::Path::w4a8) {
    const auto qx = test_gpu::download_vec<std::uint8_t>(coded.codes, sz(k_rows, k_cols));
    const int k64 = linear::nvfp4::scale_k64_count(k_cols);
    const auto sx_p = test_gpu::download_vec<std::uint16_t>(coded.block_scale, sz(k64, coded.scale_stride));
    std::vector<double> deq(sz(k_rows, k_cols));
    for (int r = 0; r < k_rows; ++r) {
      for (int b32 = 0; b32 < k_cols / 32; ++b32) {
        const std::uint16_t pair = sx_p[sz(b32 >> 1, coded.scale_stride) + sz(r)];
        const std::uint8_t sf = static_cast<std::uint8_t>((b32 & 1) ? (pair >> 8) : (pair & 0xFFu));
        const double sc = double(linear::nvfp4::decode_ue8m0(sf));
        for (int j = 0; j < 32; ++j) {
          const std::size_t idx = sz(r, k_cols) + sz(b32 * 32 + j);
          deq[idx] = double(linear::nvfp4::decode_e4m3(qx[idx])) * sc;
        }
      }
    }
    rel_q = test_gpu::rel_l2(deq, act_ref, true);
  } else {
    const auto qx_got = test_gpu::download_vec<std::uint8_t>(coded.codes, sz(k_rows, k_cols / 2));
    const int k64 = linear::nvfp4::scale_k64_count(k_cols);
    const auto sx_p = test_gpu::download_vec<std::uint8_t>(coded.block_scale, sz(k64, coded.scale_stride) * 4u);
    const auto sx2_got = test_gpu::download_vec<float>(coded.scale, sz(k_rows));
    std::vector<std::uint8_t> sx_got(sz(k_rows, k_cols / 16));
    linear::nvfp4::unpack_scales_host(sx_p.data(), sx_got.data(), k_rows, k_cols);
    std::vector<std::uint8_t> qx_ref(sz(k_rows, k_cols / 2)), sx_ref(sz(k_rows, k_cols / 16));
    std::vector<float> sx2_ref(sz(k_rows)), deq_got(sz(k_rows, k_cols)), deq_ref(sz(k_rows, k_cols));
    linear::nvfp4::quantize_rows_host(act_f32.data(), k_rows, k_cols, qx_ref.data(), sx_ref.data(), sx2_ref.data(),
                                      false, true);
    for (int r = 0; r < k_rows; ++r) {
      linear::nvfp4::dequantize_host(qx_got.data() + sz(r, k_cols / 2), sx_got.data() + sz(r, k_cols / 16),
                                     sx2_got[sz(r)], 1, k_cols, deq_got.data() + sz(r, k_cols), false);
      linear::nvfp4::dequantize_host(qx_ref.data() + sz(r, k_cols / 2), sx_ref.data() + sz(r, k_cols / 16),
                                     sx2_ref[sz(r)], 1, k_cols, deq_ref.data() + sz(r, k_cols), false);
    }
    rel_q = test_gpu::rel_l2(deq_got, deq_ref, true);
  }

  double rel_lora = 0.0;
  if (rank > 0) {
    const auto got_t = test_gpu::download_vec<__nv_bfloat16>(coded.lora_t, sz(k_rows, rank));
    const auto ref_t = test_gpu::gemm_ref_f64(act_ref.data(), ld_h.data(), k_rows, rank, k_cols);
    rel_lora = test_gpu::rel_l2(got_t, ref_t, true);
  }
  const double lim_q = (path == linear::Path::w4a8) ? 5.0e-2 : 2.0e-2;
  const bool pass = rel_q <= lim_q && (rank == 0 || rel_lora <= 2.0e-2);
  return {pass, false, std::max(rel_q, rel_lora), rank > 0 ? "coded+lora_t" : "coded"};
}

Result run_cell(const Entry& e, linear::Input input, const DeviceBuf<__nv_bfloat16>& x_dev,
                const std::vector<double>& act_ref, Rng& rng) {
  try {
    switch (e.format) {
      case linear::Format::bf16: return verify_bf16(input, x_dev, act_ref);
      case linear::Format::int8: return verify_int8(input, x_dev, act_ref, rng);
      case linear::Format::int8_cb4: return verify_int8_cb4(input, x_dev, act_ref, rng);
      case linear::Format::int4: return verify_int4(e.path, input, x_dev, act_ref, rng);
      case linear::Format::nvfp4: return verify_nvfp4(e.path, e.nvfp4_rank, input, x_dev, act_ref, rng);
    }
  } catch (const std::invalid_argument& ex) {
    return {true, true, 0.0, std::string("invalid_argument: ") + ex.what()};
  } catch (const std::runtime_error& ex) {
    if (cudaPeekAtLastError() != cudaSuccess) {
      return {false, false, 0.0, std::string("CUDA error: ") + ex.what()};
    }
    return {true, true, 0.0, std::string("runtime_error: ") + ex.what()};
  }
  return {false, false, 0.0, "unhandled format"};
}

}  // namespace

int main(int argc, char** argv) {
  std::string filter;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--filter" && i + 1 < argc) filter = argv[++i];
  }

  return test_gpu::run("kernels_linear_matrix", [&] {
    Rng rng{2026};
    const auto x_plain_h = test_gpu::rand_bf16_g4(rng, sz(k_rows, k_cols), 1.5, -0.3);
    const auto x_swiglu_h = test_gpu::rand_bf16_g4(rng, sz(k_rows, 2 * k_cols), 1.5, -0.3);
    const DeviceBuf<__nv_bfloat16> x_plain_dev(x_plain_h);
    const DeviceBuf<__nv_bfloat16> x_swiglu_dev(x_swiglu_h);

    int passed = 0, rejected = 0, failed = 0;
    for (const Entry& e : k_formats) {
      for (const linear::Input input : k_inputs) {
        const std::string tag = std::string(e.label) + " x " + input_name(input);
        if (!filter.empty() && tag.find(filter) == std::string::npos) continue;
        const auto& x_h = (input == linear::Input::swiglu) ? x_swiglu_h : x_plain_h;
        const auto& x_d = (input == linear::Input::swiglu) ? x_swiglu_dev : x_plain_dev;
        const auto act_ref = reference_act_f64(input, x_h, k_rows, k_cols);
        const Result r = run_cell(e, input, x_d, act_ref, rng);
        if (r.ok) {
          ++passed;
          if (r.rejected) {
            ++rejected;
            std::printf("  PASS (rejected) %-28s  %s\n", tag.c_str(), r.detail.c_str());
          } else {
            std::printf("  PASS (exact)    %-28s  rel_l2=%.3e (%s)\n", tag.c_str(), r.rel_l2, r.detail.c_str());
          }
        } else {
          ++failed;
          std::printf("  FAIL            %-28s  rel_l2=%.3e (%s)\n", tag.c_str(), r.rel_l2, r.detail.c_str());
        }
      }
    }
    std::printf("linear matrix summary: %d passed (%d rejected cleanly), %d failed\n", passed, rejected, failed);
    require(failed == 0, "linear Format x Input matrix had " + std::to_string(failed) + " failure(s)");
  });
}
