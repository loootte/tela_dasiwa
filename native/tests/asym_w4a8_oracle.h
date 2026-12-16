#pragma once

#include "core/cast.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::test::asym_w4a8 {

inline constexpr int k_codebook = 16;
inline constexpr int k_group = 16;
inline constexpr int k_lut_scales = 256;

inline int nibble(std::uint8_t packed, int k) noexcept {
  return (k & 1) ? static_cast<int>((packed >> 4) & 0x0Fu) : static_cast<int>(packed & 0x0Fu);
}

inline int round_i8(float x) noexcept {
  if (!std::isfinite(x)) return 0;
  const float q = std::nearbyint(x);
  if (q > 127.f) return 127;
  if (q < -127.f) return -127;
  return static_cast<int>(q);
}

inline std::int8_t round_i8_code(float codebook_level, float s_rel) noexcept {
  return static_cast<std::int8_t>(round_i8(codebook_level * s_rel));
}

struct View {
  const std::uint8_t* packed = nullptr;
  const float* codebook = nullptr;
  const float* s_channel = nullptr;
  const std::uint8_t* s_rel_fp8 = nullptr;
  const float* s_rel_f32 = nullptr;
  int rows = 0;
  int cols = 0;
  int group = k_group;
};

inline float s_rel_at(const View& v, int row, int k) noexcept {
  const int groups = v.cols / v.group;
  const std::size_t i = static_cast<std::size_t>(row) * static_cast<std::size_t>(groups) + static_cast<std::size_t>(k / v.group);
  if (v.s_rel_f32) return v.s_rel_f32[i];
  return decode_e4m3(v.s_rel_fp8[i]);
}

inline int code_at(const View& v, int row, int k) noexcept {
  const std::size_t i = static_cast<std::size_t>(row) * static_cast<std::size_t>(v.cols / 2) + static_cast<std::size_t>(k / 2);
  return nibble(v.packed[i], k);
}

inline void grouped_int8(const View& v, std::int8_t* codes, float* scale) noexcept {
  for (int n = 0; n < v.rows; ++n) {
    if (scale) scale[n] = v.s_channel[n];
    std::int8_t* dst = codes + static_cast<std::size_t>(n) * static_cast<std::size_t>(v.cols);
    for (int k = 0; k < v.cols; ++k) dst[k] = round_i8_code(v.codebook[code_at(v, n, k)], s_rel_at(v, n, k));
  }
}

inline void dequant_fp32(const View& v, float* out) noexcept {
  for (int n = 0; n < v.rows; ++n) {
    float* dst = out + static_cast<std::size_t>(n) * static_cast<std::size_t>(v.cols);
    for (int k = 0; k < v.cols; ++k)
      dst[k] = v.codebook[code_at(v, n, k)] * v.s_channel[n] * s_rel_at(v, n, k);
  }
}

inline void build_lut(const float codebook[k_codebook], std::int8_t* lut) noexcept {
  for (int b = 0; b < k_lut_scales; ++b) {
    const float s = decode_e4m3(static_cast<std::uint8_t>(b));
    std::int8_t* row = lut + static_cast<std::size_t>(b) * k_codebook;
    for (int c = 0; c < k_codebook; ++c) row[c] = round_i8_code(codebook[c], s);
  }
}

inline std::int8_t lut_at(const std::int8_t* lut, std::uint8_t scale_byte, int code) noexcept {
  return lut[static_cast<std::size_t>(scale_byte) * k_codebook + static_cast<std::size_t>(code)];
}

}
