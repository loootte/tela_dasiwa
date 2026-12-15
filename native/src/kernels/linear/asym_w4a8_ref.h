#pragma once

// asym_w4a8_int8 host layout. Even k is the low nibble. Grouped INT8 is
// clamp(round_half_even(codebook[code] * s_rel), -127, 127); s_channel is the row scale.
// Do not run int8::quantize_weight on these values: that applies ConvRot-256 again.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace tela::linear::asym_w4a8 {
namespace ref {

inline constexpr int k_codebook = 16;
inline constexpr int k_group = 16;
inline constexpr int k_convrot = 256;
inline constexpr int k_lut_scales = 256;
inline constexpr int k_lut_bytes = k_lut_scales * k_codebook;

inline float fp8_e4m3_to_f32(std::uint8_t code) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(code) & 0x80u) << 24;
  const std::uint8_t mag = static_cast<std::uint8_t>(code & 0x7Fu);
  auto bits = [](std::uint32_t u) noexcept {
    float f = 0.f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  };
  if (mag == 0x7Fu) return bits(sign | 0x7fc00000u);
  const std::uint32_t exp = (mag >> 3) & 0xFu;
  const std::uint32_t mant = mag & 0x7u;
  if (exp == 0u) {
    const float sub = static_cast<float>(mant) * (1.0f / 512.0f);
    std::uint32_t u = 0;
    std::memcpy(&u, &sub, sizeof(u));
    return bits(sign | u);
  }
  return bits(sign | ((exp + 120u) << 23) | (mant << 20));
}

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
  const int g = k / v.group;
  const int groups = v.cols / v.group;
  const std::size_t i = static_cast<std::size_t>(row) * static_cast<std::size_t>(groups) + static_cast<std::size_t>(g);
  if (v.s_rel_f32) return v.s_rel_f32[i];
  return fp8_e4m3_to_f32(v.s_rel_fp8[i]);
}

inline int code_at(const View& v, int row, int k) noexcept {
  const std::size_t i = static_cast<std::size_t>(row) * static_cast<std::size_t>(v.cols / 2) + static_cast<std::size_t>(k / 2);
  return nibble(v.packed[i], k);
}

inline void grouped_int8(const View& v, std::int8_t* codes, float* scale) noexcept {
  for (int n = 0; n < v.rows; ++n) {
    if (scale) scale[n] = v.s_channel[n];
    std::int8_t* dst = codes + static_cast<std::size_t>(n) * static_cast<std::size_t>(v.cols);
    for (int k = 0; k < v.cols; ++k) {
      const int code = code_at(v, n, k);
      dst[k] = round_i8_code(v.codebook[code], s_rel_at(v, n, k));
    }
  }
}

inline void dequant_fp32(const View& v, float* out) noexcept {
  for (int n = 0; n < v.rows; ++n) {
    float* dst = out + static_cast<std::size_t>(n) * static_cast<std::size_t>(v.cols);
    for (int k = 0; k < v.cols; ++k) {
      const int code = code_at(v, n, k);
      dst[k] = v.codebook[code] * v.s_channel[n] * s_rel_at(v, n, k);
    }
  }
}

inline void build_lut(const float codebook[k_codebook], std::int8_t* lut) noexcept {
  for (int b = 0; b < k_lut_scales; ++b) {
    const float s = fp8_e4m3_to_f32(static_cast<std::uint8_t>(b));
    std::int8_t* row = lut + static_cast<std::size_t>(b) * k_codebook;
    for (int c = 0; c < k_codebook; ++c) row[c] = round_i8_code(codebook[c], s);
  }
}

inline std::int8_t lut_at(const std::int8_t* lut, std::uint8_t scale_byte, int code) noexcept {
  return lut[static_cast<std::size_t>(scale_byte) * k_codebook + static_cast<std::size_t>(code)];
}

}
}
