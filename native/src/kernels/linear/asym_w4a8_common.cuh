#pragma once

#include <cstdint>

namespace tela::linear::int8_cb4 {

// Four consecutive K values, even k in the low nibble of the DaSiWa byte.
// `row` is one K-tile in smem: 64 code bytes then 8 FP8 scale bytes (stride 80).
// The four int8s are packed little-endian, which is the order mma.m16n8k32 consumes
// for the sign-magnitude kernel's fragment slots (those slots are consecutive K).
__device__ __forceinline__ std::uint32_t lut_k4(const std::uint8_t* row, const std::int8_t* lut, int k0) {
  std::uint32_t out = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int k = k0 + j;
    const std::uint8_t byte = row[k >> 1];
    const int nib = (k & 1) ? static_cast<int>((byte >> 4) & 0x0Fu) : static_cast<int>(byte & 0x0Fu);
    const std::uint8_t scale = row[64 + (k >> 4)];
    const auto v = static_cast<std::uint8_t>(lut[static_cast<int>(scale) * 16 + nib]);
    out |= static_cast<std::uint32_t>(v) << (8 * j);
  }
  return out;
}

}
