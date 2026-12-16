#pragma once

#include <cstdint>

namespace tela::linear::int8_cb4 {

// k0 is a multiple of 4, so one group scale and two packed bytes cover the fragment (layout).
__device__ __forceinline__ std::uint32_t lut_k4(const std::uint8_t* row, const std::int8_t* lut, int k0) {
  const std::int8_t* lut_row = lut + static_cast<int>(row[64 + (k0 >> 4)]) * 16;
  const std::uint8_t b0 = row[k0 >> 1];
  const std::uint8_t b1 = row[(k0 >> 1) + 1];
  const std::uint32_t n0 = static_cast<std::uint8_t>(lut_row[b0 & 0x0Fu]);
  const std::uint32_t n1 = static_cast<std::uint8_t>(lut_row[(b0 >> 4) & 0x0Fu]);
  const std::uint32_t n2 = static_cast<std::uint8_t>(lut_row[b1 & 0x0Fu]);
  const std::uint32_t n3 = static_cast<std::uint8_t>(lut_row[(b1 >> 4) & 0x0Fu]);
  return n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
}

}
