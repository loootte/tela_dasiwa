#pragma once

#include "kernels/linear/linear.h"

#include <cstddef>
#include <cstdint>

namespace tela::linear::int8_cb4 {

inline constexpr int k_m_chunk = 4096;

inline int chunk_of(int n) noexcept {
  if (n <= 0) return 0;
  for (int c : {2048, 1024, 512, 256, 128})
    if (n % c == 0) return c;
  return n;
}

std::size_t weight_bytes(int rows, int cols);
Weight place(void* memory, int rows, int cols);

enum class Epilogue : std::uint8_t { plain, gate, swiglu };

std::size_t scratch_bytes(int rows, int cols, Epilogue epilogue);

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream, void* scratch,
              std::size_t scratch_bytes);
void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream, void* scratch,
                   std::size_t scratch_bytes);
void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream, void* scratch,
                     std::size_t scratch_bytes);

}
