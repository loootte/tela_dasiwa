#pragma once

#include "kernels/linear/linear.h"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace tela::linear::int8_cb4 {

// Packed asym_w4a8_int8 weight layout. int8=phase1, chunk=2a, fused=2b (gate/swiglu stay 2a).
enum class Runtime : std::uint8_t { int8, chunk, fused };

Runtime runtime();
void set_runtime(Runtime runtime);
const char* runtime_name(Runtime runtime);
Runtime parse_runtime(std::string_view text);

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
void reserve_workspace(std::size_t bytes);
void release_workspace() noexcept;

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream);
void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);

}
