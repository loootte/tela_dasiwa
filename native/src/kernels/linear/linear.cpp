#include "kernels/linear/linear.h"

#include "core/math.h"
#include "core/os.h"
#include "kernels/linear/asym_w4a8.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace tela::linear {
namespace {

[[noreturn]] inline void unreachable() {
#if defined(_MSC_VER)
  __assume(0);
#else
  __builtin_unreachable();
#endif
}

enum class Kind : std::uint8_t { bf16, int8, int4, w4a8, nvfp4, int8_cb4 };

constexpr Kind kind_of(Format format, Path path) {
  switch (format) {
    case Format::bf16: return Kind::bf16;
    case Format::int8: return Kind::int8;
    case Format::int4: return path == Path::w4a8 ? Kind::w4a8 : Kind::int4;
    case Format::nvfp4: return Kind::nvfp4;
    case Format::int8_cb4: return Kind::int8_cb4;
  }
  unreachable();
}

constexpr std::size_t code_row_bytes(Format format, int cols) {
  switch (format) {
    case Format::bf16: return std::size_t(cols) * 2;
    case Format::int8: return std::size_t(cols);
    case Format::int4:
    case Format::nvfp4:
    case Format::int8_cb4: return std::size_t(cols / 2);
  }
  unreachable();
}

}

std::size_t weight_bytes(Format format, int rows, int cols) {
  const std::size_t codes = std::size_t(rows) * cols;
  switch (format) {
    case Format::int8: return round_up(codes, 256) + round_up(std::size_t(rows) * sizeof(float), 256);
    case Format::bf16: return codes * sizeof(__nv_bfloat16);
    case Format::int4: return int4::weight_bytes(rows, cols, int4::default_rank, int4::default_group_size);
    case Format::nvfp4: return nvfp4::weight_bytes(rows, cols);
    case Format::int8_cb4: return int8_cb4::weight_bytes(rows, cols);
  }
  unreachable();
}

Weight slice_rows(const Weight& w, Format format, int row_begin, int count) {
  if (row_begin < 0 || count <= 0 || row_begin + count > w.rows || (row_begin % 128) != 0 || (count % 128) != 0)
    throw std::invalid_argument("linear::slice_rows: invalid row slice");
  Weight out = w;
  out.rows = count;
  if (w.bias) out.bias = w.bias + row_begin;
  if (w.codes) {
    const std::size_t row_bytes = code_row_bytes(format, w.cols);
    out.codes = static_cast<std::byte*>(w.codes) + std::size_t(row_begin) * row_bytes;
  }
  if (format == Format::int8) {
    if (w.scale) out.scale = w.scale + row_begin;
  } else if (format == Format::int8_cb4) {
    if (w.scale) out.scale = w.scale + row_begin;
    if (w.block_scale) out.block_scale = w.block_scale + std::size_t(row_begin) * std::size_t(w.cols / 16);
  } else if (format == Format::int4 || format == Format::nvfp4) {
    if (format == Format::int4 && w.w_scale) out.w_scale = w.w_scale + row_begin;
    if (format == Format::nvfp4 && w.block_scale)
      out.block_scale = w.block_scale + std::size_t(row_begin) * sizeof(std::uint32_t);
    if (w.lora_up && w.rank > 0) out.lora_up = w.lora_up + std::size_t(row_begin) * w.rank;
    out.scale_stride = w.scale_stride > 0 ? w.scale_stride : w.rows;
  }
  return out;
}

std::size_t coded_bytes(Format format, Input input, int rows, int cols, Path path) {
  switch (kind_of(format, path)) {
    case Kind::bf16: return bf16::coded_bytes(input, rows, cols);
    case Kind::int8:
    case Kind::int8_cb4: return int8::coded_bytes(input, rows, cols);
    case Kind::int4: return int4::coded_bytes(input, rows, cols);
    case Kind::w4a8: return w4a8::coded_bytes(input, rows, cols);
    case Kind::nvfp4: return nvfp4::coded_bytes(input, rows, cols, path, nvfp4::k_default_rank);
  }
  unreachable();
}

Coded quantize(Format format, Path path, Input input, const __nv_bfloat16* x, int rows, int cols, void* memory,
               cudaStream_t stream, const Weight* w) {
  switch (kind_of(format, path)) {
    case Kind::bf16: return bf16::quantize(input, x, rows, cols, memory, stream);
    case Kind::int8:
    case Kind::int8_cb4: return int8::quantize(input, x, rows, cols, memory, stream);
    case Kind::int4:
      if (!w) throw std::invalid_argument("int4 quantize requires Weight (for smooth_scale and lora_down)");
      return int4::quantize(input, x, rows, cols, *w, memory, stream);
    case Kind::w4a8:
      if (!w) throw std::invalid_argument("w4a8 quantize requires Weight (for smooth_scale and lora_down)");
      return w4a8::quantize(input, x, rows, cols, *w, memory, stream);
    case Kind::nvfp4:
      return w ? nvfp4::quantize(input, x, rows, cols, *w, memory, stream, path)
               : nvfp4::quantize(input, x, rows, cols, memory, stream, 0, nullptr, path);
  }
  unreachable();
}

Coded quantize_norm(Format format, Path path, const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols,
                    void* memory, cudaStream_t stream, const Weight* w, __nv_bfloat16* smooth_out) {
  switch (kind_of(format, path)) {
    case Kind::bf16:
      throw std::invalid_argument("bf16 rows have no fused norm: their plain input is a view of x, so norm::modulate writes it");
    case Kind::int8:
    case Kind::int8_cb4: return int8::quantize_norm(norm, x, begin, rows, cols, memory, stream);
    case Kind::int4:
      if (!w || !smooth_out) throw std::invalid_argument("int4 quantize_norm requires Weight and smooth_out scratch buffer");
      return int4::quantize_norm(norm, x, begin, rows, cols, *w, memory, smooth_out, stream);
    case Kind::w4a8:
      if (!w || !smooth_out) throw std::invalid_argument("w4a8 quantize_norm requires Weight and smooth_out scratch buffer");
      return w4a8::quantize_norm(norm, x, begin, rows, cols, *w, memory, smooth_out, stream);
    case Kind::nvfp4:
      return w ? nvfp4::quantize_norm(norm, x, begin, rows, cols, *w, memory, smooth_out, stream, path)
               : nvfp4::quantize_norm(norm, x, begin, rows, cols, memory, stream, 0, nullptr, path);
  }
  unreachable();
}

void multiply(Format format, Path path, const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  switch (kind_of(format, path)) {
    case Kind::bf16: return bf16::multiply(x, w, y, stream);
    case Kind::int8: return int8::multiply(x, w, y, stream);
    case Kind::int8_cb4: return int8_cb4::multiply(x, w, y, stream);
    case Kind::int4: return int4::multiply(x, w, y, stream);
    case Kind::w4a8: return w4a8::multiply(x, w, y, stream);
    case Kind::nvfp4: return nvfp4::multiply(x, w, y, stream, path);
  }
}

void multiply_gate(Format format, Path path, const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  switch (kind_of(format, path)) {
    case Kind::bf16: throw std::invalid_argument("bf16 multiply_gate is not supported: use multiply then norm::gate");
    case Kind::int8: return int8::multiply_gate(x, w, gate, stream);
    case Kind::int8_cb4: return int8_cb4::multiply_gate(x, w, gate, stream);
    case Kind::int4: return int4::multiply_gate(x, w, gate, stream);
    case Kind::w4a8: return w4a8::multiply_gate(x, w, gate, stream);
    case Kind::nvfp4: return nvfp4::multiply_gate(x, w, gate, stream, path);
  }
}

void multiply_swiglu(Format format, Path path, const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  switch (kind_of(format, path)) {
    case Kind::bf16: throw std::invalid_argument("bf16 multiply_swiglu is not supported: use multiply then quantize(swiglu)");
    case Kind::int8: return int8::multiply_swiglu(x, w, y, stream);
    case Kind::int8_cb4: return int8_cb4::multiply_swiglu(x, w, y, stream);
    case Kind::int4: return int4::multiply_swiglu(x, w, y, stream);
    case Kind::w4a8: return w4a8::multiply_swiglu(x, w, y, stream);
    case Kind::nvfp4: return nvfp4::multiply_swiglu(x, w, y, stream, path);
  }
}

const char* swiglu_quant_gate_tag(SwiGLUQuantGate gate) {
  switch (gate) {
    case SwiGLUQuantGate::ready: return "ready";
    case SwiGLUQuantGate::old_arch: return "cc<80";
    case SwiGLUQuantGate::small_smem: return "small_smem";
    case SwiGLUQuantGate::unsupported_format: return "format";
    case SwiGLUQuantGate::unknown: return "unknown";
  }
  unreachable();
}

SwiGLUQuantGate swiglu_quant_gate(Format format, Path path, int group_size) {
  const Kind kind = kind_of(format, path);
  if (kind == Kind::bf16 || kind == Kind::nvfp4) return SwiGLUQuantGate::unsupported_format;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return SwiGLUQuantGate::unknown;
  }
  if (kind == Kind::int8 || kind == Kind::int8_cb4)
    return device_sm(dev) >= 80 ? SwiGLUQuantGate::ready : SwiGLUQuantGate::old_arch;
  const int need = kind == Kind::w4a8
                       ? int(w4a8::k_swiglu_quant_smem_bytes)
                       : int(group_size == 128 ? int4::k_swiglu_quant128_smem_bytes
                                               : int4::k_swiglu_quant256_smem_bytes);
  return device_smem_optin_bytes(dev) >= need ? SwiGLUQuantGate::ready : SwiGLUQuantGate::small_smem;
}

void quantize_weight(Format format, const float* w, std::optional<std::uint64_t> seed, const Weight& out, cudaStream_t stream) {
  switch (format) {
    case Format::int8: return int8::quantize_weight(w, seed, out, stream);
    case Format::bf16: return bf16::quantize_weight(w, out, stream);
    case Format::int8_cb4:
      throw std::invalid_argument("int8_cb4 weights are loaded from asym_w4a8_int8 checkpoints, not quantize_weight");
    case Format::int4:
      throw std::invalid_argument("int4 weights require SVDQuant calibration (calibrate_int4) or pre-calibrated checkpoint");
    case Format::nvfp4:
      throw std::invalid_argument(
          "nvfp4 weights require SmoothQuant+AWQ calibration (nvfp4::calibrate_weight) or pre-calibrated checkpoint");
  }
}

void dequantize_weight(Format format, const Weight& w, float* out, cudaStream_t stream) {
  switch (format) {
    case Format::int8: return int8::dequantize_weight(w, out, stream);
    case Format::bf16: return bf16::dequantize_weight(w, out, stream);
    case Format::int8_cb4:
      throw std::invalid_argument(
          "int8_cb4 dequantize_weight would rotate ConvRot-256 weights a second time; fold uses the host original-domain path");
    case Format::int4: throw std::invalid_argument("int4 dequantize_weight is not supported");
    case Format::nvfp4: return nvfp4::dequantize_weight(w, out, stream);
  }
}

namespace int8_cb4 {
namespace {

Runtime g_runtime = Runtime::int8;
bool g_cli = false;
bool g_env = false;

std::string lower_copy(std::string_view text) {
  std::string out(text);
  for (char& c : out)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return out;
}

Runtime parse_token(std::string_view text) {
  const std::string low = lower_copy(text);
  std::string_view s = low;
  constexpr std::string_view k_prefix = "asym_w4a8:";
  if (s.starts_with(k_prefix)) s.remove_prefix(k_prefix.size());
  if (s == "int8" || s == "phase1") return Runtime::int8;
  if (s == "chunk" || s == "2a") return Runtime::chunk;
  if (s == "fused" || s == "2b" || s == "packed") return Runtime::fused;
  throw std::invalid_argument(
      "TELA_ASYM_W4A8 / --quant dit=asym_w4a8:<mode> must be int8, chunk (2a), or fused (2b); got '" +
      std::string(text) + "'");
}

}

Runtime parse_runtime(std::string_view text) { return parse_token(text); }

const char* runtime_name(Runtime runtime) {
  switch (runtime) {
    case Runtime::int8: return "int8";
    case Runtime::chunk: return "chunk";
    case Runtime::fused: return "fused";
  }
  return "int8";
}

void set_runtime(Runtime runtime) {
  g_runtime = runtime;
  g_cli = true;
}

Runtime runtime() {
  if (!g_cli && !g_env) {
    g_env = true;
    const std::string env = os::env_var("TELA_ASYM_W4A8");
    if (!env.empty()) g_runtime = parse_token(env);
  }
  return g_runtime;
}

std::size_t weight_bytes(int rows, int cols) {
  if (rows < 0 || cols < 0 || (cols > 0 && (cols % 16) != 0))
    throw std::invalid_argument("int8_cb4 weight_bytes: rows >= 0 and cols a non-negative multiple of 16");
  const std::size_t codes = round_up(std::size_t(rows) * std::size_t(cols / 2), std::size_t(256));
  const std::size_t rel = round_up(std::size_t(rows) * std::size_t(cols / 16), std::size_t(256));
  const std::size_t channel = round_up(std::size_t(rows) * sizeof(float), std::size_t(256));
  return codes + rel + channel + std::size_t(4096);
}

Weight place(void* memory, int rows, int cols) {
  auto* p = static_cast<std::byte*>(memory);
  Weight w;
  w.rows = rows;
  w.cols = cols;
  w.group_size = 16;
  w.codes = p;
  p += round_up(std::size_t(rows) * std::size_t(cols / 2), std::size_t(256));
  w.block_scale = reinterpret_cast<const std::uint8_t*>(p);
  p += round_up(std::size_t(rows) * std::size_t(cols / 16), std::size_t(256));
  w.scale = reinterpret_cast<float*>(p);
  p += round_up(std::size_t(rows) * sizeof(float), std::size_t(256));
  w.codebook_lut = reinterpret_cast<const std::int8_t*>(p);
  return w;
}

std::size_t scratch_bytes(int rows, int cols, Epilogue epilogue) {
  if (rows <= 0 || cols <= 0) return 0;
  int code_rows = rows;
  int y_cols = 0;
  int scale_rows = 0;
  if (epilogue == Epilogue::plain) {
    code_rows = chunk_of(rows);
    y_cols = code_rows;
  } else if (epilogue == Epilogue::swiglu) {
    const int half = rows / 2;
    const int hc = half > 0 ? chunk_of(half) : 0;
    code_rows = std::max(hc * 2, 0);
    y_cols = hc;
    scale_rows = hc * 2;
  }
  const std::size_t codes = round_up(std::size_t(code_rows) * std::size_t(cols), std::size_t(256));
  const std::size_t scales = round_up(std::size_t(scale_rows) * sizeof(float), std::size_t(256));
  const std::size_t bias = round_up(std::size_t(scale_rows) * sizeof(__nv_bfloat16), std::size_t(256));
  const std::size_t ytmp =
      round_up(std::size_t(k_m_chunk) * std::size_t(y_cols) * sizeof(__nv_bfloat16), std::size_t(256));
  return codes + scales + bias + ytmp;
}

void reserve_workspace(std::size_t) {}
void release_workspace() noexcept {}

void multiply(const Coded&, const Weight&, __nv_bfloat16*, cudaStream_t) {
  throw std::runtime_error("int8_cb4 multiply requires the packed GEMM runtime");
}
void multiply_gate(const Coded&, const Weight&, const Gate&, cudaStream_t) {
  throw std::runtime_error("int8_cb4 multiply_gate requires the packed GEMM runtime");
}
void multiply_swiglu(const Coded&, const Weight&, __nv_bfloat16*, cudaStream_t) {
  throw std::runtime_error("int8_cb4 multiply_swiglu requires the packed GEMM runtime");
}

}

}
