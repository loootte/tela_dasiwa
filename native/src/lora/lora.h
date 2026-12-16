#pragma once

#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tela::lora {

enum class Apply : std::uint8_t { fold, branch };
inline constexpr std::pair<std::string_view, Apply> apply_names[] = {{"fold", Apply::fold}, {"branch", Apply::branch}};

enum class AdapterKind : std::uint8_t { lora, kron, loha, diff };
enum class BranchKind : std::uint8_t { kernel, shadow_fold };

struct File {
  std::filesystem::path path;
  float strength = 1.f;
  Apply apply = Apply::fold;
};

struct Linear {
  std::string key;
  int rows = 0;
  int cols = 0;
  int base_rows = 0;
  BranchKind branch = BranchKind::kernel;
  bool has_bias = false;
  int skip_in_cols = 0;
};

struct Alias {
  std::string target_key;
  int row_offset = 0;
  bool swap_up_halves = false;
};

struct KeyPolicy {
  const void* ctx = nullptr;
  std::optional<Alias> (*alias)(const void* ctx, std::string_view raw_key) = nullptr;
  bool (*is_overlay)(const void* ctx, std::string_view tensor_name) = nullptr;
  bool (*is_external_adapter)(const void* ctx, std::string_view tensor_name) = nullptr;
  std::string_view (*unmatched_hint)(const void* ctx, std::string_view tensor_name) = nullptr;
};

struct Factors {
  AdapterKind kind = AdapterKind::lora;
  int out_rows = 0;
  int row_offset = 0;
  float scale = 0.f;
  float alpha_scale = 1.f;
  float strength = 1.f;
  const float* dora_scale = nullptr;
  bool dora_input_axis = false;

  struct Lora {
    const __nv_bfloat16* a;
    const __nv_bfloat16* b;
    int rank;
  };
  struct Kron {
    const __nv_bfloat16* w1;
    const __nv_bfloat16* w2;
    int r1, c1, r2, c2;
    bool swap_halves;
  };
  struct Loha {
    const __nv_bfloat16 *w1_a, *w1_b, *w2_a, *w2_b;
    int r1, r2;
  };
  struct Diff {
    const __nv_bfloat16* delta;
  };
  union {
    Lora lora;
    Kron kron;
    Loha loha;
    Diff diff;
  };

  constexpr Factors() noexcept : lora{} {}

  static Factors make_lora(const __nv_bfloat16* a, const __nv_bfloat16* b, int rank, int out_rows, float scale,
                           float alpha_scale, float strength, int row_offset = 0, const float* dora_scale = nullptr,
                           bool dora_input_axis = false) noexcept {
    Factors f{};
    f.kind = AdapterKind::lora;
    f.out_rows = out_rows;
    f.row_offset = row_offset;
    f.scale = scale;
    f.alpha_scale = alpha_scale;
    f.strength = strength;
    f.dora_scale = dora_scale;
    f.dora_input_axis = dora_input_axis;
    f.lora = {a, b, rank};
    return f;
  }

  static Factors make_kron(const __nv_bfloat16* w1, const __nv_bfloat16* w2, int r1, int c1, int r2, int c2,
                           bool swap_halves, float scale, float alpha_scale, float strength, int row_offset = 0,
                           const float* dora_scale = nullptr, bool dora_input_axis = false) noexcept {
    Factors f{};
    f.kind = AdapterKind::kron;
    f.out_rows = r1 * r2;
    f.row_offset = row_offset;
    f.scale = scale;
    f.alpha_scale = alpha_scale;
    f.strength = strength;
    f.dora_scale = dora_scale;
    f.dora_input_axis = dora_input_axis;
    f.kron = {w1, w2, r1, c1, r2, c2, swap_halves};
    return f;
  }

  static Factors make_loha(const __nv_bfloat16* w1_a, const __nv_bfloat16* w1_b, const __nv_bfloat16* w2_a,
                           const __nv_bfloat16* w2_b, int r1, int r2, int out_rows, float scale, float alpha_scale,
                           float strength, int row_offset = 0, const float* dora_scale = nullptr,
                           bool dora_input_axis = false) noexcept {
    Factors f{};
    f.kind = AdapterKind::loha;
    f.out_rows = out_rows;
    f.row_offset = row_offset;
    f.scale = scale;
    f.alpha_scale = alpha_scale;
    f.strength = strength;
    f.dora_scale = dora_scale;
    f.dora_input_axis = dora_input_axis;
    f.loha = {w1_a, w1_b, w2_a, w2_b, r1, r2};
    return f;
  }

  static Factors make_diff(const __nv_bfloat16* delta, int out_rows, float scale, float strength, int row_offset = 0,
                           const float* dora_scale = nullptr, bool dora_input_axis = false) noexcept {
    Factors f{};
    f.kind = AdapterKind::diff;
    f.out_rows = out_rows;
    f.row_offset = row_offset;
    f.scale = scale;
    f.alpha_scale = 1.f;
    f.strength = strength;
    f.dora_scale = dora_scale;
    f.dora_input_axis = dora_input_axis;
    f.diff = {delta};
    return f;
  }
};
static_assert(std::is_default_constructible_v<Factors>);
static_assert(std::is_trivially_copyable_v<Factors>);

struct HostFactors {
  std::vector<std::byte> storage;
  std::vector<Factors> items;
  HostFactors() = default;
  HostFactors(const HostFactors&) = delete;
  HostFactors& operator=(const HostFactors&) = delete;
  HostFactors(HostFactors&&) noexcept = default;
  HostFactors& operator=(HostFactors&&) noexcept = default;
};

struct FileStats {
  std::size_t matched_adapters = 0;
  std::size_t skipped_tensors = 0;
  std::uint64_t matched_params = 0;
  std::uint64_t skipped_params = 0;
  std::vector<std::string> skipped_samples;
};

struct Stack {
  struct Impl;
  std::vector<File> files;
  std::vector<Safetensors> maps;
  std::vector<FileStats> stats;
  std::unique_ptr<Impl> impl;
  Stack();
  ~Stack();
  Stack(const Stack&) = delete;
  Stack& operator=(const Stack&) = delete;
  Stack(Stack&&) noexcept;
  Stack& operator=(Stack&&) noexcept;
};

enum class KeyRole : std::uint8_t {
  lora_down, lora_up, lora_mid,
  lokr_w1, lokr_w2, lokr_w1_a, lokr_w1_b, lokr_w2_a, lokr_w2_b, lokr_t2,
  hada_w1_a, hada_w1_b, hada_w2_a, hada_w2_b, hada_t1, hada_t2,
  diff, diff_b, alpha, dora_scale,
};

struct ParsedKey {
  std::string_view stem;
  std::string_view adapter_name;
  KeyRole role = KeyRole::lora_down;
};

std::optional<ParsedKey> parse_adapter_key(std::string_view name) noexcept;
std::string_view strip_prefixes(std::string_view sv) noexcept;
inline bool eq_sep(std::string_view input, std::string_view dotted, bool under) noexcept {
  if (!under) return input == dotted;
  if (input.size() != dotted.size()) return false;
  for (std::size_t i = 0; i < dotted.size(); ++i) {
    if (input[i] != (dotted[i] == '.' ? '_' : dotted[i])) return false;
  }
  return true;
}
float resolve_scale(const Safetensors& map, const std::filesystem::path& path, std::string_view stem,
                    std::string_view adapter_name, int rank, float strength);

Stack open(std::span<const File> files, std::span<const Linear> linears, KeyPolicy policy = {});
bool has_entries(const Stack& stack, Apply apply, std::string_view key) noexcept;
bool has_bias_entries(const Stack& stack, Apply apply, std::string_view key) noexcept;
std::size_t factor_bytes(const Stack& stack, Apply apply, std::string_view key);
std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key, void* memory,
                                  cudaStream_t stream, PinnedUploader* uploader = nullptr);
std::vector<Factors> read_factors_host(const Stack& stack, Apply apply, std::string_view key, std::byte* host_dst,
                                       std::uintptr_t va_base, PinnedUploader* uploader = nullptr);
HostFactors read_host(const Stack& stack, Apply apply, std::string_view key);
void fold_bias(const Stack& stack, Apply apply, std::string_view key, std::span<float> host_bias);

Factors rebase(Factors f, std::uintptr_t old_base, std::uintptr_t new_base) noexcept;
std::uint64_t hash(const Factors& f) noexcept;
bool try_slice_factors(std::span<const Factors> src, int row_begin, int count, std::vector<Factors>& dst);

void fold(float* w, int rows, int cols, std::span<const Factors> factors, cudaStream_t stream,
          void* scratch = nullptr, std::size_t scratch_bytes = 0);
std::uint32_t seed_of(std::string_view key);

inline bool can_branch_down(std::span<const Factors> factors, int full_out_rows = 0) noexcept {
  for (const Factors& f : factors) {
    if (f.scale == 0.f) continue;
    if (f.kind != AdapterKind::lora || f.dora_scale != nullptr) return false;
    if (f.lora.rank <= 0) continue;
    if (f.row_offset != 0) return false;
    if (full_out_rows > 0 && f.out_rows != full_out_rows) return false;
  }
  return true;
}

std::size_t branch_scratch_bytes(std::span<const Factors> factors, int rows, int cols,
                                 linear::Input input = linear::Input::plain, bool gated = true, int out_cols = 0);
std::size_t down_scratch_bytes(std::span<const Factors> factors, int rows);
int branch_down(std::span<const Factors> factors, const __nv_bfloat16* x, int rows, int cols, void* scratch,
                linear::SwiGLUBranch* out, int max_out, cudaStream_t stream);
void branch(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
            __nv_bfloat16* y, void* scratch, cudaStream_t stream, int out_cols = 0);
struct BranchSlice {
  int first;
  __nv_bfloat16* y;
};
bool can_share_down(std::span<const Factors> factors, int cols, int out_cols) noexcept;
void branch_slices(const Factors& factor, const __nv_bfloat16* x, int rows, int cols, int width,
                   std::span<const BranchSlice> slices, void* scratch, cudaStream_t stream);
bool try_branch_swiglu(std::span<const Factors> factors, const __nv_bfloat16* x, int rows, int cols,
                       __nv_bfloat16* fc1, __nv_bfloat16* out, void* scratch, cudaStream_t stream, int out_cols);
void branch_gate(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                 const linear::Gate& gate, void* scratch, cudaStream_t stream, int out_cols = 0);

}
