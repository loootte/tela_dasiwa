#pragma once

#include "core/os.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>

namespace tela::vram {

constexpr std::size_t k_ctx_overhead_bytes = std::size_t(450) << 20;
constexpr std::size_t k_min_safety_bytes = std::size_t(128) << 20;
constexpr std::size_t k_max_safety_bytes = std::size_t(512) << 20;
constexpr std::size_t k_wddm_tier_high_bytes = std::size_t(15) << 30;
constexpr std::size_t k_wddm_tier_mid_bytes = std::size_t(19) << 29;
constexpr std::size_t k_wddm_tier_low_bytes = std::size_t(11) << 29;
constexpr std::size_t k_wddm_floor_high_bytes = std::size_t(1280) << 20;
constexpr std::size_t k_wddm_floor_mid_bytes = std::size_t(960) << 20;
constexpr std::size_t k_wddm_floor_low_bytes = std::size_t(640) << 20;
constexpr std::size_t k_wddm_floor_min_bytes = std::size_t(448) << 20;

constexpr std::size_t sat_add(std::size_t a, std::size_t b) noexcept {
  return a > std::numeric_limits<std::size_t>::max() - b ? std::numeric_limits<std::size_t>::max() : a + b;
}
constexpr std::size_t sat_sub(std::size_t a, std::size_t b) noexcept { return a > b ? a - b : 0; }
constexpr std::size_t safety_bytes(std::size_t raw, bool is_wddm = false) noexcept {
  if (!is_wddm) return std::clamp(raw / 16, k_min_safety_bytes, k_max_safety_bytes);
  if (raw >= k_wddm_tier_high_bytes) return k_wddm_floor_high_bytes;
  if (raw >= k_wddm_tier_mid_bytes) return k_wddm_floor_mid_bytes;
  if (raw >= k_wddm_tier_low_bytes) return k_wddm_floor_low_bytes;
  return k_wddm_floor_min_bytes;
}
constexpr std::size_t budget_from_raw(std::size_t raw, bool is_wddm = false) noexcept {
  return sat_sub(raw, safety_bytes(raw, is_wddm));
}
constexpr std::size_t usable_from_free(std::size_t cuda_free_bytes, std::size_t nvml_free_bytes, bool has_nvml_free,
                                       std::size_t owned_bytes, std::size_t cap_bytes,
                                       std::size_t fixed_bytes = 0, bool is_wddm = false,
                                       std::size_t total_bytes = 0) noexcept {
  const std::size_t free_bytes = has_nvml_free ? std::min(cuda_free_bytes, nvml_free_bytes) : cuda_free_bytes;
  const std::size_t hw = sat_add(free_bytes, owned_bytes);
  if (!is_wddm) {
    const std::size_t raw = cap_bytes > 0 ? std::min(hw, sat_sub(cap_bytes, k_ctx_overhead_bytes)) : hw;
    return sat_sub(budget_from_raw(raw), fixed_bytes);
  }
  const std::size_t hw_tier = total_bytes > 0 ? total_bytes : hw;
  const std::size_t hw_budget = sat_sub(hw, safety_bytes(hw_tier, true));
  if (cap_bytes == 0) return sat_sub(hw_budget, fixed_bytes);
  const std::size_t cap_raw = sat_sub(cap_bytes, k_ctx_overhead_bytes);
  const std::size_t cap_budget = sat_sub(cap_raw, safety_bytes(cap_bytes, true));
  return sat_sub(std::min(hw_budget, cap_budget), fixed_bytes);
}

std::size_t usable_bytes(int device, std::size_t owned_bytes, std::size_t cap_bytes, std::size_t fixed_bytes = 0);
std::size_t usable_bytes_or_fallback(int device, std::size_t owned_bytes, std::size_t cap_bytes,
                                     std::size_t fixed_bytes = 0);
std::size_t self_used_bytes(int device = -1) noexcept;
bool is_unified_memory(int device = -1) noexcept;
bool is_wddm_device(int device = -1) noexcept;
os::HostBudget probe_host_budget(int device = -1) noexcept;
int fit_resident(std::size_t avail_bytes, std::span<const std::size_t> block_bytes,
                 std::span<const std::size_t> extra_block_bytes = {}) noexcept;

struct RingPlan {
  int resident_layers = 0;
  int ring_slots = 0;
};

struct Option {
  std::size_t fixed_bytes = 0, workspace_bytes = 0, ring_bytes = 0;
  std::span<const std::size_t> extra_block_bytes{};
  double extra_ms = 0, non_overlap_ms = 0;
  bool allow_graph = true;
};
struct Pick { int index = -1, resident_blocks = 0; std::size_t peak_bytes = 0; };

Pick pick(std::size_t budget_bytes, std::span<const std::size_t> block_bytes, std::span<const Option> options,
          double pcie_gbps, double block_compute_ms) noexcept;
RingPlan pick_ring_plan(std::size_t avail_bytes, std::span<const std::size_t> layer_bytes,
                        std::size_t ring_slot_bytes, double pcie_gbps, double block_compute_ms) noexcept;

}
