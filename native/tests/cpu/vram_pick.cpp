#include "check.h"
#include "models/common/vram.h"

#include <array>
#include <cstddef>
#include <limits>
#include <vector>

namespace {

using check::require;
namespace vram = tela::vram;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;

void check_safety_curve() {
  require(vram::safety_bytes(0) == vram::k_min_safety_bytes, "safety min clamp at 0");
  require(vram::safety_bytes(1 * GiB) == vram::k_min_safety_bytes, "safety min clamp at 1 GiB");
  require(vram::safety_bytes(3 * GiB) == 192 * MiB, "safety at 3 GiB must be 192 MiB");
  require(vram::safety_bytes(4 * GiB) == 256 * MiB, "safety at 4 GiB must be 256 MiB");
  require(vram::safety_bytes(8 * GiB) == 512 * MiB, "safety at 8 GiB must be 512 MiB");
  require(vram::safety_bytes(24 * GiB) == vram::k_max_safety_bytes, "safety max clamp at 24 GiB");
}

void check_roomy_32gb_fast_path() {
  std::vector<std::size_t> blocks(50, 370 * MiB);
  const std::vector<vram::Option> opts{
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 2900 * MiB, .ring_bytes = 740 * MiB, .extra_ms = 0.0},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1700 * MiB, .ring_bytes = 740 * MiB, .extra_ms = 2.0},
  };
  const std::size_t budget = 32 * GiB - vram::k_ctx_overhead_bytes - vram::k_max_safety_bytes;
  const vram::Pick p = vram::pick(budget, blocks, opts, 24.0, 8.0);
  require(p.index == 0, "32 GB must pick baseline option 0");
  require(p.resident_blocks == 50, "32 GB must keep 50/50 resident");
  require(p.peak_bytes == 5 * MiB + 50 * 370 * MiB + 2900 * MiB, "32 GB peak excludes ring");
}

void check_24gb_snap_to_50_with_branch() {
  std::vector<std::size_t> blocks(50, 370 * MiB);
  std::vector<std::size_t> branch(50, 16 * MiB);
  const std::vector<vram::Option> opts{
      {.fixed_bytes = 5 * MiB + 800 * MiB, .workspace_bytes = 2950 * MiB, .ring_bytes = 740 * MiB,
       .extra_ms = 0.0, .allow_graph = true},
      {.fixed_bytes = 5 * MiB + 800 * MiB, .workspace_bytes = 1750 * MiB, .ring_bytes = 740 * MiB,
       .extra_ms = 2.0, .allow_graph = true},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1750 * MiB, .ring_bytes = 772 * MiB,
       .extra_block_bytes = branch, .extra_ms = 2.5, .allow_graph = false},
  };
  const std::size_t budget = 21500 * MiB;
  const vram::Pick p = vram::pick(budget, blocks, opts, 24.0, 8.0);
  require(p.index == 1, "24 GB int8+branch must pick qkv_chunk=2048 resident-branch option");
  require(p.resident_blocks == 50, "24 GB int8+branch must snap to 50/50 resident");
}

void check_mid_tier_residency_lift() {
  std::vector<std::size_t> blocks(50, 370 * MiB);
  std::vector<std::size_t> branch(50, 16 * MiB);
  const std::vector<vram::Option> opts{
      {.fixed_bytes = 5 * MiB + 800 * MiB, .workspace_bytes = 2950 * MiB, .ring_bytes = 740 * MiB,
       .extra_ms = 0.0, .allow_graph = true},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1750 * MiB, .ring_bytes = 772 * MiB,
       .extra_block_bytes = branch, .extra_ms = 2.5, .allow_graph = false},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1750 * MiB, .ring_bytes = 306 * MiB,
       .extra_block_bytes = branch, .extra_ms = 2.5, .non_overlap_ms = 1.5, .allow_graph = false},
  };
  for (std::size_t tier_gb : {12, 8, 6}) {
    const std::size_t raw = tier_gb * GiB - vram::k_ctx_overhead_bytes;
    const std::size_t budget = raw - vram::safety_bytes(raw);
    const vram::Pick base = vram::pick(budget, blocks, std::span(opts).subspan(0, 1), 24.0, 8.0);
    const vram::Pick best = vram::pick(budget, blocks, opts, 24.0, 8.0);
    require(best.index > 0, "mid-tier must select levered option");
    require(best.resident_blocks > base.resident_blocks, "mid-tier must increase resident blocks");
  }
}

void check_sub3gb_ref2va_and_720p() {
  std::vector<std::size_t> blocks(50, 370 * MiB);
  std::vector<std::size_t> branch(50, 16 * MiB);
  const std::size_t raw = 3 * GiB - vram::k_ctx_overhead_bytes;
  const std::size_t budget = raw - vram::safety_bytes(raw);

  const std::vector<vram::Option> ref2va_opts{
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1790 * MiB, .ring_bytes = 758 * MiB,
       .extra_block_bytes = branch, .extra_ms = 2.5},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1490 * MiB, .ring_bytes = 306 * MiB,
       .extra_block_bytes = branch, .extra_ms = 6.0, .non_overlap_ms = 1.5},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1200 * MiB, .ring_bytes = 306 * MiB,
       .extra_block_bytes = branch, .extra_ms = 16.0, .non_overlap_ms = 1.5},
  };
  const vram::Pick p1 = vram::pick(budget, blocks, ref2va_opts, 24.0, 8.0);
  require(p1.index == 1, "3 GB Ref2VA should pick G=2 linear_2slot");
  require(p1.resident_blocks < 50, "3 GB Ref2VA must stream non-resident blocks");
  require(p1.peak_bytes + vram::k_ctx_overhead_bytes <= 3 * GiB, "3 GB Ref2VA peak <= 3 GiB");

  const std::vector<vram::Option> hd_opts{
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 2500 * MiB, .ring_bytes = 306 * MiB, .extra_ms = 6.0},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1800 * MiB, .ring_bytes = 306 * MiB, .extra_ms = 16.0},
  };
  const vram::Pick p2 = vram::pick(budget, blocks, hd_opts, 24.0, 12.0);
  require(p2.index == 1, "3 GB 720p 124f should pick G=4 linear_2slot");
  require(p2.peak_bytes + vram::k_ctx_overhead_bytes <= 3 * GiB, "3 GB 720p 124f peak <= 3 GiB");
}

void check_qwen3vl_and_vae_empty_blocks() {
  const std::vector<vram::Option> qwen_opts{
      {.fixed_bytes = 0, .workspace_bytes = 900 * MiB, .ring_bytes = 976 * MiB, .extra_ms = 0.0},
      {.fixed_bytes = 0, .workspace_bytes = 340 * MiB, .ring_bytes = 976 * MiB, .extra_ms = 1.0},
      {.fixed_bytes = 0, .workspace_bytes = 340 * MiB, .ring_bytes = 488 * MiB, .extra_ms = 50.0},
  };
  const vram::Pick q_mid = vram::pick(1500 * MiB, {}, qwen_opts, 24.0, 0.0);
  require(q_mid.index == 1, "Qwen mid budget must pick save_prefix=false 2-slot");
  const vram::Pick q_tight = vram::pick(1200 * MiB, {}, qwen_opts, 24.0, 0.0);
  require(q_tight.index == 2, "Qwen tight budget must pick 1-slot ring");

  const std::vector<vram::Option> vae_opts{
      {.fixed_bytes = 0, .workspace_bytes = 1100 * MiB, .ring_bytes = 0, .extra_ms = 0.0},
      {.fixed_bytes = 0, .workspace_bytes = 780 * MiB, .ring_bytes = 0, .extra_ms = 1.0},
  };
  const vram::Pick v = vram::pick(900 * MiB, {}, vae_opts, 24.0, 0.0);
  require(v.index == 1, "Video VAE must pick blend_per_batch when full buffer exceeds budget");
}

void check_boundaries_and_tiebreak() {
  std::vector<std::size_t> blocks(4, 256 * MiB);
  const std::vector<vram::Option> opts{
      {.fixed_bytes = 100 * MiB, .workspace_bytes = 500 * MiB, .ring_bytes = 256 * MiB, .extra_ms = 0.0},
      {.fixed_bytes = 100 * MiB, .workspace_bytes = 500 * MiB, .ring_bytes = 256 * MiB, .extra_ms = 0.0},
  };
  const vram::Pick infeasible = vram::pick(0, blocks, opts, 0.0, 1.0);
  require(infeasible.index == -1, "budget=0 must return index=-1");
  require(infeasible.peak_bytes == 856 * MiB, "infeasible peak_bytes must equal min infeasible peak");

  const vram::Pick tie = vram::pick(1024 * MiB, blocks, opts, -5.0, 1.0);
  require(tie.index == 0, "equal cost must preserve simpler option 0 and clamp pcie_gbps");

  std::vector<std::size_t> extra(4, 64 * MiB);
  require(vram::fit_resident(640 * MiB, blocks, extra) == 2, "fit_resident with extra_block_bytes");
  require(vram::fit_resident(639 * MiB, blocks, extra) == 1, "fit_resident boundary");
  require(vram::fit_resident(0, blocks, extra) == 0, "fit_resident zero avail");
}

void check_sat_sub_and_budget_from_raw() {
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  require(vram::sat_add(10, 20) == 30, "sat_add normal");
  require(vram::sat_add(k_max - 10, 100) == k_max, "sat_add saturates on overflow");
  require(vram::sat_add(k_max, 1) == k_max, "sat_add saturates at SIZE_MAX");

  const std::vector<std::size_t> wrap_blocks{k_max - 10, 100};
  const std::vector<vram::Option> wrap_opts{{.fixed_bytes = 0, .workspace_bytes = 0, .ring_bytes = 0}};
  const vram::Pick p_wrap = vram::pick(1 * GiB, wrap_blocks, wrap_opts, 25.0, 1.0);
  require(p_wrap.index == 0 && p_wrap.resident_blocks == 0 && p_wrap.peak_bytes == 0,
          "vram::pick must saturate instead of wrapping infeasible blocks into 100% resident");
  require(vram::fit_resident(1 * GiB, wrap_blocks) == 0, "fit_resident saturates on huge block sizes");

  const std::vector<vram::Option> base_wrap_opts{{.fixed_bytes = k_max - 10, .workspace_bytes = 100, .ring_bytes = 0}};
  const vram::Pick p_base_wrap = vram::pick(1 * GiB, {}, base_wrap_opts, 25.0, 1.0);
  require(p_base_wrap.index == -1 && p_base_wrap.peak_bytes == k_max,
          "vram::pick base overflow must remain infeasible");

  require(vram::sat_sub(10, 3) == 7, "sat_sub normal");
  require(vram::sat_sub(3, 10) == 0, "sat_sub underflow clamp");
  require(vram::sat_sub(0, 0) == 0, "sat_sub zero");
  require(vram::budget_from_raw(0) == 0, "budget_from_raw 0");
  require(vram::budget_from_raw(64 * MiB) == 0, "budget_from_raw below min safety clamps to 0");
  require(vram::budget_from_raw(3 * GiB) == 3 * GiB - 192 * MiB, "budget_from_raw 3 GiB");
  require(vram::budget_from_raw(24 * GiB) == 24 * GiB - 512 * MiB, "budget_from_raw 24 GiB");
  require(!check::error_of([] { (void)vram::usable_bytes(999, 0, 0, 0); }).empty(), "usable_bytes throws on invalid device");
}

void check_usable_from_free_wddm_clamp() {
  const std::size_t cuda_free = 14950 * MiB;
  const std::size_t nvml_free = 4400 * MiB;
  require(vram::usable_from_free(cuda_free, nvml_free, true, 0, 0, 0) == vram::budget_from_raw(nvml_free),
          "WDDM over-report must clamp to physical NVML free bytes");
  require(vram::usable_from_free(cuda_free, nvml_free, false, 0, 0, 0) == vram::budget_from_raw(cuda_free),
          "fallback without NVML keeps cudaMemGetInfo free bytes");
  require(vram::usable_from_free(4000 * MiB, 8000 * MiB, true, 0, 0, 0) == vram::budget_from_raw(4000 * MiB),
          "min(cuda_free, nvml_free) never inflates above cuda_free");
  require(vram::usable_from_free(cuda_free, 800 * MiB, true, 3600 * MiB, 0, 0) == vram::budget_from_raw(4400 * MiB),
          "owned_bytes adds back to clamped physical free");
  require(vram::usable_from_free(cuda_free, 12 * GiB, true, 0, 8 * GiB, 512 * MiB) ==
              vram::sat_sub(vram::budget_from_raw(8 * GiB - vram::k_ctx_overhead_bytes), 512 * MiB),
          "explicit cap_bytes and fixed_bytes still apply after NVML clamp");

  const std::vector<std::size_t> blocks(50, 370 * MiB);
  const std::vector<vram::Option> opts{
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 2900 * MiB, .ring_bytes = 740 * MiB, .extra_ms = 0.0},
      {.fixed_bytes = 5 * MiB, .workspace_bytes = 1700 * MiB, .ring_bytes = 306 * MiB, .extra_ms = 2.0},
  };
  for (const auto& [tier_gb, nvml_free_gb] : std::array<std::pair<std::size_t, std::size_t>, 3>{
           {{16, 14}, {12, 10}, {8, 6}}}) {
    const std::size_t wddm_inflated = (tier_gb + 14) * GiB;
    const std::size_t clamped_budget = vram::usable_from_free(wddm_inflated, nvml_free_gb * GiB, true, 0, 0, 0);
    const std::size_t unclamped_budget = vram::usable_from_free(wddm_inflated, nvml_free_gb * GiB, false, 0, 0, 0);
    const vram::Pick p_clamped = vram::pick(clamped_budget, blocks, opts, 24.0, 8.0);
    const vram::Pick p_unclamped = vram::pick(unclamped_budget, blocks, opts, 24.0, 8.0);
    require(p_clamped.index >= 0 && p_clamped.resident_blocks < 50 && p_clamped.peak_bytes <= nvml_free_gb * GiB,
            "WDDM-clamped consumer GPU must stream blocks within physical NVML free VRAM");
    require(p_clamped.resident_blocks < p_unclamped.resident_blocks,
            "WDDM clamp must prevent inflated shared-RAM cuda_free from over-allocating resident blocks");
  }
}

void check_wddm_safety_tiers_and_budgets() {
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  constexpr std::size_t k_5_5g = std::size_t(11) << 29;
  constexpr std::size_t k_9_5g = std::size_t(19) << 29;
  constexpr std::size_t k_15g = std::size_t(15) << 30;

  require(vram::safety_bytes(0, true) == 448 * MiB, "WDDM tier 0 -> 448 MiB");
  require(vram::safety_bytes(4 * GiB, true) == 448 * MiB, "WDDM tier 4 GiB -> 448 MiB");
  require(vram::safety_bytes(k_5_5g - 1, true) == 448 * MiB, "WDDM boundary 5.5 GiB - 1 -> 448 MiB");
  require(vram::safety_bytes(k_5_5g, true) == 640 * MiB, "WDDM boundary 5.5 GiB -> 640 MiB");
  require(vram::safety_bytes(8 * GiB, true) == 640 * MiB, "WDDM tier 8 GiB -> 640 MiB");
  require(vram::safety_bytes(k_9_5g - 1, true) == 640 * MiB, "WDDM boundary 9.5 GiB - 1 -> 640 MiB");
  require(vram::safety_bytes(k_9_5g, true) == 960 * MiB, "WDDM boundary 9.5 GiB -> 960 MiB");
  require(vram::safety_bytes(10 * GiB, true) == 960 * MiB, "WDDM tier 10 GiB -> 960 MiB");
  require(vram::safety_bytes(12 * GiB, true) == 960 * MiB, "WDDM tier 12 GiB -> 960 MiB");
  require(vram::safety_bytes(k_15g - 1, true) == 960 * MiB, "WDDM boundary 15 GiB - 1 -> 960 MiB");
  require(vram::safety_bytes(k_15g, true) == 1280 * MiB, "WDDM boundary 15 GiB -> 1280 MiB");
  require(vram::safety_bytes(16 * GiB, true) == 1280 * MiB, "WDDM tier 16 GiB -> 1280 MiB");
  require(vram::safety_bytes(24 * GiB, true) == 1280 * MiB, "WDDM tier 24 GiB -> 1280 MiB");
  require(vram::safety_bytes(k_max, true) == 1280 * MiB, "WDDM tier SIZE_MAX -> 1280 MiB");

  for (std::size_t sz : {4 * GiB, 8 * GiB, 10 * GiB, 12 * GiB, 16 * GiB, 24 * GiB}) {
    require(vram::safety_bytes(sz, false) == std::clamp(sz / 16, 128 * MiB, 512 * MiB),
            "Linux/TCC/UMA safety curve unchanged across tiers");
  }

  require(vram::budget_from_raw(0, true) == 0, "WDDM budget_from_raw(0) saturates to 0");
  require(vram::budget_from_raw(400 * MiB, true) == 0, "WDDM budget_from_raw below 448 MiB floor saturates to 0");
  require(vram::budget_from_raw(24 * GiB, true) == 24 * GiB - 1280 * MiB, "WDDM budget_from_raw 24 GiB");

  require(vram::usable_from_free(14500 * MiB, 14500 * MiB, true, 0, 0, 0, true, 16 * GiB) ==
              14500 * MiB - 1280 * MiB,
          "WDDM 16 GiB GPU with 14.5 GiB free deducts 16 GiB tier floor (1280 MiB)");
  require(vram::usable_from_free(9000 * MiB, 8800 * MiB, true, 0, 0, 0, true, 10 * GiB) ==
              8800 * MiB - 960 * MiB,
          "WDDM 10 GiB GPU with 8.8 GiB free deducts 10 GiB tier floor (960 MiB)");
  require(vram::usable_from_free(5200 * MiB, 5000 * MiB, true, 0, 0, 0, true, 6 * GiB) ==
              5000 * MiB - 640 * MiB,
          "WDDM 6 GiB GPU with 5.0 GiB free deducts 6 GiB tier floor (640 MiB)");
  require(vram::usable_from_free(3400 * MiB, 3200 * MiB, true, 0, 0, 0, true, 4 * GiB) ==
              3200 * MiB - 448 * MiB,
          "WDDM 4 GiB GPU with 3.2 GiB free deducts 4 GiB tier floor (448 MiB)");

  require(vram::usable_from_free(22 * GiB, 22 * GiB, true, 0, 8 * GiB, 0, true, 24 * GiB) ==
              8 * GiB - vram::k_ctx_overhead_bytes - 640 * MiB,
          "24 GiB WDDM GPU with --vram-budget 8gb uses 8 GiB tier floor");
  require(vram::usable_from_free(22 * GiB, 22 * GiB, true, 0, 1536 * MiB, 0, true, 24 * GiB) ==
              1536 * MiB - vram::k_ctx_overhead_bytes - 448 * MiB,
          "24 GiB WDDM GPU with --vram-budget 1.5gb stays positive (638 MiB)");
  require(vram::usable_from_free(1000 * MiB, 1000 * MiB, true, 0, 8 * GiB, 0, true, 24 * GiB) == 0,
          "24 GiB WDDM GPU below physical 1280 MiB floor saturates to 0 even with --vram-budget 8gb");
  require(vram::usable_from_free(22 * GiB, 22 * GiB, true, 0, 128 * MiB, 0, true, 24 * GiB) == 0,
          "WDDM tiny cap_bytes saturates cleanly to 0");
  require(vram::usable_from_free(22 * GiB, 22 * GiB, true, 0, 8 * GiB, 10 * GiB, true, 24 * GiB) == 0,
          "WDDM large fixed_bytes saturates cleanly to 0");
  require(vram::usable_from_free(k_max, k_max, true, 1 * GiB, k_max, 0, true, k_max) ==
              k_max - vram::k_ctx_overhead_bytes - 1280 * MiB,
          "WDDM usable_from_free is overflow-safe at SIZE_MAX");

  if (!tela::os::k_is_windows) {
    require(!vram::is_wddm_device(0), "is_wddm_device must be false on non-Windows");
    require(!vram::is_wddm_device(-1), "is_wddm_device(-1) must be false on non-Windows");
  }
}

}

int main() {
  return check::run("vram_pick", [] {
    check_safety_curve();
    check_roomy_32gb_fast_path();
    check_24gb_snap_to_50_with_branch();
    check_mid_tier_residency_lift();
    check_sub3gb_ref2va_and_720p();
    check_qwen3vl_and_vae_empty_blocks();
    check_boundaries_and_tiebreak();
    check_sat_sub_and_budget_from_raw();
    check_usable_from_free_wddm_clamp();
    check_wddm_safety_tiers_and_budgets();
  });
}
