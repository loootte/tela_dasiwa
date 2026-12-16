#include "models/common/vram.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/perf.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace tela::vram {
namespace {

struct NvmlMemory {
  std::uint64_t total = 0;
  std::uint64_t free = 0;
  std::uint64_t used = 0;
};

struct NvmlProcessInfo {
  unsigned int pid = 0;
  unsigned long long used_gpu_memory = 0;
  unsigned int gpu_instance_id = 0;
  unsigned int compute_instance_id = 0;
};

struct NvmlApi {
  int (*init_v2)() = nullptr;
  int (*handle_by_pci)(const char*, void**) = nullptr;
  int (*memory_info)(void*, NvmlMemory*) = nullptr;
  int (*compute_procs)(void*, unsigned int*, NvmlProcessInfo*) = nullptr;
  int (*graphics_procs)(void*, unsigned int*, NvmlProcessInfo*) = nullptr;
  bool ready = false;
};

const NvmlApi& nvml_api() noexcept {
  static const NvmlApi api = [] {
    NvmlApi out;
    void* lib = os::load_nvml_library();
    if (!lib) return out;
    auto load = [&](auto& fn, const char* sym) noexcept {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(os::load_symbol(lib, sym));
      return fn != nullptr;
    };
    if (!load(out.init_v2, "nvmlInit_v2") ||
        !load(out.handle_by_pci, "nvmlDeviceGetHandleByPciBusId_v2") ||
        !load(out.memory_info, "nvmlDeviceGetMemoryInfo"))
      return out;
    if (!load(out.compute_procs, "nvmlDeviceGetComputeRunningProcesses_v3"))
      load(out.compute_procs, "nvmlDeviceGetComputeRunningProcesses_v2");
    if (!load(out.graphics_procs, "nvmlDeviceGetGraphicsRunningProcesses_v3"))
      load(out.graphics_procs, "nvmlDeviceGetGraphicsRunningProcesses_v2");
    out.ready = (out.init_v2() == 0);
    return out;
  }();
  return api;
}

void* nvml_handle_for_device(const NvmlApi& api, int device) noexcept {
  int dev = device;
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  char pci_bus_id[64] = {};
  if (cudaDeviceGetPCIBusId(pci_bus_id, int(sizeof(pci_bus_id)), dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  void* handle = nullptr;
  if (api.handle_by_pci(pci_bus_id, &handle) != 0) return nullptr;
  return handle;
}

bool query_nvml_free_bytes(int device, std::size_t& out_free_bytes) noexcept {
  const NvmlApi& api = nvml_api();
  if (!api.ready) return false;
  void* handle = nvml_handle_for_device(api, device);
  if (!handle) return false;
  NvmlMemory mem{};
  if (api.memory_info(handle, &mem) != 0 || mem.total == 0) return false;
  out_free_bytes = static_cast<std::size_t>(mem.free);
  return true;
}

bool query_nvml_self_used_bytes(int device, std::size_t total_vram, std::size_t& out_used_bytes) noexcept {
  const NvmlApi& api = nvml_api();
  if (!api.ready || (!api.compute_procs && !api.graphics_procs)) return false;
  void* handle = nvml_handle_for_device(api, device);
  if (!handle) return false;
  constexpr int k_nvml_insufficient_size = 7;
  constexpr unsigned long long k_nvml_not_available = ~0ULL;
  const std::uint64_t self_pid = os::process_id();
  bool found = false;
  std::size_t best = 0;

  auto scan_list = [&](int (*fn)(void*, unsigned int*, NvmlProcessInfo*)) noexcept {
    if (!fn) return;
    try {
      unsigned int cap = 32;
      std::vector<NvmlProcessInfo> buf;
      for (int attempt = 0; attempt < 4; ++attempt) {
        unsigned int count = cap;
        buf.resize(count);
        const int rc = fn(handle, &count, buf.data());
        if (rc == 0) {
          const unsigned int n = std::min(count, cap);
          for (unsigned int i = 0; i < n; ++i) {
            if (static_cast<std::uint64_t>(buf[i].pid) != self_pid) continue;
            const unsigned long long mem = buf[i].used_gpu_memory;
            if (mem == k_nvml_not_available || (total_vram > 0 && mem > total_vram)) continue;
            best = std::max(best, static_cast<std::size_t>(mem));
            found = true;
          }
          return;
        }
        if (rc == k_nvml_insufficient_size) {
          cap = std::min<unsigned int>(std::max(count, cap * 2), 4096u);
          continue;
        }
        return;
      }
    } catch (...) {}
  };

  scan_list(api.compute_procs);
  scan_list(api.graphics_procs);
  if (!found || best == 0) return false;
  out_used_bytes = best;
  return true;
}

std::pair<int, std::size_t> fit_prefix(std::size_t avail, std::span<const std::size_t> blocks,
                                       std::span<const std::size_t> extra) noexcept {
  assert(extra.empty() || extra.size() == blocks.size());
  std::size_t acc = 0;
  int r = 0;
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    const std::size_t need = sat_add(blocks[i], extra.empty() ? 0 : extra[i]);
    const std::size_t next = sat_add(acc, need);
    if (next > avail) break;
    acc = next;
    r = int(i) + 1;
  }
  return {r, acc};
}

bool cached_device_flag(int device, cudaDeviceAttr attr, bool match_nonzero,
                        std::array<std::atomic<std::int8_t>, 64>& cache) noexcept {
  static const bool has_driver = os::load_library(os::cuda_driver_library_name()) != nullptr;
  if (!has_driver) return false;
  int dev = device;
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    dev = 0;
  }
  if (dev < 0) return false;
  if (dev < static_cast<int>(cache.size())) {
    const std::int8_t cached = cache[static_cast<std::size_t>(dev)].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;
  }
  int val = 0;
  if (cudaDeviceGetAttribute(&val, attr, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const bool result = match_nonzero ? (val != 0) : (val == 0);
  if (dev < static_cast<int>(cache.size())) {
    cache[static_cast<std::size_t>(dev)].store(result ? 2 : 1, std::memory_order_release);
  }
  return result;
}

}

std::size_t usable_bytes(int device, std::size_t owned_bytes, std::size_t cap_bytes, std::size_t fixed_bytes) {
  static const bool has_driver = os::load_library(os::cuda_driver_library_name()) != nullptr;
  if (!has_driver) throw std::runtime_error("vram::usable_bytes: no CUDA driver");
  gpu::DeviceGuard scope(device);
  std::size_t free_bytes = 0, total_bytes = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  std::size_t nvml_free_bytes = 0;
  const bool has_nvml_free = query_nvml_free_bytes(device, nvml_free_bytes);
  return usable_from_free(free_bytes, nvml_free_bytes, has_nvml_free, owned_bytes, cap_bytes, fixed_bytes,
                          is_wddm_device(device), total_bytes);
}

std::size_t usable_bytes_or_fallback(int device, std::size_t owned_bytes, std::size_t cap_bytes,
                                     std::size_t fixed_bytes) {
  try {
    return usable_bytes(device, owned_bytes, cap_bytes, fixed_bytes);
  } catch (...) {
    const std::size_t raw = cap_bytes > 0 ? sat_sub(cap_bytes, k_ctx_overhead_bytes) : (std::size_t(24) << 30);
    perf::state().note("vram_estimate_fallback",
                       cap_bytes > 0 ? "cudaMemGetInfo_failed; using vram_budget" : "cudaMemGetInfo_failed; assuming 24 GiB");
    const bool wddm = is_wddm_device(device);
    const std::size_t floor_ref = (wddm && cap_bytes > 0) ? cap_bytes : raw;
    return sat_sub(sat_sub(raw, safety_bytes(floor_ref, wddm)), fixed_bytes);
  }
}

std::size_t self_used_bytes(int device) noexcept {
  static const bool has_driver = os::load_library(os::cuda_driver_library_name()) != nullptr;
  if (!has_driver) return 0;
  int dev = device;
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (dev < 0) return 0;
  gpu::NothrowDeviceGuard scope(dev);
  std::size_t free_bytes = 0, total_bytes = 0;
  const bool has_mem = (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess);
  if (!has_mem) (void)cudaGetLastError();
  std::size_t nvml_used = 0;
  if (query_nvml_self_used_bytes(dev, total_bytes, nvml_used)) return nvml_used;
  return (has_mem && total_bytes >= free_bytes) ? (total_bytes - free_bytes) : 0;
}

bool is_unified_memory(int device) noexcept {
  static std::array<std::atomic<std::int8_t>, 64> cache{};
  return cached_device_flag(device, cudaDevAttrIntegrated, true, cache);
}

bool is_wddm_device(int device) noexcept {
  if constexpr (!os::k_is_windows) {
    (void)device;
    return false;
  } else {
    if (is_unified_memory(device)) return false;
    static std::array<std::atomic<std::int8_t>, 64> cache{};
    return cached_device_flag(device, cudaDevAttrTccDriver, false, cache);
  }
}

os::HostBudget probe_host_budget(int device) noexcept {
  return os::probe_host_budget(!is_unified_memory(device));
}

int fit_resident(std::size_t avail_bytes, std::span<const std::size_t> block_bytes,
                 std::span<const std::size_t> extra_block_bytes) noexcept {
  return fit_prefix(avail_bytes, block_bytes, extra_block_bytes).first;
}

Pick pick(std::size_t budget_bytes, std::span<const std::size_t> block_bytes, std::span<const Option> options,
          double pcie_gbps, double block_compute_ms) noexcept {
  if (options.empty()) return {};
  const int n_blocks = int(block_bytes.size());
  std::size_t total_blocks = 0, max_block = 0;
  for (std::size_t b : block_bytes) { total_blocks = sat_add(total_blocks, b); max_block = std::max(max_block, b); }

  const double dma_ms = double(max_block) / (std::max(pcie_gbps, 0.1) * 1e6);
  const double stall_ms = std::max(dma_ms - block_compute_ms, 0.15 * dma_ms);
  Pick best{};
  double best_score = std::numeric_limits<double>::infinity();
  std::size_t min_infeasible = std::numeric_limits<std::size_t>::max();
  bool has_infeasible = false;

  for (int i = 0; i < int(options.size()); ++i) {
    const Option& o = options[i];
    assert(o.extra_block_bytes.empty() || o.extra_block_bytes.size() == block_bytes.size());
    if (n_blocks > 0) {
      std::size_t extra_sum = 0;
      for (std::size_t e : o.extra_block_bytes) extra_sum = sat_add(extra_sum, e);
      const std::size_t full_peak = sat_add(sat_add(o.fixed_bytes, total_blocks), sat_add(extra_sum, o.workspace_bytes));
      if (full_peak <= budget_bytes) {
        if (i == 0) return {0, n_blocks, full_peak};
        const double score = o.extra_ms - (o.allow_graph ? 2.0 : 0.0);
        if (score < best_score) { best_score = score; best = {i, n_blocks, full_peak}; }
        continue;
      }
    }
    const std::size_t base = sat_add(sat_add(o.fixed_bytes, o.workspace_bytes), o.ring_bytes);
    min_infeasible = std::min(min_infeasible, base);
    has_infeasible = true;
    if (base > budget_bytes) continue;
    const auto [r, prefix] = n_blocks > 0 ? fit_prefix(budget_bytes - base, block_bytes, o.extra_block_bytes)
                                          : std::pair<int, std::size_t>{0, 0};
    const double score = o.extra_ms + double(n_blocks - r) * (stall_ms + o.non_overlap_ms);
    if (score < best_score) { best_score = score; best = {i, r, sat_add(base, prefix)}; }
  }
  if (best.index < 0 && has_infeasible) best.peak_bytes = min_infeasible;
  return best;
}

RingPlan pick_ring_plan(std::size_t avail_bytes, std::span<const std::size_t> layer_bytes,
                        std::size_t ring_slot_bytes, double pcie_gbps, double block_compute_ms) noexcept {
  const int n = static_cast<int>(layer_bytes.size());
  if (n <= 0) return {0, 0};
  const std::array<Option, 2> options = {{
      {.ring_bytes = sat_add(ring_slot_bytes, ring_slot_bytes), .extra_ms = 0.0},
      {.ring_bytes = ring_slot_bytes, .extra_ms = 50.0},
  }};
  const Pick chosen = pick(avail_bytes, layer_bytes, options, pcie_gbps, block_compute_ms);
  if (chosen.index >= 0 && chosen.resident_blocks >= n) return {n, 0};
  if (chosen.index >= 0) return {chosen.resident_blocks, chosen.index == 0 ? 2 : 1};
  return {0, 1};
}

}
