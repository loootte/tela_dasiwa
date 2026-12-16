#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tela::os {

#ifdef _WIN32
inline constexpr bool k_is_windows = true;
#else
inline constexpr bool k_is_windows = false;
#endif

struct HostMemInfo {
  std::size_t total_bytes = 0;
  std::size_t available_bytes = 0;
  std::size_t commit_available_bytes = 0;
  std::size_t reclaimable_ws_bytes = 0;

  std::size_t effective_available_bytes() const noexcept {
    return total_bytes > 0 ? std::min(available_bytes, commit_available_bytes) : 0;
  }
};

struct HostRangeResidency {
  std::size_t resident_bytes = 0;
  std::size_t committed_bytes = 0;
};

class MappedFile {
 public:
  MappedFile() noexcept;
  explicit MappedFile(const std::filesystem::path& path);
  ~MappedFile();
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const std::byte* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  const std::filesystem::path& path() const noexcept { return path_; }
  void advise_dontneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;
  std::optional<std::size_t> offset_of(const void* ptr, std::size_t bytes) const noexcept;
  bool is_cached(std::size_t offset_bytes, std::size_t bytes) const noexcept;
  static bool prefers_file_backed_tail(std::size_t need_bytes) noexcept;
  bool prefers_cached_read() const noexcept;
  bool prefers_cached_read_cold() const noexcept;
  std::size_t direct_align_bytes() const noexcept;
  void read_direct(std::size_t aligned_offset_bytes, void* aligned_dst, std::size_t aligned_bytes) const;
  void read_cached(std::size_t offset_bytes, void* dst, std::size_t bytes) const;

 private:
  struct DirectState;
  void close() noexcept;

  std::filesystem::path path_;
  const std::byte* data_ = nullptr;
  std::size_t size_ = 0;
#ifdef _WIN32
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#endif
  std::unique_ptr<DirectState> direct_;
};

struct PrefaultRange {
  const std::byte* data = nullptr;
  std::size_t bytes = 0;
};

class AsyncPrefaulter {
 public:
  AsyncPrefaulter() noexcept;
  ~AsyncPrefaulter() noexcept;

  AsyncPrefaulter(const AsyncPrefaulter&) = delete;
  AsyncPrefaulter& operator=(const AsyncPrefaulter&) = delete;
  AsyncPrefaulter(AsyncPrefaulter&& other) noexcept;
  AsyncPrefaulter& operator=(AsyncPrefaulter&& other) noexcept;

  void start(std::vector<PrefaultRange> ranges);
  void stop() noexcept;
  bool active() const noexcept;
  bool finished() const noexcept;
  std::size_t prefaulted_bytes() const noexcept;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

class Process {
 public:
  Process(const std::vector<std::string>& args, bool pipe_stdin, bool pipe_stdout, bool merge_stderr = false);
  ~Process();
  Process(const Process&) = delete;
  Process& operator=(const Process&) = delete;

  void write_all(const void* data, std::size_t bytes) const;
  void close_stdin() noexcept;
  std::vector<std::uint8_t> read_all(int timeout_ms = 0) const;
  int finish(int timeout_ms = 0, const std::atomic<bool>* cancel = nullptr);

 private:
  std::string name_;
#ifdef _WIN32
  void* process_ = nullptr;
  void* in_ = nullptr;
  void* out_ = nullptr;
#else
  std::int64_t pid_ = 0;
  int in_ = -1;
  int out_ = -1;
#endif
};

void* alloc_host(std::size_t bytes);
void* alloc_host_huge(std::size_t bytes);
void free_host(void* ptr, std::size_t bytes) noexcept;
void* reserve_host(std::size_t bytes);
void commit_host(void* base, std::size_t offset_bytes, std::size_t bytes);
void decommit_host(void* base, std::size_t offset_bytes, std::size_t bytes) noexcept;
void release_host(void* ptr, std::size_t bytes) noexcept;
void copy_stream(void* dst, const void* src, std::size_t bytes) noexcept;
std::size_t page_size_bytes() noexcept;

enum class HostTier : std::uint8_t {
  none,
  host_pinned,
  host_pageable,
  disk,
};

struct HostBudget {
  std::size_t total_bytes = 0;
  std::size_t avail_bytes = 0;
  std::size_t pin_free_bytes = 0;
  bool allow_pin = true;
};

constexpr std::size_t k_win_pin_ratio_threshold_bytes = std::size_t(48) << 30;
constexpr std::size_t k_win_pin_ratio_cap_bytes = std::size_t(16) << 30;
constexpr std::size_t k_win_commit_guard_bytes = std::size_t(4352) << 20;
constexpr std::size_t k_win_commit_guard_min_total_bytes = std::size_t(8) << 30;

constexpr std::size_t mul_div_floor(std::size_t val, std::size_t num, std::size_t den) noexcept {
  if (den == 0 || num == 0 || val == 0) return 0;
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  if (val <= k_max / num) return (val * num) / den;
  const std::size_t q = val / den;
  const std::size_t r = val % den;
  if (q > k_max / num) return k_max;
  const std::size_t hi = q * num;
  const std::size_t lo = r <= k_max / num ? (r * num) / den : (r / den) * num;
  return hi > k_max - lo ? k_max : hi + lo;
}

constexpr std::size_t host_reserve_bytes(std::size_t total_bytes) noexcept {
  if (total_bytes == 0) return 0;
  return std::min(total_bytes / 4, std::clamp(total_bytes / 8, std::size_t(512) << 20, std::size_t(4) << 30));
}

constexpr std::size_t host_pin_limit_for_total(std::size_t total_bytes, bool is_windows = k_is_windows) noexcept {
  if (total_bytes == 0) return std::numeric_limits<std::size_t>::max();
  const std::size_t reserve = host_reserve_bytes(total_bytes);
  if (is_windows) return std::min(total_bytes / 2, total_bytes - reserve);
  return std::min((total_bytes / 4) * 3, total_bytes - reserve);
}

constexpr std::size_t host_pin_free_bytes(const HostMemInfo& mem, std::size_t already_pinned_bytes,
                                          std::optional<std::size_t> explicit_pin_limit = std::nullopt,
                                          bool is_windows = k_is_windows) noexcept {
  const auto sat_sub = [](std::size_t a, std::size_t b) noexcept { return a > b ? a - b : 0; };
  if (explicit_pin_limit.has_value()) return sat_sub(*explicit_pin_limit, already_pinned_bytes);
  const std::size_t static_limit = host_pin_limit_for_total(mem.total_bytes, is_windows);
  std::size_t free_pin = sat_sub(static_limit, already_pinned_bytes);
  if (!is_windows || mem.total_bytes == 0) return free_pin;
  if (mem.commit_available_bytes > 0) {
    const std::size_t commit_guard =
        mem.total_bytes >= k_win_commit_guard_min_total_bytes ? k_win_commit_guard_bytes
                                                              : host_reserve_bytes(mem.total_bytes);
    free_pin = std::min(free_pin, sat_sub(mem.commit_available_bytes, commit_guard));
  }
  if (mem.total_bytes <= k_win_pin_ratio_threshold_bytes) {
    const std::size_t ratio_cap = std::min(k_win_pin_ratio_cap_bytes, mul_div_floor(mem.available_bytes, 35, 100));
    free_pin = std::min(free_pin, ratio_cap);
  }
  return free_pin;
}

inline HostTier plan_host_tier(std::size_t extra_ram_bytes, std::size_t extra_pin_bytes,
                               const HostBudget& b) noexcept {
  if (b.total_bytes == 0) return b.allow_pin ? HostTier::host_pinned : HostTier::host_pageable;
  const std::size_t reserve = host_reserve_bytes(b.total_bytes);
  if (b.avail_bytes <= reserve || extra_ram_bytes > b.avail_bytes - reserve) return HostTier::disk;
  if (b.allow_pin && extra_pin_bytes <= b.pin_free_bytes) return HostTier::host_pinned;
  return HostTier::host_pageable;
}

inline const char* tier_name(HostTier t) noexcept {
  switch (t) {
    case HostTier::none: return "none";
    case HostTier::host_pinned: return "host_pinned";
    case HostTier::host_pageable: return "host_pageable";
    case HostTier::disk: return "disk";
  }
  return "disk";
}

HostMemInfo host_mem_info() noexcept;
std::size_t process_private_rss_bytes() noexcept;
std::size_t currently_pinned_bytes() noexcept;
HostBudget probe_host_budget(bool allow_pin = true) noexcept;
HostRangeResidency host_range_residency(const void* ptr, std::size_t bytes) noexcept;
std::size_t host_mem_available_bytes() noexcept;
std::size_t host_mem_total_bytes() noexcept;
std::size_t host_ram_env_bytes() noexcept;
std::size_t host_ram_budget_bytes() noexcept;
void set_host_ram_budget_bytes(std::size_t bytes) noexcept;
void clear_host_ram_budget_bytes() noexcept;
bool prefers_nvme_spill(std::size_t need_bytes) noexcept;
bool prefers_parallel_direct() noexcept;

namespace detail {
std::atomic<std::size_t>& pinned_bytes_counter() noexcept;
struct CgroupMemCap {
  std::size_t limit = std::numeric_limits<std::size_t>::max();
  std::size_t available = std::numeric_limits<std::size_t>::max();
};
CgroupMemCap read_cgroup_v2_mem_at(const std::filesystem::path& proc_cgroup_path,
                                   const std::filesystem::path& cgroup_root) noexcept;
CgroupMemCap read_cgroup_v1_mem_at(const std::filesystem::path& proc_cgroup_path,
                                   const std::filesystem::path& cgroup_root,
                                   std::size_t host_total_bytes = std::numeric_limits<std::size_t>::max()) noexcept;
}
std::size_t host_pin_limit_bytes() noexcept;
std::size_t host_pin_ceiling_bytes(const HostMemInfo& mem, std::size_t already_pinned_bytes) noexcept;
std::size_t host_pin_headroom_bytes() noexcept;
void trim_working_set(std::size_t min_reclaimable_bytes = 0) noexcept;

std::FILE* open_file_write(const std::filesystem::path& path) noexcept;
void sync_file(std::FILE* fp, const std::filesystem::path& path);

class DirectWriter {
 public:
  static constexpr std::size_t k_align_bytes = 4096;

  DirectWriter() noexcept = default;
  DirectWriter(const std::filesystem::path& path, std::size_t preallocate_bytes);
  ~DirectWriter() noexcept;
  DirectWriter(const DirectWriter&) = delete;
  DirectWriter& operator=(const DirectWriter&) = delete;
  DirectWriter(DirectWriter&& other) noexcept;
  DirectWriter& operator=(DirectWriter&& other) noexcept;

  void write_at(std::size_t aligned_offset, const void* src, std::size_t bytes);
  void flush_range(std::size_t aligned_offset, std::size_t aligned_bytes) noexcept;
  void close() noexcept;
  bool is_direct() const noexcept { return is_direct_.load(std::memory_order_acquire); }

 private:
  void pwrite_aligned(std::size_t aligned_offset, const void* aligned_buf, std::size_t aligned_bytes);

  std::filesystem::path path_;
#ifdef _WIN32
  void* handle_ = nullptr;
#else
  int fd_ = -1;
#endif
  std::atomic<bool> is_direct_{false};
};
void atomic_replace(const std::filesystem::path& tmp, const std::filesystem::path& final_path, bool accept_existing_on_race = false);
const char* cuda_driver_library_name() noexcept;
void* load_nvml_library() noexcept;
void* load_library(const char* name) noexcept;
void* load_symbol(void* lib, const char* name) noexcept;

bool is_tty(int fd) noexcept;
void init_console_utf8() noexcept;
std::string system_acp_to_utf8(std::string_view raw) noexcept;
std::vector<std::string> command_line_args(int argc, char** argv);
std::filesystem::path executable_dir();
std::filesystem::path home_dir();
std::string env_var(const char* name);
void set_env(const char* name, const char* value);
void unset_env(const char* name);
std::uint64_t process_id() noexcept;
bool is_process_alive(std::uint64_t pid) noexcept;
bool is_executable(const std::filesystem::path& path) noexcept;

int run_subprocess_stdin(const std::vector<std::string>& args, const void* stdin_data, std::size_t stdin_bytes,
                         const std::atomic<bool>* cancel = nullptr);

}

namespace tela {

struct ByteSource {
  const std::byte* data = nullptr;
  std::size_t bytes = 0;
  const os::MappedFile* file = nullptr;
  std::size_t offset_bytes = 0;

  const std::byte* ptr() const noexcept {
    if (data) return data;
    return (file && offset_bytes <= file->size()) ? file->data() + offset_bytes : nullptr;
  }
};

struct HostCopy {
  void* dst_host = nullptr;
  ByteSource src;
};

}
