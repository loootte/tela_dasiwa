#include "core/os.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>
#  if defined(_MSC_VER) && !defined(__clang__)
#    include <intrin.h>
#  endif
#endif

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace tela::os {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_stream_min_bytes = std::size_t(256) << 10;
constexpr std::size_t k_huge_page_bytes = std::size_t(2) << 20;

std::optional<std::size_t> parse_env_mb_bytes(const char* name) noexcept {
  const std::string env = env_var(name);
  if (env.empty()) return std::nullopt;
  char* end = nullptr;
  const long long mb = std::strtoll(env.c_str(), &end, 10);
  if (end == env.c_str() || *end != 0) return std::nullopt;
  if (mb <= 0) return std::size_t(0);
  constexpr std::size_t k_max_mb = std::numeric_limits<std::size_t>::max() >> 20;
  if (static_cast<std::size_t>(mb) >= k_max_mb) return std::numeric_limits<std::size_t>::max();
  return static_cast<std::size_t>(mb) << 20;
}

constexpr std::size_t k_ram_budget_unset = std::numeric_limits<std::size_t>::max();
std::atomic<std::size_t> g_host_ram_budget_bytes{k_ram_budget_unset};

std::optional<std::size_t> parse_budget_env_str(std::string_view raw) noexcept {
  while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) raw.remove_prefix(1);
  while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) raw.remove_suffix(1);
  if (raw.empty()) return std::nullopt;
  std::string low(raw);
  for (char& c : low)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  if (low == "auto") return std::size_t(0);
  std::size_t mult = std::size_t(1) << 30;
  std::string_view num = low;
  if (num.ends_with("gib")) { mult = std::size_t(1) << 30; num.remove_suffix(3); }
  else if (num.ends_with("gb")) { mult = std::size_t(1) << 30; num.remove_suffix(2); }
  else if (num.ends_with("g")) { mult = std::size_t(1) << 30; num.remove_suffix(1); }
  else if (num.ends_with("mib")) { mult = std::size_t(1) << 20; num.remove_suffix(3); }
  else if (num.ends_with("mb")) { mult = std::size_t(1) << 20; num.remove_suffix(2); }
  else if (num.ends_with("m")) { mult = std::size_t(1) << 20; num.remove_suffix(1); }
  else return std::nullopt;
  if (num.empty()) return std::nullopt;
  char* end = nullptr;
  const std::string buf(num);
  const double v = std::strtod(buf.c_str(), &end);
  if (!end || *end != '\0' || !(v > 0.0) || !std::isfinite(v)) return std::nullopt;
  const double bytes = v * static_cast<double>(mult);
  if (bytes >= static_cast<double>(std::numeric_limits<std::size_t>::max())) return std::numeric_limits<std::size_t>::max();
  return static_cast<std::size_t>(bytes);
}

std::size_t host_mem_override_bytes() noexcept {
  const std::size_t explicit_bytes = g_host_ram_budget_bytes.load(std::memory_order_acquire);
  if (explicit_bytes != k_ram_budget_unset) return explicit_bytes;
  return host_ram_env_bytes();
}

#if defined(__x86_64__) || defined(_M_X64)
bool detect_avx2() noexcept {
#  if defined(_MSC_VER) && !defined(__clang__)
  int regs[4] = {};
  __cpuid(regs, 0);
  if (regs[0] < 7) return false;
  __cpuid(regs, 1);
  const bool osxsave = (regs[2] & (1 << 27)) != 0;
  const bool avx = (regs[2] & (1 << 28)) != 0;
  if (!osxsave || !avx) return false;
  if ((_xgetbv(0) & 0x6ULL) != 0x6ULL) return false;
  __cpuidex(regs, 7, 0);
  return (regs[1] & (1 << 5)) != 0;
#  else
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") != 0;
#  endif
}

#  if defined(_MSC_VER) && !defined(__clang__)
__declspec(noinline)
#  else
[[gnu::noinline, gnu::target("avx2")]]
#  endif
void copy_nt_avx2(std::byte* d, const std::byte* s, std::size_t n) noexcept {
  const std::size_t head = (32u - static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(d) & 31u)) & 31u;
  if (head > 0) {
    std::memcpy(d, s, head);
    d += head;
    s += head;
    n -= head;
  }
  while (n >= 128) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64));
    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v0);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 32), v1);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 64), v2);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d + 96), v3);
    d += 128;
    s += 128;
    n -= 128;
  }
  while (n >= 32) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d), v);
    d += 32;
    s += 32;
    n -= 32;
  }
  if (n > 0) std::memcpy(d, s, n);
  // WC non-temporal stores are weakly ordered; sfence makes them visible to CUDA DMA.
  _mm_sfence();
}

void copy_nt_sse2(std::byte* d, const std::byte* s, std::size_t n) noexcept {
  const std::size_t head = (16u - static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(d) & 15u)) & 15u;
  if (head > 0) {
    std::memcpy(d, s, head);
    d += head;
    s += head;
    n -= head;
  }
  while (n >= 64) {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48));
    _mm_stream_si128(reinterpret_cast<__m128i*>(d), v0);
    _mm_stream_si128(reinterpret_cast<__m128i*>(d + 16), v1);
    _mm_stream_si128(reinterpret_cast<__m128i*>(d + 32), v2);
    _mm_stream_si128(reinterpret_cast<__m128i*>(d + 48), v3);
    d += 64;
    s += 64;
    n -= 64;
  }
  while (n >= 16) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
    _mm_stream_si128(reinterpret_cast<__m128i*>(d), v);
    d += 16;
    s += 16;
    n -= 16;
  }
  if (n > 0) std::memcpy(d, s, n);
  // WC non-temporal stores are weakly ordered; sfence makes them visible to CUDA DMA.
  _mm_sfence();
}
#endif

std::optional<std::size_t> read_cgroup_u64(const fs::path& path) noexcept {
  try {
    std::ifstream in(path);
    std::string tok;
    if (!(in >> tok) || tok == "max") return std::nullopt;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(tok.c_str(), &end, 10);
    if (end == tok.c_str() || *end != 0) return std::nullopt;
    return static_cast<std::size_t>(val);
  } catch (...) {
    return std::nullopt;
  }
}

std::size_t read_cgroup_stat_field(const fs::path& path, const char* field) noexcept {
  try {
    std::ifstream in(path);
    std::string key;
    unsigned long long val = 0;
    while (in >> key >> val) {
      if (key == field) return static_cast<std::size_t>(val);
    }
  } catch (...) {
  }
  return 0;
}

std::size_t read_cgroup_v1_inactive_file(const fs::path& path) noexcept {
  try {
    std::ifstream in(path);
    std::string key;
    unsigned long long val = 0;
    std::size_t fallback = 0;
    while (in >> key >> val) {
      if (key == "total_inactive_file") return static_cast<std::size_t>(val);
      if (key == "inactive_file") fallback = static_cast<std::size_t>(val);
    }
    return fallback;
  } catch (...) {
  }
  return 0;
}

bool cgroup_controllers_has_memory(std::string_view controllers) noexcept {
  while (!controllers.empty()) {
    const std::size_t comma = controllers.find(',');
    const std::string_view tok = (comma == std::string_view::npos) ? controllers : controllers.substr(0, comma);
    if (tok == "memory") return true;
    if (comma == std::string_view::npos) break;
    controllers.remove_prefix(comma + 1);
  }
  return false;
}

#ifndef _WIN32
std::size_t round_up_page(std::size_t bytes) noexcept {
  const std::size_t pg = page_size_bytes();
  return (bytes + pg - 1) / pg * pg;
}

std::size_t round_up_page_checked(std::size_t bytes) {
  const std::size_t pg = page_size_bytes();
  if (bytes > std::numeric_limits<std::size_t>::max() - (pg - 1)) throw std::bad_alloc();
  return (bytes + pg - 1) / pg * pg;
}

struct LinuxMemInfo {
  std::size_t total = 0;
  std::size_t available = 0;
};

LinuxMemInfo read_proc_meminfo() noexcept {
  LinuxMemInfo info;
  try {
    std::ifstream in("/proc/meminfo");
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("MemTotal:", 0) == 0) info.total = std::strtoull(line.c_str() + 9, nullptr, 10) * 1024ULL;
      else if (line.rfind("MemAvailable:", 0) == 0) info.available = std::strtoull(line.c_str() + 13, nullptr, 10) * 1024ULL;
      if (info.total > 0 && info.available > 0) break;
    }
  } catch (...) {
  }
  return info;
}

#if defined(__linux__) && defined(MADV_HUGEPAGE)
std::size_t free_huge_buddy_bytes() noexcept {
  const std::size_t pg = page_size_bytes();
  if (pg == 0 || pg > k_huge_page_bytes) return 0;
  std::size_t huge_order = 0;
  while ((pg << huge_order) < k_huge_page_bytes) ++huge_order;
  std::size_t total = 0;
  try {
    std::ifstream in("/proc/buddyinfo");
    for (std::string line; std::getline(in, line);) {
      const std::size_t z = line.find("zone");
      if (z == std::string::npos) continue;
      const char* p = line.c_str() + z + 4;
      while (*p == ' ' || *p == '\t') ++p;
      if (std::strncmp(p, "DMA", 3) == 0 && (p[3] == ' ' || p[3] == '\t')) continue;
      while (*p && *p != ' ' && *p != '\t') ++p;
      for (std::size_t order = 0; *p; ++order) {
        char* end = nullptr;
        const unsigned long long cnt = std::strtoull(p, &end, 10);
        if (end == p) break;
        if (order >= huge_order && cnt > 0) {
          if (order >= sizeof(std::size_t) * 8 || pg > (std::numeric_limits<std::size_t>::max() >> order))
            return std::numeric_limits<std::size_t>::max();
          const std::size_t blk = pg << order;
          if (static_cast<std::size_t>(cnt) > (std::numeric_limits<std::size_t>::max() - total) / blk)
            return std::numeric_limits<std::size_t>::max();
          total += static_cast<std::size_t>(cnt) * blk;
        }
        p = end;
      }
    }
  } catch (...) {
  }
  return total;
}
#endif
#else
// NT ProcessVmCounters (3) VM_COUNTERS_EX2 ABI layout (x64 sizeof == 112).
struct VmCountersEx2 {
  SIZE_T peak_virtual_size;
  SIZE_T virtual_size;
  ULONG page_fault_count;
  SIZE_T peak_working_set_size;
  SIZE_T working_set_size;
  SIZE_T quota_peak_paged_pool_usage;
  SIZE_T quota_paged_pool_usage;
  SIZE_T quota_peak_non_paged_pool_usage;
  SIZE_T quota_non_paged_pool_usage;
  SIZE_T pagefile_usage;
  SIZE_T peak_pagefile_usage;
  SIZE_T private_usage;
  SIZE_T private_working_set_size;
  ULONGLONG shared_commit_usage;
};
#  if defined(_M_X64) || defined(__x86_64__)
static_assert(sizeof(VmCountersEx2) == 112);
static_assert(offsetof(VmCountersEx2, working_set_size) == 32);
static_assert(offsetof(VmCountersEx2, private_working_set_size) == 96);
#  endif

struct ProcessMemoryCountersEx {
  DWORD cb;
  DWORD page_fault_count;
  SIZE_T peak_working_set_size;
  SIZE_T working_set_size;
  SIZE_T quota_peak_paged_pool_usage;
  SIZE_T quota_paged_pool_usage;
  SIZE_T quota_peak_non_paged_pool_usage;
  SIZE_T quota_non_paged_pool_usage;
  SIZE_T pagefile_usage;
  SIZE_T peak_pagefile_usage;
  SIZE_T private_usage;
};

struct WinProcMem {
  std::size_t ws_bytes = 0;
  std::size_t priv_bytes = 0;
  bool ok = false;
};

WinProcMem query_win_proc_mem() noexcept {
  using NtQueryInfoProcFn = LONG(WINAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
  static const NtQueryInfoProcFn nt_query = []() noexcept -> NtQueryInfoProcFn {
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    return ntdll ? reinterpret_cast<NtQueryInfoProcFn>(GetProcAddress(ntdll, "NtQueryInformationProcess")) : nullptr;
  }();
  if (nt_query) {
    VmCountersEx2 vm{};
    ULONG ret_len = 0;
    const LONG status = nt_query(GetCurrentProcess(), 3UL, &vm, static_cast<ULONG>(sizeof(vm)), &ret_len);
    if (status >= 0 && ret_len >= offsetof(VmCountersEx2, private_working_set_size) + sizeof(SIZE_T))
      return {static_cast<std::size_t>(vm.working_set_size),
              static_cast<std::size_t>(vm.private_working_set_size), true};
  }
  using K32GetMemInfoFn = BOOL(WINAPI*)(HANDLE, void*, DWORD);
  static const K32GetMemInfoFn k32_mem = []() noexcept -> K32GetMemInfoFn {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    return k32 ? reinterpret_cast<K32GetMemInfoFn>(GetProcAddress(k32, "K32GetProcessMemoryInfo")) : nullptr;
  }();
  if (k32_mem) {
    ProcessMemoryCountersEx pmc{};
    pmc.cb = static_cast<DWORD>(sizeof(pmc));
    if (k32_mem(GetCurrentProcess(), &pmc, pmc.cb))
      return {static_cast<std::size_t>(pmc.working_set_size),
              static_cast<std::size_t>(pmc.private_usage), true};
  }
  return {};
}

std::size_t query_reclaimable_ws_bytes() noexcept {
  constexpr std::size_t k_dll_allowance_bytes = std::size_t(64) << 20;
  const WinProcMem pm = query_win_proc_mem();
  if (!pm.ok) return 0;
  const std::size_t shared = pm.ws_bytes > pm.priv_bytes ? (pm.ws_bytes - pm.priv_bytes) : 0;
  return shared > k_dll_allowance_bytes ? (shared - k_dll_allowance_bytes) : 0;
}

std::string win_alloc_error(const char* fn, std::size_t bytes) {
  const DWORD err = GetLastError();
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  const std::uint64_t avail_commit = GlobalMemoryStatusEx(&st) ? static_cast<std::uint64_t>(st.ullAvailPageFile) : 0;
  return std::string(fn) + ": VirtualAlloc of " + std::to_string(bytes) + " bytes failed (win32 error " +
         std::to_string(err) + ", avail_commit=" + std::to_string(avail_commit) + ")";
}
#endif

}

void* alloc_host(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("alloc_host: size must be nonzero");
#ifdef _WIN32
  void* ptr = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!ptr) throw std::runtime_error(win_alloc_error("alloc_host", bytes));
  return ptr;
#else
  const std::size_t mapped = round_up_page_checked(bytes);
  void* ptr = ::mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (ptr == MAP_FAILED) throw std::runtime_error("alloc_host: mmap of " + std::to_string(mapped) + " bytes failed");
#  ifdef MADV_NOHUGEPAGE
  // Explicit opt-out prevents Linux THP compaction stalls under [madvise] and [always].
  ::madvise(ptr, mapped, MADV_NOHUGEPAGE);
#  endif
  return ptr;
#endif
}

void* alloc_host_huge(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("alloc_host_huge: size must be nonzero");
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  const std::size_t mapped = round_up_page_checked(bytes);
  if (mapped < k_huge_page_bytes || mapped > std::numeric_limits<std::size_t>::max() - k_huge_page_bytes)
    return alloc_host(mapped);
  const std::size_t span = mapped + k_huge_page_bytes;
  void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (raw == MAP_FAILED) return alloc_host(mapped);
  const auto base = reinterpret_cast<std::uintptr_t>(raw);
  const auto start = (base + k_huge_page_bytes - 1) & ~(std::uintptr_t(k_huge_page_bytes) - 1);
  if (start > base) ::munmap(raw, start - base);
  if (base + span > start + mapped)
    ::munmap(reinterpret_cast<void*>(start + mapped), (base + span) - (start + mapped));
  void* ptr = reinterpret_cast<void*>(start);
  // Gate MADV_HUGEPAGE on free >=2 MiB buddy blocks so THP defrag=[madvise] never stalls.
  constexpr std::size_t k_buddy_headroom_bytes = std::size_t(512) << 20;
  const bool use_huge =
      mapped <= std::numeric_limits<std::size_t>::max() - k_buddy_headroom_bytes &&
      free_huge_buddy_bytes() >= mapped + k_buddy_headroom_bytes;
#ifdef MADV_NOHUGEPAGE
  ::madvise(ptr, mapped, use_huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#else
  if (use_huge) ::madvise(ptr, mapped, MADV_HUGEPAGE);
#endif
  return ptr;
#else
  return alloc_host(bytes);
#endif
}

void free_host(void* ptr, std::size_t bytes) noexcept {
  if (!ptr) return;
#ifdef _WIN32
  (void)bytes;
  VirtualFree(ptr, 0, MEM_RELEASE);
#else
  if (bytes == 0) return;
  ::munmap(ptr, round_up_page(bytes));
#endif
}

void* reserve_host(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("reserve_host: size must be nonzero");
#ifdef _WIN32
  void* ptr = VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_NOACCESS);
  if (!ptr) throw std::runtime_error(win_alloc_error("reserve_host", bytes));
  return ptr;
#else
  return alloc_host(bytes);
#endif
}

void commit_host(void* base, std::size_t offset_bytes, std::size_t bytes) {
  if (!base || bytes == 0) return;
#ifdef _WIN32
  const std::size_t pg = page_size_bytes();
  const std::size_t start = (offset_bytes / pg) * pg;
  if (bytes > std::numeric_limits<std::size_t>::max() - offset_bytes) throw std::bad_alloc();
  const std::size_t raw_end = offset_bytes + bytes;
  if (raw_end > std::numeric_limits<std::size_t>::max() - (pg - 1)) throw std::bad_alloc();
  const std::size_t end = ((raw_end + pg - 1) / pg) * pg;
  if (!VirtualAlloc(static_cast<std::byte*>(base) + start, end - start, MEM_COMMIT, PAGE_READWRITE))
    throw std::runtime_error(win_alloc_error("commit_host", end - start));
#else
  (void)base;
  (void)offset_bytes;
  (void)bytes;
#endif
}

void decommit_host(void* base, std::size_t offset_bytes, std::size_t bytes) noexcept {
  if (!base || bytes == 0) return;
  const std::size_t pg = page_size_bytes();
  if (offset_bytes > std::numeric_limits<std::size_t>::max() - (pg - 1)) return;
  const std::size_t begin = ((offset_bytes + pg - 1) / pg) * pg;
  const std::size_t raw_end = (bytes > std::numeric_limits<std::size_t>::max() - offset_bytes)
                                  ? std::numeric_limits<std::size_t>::max()
                                  : (offset_bytes + bytes);
  const std::size_t end = (raw_end / pg) * pg;
  if (begin >= end) return;
#ifdef _WIN32
  (void)VirtualFree(static_cast<std::byte*>(base) + begin, end - begin, MEM_DECOMMIT);
#else
  (void)::madvise(static_cast<std::byte*>(base) + begin, end - begin, MADV_DONTNEED);
#endif
}

void release_host(void* ptr, std::size_t bytes) noexcept { free_host(ptr, bytes); }

void copy_stream(void* dst, const void* src, std::size_t bytes) noexcept {
  if (bytes == 0 || dst == src) return;
  if (bytes < k_stream_min_bytes) {
    std::memcpy(dst, src, bytes);
    return;
  }
#if defined(__x86_64__) || defined(_M_X64)
  static const bool has_avx2 = detect_avx2();
  auto* d = static_cast<std::byte*>(dst);
  const auto* s = static_cast<const std::byte*>(src);
  if (has_avx2) copy_nt_avx2(d, s, bytes);
  else copy_nt_sse2(d, s, bytes);
#else
  std::memcpy(dst, src, bytes);
#endif
}

std::size_t page_size_bytes() noexcept {
  static const std::size_t page = [] {
#ifdef _WIN32
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return info.dwPageSize > 0 ? static_cast<std::size_t>(info.dwPageSize) : std::size_t(4096);
#else
    const long sz = ::sysconf(_SC_PAGESIZE);
    return sz > 0 ? static_cast<std::size_t>(sz) : std::size_t(4096);
#endif
  }();
  return page;
}

std::size_t process_private_rss_bytes() noexcept {
#ifdef _WIN32
  return query_win_proc_mem().priv_bytes;
#elif defined(__linux__)
  std::size_t anon_kb = 0, shmem_kb = 0;
  bool got_anon = false, got_shmem = false;
  try {
    std::ifstream in("/proc/self/status");
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("RssAnon:", 0) == 0) {
        anon_kb = static_cast<std::size_t>(std::strtoull(line.c_str() + 8, nullptr, 10));
        got_anon = true;
      } else if (line.rfind("RssShmem:", 0) == 0) {
        shmem_kb = static_cast<std::size_t>(std::strtoull(line.c_str() + 9, nullptr, 10));
        got_shmem = true;
      }
      if (got_anon && got_shmem) break;
    }
  } catch (...) {
  }
  constexpr std::size_t k_max_kb = std::numeric_limits<std::size_t>::max() >> 10;
  const std::size_t sum_kb = anon_kb > k_max_kb - shmem_kb ? k_max_kb : (anon_kb + shmem_kb);
  return sum_kb << 10;
#else
  return 0;
#endif
}

std::size_t currently_pinned_bytes() noexcept {
  return detail::pinned_bytes_counter().load(std::memory_order_relaxed);
}

HostBudget probe_host_budget(bool allow_pin) noexcept {
  const HostMemInfo mem = host_mem_info();
  const auto explicit_limit = parse_env_mb_bytes("H3_HOST_PIN_LIMIT_MB");
  const std::size_t pinned = currently_pinned_bytes();
  const std::size_t static_limit = explicit_limit.value_or(host_pin_limit_for_total(mem.total_bytes, k_is_windows));
  return {
      .total_bytes = mem.total_bytes,
      .avail_bytes = mem.effective_available_bytes(),
      .pin_free_bytes = host_pin_free_bytes(mem, pinned, explicit_limit, k_is_windows),
      .allow_pin = allow_pin && (static_limit > 0),
  };
}

HostMemInfo host_mem_info() noexcept {
  HostMemInfo info{};
#ifdef _WIN32
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  if (GlobalMemoryStatusEx(&st)) {
    info.total_bytes = static_cast<std::size_t>(st.ullTotalPhys);
    info.commit_available_bytes = static_cast<std::size_t>(st.ullAvailPageFile);
    const std::size_t raw_avail = static_cast<std::size_t>(st.ullAvailPhys);
    const std::size_t reclaim = query_reclaimable_ws_bytes();
    const std::size_t capped_reclaim =
        info.total_bytes > raw_avail ? std::min(reclaim, info.total_bytes - raw_avail) : 0;
    info.reclaimable_ws_bytes = capped_reclaim;
    info.available_bytes = raw_avail + capped_reclaim;
  }
#else
  const LinuxMemInfo lm = read_proc_meminfo();
  info.total_bytes = lm.total;
  info.available_bytes = lm.available;
  info.commit_available_bytes = lm.available;
  info.reclaimable_ws_bytes = 0;
#ifdef __linux__
  detail::CgroupMemCap cg = detail::read_cgroup_v2_mem_at("/proc/self/cgroup", "/sys/fs/cgroup");
  if (cg.limit == std::numeric_limits<std::size_t>::max()) {
    const std::size_t host_total = info.total_bytes > 0 ? info.total_bytes : std::numeric_limits<std::size_t>::max();
    cg = detail::read_cgroup_v1_mem_at("/proc/self/cgroup", "/sys/fs/cgroup", host_total);
  }
  if (cg.limit < std::numeric_limits<std::size_t>::max()) {
    info.total_bytes = info.total_bytes > 0 ? std::min(info.total_bytes, cg.limit) : cg.limit;
    info.available_bytes = std::min(info.available_bytes, cg.available);
    info.commit_available_bytes = std::min(info.commit_available_bytes, cg.available);
  }
#endif
#endif
  if (const std::size_t over = host_mem_override_bytes(); over > 0) {
    const std::size_t priv_rss = process_private_rss_bytes();
    const std::size_t cap_avail = over > priv_rss ? (over - priv_rss) : 0;
    info.total_bytes = over;
    info.available_bytes = info.available_bytes > 0 ? std::min(info.available_bytes, cap_avail) : cap_avail;
    info.commit_available_bytes =
        info.commit_available_bytes > 0 ? std::min(info.commit_available_bytes, cap_avail) : cap_avail;
    info.reclaimable_ws_bytes = std::min(info.reclaimable_ws_bytes, info.available_bytes);
  }
  return info;
}

HostRangeResidency host_range_residency(const void* ptr, std::size_t bytes) noexcept {
  HostRangeResidency out{};
  if (!ptr || bytes == 0) return out;
  const std::size_t pg = page_size_bytes();
  const auto start = reinterpret_cast<std::uintptr_t>(ptr);
  const auto mask = static_cast<std::uintptr_t>(pg - 1);
  constexpr auto k_max = std::numeric_limits<std::uintptr_t>::max();
  if (bytes > k_max - start || start > k_max - mask) return out;
  const std::uintptr_t lo = (start + mask) & ~mask;
  const std::uintptr_t hi = (start + bytes) & ~mask;
  if (hi <= lo) return out;
#ifdef _WIN32
  // PSAPI_WORKING_SET_EX_INFORMATION ABI layout (x64 sizeof == 16, attributes bit 0 = Valid).
  struct WsExInfo {
    PVOID addr;
    ULONG_PTR attrs;
  };
#  if defined(_M_X64) || defined(__x86_64__)
  static_assert(sizeof(WsExInfo) == 16);
#  endif
  using QueryWsExFn = BOOL(WINAPI*)(HANDLE, PVOID, DWORD);
  static const QueryWsExFn query_ws_ex = []() noexcept -> QueryWsExFn {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    return k32 ? reinterpret_cast<QueryWsExFn>(GetProcAddress(k32, "K32QueryWorkingSetEx")) : nullptr;
  }();
  constexpr std::size_t k_chunk = 1024;
  WsExInfo batch[k_chunk];
  HANDLE proc = GetCurrentProcess();
  for (std::uintptr_t cur = lo; cur < hi;) {
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(reinterpret_cast<LPCVOID>(cur), &mbi, sizeof(mbi)) || mbi.RegionSize == 0) break;
    const auto base = reinterpret_cast<std::uintptr_t>(mbi.BaseAddress);
    const std::uintptr_t end = mbi.RegionSize > k_max - base ? k_max : base + mbi.RegionSize;
    const std::uintptr_t step = std::min(hi, end) & ~mask;
    if (step <= cur) break;
    if (mbi.State == MEM_COMMIT) {
      out.committed_bytes += static_cast<std::size_t>(step - cur);
      for (std::uintptr_t p = cur; query_ws_ex && p < step;) {
        const std::size_t n = std::min(static_cast<std::size_t>((step - p) / pg), k_chunk);
        for (std::size_t i = 0; i < n; ++i) batch[i] = {reinterpret_cast<PVOID>(p + i * pg), 0};
        if (!query_ws_ex(proc, batch, static_cast<DWORD>(n * sizeof(WsExInfo)))) break;
        for (std::size_t i = 0; i < n; ++i) out.resident_bytes += (batch[i].attrs & ULONG_PTR(1)) ? pg : 0;
        p += n * pg;
      }
    }
    cur = step;
  }
#elif defined(__linux__)
  constexpr std::size_t k_chunk = 4096;
  unsigned char vec[k_chunk];
  std::size_t pages = 0;
  for (std::uintptr_t cur = lo; cur < hi;) {
    const std::size_t n = std::min(static_cast<std::size_t>((hi - cur) / pg), k_chunk);
    if (::mincore(reinterpret_cast<void*>(cur), n * pg, vec) != 0) break;
    for (std::size_t i = 0; i < n; ++i) pages += vec[i] & 1u;
    cur += n * pg;
  }
  out.resident_bytes = out.committed_bytes = pages * pg;
#endif
  return out;
}

std::size_t host_mem_total_bytes() noexcept { return host_mem_info().total_bytes; }

std::size_t host_mem_available_bytes() noexcept { return host_mem_info().available_bytes; }

std::size_t host_ram_env_bytes() noexcept {
  if (const auto b = parse_budget_env_str(env_var("TELA_RAM_BUDGET"))) return *b;
  const auto parsed = parse_env_mb_bytes("H3_HOST_RAM_MB");
  return parsed && *parsed > 0 ? *parsed : 0;
}

std::size_t host_ram_budget_bytes() noexcept { return host_mem_override_bytes(); }

void set_host_ram_budget_bytes(std::size_t bytes) noexcept {
  g_host_ram_budget_bytes.store(bytes, std::memory_order_release);
}

void clear_host_ram_budget_bytes() noexcept {
  g_host_ram_budget_bytes.store(k_ram_budget_unset, std::memory_order_release);
}

bool prefers_nvme_spill(std::size_t need_bytes) noexcept {
  return plan_host_tier(need_bytes, 0, probe_host_budget(false)) == HostTier::disk;
}

bool prefers_parallel_direct() noexcept {
#ifdef _WIN32
  return true;
#else
  return false;
#endif
}

namespace detail {

std::atomic<std::size_t>& pinned_bytes_counter() noexcept {
  static std::atomic<std::size_t> g_pinned_bytes{0};
  return g_pinned_bytes;
}

CgroupMemCap read_cgroup_v2_mem_at(const fs::path& proc_cgroup_path, const fs::path& cgroup_root) noexcept {
  CgroupMemCap cap;
  try {
    std::ifstream cg(proc_cgroup_path);
    if (!cg) return cap;
    std::string rel;
    bool found = false;
    for (std::string line; std::getline(cg, line);) {
      if (line.rfind("0::", 0) == 0) {
        rel = line.substr(3);
        found = true;
        break;
      }
    }
    if (!found) return cap;
    while (!rel.empty() && (rel.back() == '\r' || rel.back() == '\n')) rel.pop_back();
    while (!rel.empty() && rel.front() == '/') rel.erase(rel.begin());
    fs::path dir = rel.empty() ? cgroup_root : (cgroup_root / rel);
    for (int depth = 0; depth < 64; ++depth) {
      if (const auto lim = read_cgroup_u64(dir / "memory.max")) {
        cap.limit = std::min(cap.limit, *lim);
        const std::size_t cur = read_cgroup_u64(dir / "memory.current").value_or(0);
        const std::size_t inactive_file = read_cgroup_stat_field(dir / "memory.stat", "inactive_file");
        const std::size_t free_part = *lim > cur ? *lim - cur : std::size_t(0);
        const std::size_t avail =
            inactive_file >= *lim - free_part ? *lim : (free_part + inactive_file);
        cap.available = std::min(cap.available, avail);
      }
      if (dir == cgroup_root) break;
      const fs::path parent = dir.parent_path();
      if (parent.empty() || parent == dir) break;
      dir = parent;
    }
  } catch (...) {
  }
  return cap;
}

CgroupMemCap read_cgroup_v1_mem_at(const fs::path& proc_cgroup_path, const fs::path& cgroup_root,
                                   std::size_t host_total_bytes) noexcept {
  CgroupMemCap cap;
  constexpr std::size_t k_unlimited_sentinel = std::size_t(1) << 60;
  try {
    std::ifstream cg(proc_cgroup_path);
    if (!cg) return cap;
    std::string rel;
    bool found = false;
    for (std::string line; std::getline(cg, line);) {
      const std::size_t c1 = line.find(':');
      if (c1 == std::string::npos) continue;
      const std::size_t c2 = line.find(':', c1 + 1);
      if (c2 == std::string::npos) continue;
      const std::string_view ctrls(line.data() + c1 + 1, c2 - c1 - 1);
      if (cgroup_controllers_has_memory(ctrls)) {
        rel = line.substr(c2 + 1);
        found = true;
        break;
      }
    }
    if (!found) return cap;
    while (!rel.empty() && (rel.back() == '\r' || rel.back() == '\n')) rel.pop_back();
    while (!rel.empty() && rel.front() == '/') rel.erase(rel.begin());
    std::error_code ec;
    fs::path root_dir = cgroup_root / "memory";
    if (!fs::is_directory(root_dir, ec) || ec) root_dir = cgroup_root;
    fs::path dir = rel.empty() ? root_dir : (root_dir / rel);
    for (int depth = 0; depth < 64; ++depth) {
      if (const auto lim = read_cgroup_u64(dir / "memory.limit_in_bytes")) {
        if (*lim > 0 && *lim < k_unlimited_sentinel && *lim < host_total_bytes) {
          cap.limit = std::min(cap.limit, *lim);
          const std::size_t cur = read_cgroup_u64(dir / "memory.usage_in_bytes").value_or(0);
          const std::size_t inactive_file = read_cgroup_v1_inactive_file(dir / "memory.stat");
          const std::size_t free_part = *lim > cur ? *lim - cur : std::size_t(0);
          const std::size_t avail =
              inactive_file >= *lim - free_part ? *lim : (free_part + inactive_file);
          cap.available = std::min(cap.available, avail);
        }
      }
      if (dir == root_dir) break;
      const fs::path parent = dir.parent_path();
      if (parent.empty() || parent == dir) break;
      dir = parent;
    }
  } catch (...) {
  }
  return cap;
}

}

std::size_t host_pin_limit_bytes() noexcept {
  if (const auto parsed = parse_env_mb_bytes("H3_HOST_PIN_LIMIT_MB")) return *parsed;
  return host_pin_limit_for_total(host_mem_total_bytes(), k_is_windows);
}

std::size_t host_pin_ceiling_bytes(const HostMemInfo& mem, std::size_t already_pinned_bytes) noexcept {
  const std::size_t pin_free =
      host_pin_free_bytes(mem, already_pinned_bytes, parse_env_mb_bytes("H3_HOST_PIN_LIMIT_MB"), k_is_windows);
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  return already_pinned_bytes > k_max - pin_free ? k_max : (already_pinned_bytes + pin_free);
}

std::size_t host_pin_headroom_bytes() noexcept {
  return host_reserve_bytes(host_mem_total_bytes());
}

void trim_working_set(std::size_t min_reclaimable_bytes) noexcept {
#ifdef _WIN32
  if (min_reclaimable_bytes > 0 && query_reclaimable_ws_bytes() < min_reclaimable_bytes) return;
  (void)::SetProcessWorkingSetSize(::GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
#else
  (void)min_reclaimable_bytes;
#endif
}

}
