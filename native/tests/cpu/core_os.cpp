#include "check.h"
#include "core/os.h"
#include "core/ring.h"
#include "core/perf.h"
#include "core/safetensors.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifndef _WIN32
#  include <fcntl.h>
#  include <unistd.h>
#endif

using check::require;
namespace fs = std::filesystem;
namespace os = tela::os;

namespace {

void evict_file_cache(const fs::path& path) {
#if defined(__linux__)
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd >= 0) {
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
  }
#else
  (void)path;
#endif
}

void test_mapped_file() {
  const fs::path file = check::scratch("core_os_mapped.bin");
  std::string payload;
  payload.reserve(16384);
  for (int i = 0; i < 16384; ++i) payload.push_back(static_cast<char>((i * 131 + 17) & 0xff));
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    require(static_cast<bool>(out), "write scratch file");
  }

  os::MappedFile mf(file);
  require(!mf.empty() && mf.size() == payload.size(), "MappedFile size matches");
  require(mf.data() != nullptr && std::memcmp(mf.data(), payload.data(), payload.size()) == 0, "MappedFile bytes match");
  require(mf.offset_of(mf.data(), 16) == std::optional<std::size_t>(0), "offset_of base");
  require(mf.offset_of(mf.data() + 123, 456) == std::optional<std::size_t>(123), "offset_of interior");
  require(!mf.offset_of(mf.data() + payload.size() - 8, 16).has_value(), "offset_of past end");
  require(!mf.offset_of(nullptr, 1).has_value(), "offset_of nullptr");
  mf.advise_dontneed(0, 4096);
  mf.advise_dontneed();

  os::MappedFile moved(std::move(mf));
  require(mf.empty() && mf.data() == nullptr, "moved-from MappedFile is empty");
  require(moved.size() == payload.size() && std::memcmp(moved.data(), payload.data(), payload.size()) == 0,
          "moved-to MappedFile retains data");
  os::MappedFile assigned;
  assigned = std::move(moved);
  require(moved.empty() && assigned.size() == payload.size(), "move-assigned MappedFile retains size");

  const fs::path empty_file = check::scratch("core_os_empty.bin");
  { std::ofstream out(empty_file, std::ios::binary | std::ios::trunc); }
  os::MappedFile empty_mf(empty_file);
  require(empty_mf.empty() && empty_mf.size() == 0 && empty_mf.data() == nullptr, "empty file maps cleanly");
  require(empty_mf.direct_align_bytes() == 0, "empty file direct align is 0");

  require(!check::error_of([] { os::MappedFile bad("/no/such/core_os_file.bin"); }).empty(), "missing file throws");
  require(!check::error_of([&] { os::MappedFile dir(file.parent_path()); }).empty(), "directory throws");

  std::error_code ec;
  fs::remove(file, ec);
  fs::remove(empty_file, ec);
}

void test_alloc_host() {
  const std::size_t pg = os::page_size_bytes();
  for (std::size_t sz : {std::size_t(4096), std::size_t(4) << 20, (std::size_t(3) << 20) + 123}) {
    void* ptr = os::alloc_host(sz);
    require(ptr != nullptr, "alloc_host non-null");
    require(reinterpret_cast<std::uintptr_t>(ptr) % pg == 0, "alloc_host page aligned");
    auto* bytes = static_cast<std::uint8_t*>(ptr);
    bytes[0] = 0x5a;
    bytes[sz - 1] = 0xa5;
    require(bytes[0] == 0x5a && bytes[sz - 1] == 0xa5, "alloc_host readable/writable");
    os::free_host(ptr, sz);
  }
  os::free_host(nullptr, 0);
  require(!check::error_of([] { (void)os::alloc_host(0); }).empty(), "alloc_host(0) throws");

  constexpr std::size_t k_2m = std::size_t(2) << 20;
  for (std::size_t sz : {std::size_t(4096), k_2m, k_2m + pg, (std::size_t(4) << 20) + 123}) {
    void* ptr = os::alloc_host_huge(sz);
    require(ptr != nullptr, "alloc_host_huge non-null");
#if defined(__linux__)
    const std::size_t expected_align = sz >= k_2m ? k_2m : pg;
#else
    const std::size_t expected_align = pg;
#endif
    require(reinterpret_cast<std::uintptr_t>(ptr) % expected_align == 0, "alloc_host_huge aligned");
    auto* bytes = static_cast<std::uint8_t*>(ptr);
    bytes[0] = 0x55;
    bytes[sz - 1] = 0xaa;
    require(bytes[0] == 0x55 && bytes[sz - 1] == 0xaa, "alloc_host_huge readable/writable");
    os::free_host(ptr, sz);
  }
  require(!check::error_of([] { (void)os::alloc_host_huge(0); }).empty(), "alloc_host_huge(0) throws");
}

void test_copy_stream() {
  constexpr std::size_t k_max = (std::size_t(8) << 20) + 128;
  std::vector<std::uint8_t> src(k_max);
  std::vector<std::uint8_t> dst(k_max);
  for (std::size_t i = 0; i < k_max; ++i) src[i] = static_cast<std::uint8_t>((i * 251 + 13) & 0xff);

  const std::size_t sizes[] = {1, 31, 32, (std::size_t(256) << 10) - 1, std::size_t(256) << 10,
                               (std::size_t(256) << 10) + 7, std::size_t(8) << 20};
  const std::size_t offsets[] = {0, 1, 7, 15, 16, 31, 32, 33};
  for (std::size_t sz : sizes) {
    for (std::size_t dst_off : offsets) {
      for (std::size_t src_off : {std::size_t(0), std::size_t(1), std::size_t(17), std::size_t(33)}) {
        if (sz >= (std::size_t(8) << 20) && (dst_off > 1 || src_off > 1)) continue;
        std::memset(dst.data() + dst_off, 0xcc, sz + 16);
        os::copy_stream(dst.data() + dst_off, src.data() + src_off, sz);
        require(std::memcmp(dst.data() + dst_off, src.data() + src_off, sz) == 0,
                "copy_stream mismatch size=" + std::to_string(sz) + " dst_off=" + std::to_string(dst_off) +
                    " src_off=" + std::to_string(src_off));
        require(dst[dst_off + sz] == 0xcc, "copy_stream overwrote sentinel");
      }
    }
  }
}

void verify_direct_file(const fs::path& dir, const char* label, bool expect_direct_possible) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return;
  const fs::path file = dir / ("tela_core_os_direct_" + std::to_string(os::process_id()) + "_" + label + ".bin");
  constexpr std::size_t k_file_bytes = (std::size_t(2) << 20) + 137;
  std::vector<std::uint8_t> payload(k_file_bytes);
  for (std::size_t i = 0; i < k_file_bytes; ++i) payload[i] = static_cast<std::uint8_t>((i * 73 + 9) & 0xff);
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    require(static_cast<bool>(out), std::string("write direct file ") + label);
  }

  evict_file_cache(file);
  os::MappedFile mf(file);
  const std::size_t align = mf.direct_align_bytes();
  if (expect_direct_possible && align > 0) {
    require(align >= 4096 && (align & (align - 1)) == 0, "direct_align_bytes power of two >= 4096");
  }

  const std::size_t read_bytes = (k_file_bytes + 4095) & ~std::size_t(4095);
  void* dst = os::alloc_host(read_bytes);
  std::memset(dst, 0xaa, read_bytes);
  mf.read_direct(0, dst, read_bytes);
  require(std::memcmp(dst, payload.data(), k_file_bytes) == 0, std::string("read_direct full match ") + label);

  std::memset(dst, 0xbb, read_bytes);
  mf.read_direct(4096, dst, read_bytes - 4096);
  require(std::memcmp(dst, payload.data() + 4096, k_file_bytes - 4096) == 0,
          std::string("read_direct offset+EOF match ") + label);
  os::free_host(dst, read_bytes);

  volatile std::uint8_t touch = 0;
  for (std::size_t i = 0; i < k_file_bytes; i += 4096) touch = static_cast<std::uint8_t>(touch ^ static_cast<std::uint8_t>(mf.data()[i]));
  (void)touch;
#ifndef _WIN32
  require(mf.is_cached(0, k_file_bytes), std::string("is_cached warm after touch ") + label);
#else
  (void)mf.is_cached(0, k_file_bytes);
#endif

  fs::remove(file, ec);
}

void test_direct_io() {
  verify_direct_file(fs::temp_directory_path(), "tmp", false);
#ifndef _WIN32
  verify_direct_file("/var/tmp", "vartmp", true);
  verify_direct_file("/dev/shm", "shm", false);
#endif
}

void test_perf_notes_uaf() {
  tela::perf::state().reset();
  const std::string expected_tag = std::string(64, 'k') + "_tag";
  const std::string expected_reason = std::string(64, 'r') + "_reason";
  {
    std::string tag = expected_tag;
    std::string reason = expected_reason;
    tela::perf::state().note(tag.c_str(), reason.c_str());
    tela::perf::state().note(tag.c_str(), "second_reason_ignored");
    std::fill(tag.begin(), tag.end(), 'X');
    std::fill(reason.begin(), reason.end(), 'Y');
  }
  std::vector<std::string> churn(32, std::string(72, 'Z'));
  tela::perf::state().note(nullptr, nullptr);
  {
    const tela::perf::Snapshot snap = tela::perf::state().snapshot();
    require(snap.note_count(expected_tag) == 2, "perf::State::notes preserved owned key and counted repeated note");
    require(snap.note_reason(expected_tag) == expected_reason,
            "perf::State::notes preserved owned reason after reason freed");
    require(snap.note_count("unknown") == 1 && snap.note_reason("unknown").empty(),
            "perf::State::note(nullptr, nullptr) recorded under unknown with empty reason");
  }
  (void)churn;
  tela::perf::state().reset();
}

void test_write_safetensors_roundtrip() {
  const fs::path path = check::scratch("core_os_st_roundtrip.safetensors");
  std::error_code ec;
  fs::remove(path, ec);

  const std::vector<float> seed_f32 = {99.0f};
  const std::vector<std::pair<std::string, tela::TensorView>> initial = {
      {"old", {tela::Dtype::f32, {1}, reinterpret_cast<const std::byte*>(seed_f32.data()), sizeof(float)}}};
  tela::write_safetensors(path, initial);

  const std::vector<float> f32_vals = {1.25f, -2.5f, 3.75f, 0.0f};
  const std::vector<std::int8_t> i8_vals = {10, -20, 30, -40, 50};
  const std::vector<std::int32_t> i32_vals = {100000, -200000, 300000};
  const std::vector<std::pair<std::string, tela::TensorView>> tensors = {
      {"b_i8", {tela::Dtype::i8, {5}, reinterpret_cast<const std::byte*>(i8_vals.data()), i8_vals.size()}},
      {"a_f32", {tela::Dtype::f32, {2, 2}, reinterpret_cast<const std::byte*>(f32_vals.data()), f32_vals.size() * sizeof(float)}},
      {"c_i32", {tela::Dtype::i32, {3}, reinterpret_cast<const std::byte*>(i32_vals.data()), i32_vals.size() * sizeof(std::int32_t)}},
  };
  const std::vector<std::pair<std::string, std::string>> meta = {{"format", "pt"}, {"tag", "atomic"}};
  tela::write_safetensors(path, tensors, meta);

  const tela::Safetensors st(path);
  require(!st.has("old"), "atomic write_safetensors replaced prior file");
  require(st.has("a_f32") && st.has("b_i8") && st.has("c_i32"), "round-trip tensor names present");
  require(st.metadata().at("format") == "pt" && st.metadata().at("tag") == "atomic", "round-trip metadata intact");

  std::vector<float> got_f32(f32_vals.size(), 0.f);
  tela::read_into(st, "a_f32", got_f32.data(), got_f32.size());
  require(got_f32 == f32_vals, "round-trip f32 values match");
  const tela::TensorView& got_i8 = st.at("b_i8");
  require(got_i8.dtype == tela::Dtype::i8 && got_i8.bytes == i8_vals.size() &&
              std::memcmp(got_i8.data, i8_vals.data(), i8_vals.size()) == 0,
          "round-trip i8 bytes match");
  const tela::TensorView& got_i32 = st.at("c_i32");
  require(got_i32.dtype == tela::Dtype::i32 && got_i32.bytes == i32_vals.size() * sizeof(std::int32_t) &&
              std::memcmp(got_i32.data, i32_vals.data(), got_i32.bytes) == 0,
          "round-trip i32 bytes match");

  fs::remove(path, ec);
}

void test_host_memory() {
  const std::size_t pg = os::page_size_bytes();
  require(pg >= 4096 && (pg & (pg - 1)) == 0, "page_size_bytes >= 4096 and power of two");

  check::EnvGuard guard("H3_HOST_RAM_MB");
  const std::size_t total = os::host_mem_total_bytes();
  const std::size_t avail = os::host_mem_available_bytes();
  require(total > (std::size_t(64) << 20), "host_mem_total_bytes > 64 MiB");
  require(avail > 0 && avail <= total, "0 < host_mem_available_bytes <= total");

  const os::HostMemInfo raw_info = os::host_mem_info();
  require(raw_info.total_bytes == total, "host_mem_info().total_bytes matches total");
  require(raw_info.available_bytes > 0 && raw_info.available_bytes <= raw_info.total_bytes,
          "host_mem_info().available_bytes within total");
  require(raw_info.commit_available_bytes > 0, "host_mem_info().commit_available_bytes > 0");

  check::EnvGuard pin_guard("H3_HOST_PIN_LIMIT_MB");
  os::set_env("H3_HOST_RAM_MB", "4096");
  constexpr std::size_t k_override = std::size_t(4096) << 20;
  require(os::host_mem_total_bytes() == k_override, "H3_HOST_RAM_MB overrides total");
  require(os::host_mem_available_bytes() > 0 && os::host_mem_available_bytes() <= k_override,
          "H3_HOST_RAM_MB caps available");
  const std::size_t capped_commit = os::host_mem_info().commit_available_bytes;
  require(capped_commit > 0 && capped_commit <= k_override, "H3_HOST_RAM_MB caps commit_available");
  require(os::host_pin_limit_bytes() > 0 && os::host_pin_limit_bytes() <= k_override,
          "host_pin_limit_bytes bounded by total");
  require(os::host_pin_headroom_bytes() > 0 && os::host_pin_headroom_bytes() < k_override,
          "host_pin_headroom_bytes positive and below total");

  os::set_env("H3_HOST_RAM_MB", "10");
  constexpr std::size_t k_small_pin_limit = os::k_is_windows ? (std::size_t(5) << 20) : ((std::size_t(10) << 20) / 4) * 3;
  require(os::host_pin_limit_bytes() == k_small_pin_limit, "small host pin limit scales continuously");
  require(os::host_pin_headroom_bytes() == (std::size_t(10) << 20) / 4, "small host pin headroom scales to total / 4");

  os::set_env("H3_HOST_PIN_LIMIT_MB", "128");
  require(os::host_pin_limit_bytes() == (std::size_t(128) << 20), "H3_HOST_PIN_LIMIT_MB overrides pin limit");
  os::set_env("H3_HOST_PIN_LIMIT_MB", "0");
  require(os::host_pin_limit_bytes() == 0, "H3_HOST_PIN_LIMIT_MB=0 sets pin limit to 0");
  os::set_env("H3_HOST_PIN_LIMIT_MB", "128abc");
  require(os::host_pin_limit_bytes() == k_small_pin_limit, "trailing garbage in H3_HOST_PIN_LIMIT_MB ignored");
  os::set_env("H3_HOST_PIN_LIMIT_MB", "99999999999999999999");
  require(os::host_pin_limit_bytes() == std::numeric_limits<std::size_t>::max(), "H3_HOST_PIN_LIMIT_MB overflow clamps");
  os::unset_env("H3_HOST_PIN_LIMIT_MB");
  os::set_env("H3_HOST_RAM_MB", "4096xyz");
  require(os::host_mem_total_bytes() == total, "trailing garbage in H3_HOST_RAM_MB ignored");
  os::trim_working_set(std::size_t(256) << 20);
}

void test_reserved_host_va() {
  constexpr std::size_t k_bytes = std::size_t(4) << 20;
  const std::size_t pg = os::page_size_bytes();
  void* base = os::reserve_host(k_bytes);
  require(base != nullptr, "reserve_host non-null");
  require(reinterpret_cast<std::uintptr_t>(base) % pg == 0, "reserve_host page aligned");

  auto check_res = [](const void* addr, std::size_t len, std::size_t res, std::size_t com, const char* msg) {
    const auto r = os::host_range_residency(addr, len);
    require(r.resident_bytes == res && r.committed_bytes == com, msg);
  };
  check_res(nullptr, 0, 0, 0, "null residency is zero");
  check_res(base, k_bytes, 0, 0, "fresh reserve_host has zero residency");

  os::commit_host(base, std::size_t(1) << 20, std::size_t(2) << 20);
  auto* p = static_cast<std::uint8_t*>(base);
  std::memset(p + (std::size_t(1) << 20), 0x3c, std::size_t(2) << 20);
  require(p[std::size_t(1) << 20] == 0x3c && p[(std::size_t(3) << 20) - 1] == 0x3c, "committed range writable");
#if defined(__linux__) || defined(_WIN32)
  check_res(p + (std::size_t(1) << 20), std::size_t(2) << 20, std::size_t(2) << 20, std::size_t(2) << 20, "touched range resident");
  check_res(base, std::size_t(1) << 20, 0, 0, "untouched prefix stays non-resident");
#endif

  os::decommit_host(base, std::size_t(1) << 20, std::size_t(1) << 20);
  require(p[std::size_t(2) << 20] == 0x3c && p[(std::size_t(3) << 20) - 1] == 0x3c,
          "decommit preserves untouched neighbor range");
#if defined(__linux__) || defined(_WIN32)
  check_res(p + (std::size_t(1) << 20), std::size_t(1) << 20, 0, 0, "decommit clears residency");
  check_res(p + (std::size_t(2) << 20), std::size_t(1) << 20, std::size_t(1) << 20, std::size_t(1) << 20, "neighbor remains resident");
#endif
  os::commit_host(base, std::size_t(1) << 20, std::size_t(1) << 20);
  p[std::size_t(1) << 20] = 0x7e;
  require(p[std::size_t(1) << 20] == 0x7e, "recommitted range writable");
  os::release_host(base, k_bytes);
  os::release_host(nullptr, 0);
  require(!check::error_of([] { (void)os::reserve_host(0); }).empty(), "reserve_host(0) throws");
}

void test_read_cached_and_atomic_replace() {
  const fs::path dst = check::scratch("core_os_atomic_dst.bin");
  const fs::path tmp = check::scratch("core_os_atomic_tmp.bin");
  std::error_code ec;
  fs::remove(dst, ec);
  fs::remove(tmp, ec);

  auto write_checked = [](const fs::path& path, const std::vector<std::uint8_t>& data) {
    std::FILE* fp = os::open_file_write(path);
    require(fp != nullptr, "open_file_write succeeded");
    require(std::fwrite(data.data(), 1, data.size(), fp) == data.size(), "fwrite payload");
    require(std::fflush(fp) == 0, "fflush payload");
    os::sync_file(fp, path);
    require(std::fclose(fp) == 0, "fclose payload");
  };

  std::vector<std::uint8_t> old_payload(65536, 0x11);
  write_checked(dst, old_payload);

  std::vector<std::uint8_t> new_payload((std::size_t(1) << 20) + 333);
  for (std::size_t i = 0; i < new_payload.size(); ++i)
    new_payload[i] = static_cast<std::uint8_t>((i * 197 + 23) & 0xff);
  write_checked(tmp, new_payload);

  os::atomic_replace(tmp, dst);
  require(!fs::exists(tmp, ec) && fs::exists(dst, ec), "atomic_replace moved tmp onto existing dst");

  os::MappedFile mf(dst);
  require(mf.size() == new_payload.size(), "atomic_replace target size matches new payload");
#if defined(_WIN32) || defined(__linux__)
  require(mf.prefers_cached_read(), "prefers_cached_read enabled on Win32 and Linux");
#endif
#if defined(__linux__)
  if (!os::prefers_nvme_spill(mf.size()) && os::host_mem_available_bytes() > (std::size_t(8) << 30)) {
    require(mf.prefers_cached_read_cold(), "small file prefers_cached_read_cold on Linux with RAM headroom");
  } else if (os::prefers_nvme_spill(mf.size())) {
    require(!mf.prefers_cached_read_cold(), "tight host disables prefers_cached_read_cold");
  }
  {
    check::EnvGuard guard("H3_HOST_RAM_MB", "1");
    os::MappedFile mf_tight(dst);
    require(!mf_tight.prefers_cached_read_cold(), "tight RAM disables prefers_cached_read_cold");
  }
#endif
  std::vector<std::uint8_t> got(new_payload.size(), 0);
  mf.read_cached(0, got.data(), got.size());
  require(std::memcmp(got.data(), new_payload.data(), new_payload.size()) == 0, "read_cached full match");

  std::vector<std::uint8_t> sub(13579, 0);
  mf.read_cached(4123, sub.data(), sub.size());
  require(std::memcmp(sub.data(), new_payload.data() + 4123, sub.size()) == 0, "read_cached unaligned slice match");
  require(!check::error_of([&] { mf.read_cached(mf.size() - 4, sub.data(), 8); }).empty(),
          "read_cached past EOF throws");

  fs::remove(dst, ec);
  fs::remove(tmp, ec);
}

void test_utf8_env_and_paths() {
  const std::string samples[] = {
      "\xE8\xBD\xAF\xE4\xBB\xB6_\xE6\xA8\xA1\xE5\x9E\x8B.safetensors",
      "\xD0\xBC\xD0\xBE\xD0\xB4\xD0\xB5\xD0\xBB\xD1\x8C_\xD1\x82\xD0\xB5\xD1\x81\xD1\x82.safetensors",
      "caf\xC3\xA9_r\xC3\xA9sum\xC3\xA9_\xF0\x9F\x8E\xAC.png",
  };
  check::EnvGuard guard("TELA_UTF8_ROUNDTRIP_TEST");
  for (const std::string& sample : samples) {
    os::set_env("TELA_UTF8_ROUNDTRIP_TEST", sample.c_str());
    require(os::env_var("TELA_UTF8_ROUNDTRIP_TEST") == sample, "env_var round-trips UTF-8 value");

    const fs::path p = tela::parse::path_from_utf8(sample);
    require(tela::parse::utf8_from_path(p) == sample, "path_from_utf8/utf8_from_path round-trip");
    require(tela::parse::is_bare_filename(p), "is_bare_filename accepts UTF-8 bare filename");

    const std::string nested = "\xE6\xA8\xA1\xE5\x9E\x8B/" + sample;
    const fs::path nested_p = tela::parse::path_from_utf8(nested);
    require(tela::parse::utf8_from_path(nested_p) == nested, "nested UTF-8 path round-trip");
    require(!tela::parse::is_bare_filename(nested_p), "is_bare_filename rejects nested UTF-8 path");
  }
  os::unset_env("TELA_UTF8_ROUNDTRIP_TEST");
  require(os::env_var("TELA_UTF8_ROUNDTRIP_TEST").empty(), "unset_env clears UTF-8 var");

  const fs::path expanded = tela::parse::expand_env_path("~/\xE6\xA8\xA1\xE5\x9E\x8B/\xD1\x82\xD0\xB5\xD1\x81\xD1\x82");
  require(expanded == (os::home_dir() / tela::parse::path_from_utf8("\xE6\xA8\xA1\xE5\x9E\x8B/\xD1\x82\xD0\xB5\xD1\x81\xD1\x82")),
          "expand_env_path preserves UTF-8 segments");

  const check::ScratchDir utf8_dir("utf8_roundtrip");
  const fs::path utf8_dst =
      utf8_dir.dir / tela::parse::path_from_utf8("caf\xC3\xA9_\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E_\xD1\x82\xD0\xB5\xD1\x81\xD1\x82.bin");
  const fs::path utf8_tmp =
      utf8_dir.dir / tela::parse::path_from_utf8("caf\xC3\xA9_\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E_\xD1\x82\xD0\xB5\xD1\x81\xD1\x82.tmp");
  const std::string payload = "utf8_file_roundtrip_payload_1234";
  std::FILE* fp = os::open_file_write(utf8_tmp);
  require(fp != nullptr, "open_file_write succeeds on UTF-8 path");
  require(std::fwrite(payload.data(), 1, payload.size(), fp) == payload.size(), "fwrite UTF-8 payload");
  require(std::fflush(fp) == 0, "fflush UTF-8 payload");
  os::sync_file(fp, utf8_tmp);
  require(std::fclose(fp) == 0, "fclose UTF-8 payload");
  os::atomic_replace(utf8_tmp, utf8_dst);
  os::MappedFile mf(utf8_dst);
  require(mf.size() == payload.size() && std::memcmp(mf.data(), payload.data(), payload.size()) == 0,
          "MappedFile round-trips UTF-8 path");
}

void test_paths_env_tty(int argc, char** argv) {
  os::init_console_utf8();
  const std::vector<std::string> cli_args = os::command_line_args(argc, argv);
  require(!cli_args.empty() && !cli_args[0].empty(), "command_line_args returns non-empty argv[0]");
  if (!os::k_is_windows) {
    require(cli_args.size() == static_cast<std::size_t>(argc), "command_line_args preserves POSIX argc");
    require(os::command_line_args(0, nullptr).empty(), "command_line_args(0, nullptr) is empty on POSIX");
  }

  const fs::path exe_dir = os::executable_dir();
  require(!exe_dir.empty() && fs::is_directory(exe_dir), "executable_dir is an existing directory");

  check::EnvGuard env_guard("H3_CORE_OS_TEST_VAR", "sfumato-v0.1");
  require(os::env_var("H3_CORE_OS_TEST_VAR") == "sfumato-v0.1", "env_var returns set value");
  os::unset_env("H3_CORE_OS_TEST_VAR");
  require(os::env_var("H3_CORE_OS_TEST_VAR").empty(), "unset_env clears value");
  require(os::env_var("H3_DEFINITELY_UNSET_VAR_987654").empty(), "env_var returns empty for unset");
  require(os::env_var(nullptr).empty(), "env_var(nullptr) returns empty");

  const fs::path home = os::home_dir();
  require(!home.empty(), "home_dir is non-empty");
  require(os::process_id() > 0, "process_id > 0");

  require(!os::is_tty(-1), "is_tty(-1) is false");

#ifndef _WIN32
  require(os::is_executable("/bin/sh"), "is_executable(/bin/sh) is true");
  require(!os::is_executable("/no/such/binary"), "is_executable(missing) is false");
#endif
}

void test_subprocess() {
  const std::string token = "sfumato-stdin-check\n";
#ifdef _WIN32
  const std::vector<std::string> ok_cmd = {"findstr.exe", "/C:sfumato-stdin-check"};
#else
  const std::vector<std::string> ok_cmd = {"/bin/sh", "-c", "read line && [ \"$line\" = sfumato-stdin-check ]"};
#endif
  require(os::run_subprocess_stdin(ok_cmd, token.data(), token.size()) == 0, "run_subprocess_stdin matched stdin");
  const std::string wrong = "wrong-token\n";
  require(os::run_subprocess_stdin(ok_cmd, wrong.data(), wrong.size()) != 0, "run_subprocess_stdin reports non-zero");
  require(!check::error_of([] { (void)os::run_subprocess_stdin({}, nullptr, 0); }).empty(), "empty argv throws");

#ifdef _WIN32
  const std::vector<std::string> out_cmd = {"cmd.exe", "/c", "echo tela_os_proc_ok && echo tela_os_err_ok 1>&2"};
#else
  const std::vector<std::string> out_cmd = {"/bin/sh", "-c", "echo tela_os_proc_ok; echo tela_os_err_ok >&2"};
#endif
  os::Process proc(out_cmd, false, true, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  require(proc.finish() == 0, "os::Process exited 0");
  const std::string text(raw.begin(), raw.end());
  require(text.find("tela_os_proc_ok") != std::string::npos && text.find("tela_os_err_ok") != std::string::npos,
          "os::Process captured stdout+stderr: " + text);
}

void test_async_prefaulter() {
  const fs::path file = check::scratch("core_os_prefault.bin");
  constexpr std::size_t k_bytes = std::size_t(3) << 20;
  std::vector<std::uint8_t> payload(k_bytes);
  for (std::size_t i = 0; i < k_bytes; ++i) payload[i] = static_cast<std::uint8_t>((i * 29 + 7) & 0xff);
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    require(static_cast<bool>(out), "write prefault test file");
  }
  evict_file_cache(file);
  os::MappedFile mf(file);

  os::AsyncPrefaulter empty_pf;
  empty_pf.start({});
  require(!empty_pf.active() && !empty_pf.finished() && empty_pf.prefaulted_bytes() == 0,
          "empty AsyncPrefaulter stays idle");

  os::AsyncPrefaulter pf;
  pf.start({{mf.data(), mf.size()}});
  os::AsyncPrefaulter moved(std::move(pf));
  moved.stop();
  require(!moved.active() && !moved.finished(), "AsyncPrefaulter stopped cleanly");
  require(moved.prefaulted_bytes() == 0, "stopped AsyncPrefaulter resets state");

  os::AsyncPrefaulter pf2;
  pf2.start({{mf.data(), std::size_t(1) << 20}, {mf.data() + (std::size_t(1) << 20), mf.size() - (std::size_t(1) << 20)}});
  while (!pf2.finished()) {}
  require(pf2.prefaulted_bytes() == mf.size(), "AsyncPrefaulter completed full prefault");
  pf2.stop();

  std::error_code ec;
  fs::remove(file, ec);
}

void write_text(const fs::path& p, const std::string& content) {
  std::error_code ec;
  fs::create_directories(p.parent_path(), ec);
  std::FILE* fp = os::open_file_write(p);
  require(fp != nullptr, "open synthetic cgroup file");
  require(std::fwrite(content.data(), 1, content.size(), fp) == content.size(), "write synthetic cgroup file");
  std::fclose(fp);
}

void test_synthetic_cgroup_v2_parser() {
  constexpr std::size_t k_gib = std::size_t(1) << 30;
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  const fs::path root = check::scratch("cgroup_v2_synth");
  std::error_code ec;
  fs::remove_all(root, ec);

  {
    const fs::path cg_root = root / "case_ancestor";
    const fs::path proc_cg = root / "proc_ancestor";
    write_text(proc_cg, "0::/parent/leaf\n");
    write_text(cg_root / "memory.max", std::to_string(16 * k_gib) + "\n");
    write_text(cg_root / "memory.current", std::to_string(1 * k_gib) + "\n");
    write_text(cg_root / "parent" / "memory.max", std::to_string(8 * k_gib) + "\n");
    write_text(cg_root / "parent" / "memory.current", std::to_string(2 * k_gib) + "\n");
    write_text(cg_root / "parent" / "memory.stat", "anon 1073741824\ninactive_file " + std::to_string(k_gib) + "\n");
    write_text(cg_root / "parent" / "leaf" / "memory.max", std::to_string(12 * k_gib) + "\n");
    write_text(cg_root / "parent" / "leaf" / "memory.current", std::to_string(2 * k_gib) + "\n");
    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
    require(cap.limit == 8 * k_gib, "tighter ancestor limit wins");
    require(cap.available == 7 * k_gib, "inactive_file added to available headroom");
  }

  {
    const fs::path cg_root = root / "case_inactive_clamp";
    const fs::path proc_cg = root / "proc_inactive_clamp";
    write_text(proc_cg, "0::/slice\n");
    write_text(cg_root / "slice" / "memory.max", std::to_string(4 * k_gib) + "\n");
    write_text(cg_root / "slice" / "memory.current", std::to_string(1 * k_gib) + "\n");
    write_text(cg_root / "slice" / "memory.stat", "inactive_file " + std::to_string(5 * k_gib) + "\n");
    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
    require(cap.limit == 4 * k_gib && cap.available == 4 * k_gib, "inactive_file clamped to limit");
  }

  {
    const fs::path cg_root = root / "case_over_max";
    const fs::path proc_cg = root / "proc_over_max";
    write_text(proc_cg, "0::/over\n");
    write_text(cg_root / "over" / "memory.max", std::to_string(4 * k_gib) + "\n");
    write_text(cg_root / "over" / "memory.current", std::to_string(5 * k_gib) + "\n");
    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
    require(cap.limit == 4 * k_gib && cap.available == 0, "current > max saturates available to 0");
  }

  {
    const fs::path cg_root = root / "case_unlimited";
    const fs::path proc_cg = root / "proc_unlimited";
    write_text(proc_cg, "0::/free\n");
    write_text(cg_root / "memory.max", "max\n");
    write_text(cg_root / "free" / "memory.max", "max\n");
    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
    require(cap.limit == k_max && cap.available == k_max, "all max returns SIZE_MAX");
  }

  {
    const fs::path cg_root = root / "case_corrupt";
    const fs::path proc_cg = root / "proc_corrupt";
    write_text(proc_cg, "1:name=systemd:/foo\n");
    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v2_mem_at(proc_cg, cg_root);
    require(cap.limit == k_max && cap.available == k_max, "missing 0:: line returns SIZE_MAX");
  }

  fs::remove_all(root, ec);
}

void test_synthetic_cgroup_v1_parser() {
  constexpr std::size_t k_gib = std::size_t(1) << 30;
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  const check::ScratchDir tmp("cgroup_mem_v1");

  {
    const fs::path root = tmp.dir / "cg1_combined";
    const fs::path proc_cg = tmp.dir / "proc_cg1_combined";
    check::write_text(proc_cg,
                      "11:blkio:/kubepods/pod1\n"
                      "4:cpu,memory:/kubepods/pod1\n"
                      "2:cpuset:/kubepods/pod1\n");
    check::write_text(root / "memory" / "kubepods" / "memory.limit_in_bytes", std::to_string(48 * k_gib) + "\n");
    check::write_text(root / "memory" / "kubepods" / "memory.usage_in_bytes", std::to_string(8 * k_gib) + "\n");
    check::write_text(root / "memory" / "kubepods" / "pod1" / "memory.limit_in_bytes", std::to_string(24 * k_gib) + "\n");
    check::write_text(root / "memory" / "kubepods" / "pod1" / "memory.usage_in_bytes", std::to_string(6 * k_gib) + "\n");
    check::write_text(root / "memory" / "kubepods" / "pod1" / "memory.stat",
                      "inactive_file " + std::to_string(1 * k_gib) + "\ntotal_inactive_file " + std::to_string(2 * k_gib) + "\n");

    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v1_mem_at(proc_cg, root);
    require(cap.limit == 24 * k_gib, "cgroup v1 comma-separated cpu,memory parses 24 GiB limit");
    require(cap.available == 20 * k_gib, "cgroup v1 prefers total_inactive_file -> 20 GiB available");
  }

  {
    const fs::path root = tmp.dir / "cg1_fallback_root";
    const fs::path proc_cg = tmp.dir / "proc_cg1_fallback";
    check::write_text(proc_cg, "5:memory:/app\n");
    check::write_text(root / "app" / "memory.limit_in_bytes", std::to_string(16 * k_gib) + "\n");
    check::write_text(root / "app" / "memory.usage_in_bytes", std::to_string(5 * k_gib) + "\n");
    check::write_text(root / "app" / "memory.stat", "inactive_file " + std::to_string(1 * k_gib) + "\n");

    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v1_mem_at(proc_cg, root);
    require(cap.limit == 16 * k_gib && cap.available == 12 * k_gib,
            "cgroup v1 falls back to <cgroup_root>/<rel> and inactive_file");
  }

  {
    const fs::path root = tmp.dir / "cg1_sentinels";
    const fs::path proc_cg = tmp.dir / "proc_cg1_sentinels";
    check::write_text(proc_cg, "6:memory:/unlimited\n");
    check::write_text(root / "memory" / "unlimited" / "memory.limit_in_bytes", "9223372036854771712\n");
    check::write_text(root / "memory" / "unlimited" / "memory.usage_in_bytes", std::to_string(4 * k_gib) + "\n");

    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v1_mem_at(proc_cg, root);
    require(cap.limit == k_max && cap.available == k_max, "cgroup v1 9223372036854771712 sentinel ignored");

    check::write_text(root / "memory" / "unlimited" / "memory.limit_in_bytes", std::to_string(64 * k_gib) + "\n");
    const os::detail::CgroupMemCap cap_ge_host = os::detail::read_cgroup_v1_mem_at(proc_cg, root, 64 * k_gib);
    require(cap_ge_host.limit == k_max, "cgroup v1 limit >= host_total ignored");
  }

  {
    const fs::path root = tmp.dir / "cg1_substring_nomatch";
    const fs::path proc_cg = tmp.dir / "proc_cg1_nomatch";
    check::write_text(proc_cg, "7:memory_extra,cpu:/fake\n");
    check::write_text(root / "memory" / "fake" / "memory.limit_in_bytes", std::to_string(8 * k_gib) + "\n");
    const os::detail::CgroupMemCap cap = os::detail::read_cgroup_v1_mem_at(proc_cg, root);
    require(cap.limit == k_max, "cgroup v1 requires exact memory controller token");
  }
}

void test_cgroup_mem_info() {
  const os::HostMemInfo info = os::host_mem_info();
  require(info.total_bytes > 0, "total_bytes > 0");
  require(info.available_bytes > 0 && info.available_bytes <= info.total_bytes, "0 < available_bytes <= total_bytes");
  require(info.commit_available_bytes > 0, "commit_available_bytes > 0");
  require(info.effective_available_bytes() > 0 && info.effective_available_bytes() <= info.total_bytes,
          "0 < effective_available_bytes <= total_bytes");

  const std::string expect_str = os::env_var("TELA_EXPECT_MAX_RAM_BYTES");
  if (!expect_str.empty()) {
    const std::size_t expect_max = static_cast<std::size_t>(std::strtoull(expect_str.c_str(), nullptr, 10));
    require(expect_max > 0, "valid TELA_EXPECT_MAX_RAM_BYTES");
    require(info.total_bytes <= expect_max, "cgroup total_bytes clamped <= MemoryMax");
    require(info.available_bytes <= expect_max, "cgroup available_bytes clamped <= MemoryMax");
    require(info.commit_available_bytes <= expect_max, "cgroup commit_available_bytes clamped <= MemoryMax");
    if (expect_max <= (std::size_t(24) << 30)) {
      require(os::prefers_nvme_spill(expect_max), "prefers_nvme_spill enabled when need exceeds tight cgroup");
      require(os::MappedFile::prefers_file_backed_tail(expect_max),
              "prefers_file_backed_tail enabled when need exceeds tight cgroup");
    }
  }
}


void test_windows_pin_guardrails() {
  constexpr std::size_t k_m = std::size_t(1) << 20;
  constexpr std::size_t k_g = std::size_t(1) << 30;
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  constexpr std::size_t k_commit_guard = std::size_t(4352) * k_m;

  require(os::mul_div_floor(0, 35, 100) == 0, "mul_div_floor zero val");
  require(os::mul_div_floor(100, 0, 100) == 0, "mul_div_floor zero num");
  require(os::mul_div_floor(100, 35, 0) == 0, "mul_div_floor zero den");
  require(os::mul_div_floor(20 * k_g, 35, 100) == 7 * k_g, "mul_div_floor exact 35% of 20 GiB");
  require(os::mul_div_floor(k_max, 35, 100) == (k_max / 100) * 35 + ((k_max % 100) * 35) / 100,
          "mul_div_floor SIZE_MAX * 35 / 100 overflow-safe exact");
  require(os::mul_div_floor(k_max, 2, 1) == k_max, "mul_div_floor saturates on >100% overflow");

  const os::HostMemInfo win16_ok{16 * k_g, 10 * k_g, 12 * k_g, 0};
  require(os::host_pin_free_bytes(win16_ok, 0, std::nullopt, true) == os::mul_div_floor(10 * k_g, 35, 100),
          "16 GiB Windows normal capped by 35% avail_phys (3.5 GiB)");
  const os::HostMemInfo win16_tight_commit{16 * k_g, 10 * k_g, 6 * k_g, 0};
  require(os::host_pin_free_bytes(win16_tight_commit, 0, std::nullopt, true) == 6 * k_g - k_commit_guard,
          "16 GiB Windows with 6 GiB commit leaves 1792 MiB positive headroom");
  const os::HostMemInfo win16_at_floor{16 * k_g, 10 * k_g, k_commit_guard, 0};
  require(os::host_pin_free_bytes(win16_at_floor, 0, std::nullopt, true) == 0,
          "Windows commit at exact 4352 MiB floor returns 0");
  const os::HostMemInfo win16_exhausted{16 * k_g, 10 * k_g, 3 * k_g, 0};
  require(os::host_pin_free_bytes(win16_exhausted, 0, std::nullopt, true) == 0,
          "Windows commit below 4352 MiB floor saturates to 0");

  const os::HostMemInfo win32_desk{32 * k_g, 22 * k_g, 28 * k_g, 0};
  require(os::host_pin_free_bytes(win32_desk, 0, std::nullopt, true) == os::mul_div_floor(22 * k_g, 35, 100),
          "32 GiB Windows desktop capped by 35% avail_phys instead of 50% total");
  const os::HostMemInfo win32_tight_commit{32 * k_g, 22 * k_g, 8 * k_g, 0};
  require(os::host_pin_free_bytes(win32_tight_commit, 0, std::nullopt, true) == 8 * k_g - k_commit_guard,
          "32 GiB Windows tight commit capped by avail_pagefile - 4352 MiB");

  const os::HostMemInfo win48_high{48 * k_g, 47 * k_g, 50 * k_g, 0};
  require(os::host_pin_free_bytes(win48_high, 0, std::nullopt, true) == 16 * k_g,
          "48 GiB Windows high avail clamps <=48 GiB ratio guard at 16 GiB");
  const os::HostMemInfo win48_mid{48 * k_g, 40 * k_g, 50 * k_g, 0};
  require(os::host_pin_free_bytes(win48_mid, 0, std::nullopt, true) == 14 * k_g,
          "48 GiB Windows 40 GiB avail uses 35% ratio guard (14 GiB)");

  const os::HostMemInfo win64_roomy{64 * k_g, 54 * k_g, 60 * k_g, 0};
  require(os::host_pin_free_bytes(win64_roomy, 0, std::nullopt, true) == 32 * k_g,
          "64 GiB Windows (>48 GiB) keeps total/2 = 32 GiB ceiling");
  const os::HostMemInfo win64_tight_commit{64 * k_g, 54 * k_g, 12 * k_g, 0};
  require(os::host_pin_free_bytes(win64_tight_commit, 0, std::nullopt, true) == 12 * k_g - k_commit_guard,
          "64 GiB Windows still enforces commit-charge guard when pagefile is tight");

  const os::HostMemInfo win32_pinned{32 * k_g, 16 * k_g, 12 * k_g, 0};
  require(os::host_pin_free_bytes(win32_pinned, 8 * k_g, std::nullopt, true) == os::mul_div_floor(16 * k_g, 35, 100),
          "Windows 32 GiB never double-subtracts already_pinned from avail_phys or avail_pagefile");
  const os::HostMemInfo win64_pinned{64 * k_g, 30 * k_g, 12 * k_g, 0};
  require(os::host_pin_free_bytes(win64_pinned, 10 * k_g, std::nullopt, true) == 12 * k_g - k_commit_guard,
          "Windows 64 GiB never double-subtracts already_pinned from avail_pagefile");
  const os::HostMemInfo win64_near_half{64 * k_g, 30 * k_g, 40 * k_g, 0};
  require(os::host_pin_free_bytes(win64_near_half, 28 * k_g, std::nullopt, true) == 4 * k_g,
          "Windows 64 GiB still subtracts already_pinned from static total/2 ceiling");
  require(os::host_pin_free_bytes(win64_near_half, 35 * k_g, std::nullopt, true) == 0,
          "Windows already_pinned above static ceiling saturates cleanly to 0");

  require(os::host_pin_free_bytes(win16_exhausted, 2 * k_g, 12 * k_g, true) == 10 * k_g,
          "explicit H3_HOST_PIN_LIMIT_MB override applies cleanly on Windows");
  require(os::host_pin_free_bytes(win64_roomy, 0, 0, true) == 0,
          "explicit H3_HOST_PIN_LIMIT_MB=0 disables pinning");

  const os::HostMemInfo win_max{k_max, k_max, k_max, 0};
  require(os::host_pin_free_bytes(win_max, 0, std::nullopt, true) == k_max / 2,
          "Windows SIZE_MAX total/avail/commit is overflow-safe");
  const os::HostMemInfo win48_max_avail{48 * k_g, k_max, k_max, 0};
  require(os::host_pin_free_bytes(win48_max_avail, 0, std::nullopt, true) == 16 * k_g,
          "Windows 48 GiB with SIZE_MAX avail clamps cleanly to 16 GiB");
  const os::HostMemInfo unknown_ram{};
  require(os::host_pin_free_bytes(unknown_ram, 1 * k_g, std::nullopt, true) == k_max - 1 * k_g,
          "unknown total_bytes=0 preserves unbounded fallback");

  require(os::host_pin_free_bytes(win16_tight_commit, 0, std::nullopt, false) == 12 * k_g,
          "Linux 16 GiB keeps (total/4)*3 = 12 GiB unchanged");
  require(os::host_pin_free_bytes(win32_tight_commit, 0, std::nullopt, false) == 24 * k_g,
          "Linux 32 GiB keeps (total/4)*3 = 24 GiB unchanged");
  require(os::host_pin_free_bytes(win64_roomy, 10 * k_g, std::nullopt, false) == 38 * k_g,
          "Linux 64 GiB keeps (total/4)*3 - pinned = 38 GiB unchanged");
  require(os::host_pin_free_bytes(win_max, 0, std::nullopt, false) == (k_max / 4) * 3,
          "Linux SIZE_MAX is overflow-safe");

  check::EnvGuard pin_guard("H3_HOST_PIN_LIMIT_MB");
  os::unset_env("H3_HOST_PIN_LIMIT_MB");
  const std::size_t expected_free = os::host_pin_free_bytes(win32_pinned, 8 * k_g, std::nullopt, os::k_is_windows);
  require(os::host_pin_ceiling_bytes(win32_pinned, 8 * k_g) == 8 * k_g + expected_free,
          "host_pin_ceiling_bytes adds already_pinned + host_pin_free_bytes without double-subtraction");
  require(os::host_pin_ceiling_bytes(win_max, k_max) == k_max,
          "host_pin_ceiling_bytes saturates cleanly at SIZE_MAX");
  os::set_env("H3_HOST_PIN_LIMIT_MB", "4096");
  require(os::host_pin_ceiling_bytes(win16_exhausted, 1 * k_g) == 4 * k_g,
          "host_pin_ceiling_bytes honors H3_HOST_PIN_LIMIT_MB override");
}

void test_ring_pin_budget() {
  constexpr std::size_t k_m = std::size_t(1) << 20;
  constexpr std::size_t k_g = std::size_t(1) << 30;
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  constexpr tela::os::HostMemInfo k_l16{16 * k_g, 5 * k_g, 5 * k_g, 0};
  constexpr tela::os::HostMemInfo k_l32{32 * k_g, 12 * k_g, 12 * k_g, 0};
  constexpr tela::os::HostMemInfo k_w16{16 * k_g, 5 * k_g, 10 * k_g, 3 * k_g};

  struct Case {
    const char* name;
    tela::PinBudget in;
    tela::PinPlan expect;
  };
  const Case cases[] = {
      {"16g_prefaulted", {9 * k_g, 1 * k_g, 0, 12 * k_g, k_l16, {9 * k_g, 9 * k_g}, true}, tela::PinPlan::ok},
      {"16g_unfaulted", {9 * k_g, 1 * k_g, 0, 12 * k_g, k_l16, {0, 0}, true}, tela::PinPlan::low_host_ram},
      {"16g_partial", {9 * k_g, 1 * k_g, 0, 12 * k_g, k_l16, {6 * k_g, 6 * k_g}, true}, tela::PinPlan::ok},
      {"16g_tight_headroom", {9 * k_g, 1 * k_g, 0, 12 * k_g, {16 * k_g, 512 * k_m, 512 * k_m, 0}, {9 * k_g, 9 * k_g}, true}, tela::PinPlan::low_host_ram},
      {"32g_prefaulted", {14 * k_g, 2 * k_g, 0, 24 * k_g, k_l32, {14 * k_g, 14 * k_g}, true}, tela::PinPlan::ok},
      {"32g_wddm_cap", {14 * k_g, 4 * k_g, 0, 16 * k_g, k_l32, {14 * k_g, 14 * k_g}, true}, tela::PinPlan::ok},
      {"32g_at_pin_limit", {12 * k_g, 2 * k_g, 12 * k_g, 24 * k_g, k_l32, {12 * k_g, 12 * k_g}, true}, tela::PinPlan::ok},
      {"32g_over_pin_limit", {12 * k_g + 4096, 2 * k_g, 12 * k_g, 24 * k_g, k_l32, {12 * k_g + 4096, 12 * k_g + 4096}, true}, tela::PinPlan::pin_limit},
      {"win16g_no_trim", {7 * k_g, 2 * k_g, 0, 8 * k_g, k_w16, {7 * k_g, 7 * k_g}, true}, tela::PinPlan::ok},
      {"win16g_over_wddm", {9 * k_g, 2 * k_g, 0, 8 * k_g, k_w16, {9 * k_g, 9 * k_g}, true}, tela::PinPlan::pin_limit},
      {"win16g_ws_trim", {7 * k_g, 2 * k_g, 0, 8 * k_g, k_w16, {6 * k_g, 7 * k_g}, true}, tela::PinPlan::trim_ws},
      {"win16g_paged_out", {7 * k_g, 2 * k_g, 0, 8 * k_g, k_w16, {2 * k_g, 7 * k_g}, true}, tela::PinPlan::low_host_ram},
      {"win16g_tight_commit", {6 * k_g, 2 * k_g, 0, 8 * k_g, {16 * k_g, 8 * k_g, 5 * k_g, 0}, {2 * k_g, 2 * k_g}, true}, tela::PinPlan::low_host_ram},
      {"unreserved_commit", {4 * k_g, 2 * k_g, 0, 8 * k_g, {16 * k_g, 4 * k_g, 512 * k_m, 0}, {4 * k_g, 4 * k_g}, false}, tela::PinPlan::ok},
      {"residency_clamp", {4 * k_m, 1 * k_m, 0, 8 * k_m, {16 * k_m, 2 * k_m, 2 * k_m, 0}, {8 * k_m, 8 * k_m}, true}, tela::PinPlan::ok},
      {"unknown_ram_limit", {4 * k_g, 1 * k_g, 6 * k_g, 8 * k_g, {}, {}, true}, tela::PinPlan::pin_limit},
      {"pinned_overflow", {4 * k_m, 1 * k_m, k_max - k_m, k_max, {}, {}, false}, tela::PinPlan::pin_limit},
  };
  for (const Case& c : cases) {
    require(tela::check_pin_budget(c.in) == c.expect, c.name);
  }

#if defined(__linux__) || defined(_WIN32)
  auto buf = tela::Pinned::reserved(4 * k_m);
  const auto zero = tela::os::host_range_residency(buf->data(), buf->size());
  require(zero.resident_bytes == 0 && zero.committed_bytes == 0, "fresh Pinned::reserved zero residency");

  buf->commit(2 * k_m, 2 * k_m);
  std::memset(buf->data() + 2 * k_m, 0x5a, 2 * k_m);
  const auto touched = tela::os::host_range_residency(buf->data() + 2 * k_m, 2 * k_m);
  require(touched.resident_bytes == 2 * k_m && touched.committed_bytes == 2 * k_m, "touched tail exact residency");

  buf->decommit(2 * k_m, 2 * k_m);
  const auto cleared = tela::os::host_range_residency(buf->data() + 2 * k_m, 2 * k_m);
  require(cleared.resident_bytes == 0 && cleared.committed_bytes == 0, "decommitted tail clears residency");
#endif
}

}

int main(int argc, char** argv) {
  const bool cgroup_only = argc > 1 && std::string_view(argv[1]) == "--cgroup-only";
  return check::run(cgroup_only ? "os_cgroup_mem_info" : "core_os", [cgroup_only, argc, argv] {
    test_synthetic_cgroup_v2_parser();
    test_synthetic_cgroup_v1_parser();
    test_cgroup_mem_info();
    if (cgroup_only) return;
    test_windows_pin_guardrails();
    test_ring_pin_budget();
    test_mapped_file();
    test_alloc_host();
    test_copy_stream();
    test_direct_io();
    test_perf_notes_uaf();
    test_write_safetensors_roundtrip();
    test_host_memory();
    test_reserved_host_va();
    test_read_cached_and_atomic_replace();
    test_utf8_env_and_paths();
    test_paths_env_tty(argc, argv);
    test_subprocess();
    test_async_prefaulter();
  });
}
