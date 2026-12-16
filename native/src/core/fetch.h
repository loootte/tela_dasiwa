#pragma once

#include <atomic>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace tela::parse { struct ModelRoot; }

namespace tela::fetch {

struct ParsedUrl {
  enum class Host { huggingface, civitai };
  Host host = Host::huggingface;
  std::string url, filename, civitai_version_id;
};

struct CivitaiAsset {
  std::string download_url, filename, sha256_hex;
};

bool is_url(std::string_view spec) noexcept;
bool is_offline() noexcept;
void set_offline(bool offline) noexcept;

struct ScopedOffline {
  explicit ScopedOffline(bool offline = true) noexcept;
  ~ScopedOffline() noexcept;
  ScopedOffline(const ScopedOffline&) = delete;
  ScopedOffline& operator=(const ScopedOffline&) = delete;
 private:
  int prev_ = 0;
};

std::string sanitize_filename(std::string_view raw);
ParsedUrl parse_url(std::string_view raw_url);
CivitaiAsset select_civitai_asset(std::string_view json_body, std::string_view version_id);
void verify_downloaded_file(const std::filesystem::path& path, std::string_view filename);
std::filesystem::path resolve_url(std::string_view url, std::string_view folder,
                                  std::span<const parse::ModelRoot> roots, std::string_view role,
                                  bool emit_log = true, int max_time_s = 0,
                                  const std::atomic<bool>* cancel = nullptr);

}
