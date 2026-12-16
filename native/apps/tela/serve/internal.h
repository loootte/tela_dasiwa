#pragma once

#include "cli.h"
#include "serve.h"

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace tela::cli {

namespace serve_detail {

using Clock = std::chrono::steady_clock;

struct ArtifactFile {
  std::filesystem::path path;
  std::uint64_t bytes = 0;
  ArtifactFile() = default;
  explicit ArtifactFile(std::filesystem::path p, std::uint64_t sz = 0) : path(std::move(p)), bytes(sz) {}
  ~ArtifactFile() noexcept {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  }
  ArtifactFile(const ArtifactFile&) = delete;
  ArtifactFile& operator=(const ArtifactFile&) = delete;
};

struct ImageArtifact {
  std::shared_ptr<ArtifactFile> file;
  std::string content_type;
};

enum class VideoJobStatus : std::uint8_t { queued, in_progress, completed, failed };
enum class DeleteResult : std::uint8_t { ok, not_found, conflict };
struct ArtifactLookup {
  enum class Status : std::uint8_t { ok, not_found, not_ready, failed } status = Status::not_found;
  std::shared_ptr<ArtifactFile> file;
};
struct RemixSource {
  ArtifactLookup::Status status = ArtifactLookup::Status::not_found;
  std::shared_ptr<ArtifactFile> file;
  std::string model, size;
  int width = 0, height = 0, frames = 0;
  std::optional<double> seconds;
};

struct VideoRecord {
  std::string id, model, size_label;
  double fps = double(k_default_video_fps);
  VideoJobStatus status = VideoJobStatus::queued;
  int progress = 0;
  std::uint64_t version = 0;
  std::int64_t created_at = 0;
  std::optional<std::int64_t> completed_at, expires_at;
  std::optional<std::string> remixed_from_video_id, error;
  Clock::time_point started_tp{}, ended_tp{};
  bool has_started = false, has_ended = false, cancelled = false;
  RenderSpec spec;
  std::optional<RenderResult> result;
  std::shared_ptr<ArtifactFile> artifact;
  std::filesystem::path output_path;
  ScopedTempFiles temp_inputs;
};

inline double since_ms(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
nlohmann::json openai_error(int status, const std::string& message, std::optional<std::string> param = std::nullopt,
                            std::optional<std::string> code = std::nullopt);
void send_json(httplib::Response& res, int status, const nlohmann::json& body);

struct ServerCore {
  RenderBackend backend;
  std::string bind_host;
  int bound_port = 0, max_workers = 32;
  std::filesystem::path work_dir;
  bool owns_work_dir = false;

  httplib::Server http;
  std::mutex stop_mu;
  std::condition_variable stop_cv;
  bool stopped = false;
  std::thread listen_thread;

  std::atomic<bool> ready{true}, draining{false};
  std::atomic<int> active_image_renders{0};
  std::atomic<std::uint64_t> seq{0}, renders{0}, requests_total{0};

  std::mutex jobs_mu;
  std::condition_variable jobs_cv, events_cv;
  bool worker_stop = false;
  std::map<std::string, std::shared_ptr<VideoRecord>> jobs;
  std::deque<std::string> job_order, queue;
  std::thread worker;

  mutable std::mutex model_mu;
  std::string default_model;

  std::mutex img_mu;
  std::map<std::string, ImageArtifact> images;
  std::deque<std::string> image_order;

  ServerCore(RenderBackend b, std::string h, int p, int workers);
  ~ServerCore() noexcept;

  void start_bg();
  void stop() noexcept;
  void register_routes();
  std::string current_default_model() const {
    std::lock_guard<std::mutex> lk(model_mu);
    return default_model;
  }
  void set_default_model(std::string model) {
    std::lock_guard<std::mutex> lk(model_mu);
    default_model = std::move(model);
  }

  std::pair<int, int> count_active_jobs();
  std::optional<nlohmann::json> enqueue_video(const std::shared_ptr<VideoRecord>& rec);
  std::vector<nlohmann::json> list_videos(bool asc);
  std::optional<nlohmann::json> get_video_json(const std::string& id);
  ArtifactLookup get_video_artifact(const std::string& id);
  RemixSource get_video_remix_source(const std::string& id);
  DeleteResult delete_video(const std::string& id);
  void handle_video_events(httplib::Response& res, std::string_view id);
  void store_image_artifact(const std::string& id, std::shared_ptr<ArtifactFile> file, std::string content_type);
  std::optional<ImageArtifact> find_image_artifact(const std::string& id);
  void run_video_worker();
  void stop_worker() noexcept;
};

}

struct HttpServer::Impl : serve_detail::ServerCore {
  using ServerCore::ServerCore;
};

}
