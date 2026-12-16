#include "serve/internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli {
namespace {

namespace fs = std::filesystem;
using serve_detail::ArtifactFile;
using serve_detail::ArtifactLookup;
using serve_detail::Clock;
using serve_detail::DeleteResult;
using serve_detail::ImageArtifact;
using serve_detail::RemixSource;
using serve_detail::ServerCore;
using serve_detail::VideoJobStatus;
using serve_detail::VideoRecord;

const char* status_text(VideoJobStatus st) noexcept {
  static constexpr const char* k_names[] = {"queued", "in_progress", "completed", "failed"};
  return k_names[static_cast<std::size_t>(st)];
}

std::string format_seconds_str(double sec) {
  if (!(sec > 0.0)) return "0";
  const double rounded = std::round(sec);
  return std::abs(sec - rounded) < 0.05 ? std::to_string(static_cast<long long>(rounded)) : std::format("{:.2f}", sec);
}

nlohmann::json format_video_job(const VideoRecord& rec, bool force_cancelled = false) {
  const VideoJobStatus eff_status = force_cancelled ? VideoJobStatus::failed : rec.status;
  const int frames = rec.result ? rec.result->frames : rec.spec.frames;
  const double fps = rec.fps > 0.0 ? rec.fps : double(k_default_video_fps);
  const double sec_val =
      rec.spec.seconds ? *rec.spec.seconds : (frames > 0 ? double(frames) / fps : double(k_default_video_seconds));
  const std::string size_str =
      (rec.result && rec.result->width > 0 && rec.result->height > 0)
          ? (std::to_string(rec.result->width) + "x" + std::to_string(rec.result->height))
          : (!rec.size_label.empty() ? rec.size_label : std::string(k_default_video_size));
  const double elapsed =
      !rec.has_started ? 0.0 : std::chrono::duration<double>((rec.has_ended ? rec.ended_tp : Clock::now()) - rec.started_tp).count();
  const nlohmann::json err_json =
      rec.error ? nlohmann::json({{"code", "server_error"}, {"message", *rec.error}})
                : (force_cancelled ? nlohmann::json({{"code", "server_error"}, {"message", "cancelled"}}) : nlohmann::json(nullptr));
  nlohmann::json j = {
      {"id", rec.id}, {"object", "video"}, {"model", rec.model}, {"prompt", rec.spec.prompt},
      {"status", status_text(eff_status)}, {"progress", rec.progress}, {"created_at", rec.created_at},
      {"completed_at", rec.completed_at ? nlohmann::json(*rec.completed_at) : nlohmann::json(nullptr)},
      {"expires_at", rec.expires_at ? nlohmann::json(*rec.expires_at) : nlohmann::json(nullptr)},
      {"remixed_from_video_id", rec.remixed_from_video_id ? nlohmann::json(*rec.remixed_from_video_id) : nlohmann::json(nullptr)},
      {"elapsed_s", std::round(elapsed * 1000.0) / 1000.0},
      {"size", size_str},
      {"frames", frames}, {"seconds", format_seconds_str(sec_val)},
      {"error", err_json},
  };
  if (rec.result) {
    j["width"] = rec.result->width, j["height"] = rec.result->height;
    j["tela"] = {{"wall_ms", rec.result->wall_ms}, {"dit_ms", rec.result->dit_ms}, {"encode_ms", rec.result->encode_ms},
                 {"decode_ms", rec.result->decode_ms}, {"io_ms", rec.result->io_ms}, {"cache_hit", rec.result->cache_hit}};
  }
  return j;
}

bool evict_one_finished_locked(ServerCore& core) {
  for (auto it = core.job_order.begin(); it != core.job_order.end(); ++it) {
    const auto jt = core.jobs.find(*it);
    if (jt != core.jobs.end() && (jt->second->status == VideoJobStatus::completed || jt->second->status == VideoJobStatus::failed)) {
      core.jobs.erase(jt);
      core.job_order.erase(it);
      return true;
    }
  }
  return false;
}

void reap_expired_locked(ServerCore& core) {
  const std::int64_t now = unix_now();
  for (auto it = core.job_order.begin(); it != core.job_order.end();) {
    const auto jt = core.jobs.find(*it);
    if (jt != core.jobs.end() && (jt->second->status == VideoJobStatus::completed || jt->second->status == VideoJobStatus::failed) &&
        jt->second->expires_at && *jt->second->expires_at <= now) {
      core.jobs.erase(jt);
      it = core.job_order.erase(it);
    } else ++it;
  }
  if (core.backend.max_work_mb > 0) {
    const std::uint64_t cap = static_cast<std::uint64_t>(core.backend.max_work_mb) << 20;
    auto total_bytes = [&] {
      std::uint64_t sum = 0;
      for (const auto& [_, rec] : core.jobs) if (rec->artifact) sum += rec->artifact->bytes;
      return sum;
    };
    while (total_bytes() > cap && evict_one_finished_locked(core)) {}
  }
}

}

std::pair<int, int> serve_detail::ServerCore::count_active_jobs() {
  int queued = 0, running = 0;
  std::lock_guard<std::mutex> lk(jobs_mu);
  for (const auto& [_, rec] : jobs) {
    if (rec->status == VideoJobStatus::queued) ++queued;
    else if (rec->status == VideoJobStatus::in_progress) ++running;
  }
  return {queued, running};
}

std::optional<nlohmann::json> serve_detail::ServerCore::enqueue_video(const std::shared_ptr<VideoRecord>& rec) {
  nlohmann::json reply;
  {
    std::lock_guard<std::mutex> lk(jobs_mu);
    reap_expired_locked(*this);
    while (jobs.size() >= backend.max_video_jobs) {
      if (!evict_one_finished_locked(*this)) return std::nullopt;
    }
    reply = format_video_job(*rec);
    jobs.emplace(rec->id, rec);
    job_order.push_back(rec->id);
    queue.push_back(rec->id);
  }
  jobs_cv.notify_one();
  return reply;
}

std::vector<nlohmann::json> serve_detail::ServerCore::list_videos(bool asc) {
  std::vector<nlohmann::json> ordered;
  std::lock_guard<std::mutex> lk(jobs_mu);
  reap_expired_locked(*this);
  if (asc) {
    for (const std::string& id : job_order)
      if (const auto it = jobs.find(id); it != jobs.end()) ordered.push_back(format_video_job(*it->second));
  } else {
    for (auto it = job_order.rbegin(); it != job_order.rend(); ++it)
      if (const auto jt = jobs.find(*it); jt != jobs.end()) ordered.push_back(format_video_job(*jt->second));
  }
  return ordered;
}

std::optional<nlohmann::json> serve_detail::ServerCore::get_video_json(const std::string& id) {
  std::lock_guard<std::mutex> lk(jobs_mu);
  reap_expired_locked(*this);
  const auto it = jobs.find(id);
  if (it == jobs.end()) return std::nullopt;
  return format_video_job(*it->second);
}

ArtifactLookup serve_detail::ServerCore::get_video_artifact(const std::string& id) {
  std::lock_guard<std::mutex> lk(jobs_mu);
  reap_expired_locked(*this);
  const auto it = jobs.find(id);
  if (it == jobs.end()) return {ArtifactLookup::Status::not_found, nullptr};
  if (it->second->status == VideoJobStatus::failed) return {ArtifactLookup::Status::failed, nullptr};
  if (it->second->status != VideoJobStatus::completed || !it->second->artifact)
    return {ArtifactLookup::Status::not_ready, nullptr};
  return {ArtifactLookup::Status::ok, it->second->artifact};
}

RemixSource serve_detail::ServerCore::get_video_remix_source(const std::string& id) {
  std::lock_guard<std::mutex> lk(jobs_mu);
  reap_expired_locked(*this);
  const auto it = jobs.find(id);
  if (it == jobs.end()) return {ArtifactLookup::Status::not_found};
  const VideoRecord& rec = *it->second;
  if (rec.status == VideoJobStatus::failed) return {ArtifactLookup::Status::failed};
  if (rec.status != VideoJobStatus::completed || !rec.artifact) return {ArtifactLookup::Status::not_ready};
  return {ArtifactLookup::Status::ok, rec.artifact, rec.spec.model, rec.spec.size,
          rec.spec.width, rec.spec.height, rec.spec.frames, rec.spec.seconds};
}

DeleteResult serve_detail::ServerCore::delete_video(const std::string& id) {
  bool trigger_cancel = false;
  {
    std::lock_guard<std::mutex> lk(jobs_mu);
    reap_expired_locked(*this);
    const auto it = jobs.find(id);
    if (it == jobs.end()) return DeleteResult::not_found;
    if (it->second->status == VideoJobStatus::in_progress) {
      if (!backend.cancel) return DeleteResult::conflict;
      it->second->cancelled = true;
      ++it->second->version;
      trigger_cancel = (active_image_renders.load(std::memory_order_acquire) == 0);
    } else {
      it->second->cancelled = true;
      ++it->second->version;
    }
    jobs.erase(it);
    queue.erase(std::remove(queue.begin(), queue.end(), id), queue.end());
    job_order.erase(std::remove(job_order.begin(), job_order.end(), id), job_order.end());
  }
  if (trigger_cancel) backend.cancel();
  events_cv.notify_all();
  return DeleteResult::ok;
}

void serve_detail::ServerCore::handle_video_events(httplib::Response& res, std::string_view id) {
  std::shared_ptr<VideoRecord> rec;
  {
    std::lock_guard<std::mutex> lk(jobs_mu);
    reap_expired_locked(*this);
    const auto it = jobs.find(std::string(id));
    if (it == jobs.end()) {
      serve_detail::send_json(res, 404, serve_detail::openai_error(404, "video job not found: " + std::string(id), "id"));
      return;
    }
    rec = it->second;
  }
  res.status = 200;
  res.set_header("Cache-Control", "no-cache");
  auto last_ver = std::make_shared<std::uint64_t>(std::numeric_limits<std::uint64_t>::max());
  res.set_chunked_content_provider("text/event-stream", [this, rec = std::move(rec), last_ver](std::size_t, httplib::DataSink& sink) {
    if (!sink.is_writable()) return false;
    std::string payload;
    bool done = false;
    {
      std::unique_lock<std::mutex> lk(jobs_mu);
      events_cv.wait_for(lk, std::chrono::milliseconds(100), [&] {
        return worker_stop || rec->cancelled || rec->version != *last_ver || rec->status == VideoJobStatus::completed ||
               rec->status == VideoJobStatus::failed;
      });
      if (worker_stop) { sink.done(); return true; }
      if (rec->cancelled && rec->status != VideoJobStatus::completed && rec->status != VideoJobStatus::failed) {
        payload = "event: failed\ndata: " + format_video_job(*rec, true).dump() + "\n\n";
        done = true;
      } else if (rec->version != *last_ver || rec->status == VideoJobStatus::completed || rec->status == VideoJobStatus::failed) {
        *last_ver = rec->version;
        const char* ev = rec->status == VideoJobStatus::completed ? "completed" : rec->status == VideoJobStatus::failed ? "failed" : "progress";
        payload = "event: " + std::string(ev) + "\ndata: " + format_video_job(*rec).dump() + "\n\n";
        done = (rec->status == VideoJobStatus::completed || rec->status == VideoJobStatus::failed);
      }
    }
    if (payload.empty()) {
      static constexpr char k_keepalive[] = ": keepalive\n\n";
      if (!sink.write(k_keepalive, sizeof(k_keepalive) - 1)) return false;
      return true;
    }
    if (!sink.write(payload.data(), payload.size())) return false;
    if (done) sink.done();
    return true;
  });
}

void serve_detail::ServerCore::store_image_artifact(const std::string& id, std::shared_ptr<ArtifactFile> file, std::string content_type) {
  std::lock_guard<std::mutex> lk(img_mu);
  images[id] = ImageArtifact{std::move(file), std::move(content_type)};
  image_order.push_back(id);
  while (image_order.size() > backend.max_image_artifacts) {
    images.erase(image_order.front());
    image_order.pop_front();
  }
}

std::optional<ImageArtifact> serve_detail::ServerCore::find_image_artifact(const std::string& id) {
  std::lock_guard<std::mutex> lk(img_mu);
  if (auto it = images.find(id); it != images.end()) return it->second;
  return std::nullopt;
}

void serve_detail::ServerCore::run_video_worker() {
  while (true) {
    std::shared_ptr<VideoRecord> rec;
    {
      std::unique_lock<std::mutex> lk(jobs_mu);
      jobs_cv.wait_for(lk, std::chrono::seconds(5), [&] { return worker_stop || !queue.empty(); });
      reap_expired_locked(*this);
      if (worker_stop) return;
      if (queue.empty()) continue;
      const std::string id = std::move(queue.front());
      queue.pop_front();
      const auto it = jobs.find(id);
      if (it == jobs.end()) continue;
      rec = it->second;
      rec->status = VideoJobStatus::in_progress, rec->progress = 1, ++rec->version;
      rec->started_tp = Clock::now(), rec->has_started = true;
    }
    events_cv.notify_all();

    const ProgressFn on_progress = [this, rec](int pct) {
      { std::lock_guard<std::mutex> lk(jobs_mu); if (rec->status == VideoJobStatus::in_progress) { rec->progress = std::clamp(pct, 1, 99); ++rec->version; } }
      events_cv.notify_all();
    };
    auto finish = [&](std::optional<RenderResult> res, std::shared_ptr<ArtifactFile> art, std::optional<std::string> err) {
      bool remove_output = false;
      {
        std::lock_guard<std::mutex> lk(jobs_mu);
        const std::int64_t now = unix_now();
        if (err || rec->cancelled) {
          rec->status = VideoJobStatus::failed;
          rec->error = err ? std::move(*err) : std::string("cancelled");
          remove_output = true;
        } else {
          rec->artifact = std::move(art), rec->result = std::move(res);
          rec->status = VideoJobStatus::completed, rec->progress = 100;
          rec->completed_at = now;
        }
        if (backend.job_ttl_s > 0) rec->expires_at = now + backend.job_ttl_s;
        rec->ended_tp = Clock::now(), rec->has_ended = true, ++rec->version;
      }
      if (remove_output) { std::error_code ec; fs::remove(rec->output_path, ec); }
      events_cv.notify_all();
    };
    auto log_job_error = [&](std::string_view job_id, std::string_view msg) {
      if (backend.log_format == "json") {
        const std::string line =
            nlohmann::json{{"ts", unix_now()}, {"event", "video_job_failed"}, {"job_id", job_id}, {"error", msg}}
                .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
            "\n";
        write_stderr_locked(line);
      } else {
        write_stderr_locked(std::format("tela serve: video job {} failed: {}\n", job_id, msg));
      }
    };
    try {
      if (!backend.render) throw std::runtime_error("render backend not configured");
      RenderResult res = backend.render(rec->spec, on_progress);
      renders.fetch_add(1, std::memory_order_relaxed);
      std::error_code sz_ec;
      const std::uint64_t sz = fs::file_size(rec->output_path, sz_ec);
      finish(std::move(res), std::make_shared<ArtifactFile>(rec->output_path, sz_ec ? 0ull : sz), std::nullopt);
    } catch (const std::exception& e) {
      log_job_error(rec->id, e.what());
      finish(std::nullopt, nullptr, e.what());
    } catch (...) {
      log_job_error(rec->id, "unknown render error");
      finish(std::nullopt, nullptr, std::string("unknown render error"));
    }
    rec->temp_inputs.clear();
  }
}

void serve_detail::ServerCore::stop_worker() noexcept {
  { std::lock_guard<std::mutex> jlk(jobs_mu); worker_stop = true; }
  jobs_cv.notify_all();
  events_cv.notify_all();
  if (worker.joinable()) worker.join();
  { std::lock_guard<std::mutex> jlk(jobs_mu); jobs.clear(); queue.clear(); job_order.clear(); }
  { std::lock_guard<std::mutex> ilk(img_mu); images.clear(); image_order.clear(); }
}

}
