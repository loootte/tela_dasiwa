#include "models/h3/layout.h"

#include "models/h3/config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>

namespace tela::layout {

namespace {

enum class Group { text, audio, video, cond, cond_audio, guide, sheet, ref_audio };
constexpr int k_group_count = 8;

Group group_of(const Segment& segment) {
  switch (segment.kind) {
    case Kind::text: return Group::text;
    case Kind::audio: return Group::audio;
    case Kind::video: return Group::video;
    case Kind::cond: return Group::cond;
    case Kind::cond_audio: return Group::cond_audio;
    case Kind::ref_audio: return Group::ref_audio;
    case Kind::ref_img: return segment.t > 1 ? Group::guide : Group::sheet;
  }
  throw std::runtime_error("layout: unknown segment kind");
}

bool has_grid(Kind kind) { return kind == Kind::cond || kind == Kind::ref_img || kind == Kind::video; }
bool is_audio(Kind kind) { return kind == Kind::cond_audio || kind == Kind::ref_audio || kind == Kind::audio; }

int phase_of(Kind kind) {
  switch (kind) {
    case Kind::text: return 0;
    case Kind::cond:
    case Kind::cond_audio: return 1;
    case Kind::ref_img:
    case Kind::ref_audio: return 2;
    case Kind::audio: return 3;
    case Kind::video: return 4;
  }
  throw std::runtime_error("layout: unknown segment kind");
}

void validate(std::span<const Segment> segments, std::span<const double> positions, std::span<const std::uint8_t> tags) {
  const auto fail = [](std::size_t i, const std::string& what) {
    throw std::runtime_error("layout: segment " + std::to_string(i) + " " + what);
  };
  int row = 0, phase = 0;
  std::array<int, 5> per_phase{};
  for (std::size_t i = 0; i < segments.size(); ++i) {
    const Segment& s = segments[i];
    const int n = s.end - s.begin;
    if (s.begin != row || n <= 0)
      fail(i, "[" + std::to_string(s.begin) + ", " + std::to_string(s.end) + ") is empty or does not continue the rows before it (row " + std::to_string(row) + ")");
    bool bad_grid = false;
    if (has_grid(s.kind)) {
      const std::int64_t grid_cells = std::int64_t(s.t) * s.h * s.w;
      const bool allow_sparse = s.is_sparse && (s.kind == Kind::ref_img || s.kind == Kind::cond);
      bad_grid = std::min({s.t, s.h, s.w}) <= 0 || (allow_sparse ? n > grid_cells : grid_cells != n);
    } else {
      bad_grid = s.t != 0 || s.h != 0 || s.w != 0;
    }
    if (bad_grid)
      fail(i, "has the grid " + std::to_string(s.t) + "x" + std::to_string(s.h) + "x" + std::to_string(s.w) + " for " + std::to_string(n) + " rows");
    if (is_audio(s.kind) && n % 2) fail(i, "has an odd number of audio rows");
    if (phase_of(s.kind) < phase) fail(i, "is out of the required segment kind order");
    phase = phase_of(s.kind);
    ++per_phase[phase];
    row = s.end;
  }
  if (per_phase[0] != 1 || per_phase[3] > 1 || per_phase[4] != 1)
    throw std::runtime_error("layout: needs exactly one text, at most one audio and one video segment");
  if (positions.size() != std::size_t(row) * 3) throw std::runtime_error("layout: positions must be [rows, 3]");
  if (tags.size() != std::size_t(segments.front().end)) throw std::runtime_error("layout: one tag per text row");
  if (std::any_of(tags.begin(), tags.end(), [](std::uint8_t tag) { return tag > 1; }))
    throw std::runtime_error("layout: a text tag is 1 (text) or 0 (vision pad)");
}

}

Layout regroup(std::span<const Segment> segments, std::span<const double> positions, std::span<const std::uint8_t> tags) {
  validate(segments, positions, tags);
  Layout layout;
  layout.rows = segments.back().end;
  layout.segments.assign(segments.begin(), segments.end());
  layout.tags.assign(tags.begin(), tags.end());

  std::array<int, k_group_count> next{};
  for (const Segment& s : segments) next[int(group_of(s))] += s.end - s.begin;
  const int guide_n = next[int(Group::guide)], sheet_n = next[int(Group::sheet)];
  const int cond_v = next[int(Group::cond)], cond_a = next[int(Group::cond_audio)];
  const bool all_cond_sparse =
      cond_v > 0 && std::all_of(segments.begin(), segments.end(),
                                [](const Segment& s) { return s.kind != Kind::cond || s.is_sparse; });
  layout.reusable_begin = layout.rows - sheet_n - next[int(Group::ref_audio)];
  std::exclusive_scan(next.begin(), next.end(), next.begin(), 0);
  if (all_cond_sparse && cond_a == 0) {
    layout.ref_video_begin = next[int(Group::cond)];
    layout.ref_video_end = layout.ref_video_begin + cond_v + guide_n + sheet_n;
  } else {
    layout.ref_video_begin = next[int(Group::guide)];
    layout.ref_video_end = layout.ref_video_begin + guide_n + sheet_n;
  }

  layout.engine_row.resize(layout.rows);
  layout.positions.resize(positions.size());
  for (const Segment& s : segments) {
    int& to = next[int(group_of(s))];
    for (int row = s.begin; row < s.end; ++row, ++to) {
      layout.engine_row[row] = to;
      std::copy_n(positions.begin() + std::size_t(row) * 3, 3, layout.positions.begin() + std::size_t(to) * 3);
    }
  }

  layout.plan.rows = layout.rows;
  layout.plan.engine_row = layout.engine_row;
  layout.plan.segments.reserve(layout.segments.size());
  bool has_cond = false;
  for (const Segment& s : layout.segments) {
    layout.plan.segments.push_back(
        {s.begin, s.end, s.kind == Kind::video || (s.kind == Kind::ref_img && s.t > 1)});
    if (s.kind == Kind::cond || s.kind == Kind::cond_audio) has_cond = true;
  }
  int plan_tail = layout.reusable_begin;
  if (!has_cond) {
    for (const Segment& s : layout.segments)
      if (s.kind == Kind::ref_img && s.t > 1) plan_tail = std::min(plan_tail, int(layout.engine_row[s.begin]));
  }
  layout.plan.reusable_begin = plan_tail;
  return layout;
}

std::vector<double> spatial_axis(int dim, int h, int w) {
  const double ratio = dim / std::sqrt(double(h) * w);
  const int n = dim / model::patch;
  std::vector<double> at(n);
  for (int i = 0; i < n; ++i) at[i] = (double(i) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0;
  return at;
}

std::vector<double> aligned_spatial_axis(int full_dim, int full_h, int full_w, int new_dim) {
  const double ratio = full_dim / std::sqrt(double(full_h) * full_w);
  const int n_full = full_dim / model::patch, n_new = new_dim / model::patch;
  std::vector<double> at(n_new);
  for (int i = 0; i < n_new; ++i)
    at[i] = (((double(i) + 0.5) / n_new - 0.5 / n_full) * ratio + (1.0 - ratio) / 2.0) * 32.0;
  return at;
}

Layout resize_video(const Layout& full, int new_h_lat, int new_w_lat) {
  if (new_h_lat <= 0 || new_w_lat <= 0 || new_h_lat % model::patch || new_w_lat % model::patch)
    throw std::runtime_error("layout: a resized video latent of " + std::to_string(new_h_lat) + "x" +
                             std::to_string(new_w_lat) + " does not split into 2x2 patches");
  const auto video = std::find_if(full.segments.begin(), full.segments.end(),
                                  [](const Segment& s) { return s.kind == Kind::video; });
  if (video == full.segments.end()) throw std::runtime_error("layout: resize_video needs a video segment");
  if (std::next(video) != full.segments.end())
    throw std::runtime_error("spectral: resize_video expects video to be the trailing layout segment");
  const int frame_rows = video->h * video->w;
  const auto position_of = [&](int row) { return full.positions.begin() + std::size_t(full.engine_row[row]) * 3; };

  std::vector<Segment> segments(full.segments.begin(), video);
  std::vector<double> positions;
  positions.reserve(std::size_t(video->begin) * 3 + std::size_t(video->t) * (new_h_lat / model::patch) * (new_w_lat / model::patch) * 3);
  for (int row = 0; row < video->begin; ++row) positions.insert(positions.end(), position_of(row), position_of(row) + 3);

  const int rows_h = new_h_lat / model::patch, rows_w = new_w_lat / model::patch;
  const int full_h = video->h * model::patch, full_w = video->w * model::patch;
  const std::vector<double> row_at = aligned_spatial_axis(full_h, full_h, full_w, new_h_lat),
                            col_at = aligned_spatial_axis(full_w, full_h, full_w, new_w_lat);
  for (int k = 0; k < video->t; ++k) {
    const double t_coord = *position_of(video->begin + k * frame_rows);
    for (int i = 0; i < rows_h; ++i)
      for (int j = 0; j < rows_w; ++j) positions.insert(positions.end(), {t_coord, row_at[i], col_at[j]});
  }
  segments.push_back({video->begin, video->begin + video->t * rows_h * rows_w, Kind::video, video->t, rows_h, rows_w, false});
  return regroup(segments, positions, full.tags);
}

}
