#include "check.h"
#include "models/h3/layout.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace tela;
using layout::Kind;
using layout::Segment;

namespace {

struct Input {
  std::vector<Segment> segments;
  std::vector<double> positions;
  std::vector<std::uint8_t> tags;
};

struct Spec {
  Kind kind;
  int rows, t = 0, h = 0, w = 0;
};

Input make(const std::vector<Spec>& specs) {
  Input in;
  int row = 0;
  for (const Spec& s : specs) {
    in.segments.push_back({row, row + s.rows, s.kind, s.t, s.h, s.w});
    row += s.rows;
  }
  for (int r = 0; r < row; ++r) in.positions.insert(in.positions.end(), {double(r), 2.0 * r, -double(r)});
  in.tags.assign(in.segments.front().end, 1);
  return in;
}

layout::Layout regroup(const Input& in) { return layout::regroup(in.segments, in.positions, in.tags); }

int rank_of(const Segment& s) {
  switch (s.kind) {
    case Kind::text: return 0;
    case Kind::audio: return 1;
    case Kind::video: return 2;
    case Kind::cond: return 3;
    case Kind::cond_audio: return 4;
    case Kind::ref_img: return s.t > 1 ? 5 : 6;
    case Kind::ref_audio: return 7;
  }
  return -1;
}

void check_regroup(const Input& in, const layout::Layout& out) {
  const auto& segments = in.segments;
  std::vector<int> order(segments.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rank_of(segments[a]) < rank_of(segments[b]); });
  check::require(out.rows == segments.back().end && int(out.engine_row.size()) == out.rows, "rows");
  int offset = 0, reusable = out.rows;
  for (int i : order) {
    if (rank_of(segments[i]) >= 6) reusable = std::min(reusable, offset);
    for (int r = segments[i].begin; r < segments[i].end; ++r, ++offset)
      check::require(out.engine_row[r] == offset, "segment " + std::to_string(i) + " row " + std::to_string(r) + " goes to engine row " + std::to_string(out.engine_row[r]) + ", expected " + std::to_string(offset));
  }
  check::require(out.reusable_begin == reusable, "reusable_begin " + std::to_string(out.reusable_begin) + ", expected " + std::to_string(reusable));
  for (int r = 0; r < out.rows; ++r)
    check::require(std::memcmp(&out.positions[std::size_t(out.engine_row[r]) * 3], &in.positions[std::size_t(r) * 3], 3 * sizeof(double)) == 0,
                   "the position of row " + std::to_string(r) + " moves with it");
  check::require(out.tags == in.tags && out.segments.size() == segments.size() && out.segments[1].begin == segments[1].begin, "tags and segments are kept as given");
}

Input make_resizable(int latent_h, int latent_w) {
  const int rows_h = latent_h / 2, rows_w = latent_w / 2, video_t = 3;
  Input in = make({{Kind::text, 4}, {Kind::cond, 2 * rows_h * rows_w, 2, rows_h, rows_w}, {Kind::cond_audio, 4},
                   {Kind::ref_img, 6, 1, 2, 3}, {Kind::ref_audio, 2}, {Kind::audio, 4},
                   {Kind::video, video_t * rows_h * rows_w, video_t, rows_h, rows_w}});
  const std::vector<double> row_at = layout::spatial_axis(latent_h, latent_h, latent_w);
  const std::vector<double> col_at = layout::spatial_axis(latent_w, latent_h, latent_w);
  int row = in.segments.back().begin;
  for (int k = 0; k < video_t; ++k)
    for (int i = 0; i < rows_h; ++i)
      for (int j = 0; j < rows_w; ++j, ++row) {
        double* at = &in.positions[std::size_t(row) * 3];
        at[0] = 10.0 + 1.6666666666666667 * k, at[1] = row_at[i], at[2] = col_at[j];
      }
  return in;
}

void check_resize_video(const layout::Layout& full, const Input& in, int latent_h, int latent_w) {
  const layout::Layout out = layout::resize_video(full, latent_h, latent_w);
  const Segment& video = out.segments.back();
  const Segment& full_video = full.segments.back();
  const int rows_h = latent_h / 2, rows_w = latent_w / 2;
  check::require(video.kind == Kind::video && video.t == full_video.t && video.h == rows_h && video.w == rows_w &&
                     video.end - video.begin == video.t * rows_h * rows_w && video.begin == full_video.begin,
                 "resized video grid and row count");
  check::require(out.rows == video.end && out.segments.size() == full.segments.size() && out.tags == full.tags,
                 "resized layout keeps every other segment and the tags");
  for (std::size_t i = 0; i + 1 < out.segments.size(); ++i) {
    const Segment& a = out.segments[i];
    const Segment& b = full.segments[i];
    check::require(a.begin == b.begin && a.end == b.end && a.kind == b.kind && a.t == b.t && a.h == b.h && a.w == b.w,
                   "non-video segment " + std::to_string(i) + " is kept verbatim");
  }
  for (int r = 0; r < video.begin; ++r)
    check::require(std::memcmp(&out.positions[std::size_t(out.engine_row[r]) * 3], &in.positions[std::size_t(r) * 3],
                               3 * sizeof(double)) == 0,
                   "non-video row " + std::to_string(r) + " keeps its position");
  const int full_h = full_video.h * 2, full_w = full_video.w * 2;
  const double sqrt_area = std::sqrt(double(full_h) * full_w);
  const auto cell_center = [&](int dim_full, int dim_new, int i) {
    const double ratio = dim_full / sqrt_area;
    const double u = (i + 0.5) / (dim_new / 2) - 0.5 / (dim_full / 2);
    return (u * ratio + (1.0 - ratio) / 2.0) * 32.0;
  };
  const std::vector<double> full_row = layout::spatial_axis(full_h, full_h, full_w);
  const std::vector<double> full_col = layout::spatial_axis(full_w, full_h, full_w);
  const std::vector<double> row_at = layout::aligned_spatial_axis(full_h, full_h, full_w, latent_h);
  const std::vector<double> col_at = layout::aligned_spatial_axis(full_w, full_h, full_w, latent_w);
  check::require(row_at.size() == std::size_t(rows_h) && col_at.size() == std::size_t(rows_w), "aligned axes have one entry per coarse token");
  check::require(std::abs((row_at.front() + row_at.back()) - (full_row.front() + full_row.back())) <= 1e-12 &&
                     std::abs((col_at.front() + col_at.back()) - (full_col.front() + full_col.back())) <= 1e-12,
                 "a coarse axis keeps the full-resolution midpoint");
  for (int i = 0; i < rows_h; ++i)
    check::require(std::abs(row_at[i] - cell_center(full_h, latent_h, i)) <= 1e-12, "coarse row sits at its DCT cell center");
  for (int j = 0; j < rows_w; ++j)
    check::require(std::abs(col_at[j] - cell_center(full_w, latent_w, j)) <= 1e-12, "coarse column sits at its DCT cell center");
  if (latent_h == full_h && latent_w == full_w)
    for (std::size_t i = 0; i < row_at.size(); ++i) check::require(std::abs(row_at[i] - full_row[i]) <= 1e-12, "full size reduces to spatial_axis");
  int row = video.begin;
  for (int k = 0; k < video.t; ++k)
    for (int i = 0; i < rows_h; ++i)
      for (int j = 0; j < rows_w; ++j, ++row) {
        const double* at = &out.positions[std::size_t(out.engine_row[row]) * 3];
        const double t_coord = in.positions[std::size_t(full_video.begin + k * full_video.h * full_video.w) * 3];
        check::require(at[0] == t_coord && at[1] == row_at[i] && at[2] == col_at[j],
                       "video row " + std::to_string(row) + " has the frame time and the resized spatial position");
      }
}

void expect_throw(const char* what, const Input& in, const std::string& part) {
  const std::string message = check::error_of([&] { regroup(in); });
  check::require(message.find(part) != std::string::npos, std::string(what) + ": expected a throw naming \"" + part + "\", got \"" + message + "\"");
}

}  // namespace

int main() {
  return check::run("layout_regroup", [] {
    {
      for (int mask = 0; mask < 32; ++mask) {
        std::vector<Spec> specs = {{Kind::text, 6}};
        if (mask & 1) specs.push_back({Kind::cond, 8, 2, 2, 2});
        if (mask & 2) specs.push_back({Kind::cond_audio, 4});
        if (mask & 4) specs.push_back({Kind::ref_img, 6, 1, 2, 3});
        if (mask & 8) specs.push_back({Kind::ref_img, 12, 3, 2, 2});
        if (mask & 16) specs.push_back({Kind::ref_audio, 2});
        specs.push_back({Kind::audio, 4});
        specs.push_back({Kind::video, 12, 3, 2, 2});
        const Input in_m = make(specs);
        const layout::Layout out_m = regroup(in_m);
        check_regroup(in_m, out_m);
        check::require(0 <= out_m.ref_video_begin && out_m.ref_video_begin <= out_m.ref_video_end &&
                           out_m.ref_video_end <= out_m.rows,
                       "mask=" + std::to_string(mask) + " ref_video bounds");
        for (const Segment& s : out_m.segments)
          for (int r = s.begin; r < s.end; ++r) {
            const int e = out_m.engine_row[r];
            check::require((e >= out_m.ref_video_begin && e < out_m.ref_video_end) == (s.kind == Kind::ref_img),
                           "mask=" + std::to_string(mask) + " ref_video must match ref_img rows exactly");
          }
      }
      Input pcrg = make({{Kind::text, 6}, {Kind::cond, 6, 2, 2, 2}, {Kind::ref_img, 6, 1, 2, 3},
                         {Kind::audio, 4}, {Kind::video, 12, 3, 2, 2}});
      pcrg.segments[1].is_sparse = true;
      const layout::Layout pcrg_out = regroup(pcrg);
      check::require(pcrg_out.ref_video_end - pcrg_out.ref_video_begin == 12,
                     "PCRG sparse cond + sheet covers cond + sheet contiguously");
      Input pcrg_g = make({{Kind::text, 6}, {Kind::cond, 6, 2, 2, 2}, {Kind::ref_img, 12, 3, 2, 2},
                           {Kind::ref_img, 6, 1, 2, 3}, {Kind::audio, 4}, {Kind::video, 12, 3, 2, 2}});
      pcrg_g.segments[1].is_sparse = true;
      const layout::Layout pcrg_g_out = regroup(pcrg_g);
      check::require(pcrg_g_out.ref_video_end - pcrg_g_out.ref_video_begin == 24,
                     "PCRG sparse cond + guide + sheet covers all three contiguously");
    }
    const Input all = make({{Kind::text, 6}, {Kind::cond, 8, 2, 2, 2}, {Kind::cond_audio, 4}, {Kind::ref_img, 6, 1, 2, 3},
                            {Kind::ref_audio, 2}, {Kind::ref_img, 12, 3, 2, 2}, {Kind::ref_img, 4, 1, 2, 2}, {Kind::ref_img, 4, 2, 1, 2},
                            {Kind::audio, 4}, {Kind::video, 12, 3, 2, 2}});
    check_regroup(all, regroup(all));

    const std::vector<Spec> valid = {{Kind::text, 4}, {Kind::ref_img, 4, 1, 2, 2}, {Kind::ref_audio, 2}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}};
    check_regroup(make(valid), regroup(make(valid)));
    Input in = make(valid);
    in.segments[2].begin -= 1;
    expect_throw("overlap", in, "does not continue");
    in = make(valid);
    in.segments[2].begin += 1;
    expect_throw("gap", in, "does not continue");
    expect_throw("empty segment", make({{Kind::text, 4}, {Kind::ref_audio, 0}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}}), "is empty");
    expect_throw("two texts", make({{Kind::text, 4}, {Kind::text, 2}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}}), "exactly one");
    {
      const Input t2i = make({{Kind::text, 4}, {Kind::video, 8, 1, 2, 4}});
      const layout::Layout t2i_l = layout::regroup(t2i.segments, t2i.positions, t2i.tags);
      check::require(t2i_l.rows == 12, "T2I no-audio layout rows mismatch");
    }
    expect_throw("two audios", make({{Kind::text, 4}, {Kind::audio, 2}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}}), "at most one");
    expect_throw("no video", make({{Kind::text, 4}, {Kind::audio, 2}}), "exactly one");
    expect_throw("video before audio", make({{Kind::text, 4}, {Kind::video, 8, 2, 2, 2}, {Kind::audio, 2}}), "out of the required segment kind order");
    expect_throw("reference after the video", make({{Kind::text, 4}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}, {Kind::ref_audio, 2}}), "out of the required segment kind order");
    expect_throw("keyframe after a reference", make({{Kind::text, 4}, {Kind::ref_img, 4, 1, 2, 2}, {Kind::cond, 4, 1, 2, 2}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}}), "out of the required segment kind order");
    expect_throw("odd audio rows", make({{Kind::text, 4}, {Kind::ref_audio, 3}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}}), "odd");
    expect_throw("grid and rows disagree", make({{Kind::text, 4}, {Kind::ref_img, 5, 1, 2, 2}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}}), "has the grid");
    expect_throw("grid on an audio segment", make({{Kind::text, 4}, {Kind::audio, 2, 1, 1, 2}, {Kind::video, 8, 2, 2, 2}}), "has the grid");
    in = make(valid);
    in.positions.pop_back();
    expect_throw("positions", in, "positions");
    in = make(valid);
    in.tags.pop_back();
    expect_throw("tags count", in, "one tag per text row");
    in = make(valid);
    in.tags[1] = 2;
    expect_throw("tag value", in, "text tag");

    {
      const Input full_in = make_resizable(8, 12);
      const layout::Layout full = regroup(full_in);
      const layout::Layout same = layout::resize_video(full, 8, 12);
      check::require(same.rows == full.rows && same.engine_row == full.engine_row && same.tags == full.tags &&
                         same.reusable_begin == full.reusable_begin && same.ref_video_begin == full.ref_video_begin &&
                         same.ref_video_end == full.ref_video_end && same.positions.size() == full.positions.size(),
                     "resize_video at the full size keeps rows, engine rows and tags");
      for (std::size_t i = 0; i < full.segments.size(); ++i) {
        const Segment &a = same.segments[i], &b = full.segments[i];
        check::require(a.begin == b.begin && a.end == b.end && a.kind == b.kind && a.t == b.t && a.h == b.h && a.w == b.w,
                       "resize_video at the full size keeps segment " + std::to_string(i));
      }
      for (std::size_t i = 0; i < full.positions.size(); ++i)
        check::require(std::abs(same.positions[i] - full.positions[i]) <= 1e-12, "resize_video at the full size keeps position " + std::to_string(i));
      check_resize_video(full, full_in, 6, 8);
      check_resize_video(full, full_in, 4, 6);
      const std::string odd = check::error_of([&] { layout::resize_video(full, 5, 8); });
      check::require(odd.find("2x2 patches") != std::string::npos, "resize_video rejects a latent that does not split into patches");
      const std::string zero = check::error_of([&] { layout::resize_video(full, 0, 8); });
      check::require(!zero.empty(), "resize_video rejects an empty latent");
      const Input no_video_in = make({{Kind::text, 4}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}});
      layout::Layout no_video = regroup(no_video_in);
      no_video.segments.pop_back();
      check::require(!check::error_of([&] { layout::resize_video(no_video, 4, 4); }).empty(), "resize_video needs a video segment");
      layout::Layout trailing = full;
      trailing.segments.push_back({full.segments.back().end, full.segments.back().end + 2, Kind::audio, 1, 1, 2, false});
      check::require(check::error_of([&] { layout::resize_video(trailing, 6, 8); }).find("trailing") != std::string::npos,
                     "resize_video rejects a segment after the video");
    }
  });
}
