#pragma once

#include "plan/layout.h"

#include <cstdint>
#include <span>
#include <vector>

namespace tela::layout {

enum class Kind : std::uint8_t { text, cond, cond_audio, ref_img, ref_audio, audio, video };

struct Segment {
  int begin = 0, end = 0;
  Kind kind = Kind::text;
  int t = 0, h = 0, w = 0;
  bool is_sparse = false;
};

struct Layout {
  int rows = 0;
  std::vector<Segment> segments;
  std::vector<double> positions;
  std::vector<std::uint8_t> tags;
  std::vector<std::int32_t> engine_row;
  int reusable_begin = 0;
  int ref_video_begin = 0, ref_video_end = 0;
  plan::Layout plan;
};

Layout regroup(std::span<const Segment> segments, std::span<const double> positions, std::span<const std::uint8_t> tags);

std::vector<double> spatial_axis(int dim, int h, int w);

std::vector<double> aligned_spatial_axis(int full_dim, int full_h, int full_w, int new_dim);

Layout resize_video(const Layout& full, int new_h_lat, int new_w_lat);

}
