#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::spectral {

enum class Mode : std::uint8_t { off, online, fixed };

struct Stage {
  int step = 0;
  int h = 0;
  int w = 0;
};

struct Config {
  Mode mode = Mode::off;
  float delta = 0.01f;
  float min_scale = 0.f;
  std::string schedule_spec;

  bool active() const noexcept { return mode != Mode::off; }
};

inline constexpr double k_prior_p1 = 0.15;
inline constexpr double k_prior_alpha = 1.8;

int ring_capacity(int full_h, int full_w) noexcept;

double noise_floor(double t, double delta) noexcept;
double kappa(double t, double r) noexcept;
double align_timestep(double t, double r) noexcept;
double effective_ratio(int h_cur, int w_cur, int h_next, int w_next) noexcept;
std::pair<int, int> size_for_side(int side, int full_h, int full_w, int step_multiple = 2) noexcept;

struct PowerEstimate {
  double mu = 0.0;
  double eta = 0.0;
  double mode = 0.0;
  bool valid = false;
};

struct RingStats {
  std::vector<double> cross_re;
  std::vector<double> x0_power;
  std::vector<int> counts;
};

PowerEstimate estimate_nyquist_power(const RingStats* stats, double t_cur, int cur_h, int cur_w, int full_h,
                                     int full_w, int channels, int frames) noexcept;

struct GrowthDecision {
  int next_h = 0;
  int next_w = 0;
  double nyquist_power = 0.0;
  double floor_val = 0.0;
  bool grow = false;
};

GrowthDecision choose_next_size(const RingStats* stats, double t_cur, double t_end, double delta, int cur_h,
                                int cur_w, int full_h, int full_w, int channels, int frames);

void validate_schedule_syntax(std::string_view spec);
std::vector<Stage> parse_schedule(std::string_view spec, int full_h, int full_w, int steps);

}
