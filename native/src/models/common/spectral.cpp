#include "models/common/spectral.h"

#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace tela::spectral {

namespace {

[[noreturn]] void fail(const std::string& message) { throw parse::ValidationError("spectral: " + message, "spectral"); }

int round_to_multiple(double value, int multiple) { return int(std::lround(value / multiple)) * multiple; }

constexpr double k_max_observed_sigma = 0.90;
constexpr double k_band_low = 0.25;
constexpr double k_band_high = 0.80;
constexpr double k_prior_prec = 4.0;
constexpr double k_mode_min = 0.05;
constexpr double k_mode_max = 0.60;
constexpr double k_snap_full = 0.85;
constexpr double k_min_growth = 1.15;

constexpr std::string_view k_key = "spectral";

struct Item {
  int step = 0;
  bool is_scale = false;
  double scale = 0.0;
  int h = 0;
  int w = 0;
};

Item parse_item(std::string_view raw) {
  const std::string_view item = parse::trim(raw);
  if (item.empty()) fail("schedule: empty item");
  const std::string name(item);
  const auto at = item.find('@');
  if (at == std::string_view::npos) fail("schedule: item '" + name + "' is missing '@step'");
  Item out;
  out.step = parse::number<int>(k_key, item, parse::trim(item.substr(at + 1)));
  if (out.step < 0) fail("schedule: step out of range in '" + name + "'");
  const std::string_view size_text = parse::trim(item.substr(0, at));
  if (const auto cross = size_text.find('x'); cross != std::string_view::npos) {
    out.h = parse::number<int>(k_key, item, parse::trim(size_text.substr(0, cross)));
    out.w = parse::number<int>(k_key, item, parse::trim(size_text.substr(cross + 1)));
    if (out.h <= 0 || out.w <= 0 || out.h % 2 != 0 || out.w % 2 != 0) fail("schedule: size must be positive and even in '" + name + "'");
    return out;
  }
  out.is_scale = true;
  out.scale = parse::number<double>(k_key, item, size_text);
  if (!(out.scale > 0.0 && out.scale <= 1.0)) fail("schedule: scale in '" + name + "' must be in (0, 1]");
  return out;
}

bool shrinks(const Item& prev, const Item& next) {
  if (prev.is_scale != next.is_scale) return false;
  return prev.is_scale ? next.scale < prev.scale : next.h < prev.h || next.w < prev.w;
}

std::vector<Item> parse_items(std::string_view spec) {
  std::vector<Item> items;
  for (const std::string_view piece : parse::split(spec, ',')) items.push_back(parse_item(piece));
  std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.step < b.step; });
  for (std::size_t i = 1; i < items.size(); ++i) {
    if (items[i].step == items[i - 1].step) fail("schedule: duplicate step " + std::to_string(items[i].step));
    if (shrinks(items[i - 1], items[i])) fail("schedule: sizes must not shrink at step " + std::to_string(items[i].step));
  }
  if (items.front().step != 0) fail("schedule: the schedule must start at step 0");
  return items;
}

void validate_stage(const Stage& stage, int full_h, int full_w, int steps) {
  const std::string name = std::to_string(stage.h) + "x" + std::to_string(stage.w) + "@" + std::to_string(stage.step);
  if (stage.h > full_h || stage.w > full_w) fail("schedule: " + name + " exceeds the full size");
  if (stage.step >= steps) fail("schedule: step out of range in " + name);
}

}

int ring_capacity(int full_h, int full_w) noexcept {
  return int(std::lround(std::hypot(double(full_h) / 2, double(full_w) / 2))) + 2;
}

double noise_floor(double t, double delta) noexcept {
  if (t >= 1.0) return std::numeric_limits<double>::infinity();
  if (t <= 0.0) return 0.0;
  const double q = ((1.0 - t) / t) * ((1.0 - t) / t);
  return 0.5 * (std::sqrt((1.0 - delta) * (1.0 - delta) + 4.0 * delta / q) - (1.0 - delta));
}

double kappa(double t, double r) noexcept { return r / (1.0 + (r - 1.0) * t); }

double align_timestep(double t, double r) noexcept { return t * kappa(t, r); }

double effective_ratio(int h_cur, int w_cur, int h_next, int w_next) noexcept {
  return std::sqrt((double(h_next) * w_next) / (double(h_cur) * w_cur));
}

std::pair<int, int> size_for_side(int side, int full_h, int full_w, int step_multiple) noexcept {
  const int short_full = std::min(full_h, full_w), long_full = std::max(full_h, full_w);
  if (side >= short_full) return {full_h, full_w};
  const int short_side = std::clamp(round_to_multiple(side, step_multiple), step_multiple, short_full);
  const double long_exact = double(short_side) * long_full / short_full;
  const int long_side = std::clamp(round_to_multiple(long_exact, step_multiple), step_multiple, long_full);
  return full_h <= full_w ? std::pair{short_side, long_side} : std::pair{long_side, short_side};
}

PowerEstimate estimate_nyquist_power(const RingStats* stats, double t_cur, int cur_h, int cur_w, int full_h,
                                     int full_w, int channels, int frames) noexcept {
  const PowerEstimate prior{std::log(k_prior_p1), 0.5, k_prior_p1, true};
  if (stats == nullptr || !(t_cur > 0.0 && t_cur <= k_max_observed_sigma)) return prior;
  const double half_full = 0.5 * std::min(full_h, full_w);
  const double scale = double(std::min(cur_h, cur_w)) / std::min(full_h, full_w);
  const double s_area = (double(cur_h) * cur_w) / (double(full_h) * full_w);
  if (!(s_area > 0.0)) return prior;
  const std::size_t rings = std::min({stats->counts.size(), stats->cross_re.size(), stats->x0_power.size()});
  double num = 0.0, den = 0.0, var_num = 0.0;
  for (std::size_t w = 1; w < rings; ++w) {
    const double u = double(w) / half_full;
    if (u < k_band_low || u > k_band_high * scale || stats->counts[w] <= 0) continue;
    const double samples = double(channels) * frames * stats->counts[w];
    const double u_pow = std::pow(u, k_prior_alpha);
    num += samples * (stats->cross_re[w] / ((1.0 - t_cur) * s_area)) * u_pow;
    den += samples;
    var_num += samples * std::max(stats->x0_power[w], 0.0) * u_pow * u_pow;
  }
  const double p1_obs = den > 0.0 ? num / den : 0.0;
  if (!(p1_obs > 0.0) || !std::isfinite(p1_obs)) return prior;
  const double q = ((1.0 - t_cur) / t_cur) * ((1.0 - t_cur) / t_cur);
  const double obs_log_var = var_num / (q * s_area * s_area * den * den) / (p1_obs * p1_obs);
  const double obs_prec = obs_log_var > 0.0 && std::isfinite(obs_log_var) ? 1.0 / obs_log_var : 0.0;
  const double post_prec = k_prior_prec + obs_prec;
  PowerEstimate out;
  out.mu = (k_prior_prec * prior.mu + obs_prec * std::log(p1_obs)) / post_prec;
  out.eta = 1.0 / std::sqrt(post_prec);
  out.mode = std::clamp(std::exp(out.mu - out.eta * out.eta), k_mode_min, k_mode_max);
  out.valid = true;
  return out;
}

GrowthDecision choose_next_size(const RingStats* stats, double t_cur, double t_end, double delta, int cur_h,
                                int cur_w, int full_h, int full_w, int channels, int frames) {
  GrowthDecision out{cur_h, cur_w, 0.0, 0.0, false};
  const auto grow_to = [&](int h, int w) {
    out.next_h = std::max(h, cur_h), out.next_w = std::max(w, cur_w);
    out.grow = out.next_h != cur_h || out.next_w != cur_w;
    return out;
  };
  if (t_end <= 0.0) return grow_to(full_h, full_w);
  out.floor_val = noise_floor(t_end, delta);
  out.nyquist_power = estimate_nyquist_power(stats, t_cur, cur_h, cur_w, full_h, full_w, channels, frames).mode;
  const double u_req = out.floor_val <= out.nyquist_power ? 1.0 : std::pow(out.nyquist_power / out.floor_val, 1.0 / k_prior_alpha);
  if (u_req >= k_snap_full) return grow_to(full_h, full_w);
  const int full_side = std::min(full_h, full_w), cur_side = std::min(cur_h, cur_w);
  const int target_side = int(std::lround(u_req * full_side));
  if (target_side < int(std::ceil(cur_side * k_min_growth))) return out;
  const auto size = size_for_side(target_side, full_h, full_w);
  return grow_to(size.first, size.second);
}

void validate_schedule_syntax(std::string_view spec) { parse_items(spec); }

std::vector<Stage> parse_schedule(std::string_view spec, int full_h, int full_w, int steps) {
  std::vector<Stage> stages;
  for (const Item& item : parse_items(spec)) {
    Stage stage{item.step, item.h, item.w};
    if (item.is_scale)
      std::tie(stage.h, stage.w) = size_for_side(int(std::lround(item.scale * std::min(full_h, full_w))), full_h, full_w);
    validate_stage(stage, full_h, full_w, steps);
    if (!stages.empty() && (stage.h < stages.back().h || stage.w < stages.back().w))
      fail("schedule: sizes must not shrink at step " + std::to_string(stage.step));
    stages.push_back(stage);
  }
  return stages;
}

}
