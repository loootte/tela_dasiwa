#include "check.h"
#include "models/common/spectral.h"
#include "models/h3/dit_spectral.h"
#include "spectral_oracle.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace tela::spectral;
using namespace tela::model::coarse;
using tela::model::Sampler;
namespace model = tela::model;

namespace {

std::vector<float> gaussian(std::mt19937_64& rng, std::size_t count, double scale = 1.0) {
  std::normal_distribution<double> dist(0.0, scale);
  std::vector<float> out(count);
  for (float& v : out) v = float(dist(rng));
  return out;
}

double mean_square(const std::vector<float>& v) {
  double sum = 0.0;
  for (float x : v) sum += double(x) * x;
  return sum / double(v.size());
}

void require_near(double got, double want, double tol, const std::string& what) {
  check::require(std::abs(got - want) <= tol,
                 what + ": got " + std::to_string(got) + ", want " + std::to_string(want) + " +- " + std::to_string(tol));
}

void require_throw(auto&& call, const std::string& part, const std::string& what) {
  const std::string message = check::error_of(call);
  check::require(!message.empty() && message.find(part) != std::string::npos,
                 what + ": expected a throw naming \"" + part + "\", got \"" + message + "\"");
}

void test_noise_floor() {
  require_near(noise_floor(0.8, 0.01), 0.1414, 1e-4, "floor at t=0.8");
  require_near(noise_floor(0.9231, 0.01), 0.803, 1e-3, "floor at t=0.9231");
  check::require(noise_floor(0.0, 0.01) == 0.0 && noise_floor(-0.5, 0.01) == 0.0, "floor is 0 at t<=0");
  check::require(std::isinf(noise_floor(1.0, 0.01)) && std::isinf(noise_floor(1.5, 0.01)), "floor is inf at t>=1");
  check::require(noise_floor(0.3, 0.01) < noise_floor(0.6, 0.01), "floor grows with t");
}

void test_kappa() {
  for (const double t : {0.05, 0.3, 0.5, 0.9, 1.0})
    for (const double r : {1.0, 1.2, 1.7, 2.5}) {
      const double k = kappa(t, r), tilde = align_timestep(t, r);
      require_near(k * (1.0 - t) / r, 1.0 - tilde, 1e-12, "kappa(1-t)/r == 1-t_tilde");
      require_near(k * t, tilde, 1e-12, "kappa t == t_tilde");
    }
  require_near(effective_ratio(30, 54, 60, 108), 2.0, 1e-12, "effective ratio");
}

void test_dct() {
  std::mt19937_64 rng(11);
  for (const auto [h, w] : {std::pair{32, 32}, std::pair{30, 54}, std::pair{46, 80}}) {
    const std::size_t count = std::size_t(h) * w * 3;
    const std::vector<float> x = gaussian(rng, count);
    std::vector<float> freq(count), back(count);
    oracle::dct2d_ortho(x.data(), freq.data(), 3, h, w);
    oracle::idct2d_ortho(freq.data(), back.data(), 3, h, w);
    check::require(check::rel_l2(back, x) < 1e-5, "dct round trip " + std::to_string(h) + "x" + std::to_string(w));
    require_near(mean_square(freq) / mean_square(x), 1.0, 1e-5, "Parseval");
  }
}

void test_expand_pure_noise() {
  std::mt19937_64 rng(21);
  const int slices = 16, full_h = 64, full_w = 112, h0 = 30, w0 = 54, h1 = 46, w1 = 80;
  const std::vector<float> noise = gaussian(rng, std::size_t(slices) * full_h * full_w);
  std::vector<float> eps_dct(noise.size()), coarse(std::size_t(slices) * h0 * w0), next(std::size_t(slices) * h1 * w1);
  oracle::init_coarse(noise.data(), eps_dct.data(), coarse.data(), slices, full_h, full_w, h0, w0);
  require_near(mean_square(coarse), 1.0, 0.06, "coarse noise variance");
  oracle::expand_and_align(coarse.data(), eps_dct.data(), next.data(), slices, full_h, full_w, h0, w0, h1, w1, 1.0f);
  require_near(mean_square(next), 1.0, 0.06, "expanded noise variance");
  std::vector<float> freq_cur(coarse.size()), freq_next(next.size());
  oracle::dct2d_ortho(coarse.data(), freq_cur.data(), slices, h0, w0);
  oracle::dct2d_ortho(next.data(), freq_next.data(), slices, h1, w1);
  double worst = 0.0;
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < h0; ++y)
      for (int x = 0; x < w0; ++x)
        worst = std::max(worst, std::abs(double(freq_next[(std::size_t(s) * h1 + y) * w1 + x]) - freq_cur[(std::size_t(s) * h0 + y) * w0 + x]));
  check::require(worst < 1e-4, "low band of the expanded noise equals x_cur: " + std::to_string(worst));
}

void test_expand_signal() {
  std::mt19937_64 rng(31);
  const int slices = 4, full_h = 64, full_w = 112, h0 = 30, w0 = 54, h1 = 46, w1 = 80;
  const double t = 0.6;
  const std::vector<float> noise = gaussian(rng, std::size_t(slices) * full_h * full_w);
  std::vector<float> eps_dct(noise.size()), eps_cur(std::size_t(slices) * h0 * w0);
  oracle::init_coarse(noise.data(), eps_dct.data(), eps_cur.data(), slices, full_h, full_w, h0, w0);
  std::vector<float> x0_freq_cur(eps_cur.size(), 0.f), x0_freq_next(std::size_t(slices) * h1 * w1, 0.f);
  const std::vector<float> low = gaussian(rng, std::size_t(slices) * 6 * 8, 4.0);
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < 6; ++y)
      for (int x = 0; x < 8; ++x) {
        const float v = low[(std::size_t(s) * 6 + y) * 8 + x];
        x0_freq_cur[(std::size_t(s) * h0 + y) * w0 + x] = v;
        x0_freq_next[(std::size_t(s) * h1 + y) * w1 + x] = v;
      }
  std::vector<float> x0_cur(eps_cur.size()), x0_next(x0_freq_next.size()), x_cur(eps_cur.size());
  oracle::idct2d_ortho(x0_freq_cur.data(), x0_cur.data(), slices, h0, w0);
  oracle::idct2d_ortho(x0_freq_next.data(), x0_next.data(), slices, h1, w1);
  for (std::size_t i = 0; i < x_cur.size(); ++i) x_cur[i] = float((1.0 - t) * x0_cur[i] + t * eps_cur[i]);
  std::vector<float> got(x0_next.size()), eps_freq_next(x0_next.size(), 0.f), eps_next(x0_next.size());
  oracle::expand_and_align(x_cur.data(), eps_dct.data(), got.data(), slices, full_h, full_w, h0, w0, h1, w1, float(t));
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < h1; ++y)
      for (int x = 0; x < w1; ++x)
        eps_freq_next[(std::size_t(s) * h1 + y) * w1 + x] = eps_dct[(std::size_t(s) * full_h + y) * full_w + x];
  oracle::idct2d_ortho(eps_freq_next.data(), eps_next.data(), slices, h1, w1);
  const double r = effective_ratio(h0, w0, h1, w1), tilde = align_timestep(float(t), r);
  std::vector<float> want(got.size());
  for (std::size_t i = 0; i < want.size(); ++i) want[i] = float((1.0 - tilde) * r * x0_next[i] + tilde * eps_next[i]);
  check::require(check::rel_l2(got, want) < 1e-5, "expanded latent == (1-t~) r x0 + t~ eps");
}

void test_ring_stats() {
  std::mt19937_64 rng(41);
  const int slices = 64, h = 32, w = 32;
  const std::size_t count = std::size_t(slices) * h * w;
  const std::vector<float> noise = gaussian(rng, count);
  const RingStats white = oracle::ring_stats(noise.data(), noise.data(), slices, h, w);
  check::require(white.counts.size() == white.cross_re.size() && white.counts.size() == white.x0_power.size(), "ring vectors share a size");
  int total = 0;
  for (std::size_t ring = 0; ring < white.counts.size(); ++ring) {
    total += white.counts[ring];
    const double tol = 6.0 * std::sqrt(4.0 / (double(white.counts[ring]) * slices));
    require_near(white.x0_power[ring], 1.0, tol, "white ring power " + std::to_string(ring));
    require_near(white.cross_re[ring], white.x0_power[ring], 1e-9, "x_t == x0 cross equals power");
  }
  check::require(total == h * w, "counts cover every pixel once per slice");

  const std::vector<float> x0 = gaussian(rng, count, 2.0), eps = gaussian(rng, count);
  const double t = 0.6;
  std::vector<float> x_t(count), clean(count);
  for (std::size_t i = 0; i < count; ++i) {
    x_t[i] = float((1.0 - t) * x0[i] + t * eps[i]);
    clean[i] = float((1.0 - t) * x0[i]);
  }
  const RingStats mixed = oracle::ring_stats(x_t.data(), x0.data(), slices, h, w);
  const RingStats exact = oracle::ring_stats(clean.data(), x0.data(), slices, h, w);
  for (std::size_t ring = 0; ring < mixed.counts.size(); ++ring) {
    require_near(exact.cross_re[ring] / (1.0 - t), exact.x0_power[ring], 1e-6 * exact.x0_power[ring], "noise-free C_w == x0 power");
    const double n = double(mixed.counts[ring]) * slices;
    const double tol = 6.0 * (t / (1.0 - t)) * std::sqrt(2.0 * mixed.x0_power[ring] / n);
    require_near(mixed.cross_re[ring] / (1.0 - t), mixed.x0_power[ring], tol, "unbiased cross power ring " + std::to_string(ring));
  }
}

model::Request valid_request() {
  model::Request request;
  request.spectral.mode = Mode::fixed;
  request.spectral.schedule_spec = "30x54@0,64x112@2";
  request.sampler = model::Sampler::euler;
  request.sigmas = {1.f, 0.75f, 0.5f, 0.25f, 0.f};
  request.video_t = 4;
  request.video_h = 64;
  request.video_w = 112;
  return request;
}

RingStats law_stats(int full_side, double t, double p1, double s_area, bool alternate_sign) {
  RingStats stats;
  const int rings = full_side / 2 + 2;
  for (int w = 0; w < rings; ++w) {
    const double u = double(w) / (0.5 * full_side);
    const double power = w == 0 ? 0.0 : p1 * std::pow(u, -k_prior_alpha);
    const double wobble = alternate_sign ? (w % 2 == 0 ? 1.5 : -1.5) : 0.0;
    stats.x0_power.push_back(power * s_area);
    stats.cross_re.push_back(power * (1.0 - t) * s_area * (1.0 + wobble));
    stats.counts.push_back(w == 0 ? 0 : 16);
  }
  return stats;
}

void test_nyquist_power() {
  const double k_area = (46.0 * 80.0) / (72.0 * 128.0);
  const double prior_mu = std::log(k_prior_p1);
  const PowerEstimate none = estimate_nyquist_power(nullptr, 0.5, 46, 80, 72, 128, 48, 4);
  check::require(none.valid && none.mu == prior_mu && none.eta == 0.5 && none.mode == k_prior_p1, "null stats return the prior");
  const RingStats stats = law_stats(72, 0.5, 0.3, k_area, false);
  const PowerEstimate hot_t = estimate_nyquist_power(&stats, 0.95, 46, 80, 72, 128, 48, 4);
  check::require(hot_t.mode == k_prior_p1, "t_cur above 0.90 ignores the statistics");
  check::require(estimate_nyquist_power(&stats, 0.0, 46, 80, 72, 128, 48, 4).mode == k_prior_p1, "t_cur<=0 returns the prior");
  const RingStats empty;
  check::require(estimate_nyquist_power(&empty, 0.5, 46, 80, 72, 128, 48, 4).mode == k_prior_p1, "empty stats return the prior");

  const PowerEstimate mid = estimate_nyquist_power(&stats, 0.5, 46, 80, 72, 128, 48, 4);
  const RingStats strong = law_stats(72, 0.5, 0.4, k_area, false), weak = law_stats(72, 0.5, 0.2, k_area, false);
  const PowerEstimate up = estimate_nyquist_power(&strong, 0.5, 46, 80, 72, 128, 48, 4);
  const PowerEstimate down = estimate_nyquist_power(&weak, 0.5, 46, 80, 72, 128, 48, 4);
  check::require(mid.valid && mid.mode > k_prior_p1 && mid.mode < 0.3, "observation pulls the prior toward 0.3 and no further");
  check::require(up.mode > mid.mode && mid.mode > down.mode && down.mode > k_prior_p1, "mode is monotone in the observed power");
  check::require(mid.eta > 0.0 && mid.eta < 0.5, "observation tightens the posterior");
  const RingStats huge = law_stats(72, 0.5, 40.0, k_area, false), tiny = law_stats(72, 0.5, 1e-4, k_area, false);
  check::require(estimate_nyquist_power(&huge, 0.5, 46, 80, 72, 128, 48, 4).mode == 0.60, "mode is clamped above");
  check::require(estimate_nyquist_power(&tiny, 0.5, 46, 80, 72, 128, 48, 4).mode == 0.05, "mode is clamped below");

  const RingStats quarter = law_stats(72, 0.5, 0.3, 0.25, false);
  const PowerEstimate from_quarter = estimate_nyquist_power(&quarter, 0.5, 36, 64, 72, 128, 48, 4);
  check::require(from_quarter.mode > 0.25 && from_quarter.mode < 0.3,
                 "a 0.25x-area coarse plane recovers P1 instead of underestimating it 4x in area");
  const RingStats wobbly = law_stats(72, 0.5, 0.3, k_area, true);
  require_near(estimate_nyquist_power(&wobbly, 0.5, 46, 80, 72, 128, 48, 4).mu, mid.mu, 1e-9,
               "rings with negative cross power stay in the average (no truncation bias)");
  RingStats all_negative = stats;
  for (double& c : all_negative.cross_re) c = -std::abs(c);
  check::require(estimate_nyquist_power(&all_negative, 0.5, 46, 80, 72, 128, 48, 4).mode == k_prior_p1,
                 "a non-positive average falls back to the prior");
}

GrowthDecision decide(const RingStats* stats, double t_cur, double t_end, int cur_h, int cur_w, int full_h, int full_w) {
  return choose_next_size(stats, t_cur, t_end, 0.01, cur_h, cur_w, full_h, full_w, 48, 4);
}

void test_growth() {
  const GrowthDecision last = decide(nullptr, 0.3, 0.0, 30, 52, 46, 80);
  check::require(last.next_h == 46 && last.next_w == 80 && last.grow, "t_end<=0 goes to full");
  check::require(!decide(nullptr, 0.3, 0.0, 46, 80, 46, 80).grow, "already full does not grow");
  const GrowthDecision early = decide(nullptr, 0.9730, 0.9231, 30, 52, 46, 80);
  check::require(!early.grow && early.next_h == 30 && early.next_w == 52, "a high t_end keeps the current size");
  require_near(early.floor_val, noise_floor(0.9231, 0.01), 1e-15, "the decision carries the floor");
  const GrowthDecision late = decide(nullptr, 0.9231, 0.8, 30, 52, 46, 80);
  check::require(late.grow && late.next_h == 46 && late.next_w == 80, "floor under the prior power jumps to full");
  const GrowthDecision mid = decide(nullptr, 0.9, 0.86, 30, 52, 72, 128);
  check::require(mid.grow && mid.next_h > 30 && mid.next_h < 72, "an intermediate floor picks an intermediate size");
  const GrowthDecision thrash = decide(nullptr, 0.9, 0.9, 30, 52, 46, 80);
  check::require(!thrash.grow, "a +2 pixel step is not worth a resize");
  const RingStats strong = law_stats(46, 0.5, 0.6, 1560.0 / 3680.0, false), weak = law_stats(46, 0.5, 0.05, 1560.0 / 3680.0, false);
  const GrowthDecision grows = decide(&strong, 0.5, 0.7, 30, 52, 46, 80), stays = decide(&weak, 0.5, 0.7, 30, 52, 46, 80);
  check::require(grows.grow && grows.nyquist_power > stays.nyquist_power, "a high-power scene grows earlier than a low-power scene");
}

model::Request online_request(Sampler sampler, std::vector<float> sigmas, int full_h, int full_w, int frames) {
  model::Request request = valid_request();
  request.spectral = Config{.mode = Mode::online};
  request.sampler = sampler;
  request.sigmas = std::move(sigmas);
  request.video_h = full_h, request.video_w = full_w, request.video_t = frames;
  return request;
}

std::vector<std::pair<int, int>> trajectory(const model::Request& request) {
  const RunPlan plan = make_run_plan(request);
  std::vector<std::pair<int, int>> sizes{initial_size(plan)};
  for (int step = 0; step + 1 < plan.steps; ++step)
    sizes.push_back(next_size(plan, step, plan.sigmas[std::size_t(step)], sizes.back().first, sizes.back().second, nullptr));
  return sizes;
}

void test_trajectories() {
  const std::vector<float> lcm6 = {1.0f, 0.9730f, 0.9231f, 0.8000f, 0.5714f, 0.3333f, 0.0f};
  const std::vector<float> pi4 = {1.0f, 0.9545f, 0.8750f, 0.7000f, 0.0f};
  for (const auto [full_h, full_w] : {std::pair{46, 80}, std::pair{54, 70}, std::pair{72, 128}, std::pair{222, 296}}) {
    const std::string tag = std::to_string(full_h) + "x" + std::to_string(full_w);
    const auto start = size_for_side(int(std::lround(0.65 * std::min(full_h, full_w))), full_h, full_w);
    const auto lcm = trajectory(online_request(Sampler::lcm, lcm6, full_h, full_w, 4));
    check::require(lcm.size() == 6 && lcm[0] == start && lcm[1] == start && lcm[2] == std::pair(full_h, full_w),
                   tag + ": 6-step lcm starts at 0.65 and jumps once to full after step 1");
    check::require(lcm[3] == lcm[2] && lcm[4] == lcm[2] && lcm[5] == lcm[2], tag + ": 6-step lcm stays full");
    const auto pi = trajectory(online_request(Sampler::piflow, pi4, full_h, full_w, 4));
    check::require(pi.size() == 4 && pi[0] == start && pi[1] == start && pi[2] == std::pair(full_h, full_w) && pi[3] == pi[2],
                   tag + ": 4-step piflow holds 0.65 then jumps once to full");
  }
  check::require(trajectory(online_request(Sampler::euler, {1.f, 0.9f, 0.5f, 0.f}, 222, 296, 1)).front() == size_for_side(144, 222, 296),
                 "the default still starts at 0.65, not 0.25");
  model::Request tiny = online_request(Sampler::lcm, {1.f, 0.f}, 46, 80, 4);
  check::require(trajectory(tiny).front() == std::pair(46, 80), "a single step runs at full size");

  std::vector<float> ramp(31);
  for (std::size_t i = 0; i < ramp.size(); ++i) ramp[i] = 1.f - float(i) / 30.f;
  for (const auto [full_h, full_w, frames, min_scale] : {std::tuple{222, 296, 1, 0.25f}, std::tuple{222, 296, 1, 0.f}, std::tuple{72, 128, 4, 0.f},
                                                         std::tuple{46, 80, 4, 0.4f}}) {
    model::Request request = online_request(Sampler::euler, ramp, full_h, full_w, frames);
    request.spectral.min_scale = min_scale;
    const auto sizes = trajectory(request);
    std::vector<std::pair<int, int>> distinct;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      if (i > 0) check::require(sizes[i].first >= sizes[i - 1].first && sizes[i].second >= sizes[i - 1].second, "ramp never shrinks");
      if (distinct.empty() || distinct.back() != sizes[i]) distinct.push_back(sizes[i]);
    }
    check::require(distinct.size() >= 3 && distinct.back() == std::pair(full_h, full_w),
                   "a 30-step euler run ramps through intermediate sizes to full: " + std::to_string(full_h) + "x" + std::to_string(full_w));
  }
}

void test_schedule() {
  const auto sized = parse_schedule("30x54@0, 38x68@1 ,46x80@2", 64, 112, 4);
  check::require(sized.size() == 3 && sized[0].h == 30 && sized[0].w == 54 && sized[2].step == 2 && sized[2].w == 80, "HxW@step");
  const auto scaled = parse_schedule("0.5@0,1.0@2", 64, 112, 4);
  check::require(scaled.size() == 2 && scaled[0].h == 32 && scaled[0].w == 56 && scaled[1].h == 64 && scaled[1].w == 112, "scale@step");
  const auto unordered = parse_schedule("46x80@2,30x54@0", 64, 112, 4);
  check::require(unordered[0].step == 0 && unordered[1].step == 2, "stages sorted by step");
  require_throw([] { parse_schedule("31x54@0", 64, 112, 4); }, "even", "odd height");
  require_throw([] { parse_schedule("30x55@0", 64, 112, 4); }, "even", "odd width");
  require_throw([] { parse_schedule("46x80@0,30x54@1", 64, 112, 4); }, "shrink", "decreasing size");
  require_throw([] { parse_schedule("66x54@0", 64, 112, 4); }, "exceeds", "height over full");
  require_throw([] { parse_schedule("30x54@4", 64, 112, 4); }, "start at step 0", "first stage must be step 0");
  require_throw([] { parse_schedule("30x54@0,40x60@4", 64, 112, 4); }, "out of range", "step past the last");
  require_throw([] { parse_schedule("0.65@0,", 64, 112, 4); }, "empty", "trailing comma");
  require_throw([] { parse_schedule(",0.65@0", 64, 112, 4); }, "empty", "leading comma");
  require_throw([] { parse_schedule("0.65@0,,1.0@2", 64, 112, 4); }, "empty", "double comma");
  require_throw([] { parse_schedule("0.65@4294967296", 64, 112, 4); }, "whole number", "step overflow");
  require_throw([] { parse_schedule("4294967296x64@0", 64, 112, 4); }, "whole number", "dimension overflow");
  require_throw([] { parse_schedule("1.0@0,0.5@2", 64, 112, 4); }, "shrink", "decreasing scale");
  validate_schedule_syntax("0.65@0,1.0@2");
  validate_schedule_syntax("30x52@0, 46x80@2");
  for (const char* bad : {"garbage", "0.65@0,", "0.5@1", "0.5@0,0.5@0", "0.5@0,0.4@1", "31x54@0", "0.5@x"})
    require_throw([bad] { validate_schedule_syntax(bad); }, "", std::string("validate_schedule_syntax rejects ") + bad);
  require_throw([] { parse_schedule("30x54@-1", 64, 112, 4); }, "step", "negative step");
  require_throw([] { parse_schedule("30x54@1,32x56@1", 64, 112, 4); }, "duplicate", "duplicate step");
  require_throw([] { parse_schedule("30x54", 64, 112, 4); }, "@", "missing step");
  require_throw([] { parse_schedule("", 64, 112, 4); }, "empty", "empty spec");
  require_throw([] { parse_schedule("1.5@0", 64, 112, 4); }, "scale", "scale over one");
  require_throw([] { parse_schedule("abcx54@0", 64, 112, 4); }, "whole number", "garbage number");
}

void test_size_for_side() {
  check::require(size_for_side(32, 64, 112) == std::pair(32, 56), "aspect preserved");
  check::require(size_for_side(33, 64, 112) == std::pair(34, 60), "rounded to even");
  check::require(size_for_side(500, 64, 112) == std::pair(64, 112), "clamped to full");
  check::require(size_for_side(32, 112, 64) == std::pair(56, 32), "portrait");
  check::require(size_for_side(0, 64, 112) == std::pair(2, 4), "clamped to the step multiple");
}

void require_rejected(const std::string& part, const std::string& what, auto&& mutate) {
  model::Request request = valid_request();
  mutate(request);
  require_throw([&] { check_request(request); }, part, what);
}

void test_lcm_upsample() {
  const int slices = 2, h0 = 12, w0 = 20, h1 = 24, w1 = 40, full_h = 24, full_w = 40;
  const std::vector<float> ones(std::size_t(slices) * h0 * w0, 1.f), eps(std::size_t(slices) * full_h * full_w, 3.f);
  std::vector<float> up(std::size_t(slices) * h1 * w1);
  oracle::expand_and_align(ones.data(), eps.data(), up.data(), slices, full_h, full_w, h0, w0, h1, w1, 0.f);
  for (const float v : up) require_near(v, 1.0, 1e-5, "a constant field keeps its amplitude through the t=0 upsample");
  std::mt19937_64 rng(7);
  const std::vector<float> x = gaussian(rng, ones.size());
  std::vector<float> freq(x.size()), padded(up.size(), 0.f), want(up.size());
  oracle::dct2d_ortho(x.data(), freq.data(), slices, h0, w0);
  const double ratio = effective_ratio(h0, w0, h1, w1);
  for (int s = 0; s < slices; ++s)
    for (int y = 0; y < h0; ++y)
      for (int xx = 0; xx < w0; ++xx)
        padded[(std::size_t(s) * h1 + y) * w1 + xx] = float(ratio * freq[(std::size_t(s) * h0 + y) * w0 + xx]);
  oracle::idct2d_ortho(padded.data(), want.data(), slices, h1, w1);
  oracle::expand_and_align(x.data(), eps.data(), up.data(), slices, full_h, full_w, h0, w0, h1, w1, 0.f);
  for (std::size_t i = 0; i < up.size(); ++i) require_near(up[i], want[i], 1e-5, "t=0 expand is the exact zero-padded DCT upsample");
}

void test_request_guards() {
  check_request(valid_request());
  model::Request large = valid_request();
  large.video_h = 222;
  large.video_w = 296;
  large.spectral.schedule_spec = "100x134@0,222x296@2";
  check_request(large);
  model::Request off = valid_request();
  off.spectral.mode = Mode::off;
  off.sampler = model::Sampler::res_2s;
  off.stop_after_step = 2;
  check_request(off);
  check::require(!footprint(off).active() && footprint(valid_request()).active(), "footprint is active only when spectral is on");

  for (const model::Sampler ok : {model::Sampler::lcm, model::Sampler::euler, model::Sampler::piflow, model::Sampler::res_multistep,
                                  model::Sampler::dpmpp_2m}) {
    model::Request accepted = valid_request();
    accepted.sampler = ok;
    check_request(accepted);
  }
  for (const model::Sampler bad : {model::Sampler::res_2s, model::Sampler::euler_ancestral, model::Sampler::er_sde,
                                   model::Sampler::dpmpp_2m_sde, model::Sampler::dpmpp_3m_sde})
    require_rejected("single-stage sampler", "unsupported sampler", [bad](model::Request& r) { r.sampler = bad; });
  require_rejected("--stop-after-step", "early stop", [](model::Request& r) { r.stop_after_step = 2; });
  require_rejected("mask", "video mask", [](model::Request& r) { r.mask_video = {0.f}; });
  require_rejected("diff-diffusion", "diff-diffusion", [](model::Request& r) { r.diff_diffusion = true; });
  require_rejected("windowed", "windowed", [](model::Request& r) { r.extra_layouts.resize(1); });
  require_rejected("keyframe-until", "keyframe-until", [](model::Request& r) { r.layout_no_kf.rows = 8; });
  require_rejected("pure-noise", "partial-noise start", [](model::Request& r) { r.sigmas.front() = 0.6f; });
  require_rejected("denoise step", "single sigma", [](model::Request& r) { r.sigmas = {1.f}; });
  require_rejected("even", "odd latent", [](model::Request& r) { r.video_h = 63; });
  require_rejected("at most", "latent over the kernel limit", [](model::Request& r) { r.video_w = 514; });
  require_rejected("--guidance", "guidance stage", [](model::Request& r) { r.guidance.mode = tela::model::CfgMode::apg; });
  require_rejected("--guidance", "slg", [](model::Request& r) { r.guidance.slg_scale = 3.f, r.guidance.slg_block_mask = 1; });
  require_rejected("out of range", "fixed step past the last step", [](model::Request& r) { r.spectral.schedule_spec = "30x54@0,64x112@4"; });
  require_rejected("exceeds", "fixed size over the latent", [](model::Request& r) { r.spectral.schedule_spec = "30x54@0,66x112@2"; });
  require_rejected("start at step 0", "fixed schedule opening late", [](model::Request& r) { r.spectral.schedule_spec = "30x54@1,64x112@2"; });
  require_rejected("--controlnet", "controlnet", [](model::Request& r) { r.control_latent = {0.f}; });
  require_rejected("at most", "no frames", [](model::Request& r) { r.video_t = 0; });
}

void test_check_shape() {
  const Config fixed{.mode = Mode::fixed, .schedule_spec = "30x52@0,46x80@2"};
  check_shape(fixed, 4, 46, 80, 4);
  check_shape(Config{.mode = Mode::online}, 1, 222, 296, 28);
  require_throw([&] { check_shape(fixed, 4, 45, 80, 4); }, "even", "odd latent height");
  require_throw([&] { check_shape(fixed, 4, 46, 514, 4); }, "at most", "latent over the kernel limit");
  for (const int bad : {0, -2}) {
    require_throw([&] { check_shape(fixed, 4, bad, 80, 4); }, "even", "non-positive latent height " + std::to_string(bad));
    require_throw([&] { check_shape(fixed, 4, 46, bad, 4); }, "even", "non-positive latent width " + std::to_string(bad));
  }
  require_throw([&] { check_shape(fixed, 0, 46, 80, 4); }, "at most", "no frames");
  require_throw([&] { check_shape(fixed, 4, 46, 80, 2); }, "out of range", "schedule step past the steps");
  require_throw([&] { check_shape(fixed, 4, 40, 80, 4); }, "exceeds", "schedule size over the latent");
}

void test_audio_head_indices() {
  using tela::layout::Kind;
  const std::vector<tela::layout::Segment> segments = {{0, 4, Kind::text, 0, 0, 0}, {4, 8, Kind::audio, 0, 0, 0},
                                                       {8, 16, Kind::video, 2, 2, 2}};
  std::vector<double> positions;
  for (int r = 0; r < 16; ++r) positions.insert(positions.end(), {double(r), 0.0, 0.0});
  const std::vector<std::uint8_t> tags(4, 1);
  const tela::layout::Layout layout = tela::layout::regroup(segments, positions, tags);
  model::Request request;
  request.audio_t = 2, request.video_t = 2, request.video_h = 4, request.video_w = 4;
  request.shift_video = 12.f, request.shift_audio = 3.f;
  request.mask_audio.assign(std::size_t(tela::model::audio_in) * tela::model::audio_streams * request.audio_t, 1.f);
  for (std::size_t c = 0; c < std::size_t(tela::model::audio_in) * tela::model::audio_streams; ++c) request.mask_audio[c * 2] = 0.f;
  const model::StepView view{&layout, 4, 4, {0.4f, 0.8f, 0.3f, 0.7f}};
  const model::StepView same{&layout, 4, 4, {0.4f, 0.4f, 0.3f, 0.3f}};
  const model::Modulation mod = model::assign_modulation(request, view);
  const model::Modulation aligned = model::assign_modulation(request, same);
  check::require(view.sigmas.video != view.sigmas.audio, "setup: video and audio sit on different sigmas");
  check::require(mod.audio_head_t.size() == std::size_t(tela::model::audio_streams) * request.audio_t,
                 "a non-uniform audio mask yields one head timestep per stream frame");
  for (const std::int32_t row : mod.audio_head_t)
    check::require(row >= 0 && row < int(mod.timesteps.size()), "audio_head_t indexes stay inside mod.timesteps");
  check::require(mod.audio_head_t[1] != aligned.audio_head_t[1],
                 "different video and audio sigmas reorder mod.timesteps, so the free-frame head index moves");
  check::require(mod.audio_head_t[0] != mod.audio_head_t[1] && mod.audio_head_t[0] == mod.audio_head_t[2],
                 "the pinned frame and the free frame get different timesteps, identically in each stream");
  check::require(mod.audio_t >= 0 && mod.audio_t < int(mod.timesteps.size()), "audio_t stays inside mod.timesteps");
}

void test_stage_attention() {
  model::Request on = valid_request();
  tela::plan::Settings spark;
  spark.variant = tela::plan::Variant::spark;
  check::require(stage_attention(on, spark).variant == tela::plan::Variant::dense,
                 "a workspace without Spark scratch stays dense across spectral stages");
  on.spectral.mode = Mode::off;
  check::require(stage_attention(on, spark).variant == tela::plan::Variant::spark, "spectral off leaves the attention plan alone");
  tela::plan::Settings dense;
  dense.variant = tela::plan::Variant::dense;
  const auto in_spark_range = [](model::Request& r, bool is_uncond) {
    tela::plan::Layout& plan = is_uncond ? r.layout_uncond.plan : r.layout.plan;
    plan.rows = 1 << 15;
    plan.segments = {{0, 1 << 15, true}};
  };
  model::Request cfg = valid_request();
  in_spark_range(cfg, false);
  check::require(stage_attention(cfg, spark).variant == tela::plan::Variant::spark, "a Spark-sized layout keeps Spark");
  cfg.cfg_scale = 2.f;
  cfg.text_uncond.resize(1);
  cfg.layout_uncond.rows = 1;
  check::require(cfg.has_cfg() && stage_attention(cfg, spark).variant == tela::plan::Variant::dense,
                 "a dense-only uncond layout forces dense even when the cond layout fits Spark");
  in_spark_range(cfg, true);
  check::require(stage_attention(cfg, spark).variant == tela::plan::Variant::spark, "Spark stays when cond and uncond both fit");
  check::require(stage_attention(valid_request(), dense).variant == tela::plan::Variant::dense, "dense stays dense");
}

void test_fixed_plan() {
  model::Request request = valid_request();
  request.spectral.mode = Mode::fixed;
  request.spectral.schedule_spec = "30x54@1,64x112@2";
  require_throw([&] { make_run_plan(request); }, "step 0", "fixed schedule must open at step 0");
  const RunPlan plan = [] {
    model::Request ok = valid_request();
    return make_run_plan(ok);
  }();
  check::require(initial_size(plan) == std::pair(30, 54), "the fixed plan opens at its first stage");
  check::require(next_size(plan, 0, 1.f, 30, 54, nullptr) == std::pair(30, 54), "no growth before the next stage");
  check::require(next_size(plan, 2, 0.5f, 30, 54, nullptr) == std::pair(64, 112), "the last two steps run at full size");
}

}

int main() {
  return check::run("spectral_trace", [] {
    test_noise_floor();
    test_kappa();
    test_size_for_side();
    test_dct();
    test_expand_pure_noise();
    test_expand_signal();
    test_ring_stats();
    test_nyquist_power();
    test_growth();
    test_trajectories();
    test_schedule();
    test_lcm_upsample();
    test_request_guards();
    test_check_shape();
    test_audio_head_indices();
    test_stage_attention();
    test_fixed_plan();
  });
}
