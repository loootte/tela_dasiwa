#include "models/h3/pack.h"

#include "engine/inpaint.h"
#include "models/h3/layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::engine {
namespace {

using layout::Kind;
using layout::Segment;
using model::audio_in;
using model::audio_streams;
using model::latent_channels;
using model::latent_pixels;
using model::patch;

constexpr std::array<int, 5> k_frames_per_token = {1, 4, 4, 4, 4};
constexpr double k_frame_rescale = 5.0 / 3.0;
constexpr std::size_t k_row_floats = std::size_t(latent_channels) * patch * patch;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

using Words = std::array<std::uint32_t, 4>;

Words philox(std::uint64_t index, std::uint32_t stream, std::uint64_t seed) {
  Words c = {std::uint32_t(index), std::uint32_t(index >> 32), stream, 0};
  std::uint32_t k0 = std::uint32_t(seed), k1 = std::uint32_t(seed >> 32);
  for (int round = 0; round < 10; ++round) {
    const std::uint64_t p0 = std::uint64_t(0xD2511F53u) * c[0], p1 = std::uint64_t(0xCD9E8D57u) * c[2];
    c = {std::uint32_t(p1 >> 32) ^ c[1] ^ k0, std::uint32_t(p1), std::uint32_t(p0 >> 32) ^ c[3] ^ k1, std::uint32_t(p0)};
    k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
  }
  return c;
}

void box_muller(std::uint32_t radius_word, std::uint32_t angle_word, float* out) {
  const float u = (float(radius_word >> 9) + 0.5f) * 0x1p-23f;
  const float angle = float(angle_word >> 8) * 0x1p-24f * 2.f * std::numbers::pi_v<float>;
  const float radius = std::sqrt(-2.f * std::log(u));
  out[0] = radius * std::cos(angle), out[1] = radius * std::sin(angle);
}

enum Stream : std::uint32_t { noise_video_stream, noise_audio_stream, cond_video_stream, cond_audio_stream, step_noise_stream };

std::vector<float> normal(std::size_t count, std::uint64_t seed, std::uint32_t stream) {
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; i += 4) {
    const Words w = philox(i / 4, stream, seed);
    float z[4];
    box_muller(w[0], w[1], z), box_muller(w[2], w[3], z + 2);
    for (std::size_t j = 0; j < 4 && i + j < count; ++j) out[i + j] = z[j];
  }
  return out;
}

struct Frame {
  int rows = 0, cols = 0;
  std::vector<double> row_at, col_at;
};

Frame frame_of(int h, int w) {
  if (h % patch || w % patch || std::min(h, w) <= 0)
    fail("pack: a latent of " + std::to_string(h) + "x" + std::to_string(w) + " does not split into 2x2 patches");
  return {h / patch, w / patch, layout::spatial_axis(h, h, w), layout::spatial_axis(w, h, w)};
}

double frame_span(int k) { return k_frame_rescale * k_frames_per_token[k % 5]; }

double time_span(int frames) {
  double sum = 0;
  for (int k = 0; k < frames; ++k) sum += frame_span(k);
  return sum;
}

int pixel_frame_start(int latent_t) {
  int sum = 0;
  for (int k = 0; k < latent_t; ++k) sum += k_frames_per_token[k % 5];
  return sum;
}

int keyframe_pixel_frames(int kf_t) {
  if (kf_t == 1) return 1;
  if (kf_t < 2 || (kf_t - 2) % 5 != 0)
    fail("pack: keyframe temporal length " + std::to_string(kf_t) + " must be 1 or 5k + 2");
  return pixel_frame_start(kf_t);
}

int count_kept(std::span<const std::uint8_t> keep) {
  return int(std::count_if(keep.begin(), keep.end(), [](std::uint8_t v) { return v != 0; }));
}

int presented_rows(const Prompt& p) { return p.keep.empty() ? int(p.tags.size()) : int(p.keep.size()); }

void append_text_positions(std::vector<double>& positions, const Prompt& p) {
  if (!p.keep.empty() && (count_kept(p.keep) != int(p.tags.size()) || !p.keep.back()))
    fail("pack: the prompt keep mask must keep one row per tag and its last row");
  const int rows = presented_rows(p);
  for (int i = 0; i < rows; ++i)
    if (p.keep.empty() || p.keep[i]) positions.insert(positions.end(), {double(i), 0., 0.});
}

struct Sequence {
  std::vector<Segment> segments;
  std::vector<double> positions;
  int rows = 0;

  void add(Kind kind, int n, int t, int h, int w, bool sparse = false) {
    segments.push_back({rows, rows + n, kind, t, h, w, sparse});
    rows += n;
  }
  void text(const Prompt& p) {
    add(Kind::text, int(p.tags.size()), 0, 0, 0);
    append_text_positions(positions, p);
  }
  void emit_video_positions(int t, const Frame& f, double cursor, std::span<const std::uint8_t> keep) {
    double span_sum = 0;
    std::size_t idx = 0;
    for (int k = 0; k < t; ++k) {
      for (int i = 0; i < f.rows; ++i)
        for (int j = 0; j < f.cols; ++j, ++idx)
          if (keep.empty() || keep[idx]) positions.insert(positions.end(), {cursor + span_sum, f.row_at[i], f.col_at[j]});
      span_sum += frame_span(k);
    }
  }
  void video(Kind kind, int t, const Frame& f, double cursor) {
    add(kind, t * f.rows * f.cols, t, f.rows, f.cols);
    emit_video_positions(t, f, cursor, {});
  }

  void video_sparse(Kind kind, int t, const Frame& f, double cursor, std::span<const std::uint8_t> keep, bool reusable_tail = false) {
    if (keep.empty()) return video(kind, t, f, cursor);
    if (keep.size() != std::size_t(t) * f.rows * f.cols) fail("pack: sparse keep mask size mismatch");
    const int kept = count_kept(keep);
    if (kept <= 0) fail("pack: sparse keep mask keeps 0 tokens");

    add(kind, kept, reusable_tail ? 1 : t, reusable_tail ? t * f.rows : f.rows, f.cols, true);
    emit_video_positions(t, f, cursor, keep);
  }
  void audio(Kind kind, int steps, double cursor, double w_low, double w_high) {
    add(kind, audio_streams * steps, 0, 0, 0);
    for (const double w : {w_low, w_high})
      for (int k = 0; k < steps; ++k) positions.insert(positions.end(), {cursor + double(k), 0., w});
  }
};

std::vector<float> patchify(const std::vector<float>& latent, int t, int h, int w) {
  const int rows_h = h / patch, rows_w = w / patch, width = latent_channels * patch * patch;
  std::vector<float> rows(std::size_t(t) * rows_h * rows_w * width);
  for (int c = 0; c < latent_channels; ++c)
    for (int k = 0; k < t; ++k)
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
          rows[((std::size_t(k) * rows_h + y / patch) * rows_w + x / patch) * width + c * patch * patch + (y % patch) * patch + x % patch] =
              latent[((std::size_t(c) * t + k) * h + y) * w + x];
  return rows;
}

std::vector<float> audio_rows(const std::vector<float>& latent, int steps) {
  std::vector<float> rows(std::size_t(audio_streams) * steps * audio_in);
  for (int c = 0; c < audio_in; ++c)
    for (int s = 0; s < audio_streams; ++s)
      for (int k = 0; k < steps; ++k) rows[(std::size_t(s) * steps + k) * audio_in + c] = latent[(std::size_t(c) * audio_streams + s) * steps + k];
  return rows;
}

void augment(std::span<float> rows, float aug, std::uint64_t seed, std::uint32_t stream) {
  if (aug >= 1.f) return;
  const std::vector<float> noise = normal(rows.size(), seed, stream);
  const float keep = aug, add = float(1.0 - double(aug));
  for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = keep * rows[i] + add * noise[i];
}

void append_filtered(std::vector<float>& dst, std::span<const float> rows, std::span<const std::uint8_t> keep) {
  if (keep.empty()) {
    dst.insert(dst.end(), rows.begin(), rows.end());
    return;
  }
  for (std::size_t i = 0; i < keep.size(); ++i)
    if (keep[i]) dst.insert(dst.end(), rows.begin() + i * k_row_floats, rows.begin() + (i + 1) * k_row_floats);
}

std::vector<float> noise_scaling(float sigma, const std::vector<float>& noise, const std::vector<float>& clean) {
  std::vector<float> x(noise.size());
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = sigma * noise[i] + (1.f - sigma) * clean[i];
  return x;
}

std::span<const Sheet> encoded_sheets(const Encoded& e) {
  if (!e.sheets.empty()) return std::span<const Sheet>(e.sheets);
  if (e.sheet.latent.empty() && e.sheet.h == 0 && e.sheet.w == 0) return {};
  return std::span(&e.sheet, 1);
}

void set_cfg_fields(model::Request& r, const Encoded& e, float cfg_scale) {
  if (cfg_scale > 1.0f && !e.prompt_neg.states.empty()) {
    r.text_uncond = e.prompt_neg.states;
    r.layout_uncond = build_uncond_layout(r.layout, e.prompt_neg);
    if (r.layout_no_kf.rows > 0) r.layout_uncond_no_kf = build_uncond_layout(r.layout_no_kf, e.prompt_neg);
    r.cfg_scale = cfg_scale;
  }
}

void check_knots(const std::vector<float>& knots, std::string_view who) {
  if (knots.size() < 2) fail(std::string(who) + ": knots needs at least 2 sigmas");
  for (std::size_t i = 1; i < knots.size(); ++i)
    if (!(knots[i] < knots[i - 1])) fail(std::string(who) + ": knots must decrease");
}

struct PcrgGuideMasks {
  bool active = false;
  std::vector<std::uint8_t> keep_only, cache_only;
  int keep_n = 0, cache_n = 0;
};

PcrgGuideMasks split_pcrg_guide(const Guide& guide, const Frame& frame) {
  PcrgGuideMasks out;
  if (guide.cache.empty()) return out;
  out.active = true;
  const std::size_t total = std::size_t(guide.t) * frame.rows * frame.cols;
  if (guide.cache.size() != total || (!guide.keep.empty() && guide.keep.size() != total))
    fail("pack: PCRG cache/keep mask size mismatch");
  out.keep_only.assign(total, 0);
  out.cache_only.assign(total, 0);
  for (std::size_t i = 0; i < total; ++i) {
    if (!guide.keep.empty() && !guide.keep[i]) continue;
    if (guide.cache[i]) out.cache_only[i] = 1, ++out.cache_n;
    else out.keep_only[i] = 1, ++out.keep_n;
  }
  return out;
}

void check_pieces(const Encoded& e, const Geometry& g, AudioMode audio_mode) {
  const auto refuse = [](const std::string& what) { fail("pack: " + what); };
  const std::size_t text_rows = e.prompt.tags.size();
  if (!text_rows || e.prompt.states.size() != text_rows * model::text_dim)
    refuse("the prompt needs one 5120-wide state and one tag per text row");
  const auto grid = [&](const std::string& name, int got_t, int got_h, int got_w, std::size_t floats, int want_t, int want_h, int want_w) {
    if (got_t != want_t || got_h != want_h || got_w != want_w || floats != std::size_t(latent_channels) * got_t * got_h * got_w)
      refuse(name + " is " + std::to_string(got_t) + "x" + std::to_string(got_h) + "x" + std::to_string(got_w) + " latents with " +
             std::to_string(floats) + " values, the inputs need " + std::to_string(want_t) + "x" + std::to_string(want_h) + "x" + std::to_string(want_w));
  };
  const std::span<const Sheet> sheets = encoded_sheets(e);
  if (sheets.size() != g.sheets.size())
    refuse("got " + std::to_string(sheets.size()) + " encoded sheets, the inputs need " + std::to_string(g.sheets.size()));
  for (std::size_t i = 0; i < sheets.size(); ++i) {
    const std::string label = sheets.size() == 1 ? "the sheet" : "sheet " + std::to_string(i + 1);
    if (g.sheets[i].is_prompt_only) {
      if (!sheets[i].latent.empty()) refuse(label + " is :prompt but carries VAE latents");
      continue;
    }
    grid(label, 1, sheets[i].h, sheets[i].w, sheets[i].latent.size(), 1, g.sheets[i].height / latent_pixels, g.sheets[i].width / latent_pixels);
  }
  if (e.guides.size() != g.guides.size())
    refuse("got " + std::to_string(e.guides.size()) + " encoded guides, the inputs need " + std::to_string(g.guides.size()));
  for (std::size_t i = 0; i < e.guides.size(); ++i) {
    const std::string label = e.guides.size() == 1 ? "the guide" : "guide " + std::to_string(i + 1);
    if (g.guides[i].is_prompt_only) {
      if (!e.guides[i].latent.empty()) refuse(label + " is :prompt but carries VAE latents");
      continue;
    }
    grid(label, e.guides[i].t, e.guides[i].h, e.guides[i].w, e.guides[i].latent.size(),
         latent_frames(g.guides[i].frames), g.guides[i].height / latent_pixels, g.guides[i].width / latent_pixels);
  }
  if (!e.canvas.empty()) {
    grid("the canvas", e.canvas.t, e.canvas.h, e.canvas.w, e.canvas.latent.size(), g.video_t,
         g.height / latent_pixels, g.width / latent_pixels);
    if (!e.canvas.mask.empty() && e.canvas.mask.size() != e.canvas.latent.size())
      refuse("the canvas mask size does not match the canvas latent");
    if (!e.canvas.audio_latent.empty() &&
        (g.audio_t <= 0 || e.canvas.audio_t != g.audio_t ||
         e.canvas.audio_latent.size() != std::size_t(audio_in) * audio_streams * g.audio_t))
      refuse("the canvas audio latent shape does not match audio_t " + std::to_string(g.audio_t));
  }
  const auto latent_size = [](int steps) { return std::size_t(audio_in) * audio_streams * steps; };
  std::vector<std::pair<int, int>> mask_spans;
  for (std::size_t i = 0; i < e.keyframes.size(); ++i) {
    const Keyframe& kf = e.keyframes[i];
    if (kf.t <= 0) refuse("keyframe " + std::to_string(i + 1) + " has non-positive temporal length");
    const int kf_frames = keyframe_pixel_frames(kf.t);
    const int resolved = kf.frame_index >= 0 ? kf.frame_index : (g.frames + kf.frame_index);
    if (resolved < 0 || resolved + kf_frames > g.frames)
      refuse("keyframe " + std::to_string(i + 1) + " frame_index " + std::to_string(kf.frame_index) +
             " is outside the video's " + std::to_string(g.frames) + " frames");
    grid("keyframe " + std::to_string(i + 1), kf.t, kf.h, kf.w, kf.latent.size(), kf.t,
         g.height / latent_pixels, g.width / latent_pixels);
    if (kf.audio_t < 0 || (kf.audio_t == 0 && !kf.audio_latent.empty()) ||
        (kf.audio_t > 0 && kf.audio_latent.size() != latent_size(kf.audio_t)))
      refuse("keyframe " + std::to_string(i + 1) + " audio latent shape does not match audio_t " +
             std::to_string(kf.audio_t));
    if (kf.is_mask_bridge) {
      for (const auto& [s0, s1] : mask_spans)
        if (resolved < s1 && resolved + kf_frames > s0)
          refuse("extend clip " + std::to_string(i + 1) + " overlaps an earlier --extend span");
      mask_spans.emplace_back(resolved, resolved + kf_frames);
    }
  }
  const AudioMode eff_audio = (g.audio_t <= 0) ? AudioMode::none : audio_mode;
  if (eff_audio == AudioMode::forced && g.standalone_audios.size() > 1)
    refuse("forced audio takes a single soundtrack, got " + std::to_string(g.standalone_audios.size()) +
           " audio refs; pass --audio generate for multiple voice refs");
  if (eff_audio == AudioMode::forced && g.forced_audio().reference_t <= 0 && !g.is_remake) {
    if (g.guides.size() > 1)
      refuse("forced audio with multiple guide videos requires an explicit standalone audio file (--audio <path> or --ref <audio>)");
    refuse("the render needs the clip's sound (forced audio); pass --audio generate or --audio none for silent inputs");
  }
  if (eff_audio != AudioMode::none && !g.is_remake) {
    auto check_ref = [&](std::span<const AudioTrack> tracks, std::size_t i, int want_rt, const std::string& label) {
      if (want_rt <= 0) return;
      const int got_rt = i < tracks.size() ? tracks[i].steps : 0;
      if (got_rt != want_rt || tracks[i].latent.size() != latent_size(want_rt))
        refuse(label + " has " + std::to_string(got_rt) + " audio steps, the inputs need " + std::to_string(want_rt));
    };
    for (std::size_t i = 0; i < g.guides.size(); ++i)
      if (!g.guides[i].is_prompt_only)
        check_ref(e.sound.guide_refs, i, g.guides[i].audio.reference_t,
                  g.guides.size() == 1 ? "the sound's reference" : "guide " + std::to_string(i + 1) + " reference sound");
    for (std::size_t i = 0; i < g.standalone_audios.size(); ++i)
      check_ref(e.sound.standalone_refs, i, g.standalone_audios[i].reference_t,
                g.standalone_audios.size() == 1 ? "the sound's reference" : "audio ref " + std::to_string(i + 1));
  }
  if (eff_audio == AudioMode::locked_latent &&
      (e.canvas.audio_t != g.audio_t || e.canvas.audio_latent.size() != latent_size(g.audio_t)))
    refuse("locked_latent audio requires a canvas audio latent matching audio_t " + std::to_string(g.audio_t));
  if (eff_audio == AudioMode::forced &&
      (e.sound.target.steps != g.audio_t || e.sound.target.latent.size() != latent_size(e.sound.target.steps)))
    refuse("the sound's target has " + std::to_string(e.sound.target.steps) + " audio steps, the target needs " + std::to_string(g.audio_t));
  for (std::size_t i = 0; i < e.refmods.size(); ++i) {
    const RefModBlock& rm = e.refmods[i];
    const std::string label = "refmod " + std::to_string(i + 1);
    if (rm.kind == refmod::Kind::audio) {
      if (rm.t < 1 || rm.latent.size() != latent_size(rm.t))
        refuse(label + " audio has " + std::to_string(rm.t) + " steps and " + std::to_string(rm.latent.size()) + " floats");
    } else {
      if (rm.t < 1 || rm.h <= 0 || rm.w <= 0 || rm.h % patch != 0 || rm.w % patch != 0)
        refuse(label + " visual has invalid shape " + std::to_string(rm.t) + "x" + std::to_string(rm.h) + "x" + std::to_string(rm.w));
      if (rm.kind == refmod::Kind::image && rm.t != 1) refuse(label + " image must have t == 1");
      grid(label, rm.t, rm.h, rm.w, rm.latent.size(), rm.t, rm.h, rm.w);
    }
  }
}

struct PackedKeyframe {
  int frame_index = 0;
  int t = 1;
  std::span<const float> rows;
  int audio_t = 0;
  std::span<const float> audio_rows;
  double audio_rel_t = 0.0;
};

struct PackedRefMod {
  refmod::Kind kind = refmod::Kind::image;
  int t = 1, h = 0, w = 0;
  std::span<const float> rows;
};

struct PackedGuide {
  Frame frame;
  int t = 0;
  std::span<const float> rows;
  std::span<const std::uint8_t> keep;
  int ref_audio_t = 0;
  std::span<const float> ref_audio_rows;
  bool pcrg_active = false;
  std::span<const std::uint8_t> pcrg_keep;
  std::span<const std::uint8_t> pcrg_cache;
};

struct PackedSheet {
  int h = 0, w = 0;
  std::span<const float> rows;
  std::span<const std::uint8_t> keep;
};

struct PackedAudio {
  int steps = 0;
  std::span<const float> rows;
};

struct SequenceSlice {
  const Prompt& prompt;
  std::span<const PackedKeyframe> keyframes;
  std::span<const PackedSheet> sheets;
  const Frame& target;
  int video_t = 0;
  int audio_t = 0;
  std::span<const PackedGuide> guides;
  std::span<const PackedAudio> standalone_audios;
  std::span<const PackedRefMod> refmods;
  double rope_shift = 0.0;
  bool is_remake = false;
};

struct PackedSequence {
  layout::Layout layout;
  std::vector<float> cond_video;
  std::vector<float> cond_audio;
};

double refmod_time_span(const PackedRefMod& rm) {
  if (rm.kind == refmod::Kind::image) return 1.0;
  if (rm.kind == refmod::Kind::video) return time_span(rm.t);
  return double(rm.t);
}

PackedSequence build_sequence(const SequenceSlice& s, bool build_cond = true) {
  const int text_rows = presented_rows(s.prompt);
  Sequence seq;
  std::vector<float> cond_video, cond_audio;
  seq.text(s.prompt);

  double sheets_cursor = double(text_rows);
  std::vector<double> guide_cursors;
  guide_cursors.reserve(s.guides.size());
  double sa_cursor = 0.0, refmod_cursor = 0.0;
  if (s.is_remake) {
    const double guide_span = s.guides.empty() ? 0.0 : time_span(s.guides[0].t);
    if (!s.guides.empty()) guide_cursors.push_back(double(text_rows) + s.rope_shift);
    sheets_cursor = double(text_rows) + s.rope_shift + guide_span;
    refmod_cursor = sheets_cursor + double(s.sheets.size());
  } else {
    double cursor = double(text_rows) + double(s.sheets.size()) + s.rope_shift;
    for (const PackedGuide& pg : s.guides) {
      guide_cursors.push_back(cursor);
      cursor += std::max(pg.ref_audio_t > 0 ? double(pg.ref_audio_t) : 0.0, time_span(pg.t));
    }
    sa_cursor = cursor;
    for (const PackedAudio& pa : s.standalone_audios)
      if (pa.steps > 0) cursor += double(pa.steps);
    refmod_cursor = cursor;
  }
  double refmod_span = 0.0;
  for (const PackedRefMod& rm : s.refmods) refmod_span += refmod_time_span(rm);
  const double target_cursor = refmod_cursor + refmod_span;

  for (const PackedKeyframe& kf : s.keyframes) {
    const double cond_t = target_cursor + k_frame_rescale * double(kf.frame_index);
    if (kf.t > 0 && !kf.rows.empty()) {
      seq.video(Kind::cond, kf.t, s.target, cond_t);
      if (build_cond) cond_video.insert(cond_video.end(), kf.rows.begin(), kf.rows.end());
    }
    if (kf.audio_t > 0 && !kf.audio_rows.empty()) {
      seq.audio(Kind::cond_audio, kf.audio_t, target_cursor + kf.audio_rel_t, s.target.col_at.front(),
                s.target.col_at.back());
      if (build_cond) cond_audio.insert(cond_audio.end(), kf.audio_rows.begin(), kf.audio_rows.end());
    }
  }
  if (!s.is_remake) {
    for (std::size_t gi = 0; gi < s.guides.size(); ++gi) {
      const PackedGuide& pg = s.guides[gi];
      if (pg.pcrg_active && count_kept(pg.pcrg_keep) > 0) {
        seq.video_sparse(Kind::cond, pg.t, pg.frame, guide_cursors[gi], pg.pcrg_keep, false);
        if (build_cond) append_filtered(cond_video, pg.rows, pg.pcrg_keep);
      }
    }
  }

  auto emit_sheets = [&] {
    double c = sheets_cursor;
    for (const PackedSheet& sh : s.sheets) {
      seq.video_sparse(Kind::ref_img, 1, frame_of(sh.h, sh.w), c, sh.keep);
      if (build_cond) append_filtered(cond_video, sh.rows, sh.keep);
      c += 1.0;
    }
  };
  auto emit_guide_video = [&](std::size_t gi) {
    const PackedGuide& pg = s.guides[gi];
    const bool pcrg_on = !s.is_remake && pg.pcrg_active;
    const bool has_pcrg_cache = pcrg_on && count_kept(pg.pcrg_cache) > 0;
    if (pcrg_on && !has_pcrg_cache) return;
    const std::span<const std::uint8_t> tail = pcrg_on ? pg.pcrg_cache : pg.keep;
    seq.video_sparse(Kind::ref_img, pg.t, pg.frame, guide_cursors[gi], tail, pcrg_on);
    if (build_cond) append_filtered(cond_video, pg.rows, tail);
  };

  if (s.is_remake) {
    for (std::size_t gi = 0; gi < s.guides.size(); ++gi) emit_guide_video(gi);
    emit_sheets();
  } else {
    emit_sheets();
    for (std::size_t gi = 0; gi < s.guides.size(); ++gi) {
      const PackedGuide& pg = s.guides[gi];
      if (pg.ref_audio_t > 0) {
        seq.audio(Kind::ref_audio, pg.ref_audio_t, guide_cursors[gi], pg.frame.col_at.front(), pg.frame.col_at.back());
        if (build_cond) cond_audio.insert(cond_audio.end(), pg.ref_audio_rows.begin(), pg.ref_audio_rows.end());
      }
      emit_guide_video(gi);
    }
    double sa_c = sa_cursor;
    for (const PackedAudio& pa : s.standalone_audios) {
      if (pa.steps <= 0) continue;
      seq.audio(Kind::ref_audio, pa.steps, sa_c, s.target.col_at.front(), s.target.col_at.back());
      if (build_cond) cond_audio.insert(cond_audio.end(), pa.rows.begin(), pa.rows.end());
      sa_c += double(pa.steps);
    }
  }
  double rm_cursor = refmod_cursor;
  for (const PackedRefMod& rm : s.refmods) {
    if (rm.kind == refmod::Kind::audio) {
      seq.audio(Kind::ref_audio, rm.t, rm_cursor, s.target.col_at.front(), s.target.col_at.back());
      if (build_cond) cond_audio.insert(cond_audio.end(), rm.rows.begin(), rm.rows.end());
    } else {
      seq.video(Kind::ref_img, rm.t, frame_of(rm.h, rm.w), rm_cursor);
      if (build_cond) cond_video.insert(cond_video.end(), rm.rows.begin(), rm.rows.end());
    }
    rm_cursor += refmod_time_span(rm);
  }
  if (s.audio_t > 0) seq.audio(Kind::audio, s.audio_t, target_cursor, s.target.col_at.front(), s.target.col_at.back());
  seq.video(Kind::video, s.video_t, s.target, target_cursor);

  return {layout::regroup(seq.segments, seq.positions, s.prompt.tags), std::move(cond_video), std::move(cond_audio)};
}

std::vector<std::vector<float>> build_refmod_rows(std::span<const RefModBlock> refmods, float visual_aug,
                                                  float audio_aug, std::uint64_t seed) {
  std::vector<std::vector<float>> out;
  out.reserve(refmods.size());
  for (const RefModBlock& rm : refmods) {
    if (rm.kind == refmod::Kind::audio) {
      std::vector<float> rows = audio_rows(rm.latent, rm.t);
      augment(rows, audio_aug, seed, cond_audio_stream);
      out.push_back(std::move(rows));
    } else {
      std::vector<float> rows = patchify(rm.latent, rm.t, rm.h, rm.w);
      augment(rows, visual_aug, seed, cond_video_stream);
      out.push_back(std::move(rows));
    }
  }
  return out;
}

std::vector<PackedRefMod> pack_refmod_views(std::span<const RefModBlock> refmods,
                                            const std::vector<std::vector<float>>& rows) {
  std::vector<PackedRefMod> views;
  views.reserve(refmods.size());
  for (std::size_t i = 0; i < refmods.size(); ++i)
    views.push_back({refmods[i].kind, refmods[i].t, refmods[i].h, refmods[i].w, rows[i]});
  return views;
}

template <class Item>
std::vector<std::vector<float>> build_cond_rows(std::span<const Item> items, float visual_aug, std::uint64_t seed,
                                                std::span<const std::uint8_t> prompt_only = {}) {
  std::vector<std::vector<float>> out;
  out.reserve(items.size());
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (!prompt_only.empty() && prompt_only[i]) {
      out.emplace_back();
      continue;
    }
    const Item& item = items[i];
    int t = 1;
    if constexpr (requires { item.t; }) t = item.t;
    std::vector<float> rows = patchify(item.latent, t, item.h, item.w);
    augment(rows, visual_aug, seed, cond_video_stream);
    out.push_back(std::move(rows));
  }
  return out;
}

PackSettings effective_pack_settings(const PackSettings& settings, std::span<const RefModBlock> refmods) {
  if (settings.visual_refmod_count > 0 || refmods.empty()) return settings;
  PackSettings out = settings;
  out.visual_refmod_count = int(std::count_if(
      refmods.begin(), refmods.end(),
      [](const RefModBlock& rm) { return rm.kind != refmod::Kind::audio; }));
  return out;
}

tela_inputs inputs_with_keyframe_canvas(const tela_inputs& inputs, const Encoded& e) {
  tela_inputs out = inputs;
  if (out.width == 0 && out.height == 0 && !e.keyframes.empty()) {
    out.width = e.keyframes.front().w * latent_pixels;
    out.height = e.keyframes.front().h * latent_pixels;
  }
  return out;
}

void stamp_mask_bridges(model::Request& r, const Encoded& e, const Geometry& g, AudioMode eff_audio) {
  const bool has_mask_bridge =
      std::any_of(e.keyframes.begin(), e.keyframes.end(), [](const Keyframe& kf) { return kf.is_mask_bridge; });
  if (!has_mask_bridge) return;
  if (!e.canvas.empty()) fail("pack: --extend cannot be combined with --canvas (use --extend <clip>:soft)");
  const std::size_t hw = std::size_t(r.video_h) * std::size_t(r.video_w);
  const std::size_t v_floats = std::size_t(latent_channels) * r.video_t * hw;
  const std::size_t a_lanes = std::size_t(audio_in) * audio_streams;
  const std::size_t a_floats = a_lanes * r.audio_t;
  if (r.mask_video.empty()) r.mask_video.assign(v_floats, 1.f);
  for (const Keyframe& kf : e.keyframes) {
    if (!kf.is_mask_bridge) continue;
    const int kf_frames = keyframe_pixel_frames(kf.t);
    const bool has_a = eff_audio != AudioMode::none && kf.audio_t > 0 && !kf.audio_latent.empty();
    const int resolved = resolve_guide_frame_index(kf.frame_index, g.frames, kf_frames);
    validate_mask_bridge_span(resolved, kf_frames, g.frames, has_a);
    if (has_a && kf.audio_t != (kf_frames / 3) * 5)
      fail("pack: --extend audio_t must equal (frames / 3) * 5 for sample-0-aligned encoding, got " +
           std::to_string(kf.audio_t) + " for " + std::to_string(kf_frames) + " frames");
    if (has_a && eff_audio == AudioMode::forced)
      fail("pack: --extend with audio cannot be combined with --audio forced; use --audio generate or :no-audio");
    const int t0 = (resolved / 17) * 5;
    if (t0 < 0 || t0 + kf.t > r.video_t) fail("pack: --extend clip exceeds target video_t");
    for (int c = 0; c < latent_channels; ++c) {
      for (int k = 0; k < kf.t; ++k) {
        const std::size_t src_off = (std::size_t(c) * kf.t + k) * hw;
        const std::size_t dst_off = (std::size_t(c) * r.video_t + t0 + k) * hw;
        std::memcpy(r.clean_video.data() + dst_off, kf.latent.data() + src_off, hw * sizeof(float));
        std::fill_n(r.mask_video.data() + dst_off, hw, 0.f);
      }
    }
    if (has_a && r.audio_t > 0) {
      if (r.mask_audio.empty()) r.mask_audio.assign(a_floats, 1.f);
      const int a0 = (resolved / 51) * 85;
      if (a0 < 0 || a0 + kf.audio_t > r.audio_t) fail("pack: --extend clip exceeds target audio_t");
      for (std::size_t lane = 0; lane < a_lanes; ++lane) {
        for (int k = 0; k < kf.audio_t; ++k) {
          const std::size_t dst_idx = lane * r.audio_t + a0 + k;
          const std::size_t src_idx = lane * kf.audio_t + k;
          r.clean_audio[dst_idx] = kf.audio_latent[src_idx] * r.audio_scale;
          r.mask_audio[dst_idx] = 0.f;
        }
      }
    }
  }
  const bool any_open_v = std::any_of(r.mask_video.begin(), r.mask_video.end(), [](float m) { return m > 0.f; });
  if (!any_open_v) fail("pack: --extend clips cover 100% of target video leaving zero generated frames");
}

void init_request_noise(model::Request& r, const Encoded& e, const Geometry& g, AudioMode eff_audio,
                        const tela_inputs& inputs, const PackSettings& settings, bool allow_cfg) {
  const std::uint64_t seed = inputs.seed;
  r.text = e.prompt.states;
  r.visual_aug = settings.visual_aug, r.audio_aug = settings.audio_aug;
  r.video_t = g.video_t, r.video_h = g.height / latent_pixels, r.video_w = g.width / latent_pixels, r.audio_t = g.audio_t;
  const std::size_t video_floats = std::size_t(latent_channels) * r.video_t * r.video_h * r.video_w;
  const std::size_t audio_floats = std::size_t(audio_in) * audio_streams * r.audio_t;
  r.shift_video = settings.shift_video, r.shift_audio = settings.shift_audio;
  r.audio_scale = settings.shift_video / settings.shift_audio;
  r.dial_shift = settings.dial_shift;
  if (settings.has_audio_window()) {
    if (eff_audio != AudioMode::forced)
      fail("pack: --audio window requires forced audio (--audio <path>:START-END or --audio forced:START-END)");
    const double output_duration_ms = double(g.frames) * 1000.0 / 24.0;
    if (double(settings.audio_window.start_ms) >= output_duration_ms)
      fail("pack: --audio window start (" + std::to_string(settings.audio_window.start_ms) +
           " ms) is at or past output duration (" + std::to_string(int(std::floor(output_duration_ms))) + " ms)");
  }

  r.noise_video = normal(video_floats, seed, noise_video_stream);
  if (!e.canvas.empty()) {
    r.clean_video = e.canvas.latent;
    if (settings.is_lock_video) r.mask_video.assign(video_floats, 0.f);
    else if (!e.canvas.mask.empty()) r.mask_video = e.canvas.mask;
  } else {
    r.clean_video.assign(video_floats, 0.f);
  }
  if (audio_floats > 0) {
    r.noise_audio = normal(audio_floats, seed, noise_audio_stream);
    if (eff_audio == AudioMode::forced) {
      r.clean_audio = e.sound.target.latent;
      for (float& value : r.clean_audio) value *= r.audio_scale;
      if (settings.has_audio_window()) {
        constexpr double k_audio_ms_per_step = 1000.0 / 40.0;
        r.mask_audio.assign(audio_floats, 1.f);
        const int s0 = std::clamp(int(std::llround(settings.audio_window.start_ms / k_audio_ms_per_step)), 0, r.audio_t);
        const int s1 = std::clamp(int(std::llround(settings.audio_window.end_ms / k_audio_ms_per_step)), 0, r.audio_t);
        const int lanes = audio_in * audio_streams;
        for (int c = 0; c < lanes; ++c)
          std::fill_n(r.mask_audio.begin() + std::size_t(c) * r.audio_t + s0, std::max(0, s1 - s0), 0.f);
      } else {
        r.mask_audio.assign(audio_floats, 0.f);
      }
    } else if (eff_audio == AudioMode::locked_latent) {
      r.clean_audio = e.canvas.audio_latent;
      for (float& value : r.clean_audio) value *= r.audio_scale;
      r.mask_audio.assign(audio_floats, 0.f);
    } else if (eff_audio == AudioMode::generate && !e.canvas.audio_latent.empty()) {
      r.clean_audio = e.canvas.audio_latent;
      for (float& value : r.clean_audio) value *= r.audio_scale;
      r.mask_audio.clear();
    } else {
      r.clean_audio.assign(audio_floats, 0.f);
      r.mask_audio.clear();
    }
  }
  stamp_mask_bridges(r, e, g, eff_audio);
  if (settings.resume_step > 0) {
    if (settings.resume_step >= int(settings.knots.size()) - 1)
      fail("pack: resume_step " + std::to_string(settings.resume_step) + " must be < total steps " +
           std::to_string(int(settings.knots.size()) - 1));
    r.sigmas.assign(settings.knots.begin() + settings.resume_step, settings.knots.end());
  } else {
    r.sigmas = (settings.denoise < 1.f - 1e-6f)
                   ? inpaint::denoise_sigmas(settings.knots, settings.denoise, settings.shift_video)
                   : settings.knots;
  }
  r.diff_diffusion = !settings.is_lock_video && !r.mask_video.empty() &&
                     (settings.diff_diffusion == DiffDiffusion::on ||
                      (settings.diff_diffusion == DiffDiffusion::auto_ && inpaint::has_soft_mask(r.mask_video)));
  r.video = noise_scaling(r.sigmas.front(), r.noise_video, r.clean_video);
  if (audio_floats > 0) r.audio = noise_scaling(r.sigmas.front(), r.noise_audio, r.clean_audio);

  r.sampler = settings.sampler;
  r.guidance = settings.guidance;
  const int noises = model::noise_count(settings.sampler, r.sigmas);
  for (int i = 0; i < noises; ++i) {
    r.step_noise_video.push_back(normal(video_floats, seed, step_noise_stream + 2 * i));
    if (audio_floats > 0) r.step_noise_audio.push_back(normal(audio_floats, seed, step_noise_stream + 2 * i + 1));
    else r.step_noise_audio.emplace_back();
  }
  if (allow_cfg) set_cfg_fields(r, e, inputs.cfg_scale);
}

struct PreparedGuide {
  Frame frame;
  int t = 0;
  std::vector<float> rows;
  std::span<const std::uint8_t> keep;
  PcrgGuideMasks pcrg;
  int ref_audio_t = 0;
  std::vector<float> ref_audio_rows;
  std::uint64_t window_mask = 0;
};

struct PreparedAudio {
  int steps = 0;
  std::vector<float> rows;
};

struct PreparedInputs {
  Geometry g;
  std::span<const Sheet> sheets;
  Frame target;
  AudioMode eff_audio = AudioMode::none;
  std::vector<std::vector<float>> sheet_rows, kf_rows, kf_audio_rows, rm_rows;
  std::vector<PreparedGuide> guides;
  std::vector<PreparedAudio> standalone_audios;
};

std::vector<float> prepare_audio_rows(const AudioTrack& track, int ref_t, float audio_aug, std::uint64_t seed) {
  if (ref_t <= 0) return {};
  std::vector<float> rows = audio_rows(track.latent, ref_t);
  augment(rows, audio_aug, seed, cond_audio_stream);
  return rows;
}

std::vector<float> slice_audio_rows(std::span<const float> full_rows, int total_t, int begin, int len) {
  std::vector<float> out;
  if (total_t <= 0 || len <= 0) return out;
  out.reserve(std::size_t(audio_streams) * len * audio_in);
  for (int st = 0; st < audio_streams; ++st) {
    const std::size_t off = (std::size_t(st) * total_t + begin) * audio_in;
    out.insert(out.end(), full_rows.begin() + off, full_rows.begin() + off + std::size_t(len) * audio_in);
  }
  return out;
}

std::vector<PackedSheet> sheet_views(const PreparedInputs& p, int wi = -1) {
  std::vector<PackedSheet> out;
  out.reserve(p.sheets.size());
  for (std::size_t si = 0; si < p.sheets.size(); ++si) {
    if (p.g.sheets[si].is_prompt_only) continue;
    if (window_scope_includes(p.g.sheets[si].window_mask, wi))
      out.push_back({p.sheets[si].h, p.sheets[si].w, p.sheet_rows[si], p.sheets[si].keep});
  }
  return out;
}

PreparedInputs prepare_inputs(const Encoded& e, const tela_inputs& inputs, const PackSettings& settings, std::string_view who) {
  PreparedInputs p;
  p.g = geometry(inputs_with_keyframe_canvas(inputs, e), effective_pack_settings(settings, e.refmods));
  check_pieces(e, p.g, settings.audio_mode);
  check_knots(settings.knots, who);
  p.sheets = encoded_sheets(e);
  p.target = frame_of(p.g.height / latent_pixels, p.g.width / latent_pixels);
  p.eff_audio = (p.g.audio_t <= 0) ? AudioMode::none : settings.audio_mode;
  const std::uint64_t seed = inputs.seed;
  std::vector<std::uint8_t> sheet_prompt_only;
  sheet_prompt_only.reserve(p.g.sheets.size());
  for (const SheetGeometry& sg : p.g.sheets) sheet_prompt_only.push_back(sg.is_prompt_only ? 1 : 0);
  p.sheet_rows = build_cond_rows<Sheet>(p.sheets, settings.visual_aug, seed, sheet_prompt_only);
  p.kf_rows = build_cond_rows<Keyframe>(e.keyframes, settings.visual_aug, seed);
  p.kf_audio_rows.resize(e.keyframes.size());
  for (std::size_t i = 0; i < e.keyframes.size(); ++i) {
    const Keyframe& kf = e.keyframes[i];
    if (p.eff_audio != AudioMode::none && !kf.is_mask_bridge && kf.audio_t > 0 && !kf.audio_latent.empty()) {
      AudioTrack tr{kf.audio_latent, kf.audio_t};
      p.kf_audio_rows[i] = prepare_audio_rows(tr, kf.audio_t, settings.audio_aug, seed);
    }
  }
  p.rm_rows = build_refmod_rows(e.refmods, settings.visual_aug, settings.audio_aug, seed);
  const bool with_ref_audio = p.eff_audio != AudioMode::none && !p.g.is_remake;
  p.guides.reserve(e.guides.size());
  for (std::size_t i = 0; i < e.guides.size(); ++i) {
    const Guide& gd = e.guides[i];
    const bool prompt_only = p.g.guides[i].is_prompt_only;
    const Frame f = prompt_only ? Frame{} : frame_of(gd.h, gd.w);
    std::vector<float> rows;
    PcrgGuideMasks pcrg;
    if (!prompt_only) {
      rows = patchify(gd.latent, gd.t, gd.h, gd.w);
      augment(rows, settings.visual_aug, seed, cond_video_stream);
      pcrg = split_pcrg_guide(gd, f);
    }
    const int rt = with_ref_audio && !prompt_only ? p.g.guides[i].audio.reference_t : 0;
    p.guides.push_back({f, gd.t, std::move(rows), gd.keep, pcrg, rt,
                        rt > 0 ? prepare_audio_rows(e.sound.guide_refs[i], rt, settings.audio_aug, seed) : std::vector<float>{},
                        p.g.guides[i].window_mask});
  }
  if (with_ref_audio) {
    p.standalone_audios.reserve(p.g.standalone_audios.size());
    for (std::size_t i = 0; i < p.g.standalone_audios.size(); ++i) {
      const int rt = p.g.standalone_audios[i].reference_t;
      if (rt > 0)
        p.standalone_audios.push_back({rt, prepare_audio_rows(e.sound.standalone_refs[i], rt, settings.audio_aug, seed)});
    }
  }
  return p;
}

std::vector<PackedAudio> standalone_audio_views(const PreparedInputs& p) {
  std::vector<PackedAudio> out;
  out.reserve(p.standalone_audios.size());
  for (const PreparedAudio& pa : p.standalone_audios) out.push_back({pa.steps, pa.rows});
  return out;
}

}

model::Request pack(const Encoded& e, const tela_inputs& inputs, const PackSettings& settings) {
  const PreparedInputs p = prepare_inputs(e, inputs, settings, "pack");
  const std::vector<PackedRefMod> packed_rms = pack_refmod_views(e.refmods, p.rm_rows);
  const std::vector<PackedSheet> packed_sheets = sheet_views(p);

  std::vector<PackedGuide> packed_guides;
  packed_guides.reserve(p.guides.size());
  for (std::size_t gi = 0; gi < p.guides.size(); ++gi) {
    if (p.g.guides[gi].is_prompt_only) continue;
    const PreparedGuide& pg = p.guides[gi];
    packed_guides.push_back({pg.frame, pg.t, pg.rows, pg.keep, pg.ref_audio_t, pg.ref_audio_rows,
                             pg.pcrg.active, pg.pcrg.keep_only, pg.pcrg.cache_only});
  }

  const std::vector<PackedAudio> packed_sa = standalone_audio_views(p);
  std::vector<PackedKeyframe> packed_kfs;
  packed_kfs.reserve(e.keyframes.size());
  int cond_v_kf_rows = 0, cond_a_kf_rows = 0;
  for (std::size_t i = 0; i < e.keyframes.size(); ++i) {
    const Keyframe& kf = e.keyframes[i];
    if (kf.is_mask_bridge) continue;
    const int kf_frames = keyframe_pixel_frames(kf.t);
    const int resolved = resolve_guide_frame_index(kf.frame_index, p.g.frames, kf_frames);
    packed_kfs.push_back({resolved, kf.t, p.kf_rows[i], kf.audio_t, p.kf_audio_rows[i],
                          k_frame_rescale * double(resolved)});
    cond_v_kf_rows += int(p.kf_rows[i].size() / k_row_floats);
    cond_a_kf_rows += int(p.kf_audio_rows[i].size() / audio_in);
  }

  const SequenceSlice base_slice{
      .prompt = e.prompt,
      .keyframes = packed_kfs,
      .sheets = packed_sheets,
      .target = p.target,
      .video_t = p.g.video_t,
      .audio_t = p.g.audio_t,
      .guides = packed_guides,
      .standalone_audios = packed_sa,
      .refmods = packed_rms,
      .rope_shift = 0.0,
      .is_remake = p.g.is_remake,
  };
  PackedSequence packed = build_sequence(base_slice);

  model::Request r;
  r.layout = std::move(packed.layout);
  r.cond_video = std::move(packed.cond_video);
  r.cond_audio = std::move(packed.cond_audio);
  if (!packed_kfs.empty() && settings.keyframe_until > 0.f) {
    SequenceSlice no_kf_slice = base_slice;
    no_kf_slice.keyframes = {};
    r.layout_no_kf = build_sequence(no_kf_slice, false).layout;
    r.keyframe_until = settings.keyframe_until;
    r.cond_video_no_kf_rows = cond_v_kf_rows;
    r.cond_audio_no_kf_rows = cond_a_kf_rows;
  }
  init_request_noise(r, e, p.g, p.eff_audio, inputs, settings, true);
  return r;
}

int snap_window_tokens(int frames) {
  const int j = std::max(2, (frames - 5 + 8) / 17);
  return 5 * j + 2;
}

int snap_carry_tokens(int frames) {
  const int j = std::max(0, (frames - 5 + 8) / 17);
  return 5 * j + 2;
}

WindowSchedule resolve_window_schedule(const WindowBlend& blend, int steps, bool has_guide) {
  const int n = std::max(0, steps);
  switch (blend.mode) {
    case WindowBlendMode::average:
      return {0, 0};
    case WindowBlendMode::pin:
      return {n, blend.carry_frames > 0 ? snap_carry_tokens(blend.carry_frames) : 0};
    case WindowBlendMode::warmup: {
      const int auto_k = n <= 1 ? n : (n - std::max(1, n / 3));
      const int k = blend.seq_steps > 0 ? std::min(blend.seq_steps, n) : auto_k;
      return {k, snap_carry_tokens(blend.carry_frames > 0 ? blend.carry_frames : 5)};
    }
    case WindowBlendMode::auto_:
      return has_guide ? WindowSchedule{0, 0} : WindowSchedule{n, 0};
  }
  return {0, 0};
}

int window_pixel_frames(int latent_t) {
  if (latent_t <= 0) return 0;
  if (latent_t <= 2) return 5;
  return (latent_t - 2) / 5 * 17 + 5;
}

int window_audio_ticks(int latent_t) {
  return int(std::nearbyint(double(window_pixel_frames(latent_t)) * k_frame_rescale));
}

std::vector<float> pyramid_weights(int len, bool is_first, bool is_last) {
  std::vector<float> w(std::max(0, len), 1.f);
  if (len <= 1) return w;
  const float mid = 0.5f * float(len + 1);
  for (int j = 0; j < len; ++j) {
    const float left = is_first ? mid : float(j + 1);
    const float right = is_last ? mid : float(len - j);
    w[j] = std::min({left, right, mid}) / mid;
  }
  return w;
}

namespace {

int choose_window_stride(int win_t, int window_overlap) {
  if (window_overlap > 0) {
    const int want_o = std::clamp(int(std::nearbyint(double(window_overlap) * 5.0 / 17.0)), 5, win_t - 5);
    return std::clamp(((win_t - want_o + 2) / 5) * 5, 5, win_t - 5);
  }
  if (win_t >= 27) return win_t - 12;
  if (win_t == 22) return 15;
  return std::max(5, ((win_t - 7) / 5) * 5);
}

int audio_slice_begin(int total_t, int span_t, double origin, bool is_last) {
  if (span_t <= 0) return 0;
  return is_last ? (total_t - span_t) : std::clamp(int(std::nearbyint(origin)), 0, total_t - span_t);
}

Window build_window_span(int start_t, int win_t, int win_audio, int win_ref_audio,
                         int total_audio_t, int total_ref_audio_t, bool is_first, bool is_last) {
  const double origin = time_span(start_t);
  return Window{
      .video_begin = start_t, .video_len = win_t,
      .audio_begin = audio_slice_begin(total_audio_t, win_audio, origin, is_last), .audio_len = win_audio,
      .ref_audio_begin = audio_slice_begin(total_ref_audio_t, win_ref_audio, origin, is_last), .ref_audio_len = win_ref_audio,
      .time_origin = origin,
      .video_weights = pyramid_weights(win_t, is_first, is_last),
      .audio_weights = pyramid_weights(win_audio, is_first, is_last),
  };
}

PackedWindow pack_single_window(const PreparedInputs& p, const Encoded& e, std::span<const PackedRefMod> refmods,
                                const WindowPlan& plan, std::size_t wi, std::span<const Prompt> window_prompts,
                                bool is_window_rope_global, std::vector<int>& first_sparse_kept) {
  const Window& win = plan.windows[wi];
  const bool is_windowed = plan.is_windowed(), is_last = wi + 1 == plan.windows.size();
  const Prompt& win_prompt = window_prompts.empty() ? e.prompt : window_prompts[wi];
  if (win.video_begin < 0 || win.video_len <= 0 || win.video_begin + win.video_len > p.g.video_t)
    fail("pack_windows: video window out of bounds");
  if (win.video_begin % 5 != 0 || (win.video_len >= 5 && (win.video_len - 2) % 5 != 0))
    fail("pack_windows: window violates MiniMax-H3 5-token phase invariant");
  if (win.audio_begin < 0 || win.audio_len < 0 || win.audio_begin + win.audio_len > p.g.audio_t)
    fail("pack_windows: audio window out of bounds");

  auto slice_ref_audio = [&](int total_t, std::span<const float> full_rows) -> std::pair<int, std::vector<float>> {
    if (total_t <= 0) return {0, {}};
    const int len = is_windowed ? std::min(total_t, window_audio_ticks(win.video_len)) : total_t;
    return {len, slice_audio_rows(full_rows, total_t, audio_slice_begin(total_t, len, win.time_origin, is_last), len)};
  };

  const std::vector<PackedSheet> win_sheets = sheet_views(p, int(wi));
  std::vector<std::vector<float>> win_guide_audio_bufs;
  win_guide_audio_bufs.reserve(p.guides.size());
  std::vector<PackedGuide> win_guides;
  win_guides.reserve(p.guides.size());
  for (std::size_t gi = 0; gi < p.guides.size(); ++gi) {
    if (p.g.guides[gi].is_prompt_only) continue;
    const PreparedGuide& pg = p.guides[gi];
    if (!window_scope_includes(pg.window_mask, int(wi))) continue;
    const int cells = pg.frame.rows * pg.frame.cols;
    const int g_len = std::min(win.video_len, pg.t);
    const int g_begin = (pg.t == p.g.video_t) ? win.video_begin : std::min(win.video_begin, ((pg.t - g_len) / 5) * 5);
    const std::size_t g_tok_off = std::size_t(g_begin) * cells, g_tok_cnt = std::size_t(g_len) * cells;
    auto sub = [&](std::span<const std::uint8_t> m) { return m.empty() ? std::span<const std::uint8_t>{} : m.subspan(g_tok_off, g_tok_cnt); };
    const std::span<const std::uint8_t> win_keep = sub(pg.keep);
    const std::span<const std::uint8_t> win_pk = pg.pcrg.active ? sub(pg.pcrg.keep_only) : std::span<const std::uint8_t>{};
    const std::span<const std::uint8_t> win_pc = pg.pcrg.active ? sub(pg.pcrg.cache_only) : std::span<const std::uint8_t>{};
    if (is_windowed && (!pg.keep.empty() || pg.pcrg.active)) {
      const int kept = pg.pcrg.active ? (count_kept(win_pk) + count_kept(win_pc)) : count_kept(win_keep);
      if (kept == 0 || (first_sparse_kept[gi] >= 0 && first_sparse_kept[gi] != kept))
        fail("pack_windows: non-uniform sparse guide dropping is not supported with windowed MultiDiffusion; pass --ref-tokens full or set --window-frames 0");
      first_sparse_kept[gi] = kept;
    }
    auto [ra_len, ra_rows] = slice_ref_audio(pg.ref_audio_t, pg.ref_audio_rows);
    win_guide_audio_bufs.push_back(std::move(ra_rows));
    win_guides.push_back({pg.frame, g_len, std::span<const float>(pg.rows.data() + g_tok_off * k_row_floats, g_tok_cnt * k_row_floats),
                          win_keep, ra_len, win_guide_audio_bufs.back(), pg.pcrg.active, win_pk, win_pc});
  }

  const int win_px_begin = pixel_frame_start(win.video_begin), win_px_end = pixel_frame_start(win.video_begin + win.video_len);
  const int v_patches = p.target.rows * p.target.cols;
  std::vector<PackedKeyframe> win_keyframes;
  std::vector<std::vector<float>> win_kf_audio_bufs;
  win_kf_audio_bufs.reserve(e.keyframes.size());
  for (std::size_t ki = 0; ki < e.keyframes.size(); ++ki) {
    const Keyframe& kf = e.keyframes[ki];
    if (kf.is_mask_bridge) continue;
    const int kf_frames = keyframe_pixel_frames(kf.t);
    const int resolved = resolve_guide_frame_index(kf.frame_index, p.g.frames, kf_frames);
    if (resolved >= win_px_end || resolved + kf_frames <= win_px_begin) continue;
    int tok_begin = 0;
    while (tok_begin < kf.t && resolved + pixel_frame_start(tok_begin) < win_px_begin) tok_begin += 5;
    int use_t = 0;
    int rel_px = 0;
    std::span<const float> v_span;
    if (tok_begin < kf.t) {
      const int start_px = resolved + pixel_frame_start(tok_begin);
      if (start_px < win_px_end) {
        const int avail_px = win_px_end - start_px;
        for (int k = kf.t - tok_begin; k >= 1; --k) {
          if (pixel_frame_start(k) <= avail_px) {
            use_t = k;
            break;
          }
        }
        if (use_t > 0) {
          rel_px = start_px - win_px_begin;
          const std::size_t v_off = std::size_t(tok_begin) * v_patches * k_row_floats;
          const std::size_t v_floats = std::size_t(use_t) * v_patches * k_row_floats;
          if (v_off < p.kf_rows[ki].size())
            v_span = std::span<const float>(p.kf_rows[ki].data() + v_off,
                                            std::min(v_floats, p.kf_rows[ki].size() - v_off));
        }
      }
    }
    int a_t = 0;
    double a_rel_t = 0.0;
    std::span<const float> a_span;
    if (kf.audio_t > 0 && !p.kf_audio_rows[ki].empty() && win.audio_len > 0) {
      const double cond_a0 = k_frame_rescale * double(resolved);
      const int j0 = std::max(0, int(std::ceil(double(win.audio_begin) - cond_a0)));
      const int j1 = std::min(kf.audio_t, int(std::ceil(double(win.audio_begin + win.audio_len) - cond_a0)));
      if (j1 > j0) {
        a_t = j1 - j0;
        a_rel_t = cond_a0 + double(j0) - double(win.audio_begin);
        win_kf_audio_bufs.push_back(slice_audio_rows(p.kf_audio_rows[ki], kf.audio_t, j0, a_t));
        a_span = win_kf_audio_bufs.back();
      }
    }
    if (use_t > 0 || a_t > 0)
      win_keyframes.push_back({rel_px, use_t, v_span, a_t, a_span, a_rel_t});
  }

  std::vector<float> single_sa_rows;
  std::vector<PackedAudio> win_sa;
  if (p.standalone_audios.size() == 1) {
    auto [sa_len, sa_rows] = slice_ref_audio(p.standalone_audios[0].steps, p.standalone_audios[0].rows);
    single_sa_rows = std::move(sa_rows);
    if (sa_len > 0) win_sa.push_back({sa_len, single_sa_rows});
  } else {
    win_sa = standalone_audio_views(p);
  }
  PackedSequence packed = build_sequence({
      .prompt = win_prompt, .keyframes = win_keyframes, .sheets = win_sheets,
      .target = p.target, .video_t = win.video_len, .audio_t = win.audio_len,
      .guides = win_guides, .standalone_audios = win_sa,
      .refmods = refmods, .rope_shift = is_window_rope_global ? win.time_origin : 0.0, .is_remake = p.g.is_remake,
  });
  return {std::move(packed.layout), std::move(packed.cond_video), std::move(packed.cond_audio),
          window_prompts.empty() ? std::vector<__nv_bfloat16>{} : win_prompt.states};
}

}

WindowTokenEstimate estimate_window_tokens(const Geometry& g, std::span<const RefModBlock> refmods, int win_t,
                                            std::span<const engine::GuideClipSpec> guide_clips) {
  const int vh = g.height / latent_pixels, vw = g.width / latent_pixels;
  const std::size_t frame_tokens = std::size_t(vh / patch) * std::size_t(vw / patch);
  int audio_t = g.audio_t;
  if (g.video_t > 0 && g.audio_t > 0) {
    const std::int64_t ticks = (std::int64_t(g.audio_t) * win_t + g.video_t - 1) / g.video_t;
    if (ticks > std::numeric_limits<int>::max()) fail("window audio tick count exceeds maximum supported value");
    audio_t = int(std::max<std::int64_t>(1, ticks));
  }
  std::size_t ref_video_tokens = 0;
  for (const GuideGeometry& gg : g.guides) {
    if (gg.is_prompt_only) continue;
    const int guide_t = std::min(win_t, latent_frames(gg.frames));
    ref_video_tokens += std::size_t(guide_t) * std::size_t(gg.height / (latent_pixels * patch)) *
                        std::size_t(gg.width / (latent_pixels * patch));
  }
  std::size_t guide_clip_audio_tokens = 0;
  for (const engine::GuideClipSpec& gc : guide_clips) {
    if (gc.mode != engine::AnchorMode::cond) continue;
    const int raw_frames = std::max(1, gc.max_frames > 0 ? gc.max_frames : g.frames);
    const int snapped = snap_guide_frames(raw_frames);
    const int guide_t = std::min(win_t, latent_frames(snapped));
    ref_video_tokens += std::size_t(guide_t) * std::size_t(vh / patch) * std::size_t(vw / patch);
    if (gc.include_audio && g.audio_t > 0 && audio_t > 0)
      guide_clip_audio_tokens += std::size_t(std::min(audio_t, (snapped / 3) * 5)) * audio_streams;
  }
  std::size_t ref_img_tokens = 0;
  for (const SheetGeometry& sh : g.sheets) {
    if (sh.is_prompt_only) continue;
    ref_img_tokens += std::size_t(sh.height / (latent_pixels * patch)) *
                      std::size_t(sh.width / (latent_pixels * patch));
  }
  std::size_t refmod_tokens = 0;
  for (const RefModBlock& rm : refmods) {
    if (rm.kind == refmod::Kind::audio) refmod_tokens += std::size_t(rm.t) * audio_streams;
    else refmod_tokens += std::size_t(rm.t) * std::size_t(rm.h / patch) * std::size_t(rm.w / patch);
  }
  std::vector<int> kf_frames;
  kf_frames.reserve(g.pins.size() + 2);
  if (g.has_first_frame) kf_frames.push_back(0);
  if (g.has_last_frame) kf_frames.push_back(std::max(0, g.frames - 1));
  kf_frames.insert(kf_frames.end(), g.pins.begin(), g.pins.end());
  int max_win_kfs = 0;
  if (!kf_frames.empty()) {
    std::sort(kf_frames.begin(), kf_frames.end());
    const int span = win_t >= g.video_t ? g.frames : window_pixel_frames(win_t);
    for (std::size_t i = 0, j = 0; i < kf_frames.size(); ++i) {
      while (j < kf_frames.size() && kf_frames[j] - kf_frames[i] < span) ++j;
      max_win_kfs = std::max(max_win_kfs, int(j - i));
    }
  }
  const std::size_t ref_aud_rows = std::size_t(g.total_ref_audio_t()) * audio_streams;
  const std::size_t media = std::size_t(win_t) * frame_tokens + std::size_t(audio_t) * audio_streams +
                            ref_img_tokens + ref_video_tokens + refmod_tokens + guide_clip_audio_tokens +
                            std::size_t(max_win_kfs) * frame_tokens + ref_aud_rows;
  const std::size_t floats = std::size_t(latent_channels) * win_t * vh * vw +
                             std::size_t(audio_t) * audio_in * audio_streams;
  return {media, ref_video_tokens, audio_t, floats};
}

WindowPlan plan_windows(int total_video_t, int total_audio_t, int total_ref_audio_t,
                        int window_frames, int window_overlap, WindowFitFn fit_fn) {
  auto single = [&] {
    Window w = build_window_span(0, total_video_t, total_audio_t, total_ref_audio_t,
                                 total_audio_t, total_ref_audio_t, true, true);
    return WindowPlan{.window_t = total_video_t, .stride_t = total_video_t, .overlap_t = 0, .windows = {std::move(w)}};
  };
  if (total_video_t < 12 || (total_video_t - 2) % 5 != 0) return single();

  int win_t = 0;
  bool auto_windowed = false;
  std::size_t est_single_pass_bytes = 0;
  if (window_frames > 0) {
    win_t = snap_window_tokens(window_frames);
  } else if (fit_fn) {
    const WindowFit single_fit = fit_fn(total_video_t);
    est_single_pass_bytes = single_fit.peak_bytes;
    if (single_fit.fits) return single();
    auto_windowed = true;
    win_t = 12;
    for (int cand : {42, 37, 32, 27, 22, 17, 12}) {
      if (cand >= total_video_t) continue;
      if (fit_fn(cand).fits) {
        win_t = cand;
        break;
      }
    }
  } else {
    return single();
  }
  if (total_video_t <= win_t) return single();

  const int stride_t = choose_window_stride(win_t, window_overlap);
  std::vector<int> starts;
  for (int s = 0; s + win_t < total_video_t; s += stride_t) starts.push_back(s);
  const int last_s = total_video_t - win_t;
  if (starts.empty() || starts.back() != last_s) starts.push_back(last_s);

  const int win_audio = total_audio_t > 0 ? std::min(total_audio_t, window_audio_ticks(win_t)) : 0;
  const int win_ref_audio = total_ref_audio_t > 0 ? std::min(total_ref_audio_t, window_audio_ticks(win_t)) : 0;

  WindowPlan plan{.window_t = win_t, .stride_t = stride_t, .overlap_t = win_t - stride_t,
                  .auto_windowed = auto_windowed, .est_single_pass_bytes = est_single_pass_bytes};
  plan.windows.reserve(starts.size());
  for (std::size_t i = 0; i < starts.size(); ++i) {
    plan.windows.push_back(build_window_span(starts[i], win_t, win_audio, win_ref_audio,
                                             total_audio_t, total_ref_audio_t, i == 0, i + 1 == starts.size()));
  }
  return plan;
}

std::vector<WindowPins> plan_window_pins(const WindowPlan& plan, const WindowSchedule& schedule) {
  std::vector<WindowPins> pins(plan.windows.size());
  int owned_v = 0, owned_a = 0;
  for (std::size_t wi = 0; wi < plan.windows.size(); ++wi) {
    const Window& w = plan.windows[wi];
    if (schedule.seq_steps > 0 && wi > 0) {
      const int held_v = std::clamp(owned_v - w.video_begin, 0, w.video_len - 1);
      pins[wi].video = model::carry_span(held_v, schedule.carry_tokens > 0 ? schedule.carry_tokens : held_v);
      if (w.audio_len > 0) {
        const int held_a = std::clamp(owned_a - w.audio_begin, 0, w.audio_len - 1);
        const int carry_a = schedule.carry_tokens > 0 ? window_audio_ticks(pins[wi].video.len()) : held_a;
        pins[wi].audio = model::carry_span(held_a, carry_a);
      }
    }
    owned_v = std::max(owned_v, w.video_begin + w.video_len);
    owned_a = std::max(owned_a, w.audio_begin + w.audio_len);
  }
  return pins;
}

PromptBeats split_prompt_for_windows(std::string_view prompt, const WindowPlan& plan, bool allow_single_pipe) {
  const std::size_t n_win = plan.windows.size();
  if (n_win <= 1 || prompt.empty()) return {};

  auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  auto next_sep = [&](std::size_t from, bool single_pipe) -> std::pair<std::size_t, std::size_t> {
    if (single_pipe) {
      const std::size_t p = prompt.find(" | ", from);
      return p == std::string_view::npos ? std::pair{p, std::size_t(0)} : std::pair{p, std::size_t(3)};
    }
    for (std::size_t i = std::max(from, std::size_t(1)); i + 2 < prompt.size(); ++i)
      if (prompt[i] == '|' && prompt[i + 1] == '|' && is_ws(prompt[i - 1]) && is_ws(prompt[i + 2]))
        return {i, std::size_t(2)};
    return {std::string_view::npos, std::size_t(0)};
  };

  bool single_pipe = false;
  if (next_sep(0, false).first == std::string_view::npos) {
    if (!allow_single_pipe || prompt.find('\n') != std::string_view::npos ||
        prompt.find('\r') != std::string_view::npos || next_sep(0, true).first == std::string_view::npos)
      return {};
    single_pipe = true;
  }

  std::vector<std::string> parts;
  for (std::size_t pos = 0; pos <= prompt.size();) {
    const auto [at, len] = next_sep(pos, single_pipe);
    const std::string_view seg =
        parse::trim(at == std::string_view::npos ? prompt.substr(pos) : prompt.substr(pos, at - pos));
    if (!seg.empty()) parts.push_back(std::string(seg));
    if (at == std::string_view::npos) break;
    pos = at + len;
  }
  PromptBeats out{{}, int(parts.size()), true};
  if (parts.size() < 2) return out;
  out.texts.resize(n_win);
  for (std::size_t wi = 0; wi < n_win; ++wi) out.texts[wi] = parts[std::min(wi, parts.size() - 1)];
  return out;
}

void check_render_compat(const Geometry& g, const WindowPlan& wplan, const RenderCompat& c) {
  const bool has_cond_guide_clips =
      std::any_of(c.guide_clips.begin(), c.guide_clips.end(),
                  [](const engine::GuideClipSpec& gc) { return gc.mode == engine::AnchorMode::cond; });
  if (c.has_dwd_adapter && c.cfg_scale > 1.0f)
    fail("dwd_adapter: --dwd-adapter does not support CFG (--cfg > 1.0); use --cfg 1.0 or omit --dwd-adapter");
  if (c.ref_tokens_mode == RefTokensMode::pcrg && !g.guides.empty() && g.guides[0].is_prompt_only)
    fail("--ref-tokens pcrg needs VAE rows, but the first guide is :prompt; use --ref-tokens full or codec");
  if (g.guides.size() > 1) {
    if (c.ref_tokens_mode == RefTokensMode::pcrg)
      fail("multi-video rendering does not support --ref-tokens pcrg; use --ref-tokens full or --ref-tokens codec");
    if (c.has_ref_mask) fail("multi-video rendering does not support --ref-mask");
  }
  if (g.audio_t > 0 && !g.is_remake && c.audio_mode == AudioMode::forced) {
    if (g.standalone_audios.size() > 1)
      fail("forced audio takes a single soundtrack, got " + std::to_string(g.standalone_audios.size()) +
           " audio refs; pass --audio generate for multiple voice refs");
    if (g.forced_audio().reference_t <= 0) {
      fail(g.guides.size() > 1
               ? "forced audio with multiple guide videos requires an explicit standalone audio file (--audio <path> or --ref <audio>)"
               : "the render needs the clip's sound (forced audio); pass --audio generate or --audio none for silent inputs");
    }
  }
  if (c.audio_window.active()) {
    if (g.audio_t <= 0)
      fail("--audio window requires video generation with audio (--frames >= 5)");
    if (c.audio_mode != AudioMode::forced)
      fail("--audio window requires forced audio (--audio <path>:START-END or --audio forced:START-END)");
    if (g.is_remake && !g.has_any_audio())
      fail("--audio window requires a guide video with audio in --remake mode");
    const double output_duration_ms = double(g.frames) * 1000.0 / 24.0;
    if (double(c.audio_window.start_ms) >= output_duration_ms)
      fail("--audio window start (" + std::to_string(c.audio_window.start_ms) + " ms) is at or past output duration (" +
           std::to_string(int(std::floor(output_duration_ms))) + " ms)");
    const int src_samples_32k = g.forced_audio().samples;
    if (src_samples_32k > 0) {
      const double src_duration_ms = double(src_samples_32k) * 1000.0 / 32000.0;
      if (double(c.audio_window.start_ms) >= src_duration_ms)
        fail("--audio window start (" + std::to_string(c.audio_window.start_ms) +
             " ms) is at or past input audio duration (" + std::to_string(int(std::floor(src_duration_ms))) + " ms)");
    }
  }
  if (!wplan.is_windowed()) return;
  if (c.stop_after_step > 0)
    fail("sampler: render_windowed does not support --stop-after-step; pass --window-frames 0");
  if (c.has_dwd_adapter)
    fail("sampler: render_windowed does not support --dwd-adapter; disable --dwd-adapter or pass --window-frames 0");
  if (c.cfg_scale > 1.0f)
    fail("pack_windows: CFG (--cfg > 1.0) is not supported with windowed MultiDiffusion; use --cfg 1.0 or pass --window-frames 0");
  if (c.has_guidance)
    fail("pack_windows: composable guidance (--guidance / --slg) is not supported with windowed MultiDiffusion; pass --window-frames 0 or disable guidance");
  if (c.keyframe_until > 0.f && (g.has_keyframes() || has_cond_guide_clips))
    fail("pack_windows: --keyframe-until > 0 with keyframes or --extend ...:soft is not supported with windowed MultiDiffusion; set --keyframe-until 0 or pass --window-frames 0");
  if (g.has_any_vae_guide() && (c.ref_tokens_mode != RefTokensMode::full || c.has_ref_mask))
    fail("windowed MultiDiffusion does not support --ref-tokens codec/pcrg or --ref-mask; pass --ref-tokens full or set --window-frames 0");
  if (model::history_count(c.sampler) > 0) {
    const int steps = std::max(1, c.steps);
    const WindowSchedule ws = resolve_window_schedule(c.window_blend, steps, g.has_any_vae_guide());
    if (ws.seq_steps < steps)
      fail("sampler: " + std::string(parse::name_of(model::sampler_names, c.sampler)) +
           " is not supported with blended windowing; use --window-blend pin or a 0-history sampler (lcm, euler, piflow, res_2s, euler_ancestral)");
  }
}

WindowPackContext pack_windows(const Encoded& e, const tela_inputs& inputs, const PackSettings& settings,
                               const WindowPlan& plan, bool is_window_rope_global,
                               std::span<const Prompt> window_prompts) {
  const PreparedInputs p = prepare_inputs(e, inputs, settings, "pack_windows");
  if (plan.windows.empty()) fail("pack_windows: empty window plan");
  if (plan.is_windowed() && inputs.cfg_scale > 1.0f)
    fail("pack_windows: CFG (--cfg > 1.0) is not supported with windowed MultiDiffusion; use --cfg 1.0 or pass --window-frames 0");
  const bool has_non_mask_keyframes =
      std::any_of(e.keyframes.begin(), e.keyframes.end(), [](const Keyframe& kf) { return !kf.is_mask_bridge; });
  if (plan.is_windowed() && settings.keyframe_until > 0.f && has_non_mask_keyframes)
    fail("pack_windows: --keyframe-until > 0 with keyframes is not supported with windowed MultiDiffusion; set --keyframe-until 0 or pass --window-frames 0");
  if (!window_prompts.empty() && window_prompts.size() != plan.windows.size())
    fail("pack_windows: window_prompts size must match plan.windows size");

  const std::vector<PackedRefMod> packed_rms = pack_refmod_views(e.refmods, p.rm_rows);
  std::vector<int> first_sparse_kept(p.guides.size(), -1);
  WindowPackContext ctx;
  ctx.windows.reserve(plan.windows.size());
  for (std::size_t wi = 0; wi < plan.windows.size(); ++wi)
    ctx.windows.push_back(pack_single_window(p, e, packed_rms, plan, wi, window_prompts, is_window_rope_global, first_sparse_kept));

  init_request_noise(ctx.base_request, e, p.g, p.eff_audio, inputs, settings, !plan.is_windowed());
  return ctx;
}

int snap_guide_frames(int raw_frames) {
  if (raw_frames <= 0) fail("extend: frame count must be positive");
  if (raw_frames < 5) return 1;
  return ((raw_frames - 5) / 17) * 17 + 5;
}

int resolve_guide_frame_index(int frame_index, int total_frames, int guide_frames) {
  if (total_frames <= 0 || guide_frames <= 0)
    fail("extend: total_frames and guide_frames must be positive");
  const int resolved = frame_index >= 0 ? frame_index : (total_frames + frame_index);
  if (resolved < 0 || resolved + guide_frames > total_frames)
    fail("extend: frame_index " + std::to_string(frame_index) + " (resolved " + std::to_string(resolved) +
         ") with " + std::to_string(guide_frames) + " frames exceeds target " + std::to_string(total_frames));
  return resolved;
}

void validate_mask_bridge_span(int resolved_frame_index, int guide_frames, int total_frames, bool has_audio) {
  if (guide_frames < 5 || (guide_frames - 5) % 17 != 0)
    fail("extend: locked span requires frame length 5 + 17k (5, 22, 39, ...), got " +
         std::to_string(guide_frames) + "; pass :soft for 1 or 5+17k lengths and arbitrary :at=<idx> offsets");
  if (resolved_frame_index < 0 || resolved_frame_index + guide_frames > total_frames)
    fail("extend: locked span out of target range");
  if (resolved_frame_index % 17 != 0)
    fail("extend: locked start offset " + std::to_string(resolved_frame_index) +
         " must be divisible by 17 (5-latent video boundary); pass :soft for arbitrary offsets");
  if (has_audio) {
    if (resolved_frame_index % 51 != 0)
      fail("extend: locked audio+video span requires start offset divisible by 51 (shared AV boundary), got " +
           std::to_string(resolved_frame_index) + "; pass :no-audio or :soft");
    if (guide_frames < 39 || (guide_frames - 39) % 51 != 0)
      fail("extend: locked audio+video span requires length 39 + 51k (39, 90, 141, ...), got " +
           std::to_string(guide_frames) + "; pass :<N> (e.g. :39), :no-audio, or :soft");
  }
}

layout::Layout build_uncond_layout(const layout::Layout& cond_layout, const Prompt& prompt_neg) {
  if (cond_layout.segments.empty() || cond_layout.segments.front().kind != Kind::text)
    fail("build_uncond_layout: conditional layout must begin with a text segment");
  const int neg_rows = int(prompt_neg.tags.size());
  if (neg_rows <= 0 || prompt_neg.states.size() != std::size_t(neg_rows) * model::text_dim)
    fail("build_uncond_layout: negative prompt needs positive rows and 5120-wide states");
  const Segment& cond_text = cond_layout.segments.front();
  const int cond_text_rows = cond_text.end - cond_text.begin;
  double cond_text_last = -1.0;
  for (int r = cond_text.begin; r < cond_text.end; ++r)
    cond_text_last = std::max(cond_text_last, cond_layout.positions[std::size_t(cond_layout.engine_row[r]) * 3]);
  const double delta_t = double(presented_rows(prompt_neg) - (int(cond_text_last) + 1));

  std::vector<Segment> segments;
  segments.reserve(cond_layout.segments.size());
  std::vector<double> positions;
  const int new_total = cond_layout.rows - cond_text_rows + neg_rows;
  positions.reserve(std::size_t(new_total) * 3);

  segments.push_back({0, neg_rows, Kind::text, 0, 0, 0, false});
  append_text_positions(positions, prompt_neg);

  int row_cursor = neg_rows;
  for (std::size_t si = 1; si < cond_layout.segments.size(); ++si) {
    const Segment& s = cond_layout.segments[si];
    const int n = s.end - s.begin;
    segments.push_back({row_cursor, row_cursor + n, s.kind, s.t, s.h, s.w, s.is_sparse});
    for (int r_in = s.begin; r_in < s.end; ++r_in) {
      const int er = cond_layout.engine_row[r_in];
      const double* p = cond_layout.positions.data() + std::size_t(er) * 3;
      positions.insert(positions.end(), {p[0] + delta_t, p[1], p[2]});
    }
    row_cursor += n;
  }
  return layout::regroup(segments, positions, prompt_neg.tags);
}

}
