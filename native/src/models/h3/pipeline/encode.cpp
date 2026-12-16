#include "models/h3/pipeline/internal.h"

#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "engine/media.h"
#include "models/common/vram.h"
#include "models/h3/codecopsd.h"
#include "models/h3/dit_spectral.h"
#include "models/h3/pack.h"
#include "models/h3/prompt_format.h"
#include "models/h3/refmod.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::h3 {
namespace {

namespace fs = std::filesystem;

struct EncodeContext {
  cudaStream_t stream = nullptr;
  const engine::GazeSet* gazes = nullptr;
  const engine::KeyframeInputs* keyframes = nullptr;
  int prompt_frames = 0;
  bool capture_saliency = false;
  std::string_view picture_label;
};

struct ConditioningResult {
  const engine::Encoded* cached_encoded = nullptr;
  std::optional<engine::Encoded> cfg_encoded;
  std::optional<engine::GazeSet> gazes;
  double gaze_ms = 0.0;
  bool has_guide = false;
  bool is_pcrg = false;

  const engine::Encoded& source() const { return cfg_encoded ? *cfg_encoded : *cached_encoded; }
};

std::vector<float> p95_norm(std::span<const float> x) {
  std::vector<float> sorted(x.begin(), x.end());
  std::sort(sorted.begin(), sorted.end());
  const std::size_t n = sorted.size();
  const float lo = sorted[std::min(n - 1, (n * 5) / 100)];
  const float hi = sorted[std::min(n - 1, (n * 95) / 100)];
  const float span = hi - lo;
  std::vector<float> out(n, 0.f);
  if (span > 1e-12f)
    for (std::size_t i = 0; i < n; ++i) out[i] = std::clamp((x[i] - lo) / span, 0.f, 1.f);
  return out;
}

void strip_audio(RenderState& s) {
  s.eff.audio = nullptr, s.eff.audio_samples = s.eff.audio_rate = s.eff.audio_channels = 0;
  s.eff.audio_refs = nullptr, s.eff.audio_ref_count = 0;
  if (s.eff.guide_count > 0 && s.eff.guides) {
    s.eff_guides.assign(s.eff.guides, s.eff.guides + s.eff.guide_count);
    for (tela_video& v : s.eff_guides)
      v.audio = nullptr, v.audio_samples = v.audio_rate = v.audio_channels = 0;
    s.eff.guides = s.eff_guides.data();
  }
}

std::string format_window_blend(const engine::WindowBlend& b) {
  switch (b.mode) {
    case engine::WindowBlendMode::auto_: return "auto";
    case engine::WindowBlendMode::average: return "average";
    case engine::WindowBlendMode::pin: return b.carry_frames > 0 ? std::format("pin:{}", b.carry_frames) : "pin";
    case engine::WindowBlendMode::warmup:
      if (b.seq_steps > 0 && b.carry_frames > 0) return std::format("warmup:{}:{}", b.seq_steps, b.carry_frames);
      if (b.seq_steps > 0) return std::format("warmup:{}", b.seq_steps);
      if (b.carry_frames > 0) return std::format("warmup:auto:{}", b.carry_frames);
      return "warmup";
  }
  return "auto";
}

void apply_ref_mask_override(engine::Guide& g0, const fs::path& mask_path, int guide_frames, bool fill_cache) {
  if (mask_path.empty()) return;
  const auto rmask = engine::load_ref_mask(mask_path, g0.t, g0.h / 2, g0.w / 2, guide_frames);
  for (std::size_t i = 0; i < std::min(rmask.size(), g0.keep.size()); ++i) {
    if (!rmask[i]) continue;
    if (fill_cache) {
      if (!g0.keep[i]) g0.keep[i] = g0.cache[i] = 1;
    } else {
      g0.keep[i] = 1;
    }
  }
}

model::Request pack_pcrg(const engine::Encoded& encoded, const tela_inputs& eff, const engine::Geometry& geometry,
                         const model::Options& options) {
  if (geometry.guides.empty() || geometry.guides[0].is_prompt_only)
    throw std::runtime_error(
        "--ref-tokens pcrg scores the first guide video's VAE latents, but that guide is :prompt; drop "
        ":prompt from the first guide or use --ref-tokens full");
  engine::Encoded pruned = encoded;
  engine::Guide& g0 = pruned.guides.at(0);
  const int ph = g0.h / 2, pw = g0.w / 2, cells = ph * pw;
  const std::vector<float> r_map = engine::pcrg_redundancy_scores(g0.latent, g0.t, g0.h, g0.w);
  std::vector<float> g24(cells, 0.f), g40(cells, 0.f), g_map(cells, 0.f);
  const int blocks = std::max(1, pruned.prompt.guide_blocks), sv = pruned.prompt.sheet_vision_count;
  if (int(pruned.prompt.vision_rows.size()) >= sv + blocks * cells && !pruned.prompt.attn_l24.empty()) {
    for (int b = 0; b < blocks; ++b)
      for (int k = 0; k < cells; ++k) {
        const int row = pruned.prompt.vision_rows[sv + b * cells + k];
        g24[k] += pruned.prompt.attn_l24[row] / float(blocks);
        g40[k] += pruned.prompt.attn_l40[row] / float(blocks);
      }
  }
  const std::vector<float> n24 = p95_norm(g24), n40 = p95_norm(g40);
  for (int k = 0; k < cells; ++k) g_map[k] = 0.5f * (n24[k] + n40[k]);

  const float rho = options.codec_opsd.video_drop.value_or(0.70f), sigma = options.codec_opsd.pcrg_sigma;
  const engine::PcrgAssignment asgn = engine::pcrg_assign(r_map, g_map, ph, pw, rho, sigma);
  g0.keep.resize(std::size_t(g0.t) * cells);
  g0.cache.resize(std::size_t(g0.t) * cells);
  for (int tf = 0; tf < g0.t; ++tf) {
    std::copy(asgn.keep_mask.begin(), asgn.keep_mask.end(), g0.keep.begin() + std::size_t(tf) * cells);
    std::copy(asgn.cache_mask.begin(), asgn.cache_mask.end(), g0.cache.begin() + std::size_t(tf) * cells);
  }
  apply_ref_mask_override(g0, options.codec_opsd.ref_mask, geometry.guides[0].frames, true);
  model::Request req = engine::pack(pruned, eff, options.pack);
  log("pcrg", std::format("grid={}x{} rho={:.2f} sigma={:.2f} keep={} ({:.1f}%) cache={} ({:.1f}%) prune={} ({:.1f}%) rows={} reusable_begin={}",
                          ph, pw, rho, sigma, asgn.keep_count, 100.0 * asgn.keep_count / cells,
                          asgn.cache_count, 100.0 * asgn.cache_count / cells,
                          asgn.prune_count, 100.0 * asgn.prune_count / cells, req.layout.rows, req.layout.reusable_begin));
  return req;
}

model::Request pack_gaze(const engine::Encoded& encoded, const engine::GazeSet& gazes, double gaze_ms,
                         const tela_inputs& eff, const engine::Geometry& geometry, const model::Options& options) {
  engine::Encoded pruned = encoded;
  if (pruned.sheets.empty()) {
    if (!gazes.sheets.empty()) pruned.sheet.keep = gazes.sheets[0].keep;
  } else {
    for (std::size_t i = 0; i < std::min(pruned.sheets.size(), gazes.sheets.size()); ++i)
      pruned.sheets[i].keep = gazes.sheets[i].keep;
  }
  for (std::size_t i = 0; i < std::min(pruned.guides.size(), gazes.guides.size()); ++i)
    pruned.guides[i].keep = gazes.guides[i].keep;
  if (pruned.guides.size() == 1 && !geometry.guides[0].is_prompt_only)
    apply_ref_mask_override(pruned.guides[0], options.codec_opsd.ref_mask, geometry.guides[0].frames, false);
  model::Request req = engine::pack(pruned, eff, options.pack);
  int sh_kept = 0, sh_tot = 0, gd_kept = 0, gd_tot = 0;
  for (const engine::Gaze& gz : gazes.sheets) sh_kept += gz.kept_count(), sh_tot += gz.total_count();
  for (const engine::Gaze& gz : gazes.guides) gd_kept += gz.kept_count(), gd_tot += gz.total_count();
  log("codec_opsd", std::format("gaze_ms={:.1f} sheet={}/{} guide={}/{} text={} total_rows={} ref=[{},{})",
                                gaze_ms, sh_kept, sh_tot, gd_kept, gd_tot,
                                int(pruned.prompt.tags.size()), req.layout.rows, req.layout.ref_video_begin,
                                req.layout.ref_video_end));
  return req;
}

std::vector<engine::RefModBlock> open_refmod_blocks(std::span<const refmod::Spec> specs, bool allow_audio) {
  std::vector<engine::RefModBlock> blocks;
  int total_tokens = 0;
  for (const refmod::Spec& spec : specs) {
    engine::check_file(spec.path, "RefMod");
    const std::vector<refmod::Item> items = refmod::load(spec.path, spec.filter);
    for (const refmod::Item& item : items) {
      if (item.kind == refmod::Kind::audio && !allow_audio) continue;
      const std::optional<std::vector<float>> weakened = refmod::weaken(item, spec.strength);
      if (!weakened) continue;
      for (int c = 0; c < spec.copies; ++c) {
        blocks.push_back(engine::RefModBlock{item.kind, item.t, item.h, item.w, *weakened});
        total_tokens += item.token_count();
      }
    }
  }
  if (!specs.empty())
    log("refmod", std::format("files={} blocks={} tokens={}", specs.size(), blocks.size(), total_tokens));
  return blocks;
}

engine::Encoders make_encoders(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               EncodeContext ctx) {
  return {
      .prepare = [&opts, &model, &codecs, ctx](const tela_inputs& in, const engine::Geometry& g, bool np, bool nsh,
                                               bool ng, bool ns, bool nkf) {
        int pf = 0;
        for (const engine::GuideGeometry& gg : g.guides)
          pf += (ctx.prompt_frames > 0) ? std::min(gg.frames, ctx.prompt_frames) : gg.frames;
        const std::size_t need = codecs.encode_scratch_bytes(g, np, nsh, ng, ns, nkf);
        const std::size_t floor = np ? ((std::size_t(2200) << 20) + std::size_t(pf / 24) * (std::size_t(40) << 20)) : 0;
        ensure_vram(model, opts.device, opts.vram_budget_bytes, ctx.stream, std::max(need, floor),
                    std::size_t(512) << 20);
        codecs.start_prep(in, g, ng, ns);
      },
      .should_overlap = [&codecs] { return codecs.should_overlap_encode(); },
      .set_overlap = [&codecs](bool active) { codecs.set_encode_overlap(active); },
      .prompt = [&opts, &model, &codecs, ctx](const tela_inputs& in, const engine::Geometry& g) {
        engine::Geometry pg = g;
        if (ctx.prompt_frames > 0)
          for (engine::GuideGeometry& gg : pg.guides) gg.frames = std::min(gg.frames, ctx.prompt_frames);
        return codecs.encode_prompt(in, pg, model.arena, ctx.stream, opts.is_cache, ctx.gazes,
                                    ctx.capture_saliency, ctx.picture_label, ctx.keyframes);
      },
      .sheets = [&model, &codecs, ctx](const tela_inputs& in, const engine::Geometry& g) {
        return codecs.encode_sheets(in, g, model.arena, ctx.stream);
      },
      .guides = [&model, &codecs, ctx](const tela_inputs& in, const engine::Geometry& g) {
        return codecs.encode_guides(in, g, model.arena, ctx.stream);
      },
      .sound = [&model, &codecs, ctx](const tela_inputs& in, const engine::Geometry& g) {
        return codecs.encode_sound(in, g, model.arena, ctx.stream);
      },
      .keyframes = [&model, &codecs, ctx](const engine::KeyframeInputs& kf, const engine::Geometry& g) {
        return codecs.encode_keyframes(kf, g, model.arena, ctx.stream);
      },
  };
}

engine::Prompt prompt_for_window(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                 const RenderState& s, const EncodeContext& ctx, const char* prompt_text,
                                 int window_index = -1) {
  tela_inputs in = s.eff;
  in.prompt = prompt_text;
  engine::Geometry g = s.geometry;
  if (ctx.prompt_frames > 0)
    for (engine::GuideGeometry& gg : g.guides) gg.frames = std::min(gg.frames, ctx.prompt_frames);
  ensure_vram(model, opts.device, opts.vram_budget_bytes, ctx.stream,
              codecs.encode_scratch_bytes(g, true, false, false, false, false), std::size_t(512) << 20);
  return codecs.encode_prompt(in, g, model.arena, ctx.stream, opts.is_cache, ctx.gazes, false, ctx.picture_label,
                              ctx.keyframes, window_index);
}

ConditioningResult run_conditioning(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                    engine::Cache& cache, cudaStream_t stream, RenderState& s,
                                    engine::RenderResult& out) {
  ConditioningResult cond;
  cond.has_guide = s.geometry.has_any_vae_guide();
  cond.is_pcrg = cond.has_guide && (opts.codec_opsd.mode == engine::RefTokensMode::pcrg);

  const auto mark = Clock::now();
  if (!s.wplan.is_windowed() && cond.has_guide && opts.codec_opsd.is_enabled && !cond.is_pcrg) {
    const auto g0 = Clock::now();
    cond.gazes = codecs.gaze(s.eff, s.geometry, opts.codec_opsd);
    cond.gaze_ms = since_ms(g0);
  }

  const int prompt_frames = s.wplan.is_windowed() ? engine::window_pixel_frames(s.wplan.window_t) : 0;
  const EncodeContext ctx{
      .stream = stream,
      .gazes = (cond.gazes && opts.codec_opsd.is_vlm_drop) ? &*cond.gazes : nullptr,
      .keyframes = s.keyframes.empty() ? nullptr : &s.keyframes,
      .prompt_frames = prompt_frames,
      .capture_saliency = prompt_frames == 0 && opts.codec_opsd.mode == engine::RefTokensMode::pcrg,
      .picture_label = model.weights.has_audio ? model::prompt_format::k_video_picture_label
                                               : model::prompt_format::k_image_picture_label,
  };
  const engine::Encoders encoders = make_encoders(opts, model, codecs, ctx);
  const engine::Cache::Result encoded =
      cache.refresh(s.eff, s.geometry, !opts.is_cache, ctx.keyframes,
                    {ctx.prompt_frames, ctx.gazes != nullptr, ctx.capture_saliency}, &encoders);
  out.encode_ms = since_ms(mark), out.is_cache_hit = encoded.is_hit;
  if (s.relay.fn) {
    s.relay.base.encode_ms = out.encode_ms;
    s.relay.emit(TELA_STAGE_ENCODE_DONE, out.encode_ms);
  }
  s.prompt_ms = encoded.prompt_ms, s.sheet_ms = encoded.sheet_ms, s.guide_ms = encoded.guide_ms,
  s.sound_ms = encoded.sound_ms, s.keyframe_ms = encoded.keyframe_ms;
  cond.cached_encoded = &encoded.encoded;

  if (s.eff.cfg_scale > 1.0f) {
    const auto neg_t0 = Clock::now();
    cond.cfg_encoded = encoded.encoded;
    cond.cfg_encoded->prompt_neg =
        prompt_for_window(opts, model, codecs, s, ctx, s.eff.prompt_neg ? s.eff.prompt_neg : "");
    const double neg_ms = since_ms(neg_t0);
    s.prompt_ms += neg_ms, out.encode_ms += neg_ms;
  }
  return cond;
}

std::vector<engine::Prompt> window_prompts(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                                           RenderState& s, cudaStream_t stream, engine::RenderResult& out) {
  std::vector<engine::Prompt> win_prompts;
  if (!s.eff.prompt) return win_prompts;
  const std::string_view prompt_sv(s.eff.prompt);
  const engine::PromptBeats beats = engine::split_prompt_for_windows(prompt_sv, s.wplan, !opts.is_window_rope_global);
  const int n_win = int(s.wplan.windows.size());
  if (!beats.had_separator && prompt_sv.find("||") != std::string_view::npos) {
    warn("prompt", std::format("contains `||` without surrounding whitespace; using the full prompt for all {} "
                               "windows (put spaces or newlines around `||` to split beats).",
                               n_win));
  } else if (beats.had_separator && beats.beat_count < 2) {
    warn("prompt", std::format("beat separator produced only {} non-empty beat; using the full prompt for all {} windows.",
                               beats.beat_count, n_win));
  } else if (beats.beat_count > 0 && beats.beat_count != n_win) {
    warn("prompt", std::format("has {} beats for {} context windows ({}).", beats.beat_count, n_win,
                               beats.beat_count > n_win ? "trailing beats will be dropped"
                                                        : "last beat will repeat for remaining windows"));
  }
  const bool has_beats = beats.texts.size() == s.wplan.windows.size();
  const bool has_scoped_refs =
      std::any_of(s.geometry.guides.begin(), s.geometry.guides.end(),
                  [](const engine::GuideGeometry& gg) { return gg.window_mask != 0; }) ||
      std::any_of(s.geometry.sheets.begin(), s.geometry.sheets.end(),
                  [](const engine::SheetGeometry& sh) { return sh.window_mask != 0; });
  if (!has_beats && !has_scoped_refs) return win_prompts;

  const EncodeContext ctx{
      .stream = stream,
      .gazes = nullptr,
      .keyframes = s.keyframes.empty() ? nullptr : &s.keyframes,
      .prompt_frames = engine::window_pixel_frames(s.wplan.window_t),
      .capture_saliency = false,
      .picture_label = model.weights.has_audio ? model::prompt_format::k_video_picture_label
                                               : model::prompt_format::k_image_picture_label,
  };
  const auto sp_t0 = Clock::now();
  win_prompts.reserve(s.wplan.windows.size());
  for (std::size_t wi = 0; wi < s.wplan.windows.size(); ++wi) {
    const char* text = has_beats ? beats.texts[wi].c_str() : s.eff.prompt;
    win_prompts.push_back(prompt_for_window(opts, model, codecs, s, ctx, text, int(wi)));
  }
  const double sp_ms = since_ms(sp_t0);
  s.prompt_ms += sp_ms, out.encode_ms += sp_ms;
  log("context_window_prompts", std::format("windows={} ms={:.1f}", win_prompts.size(), sp_ms));
  return win_prompts;
}

void encode_control(const model::Options& opts, model::Model& model, engine::Codecs& codecs, RenderState& s,
                    cudaStream_t stream, engine::RenderResult& out) {
  if (opts.controlnet.empty()) return;
  if (opts.control.empty())
    throw engine::ValidationError("controlnet: --controlnet needs --control <image|video>", "control");
  const auto c0 = Clock::now();
  const engine::Geometry& g = s.geometry;
  const engine::ControlFrames cf = engine::load_control_frames(opts.control, g.frames, g.width, g.height);
  ensure_vram(model, opts.device, opts.vram_budget_bytes, stream,
              codecs.canvas_encode_scratch_bytes(g.frames, g.height, g.width), std::size_t(512) << 20);
  s.control_latent = codecs.encode_canvas(cf.rgb.data(), cf.frames, cf.height, cf.width, model.arena, stream);
  log("controlnet", std::format("control={} src={}x{}x{} canvas={}x{}x{} held_last={} strength={:g} start={:g} end={:g} ms={:.0f}",
                                parse::utf8_from_path(opts.control.filename()), cf.src_width, cf.src_height, cf.src_frames,
                                cf.width, cf.height, cf.frames, cf.held_last, opts.controlnet.schedule.strength,
                                opts.controlnet.schedule.start, opts.controlnet.schedule.end, since_ms(c0)));
  out.encode_ms += since_ms(c0);
}

}

void encode_guide_clips(const model::Options& opts, model::Model& model, engine::Codecs& codecs, RenderState& s,
                        cudaStream_t stream, engine::RenderResult& out) {
  if (opts.guide_clips.empty()) return;
  const auto g0 = Clock::now();
  const engine::Geometry& g = s.geometry;
  s.guide_clip_keyframes.clear();
  s.guide_clip_keyframes.reserve(opts.guide_clips.size());
  for (const engine::GuideClipSpec& spec : opts.guide_clips) {
    const engine::Clip clip = engine::read_clip(spec.path, spec.max_frames, 24.0);
    if (clip.count <= 0) throw std::runtime_error("extend: video has no frames");
    const int raw_frames = spec.max_frames > 0 ? std::min(clip.count, spec.max_frames) : clip.count;
    if (clip.width != g.width || clip.height != g.height) {
      warn("extend", std::format("rescaling {} from {}x{} to {}x{}",
                                 parse::utf8_from_path(spec.path.filename()), clip.width, clip.height, g.width,
                                 g.height));
    }
    const int snapped = engine::snap_guide_frames(raw_frames);
    if (snapped != raw_frames) {
      warn("extend", std::format("snapping {} from {} to {} frames (1 or 5+17k VAE grid)",
                                 parse::utf8_from_path(spec.path.filename()), raw_frames, snapped));
    }
    const int resolved = engine::resolve_guide_frame_index(spec.frame_index, g.frames, snapped);
    const engine::AudioMode eff_audio =
        model.weights.has_audio ? s.eff_pack.audio_mode : engine::AudioMode::none;
    const bool want_audio =
        spec.include_audio && eff_audio != engine::AudioMode::none && g.audio_t > 0 && !clip.audio.empty() &&
        clip.audio_samples > 0 && clip.audio_rate > 0;
    if (spec.mode == engine::AnchorMode::mask)
      engine::validate_mask_bridge_span(resolved, snapped, g.frames, want_audio);
    const engine::ControlFrames cf =
        engine::fit_control_frames(clip.frames.data(), snapped, clip.width, clip.height, snapped, g.width, g.height);
    ensure_vram(model, opts.device, opts.vram_budget_bytes, stream,
                codecs.canvas_encode_scratch_bytes(snapped, g.height, g.width), std::size_t(512) << 20);
    engine::Keyframe kf;
    kf.frame_index = resolved;
    kf.latent = codecs.encode_canvas(cf.rgb.data(), snapped, g.height, g.width, model.arena, stream);
    kf.t = engine::latent_frames(snapped);
    kf.h = g.height / 16;
    kf.w = g.width / 16;
    kf.is_mask_bridge = (spec.mode == engine::AnchorMode::mask);
    if (want_audio) {
      if (spec.mode == engine::AnchorMode::mask) {
        const int want_steps = (snapped / 3) * 5;
        kf.audio_latent = codecs.encode_audio_ref_aligned(clip.audio.data(), clip.audio_samples, 2, clip.audio_rate,
                                                          want_steps, model.arena, stream);
        kf.audio_t = want_steps;
      } else {
        const int max_samples = std::max(1, int(std::llround(double(snapped) * double(clip.audio_rate) / 24.0)));
        const int use_samples = std::min(clip.audio_samples, max_samples);
        auto [a_lat, a_steps] = codecs.encode_audio_ref(clip.audio.data(), use_samples, 2, clip.audio_rate,
                                                        model.arena, stream);
        kf.audio_latent = std::move(a_lat);
        kf.audio_t = a_steps;
      }
    }
    s.guide_clip_keyframes.push_back(std::move(kf));
  }
  const double gc_ms = since_ms(g0);
  s.keyframe_ms += gc_ms;
  out.encode_ms += gc_ms;
  log("extend", std::format("count={} ms={:.0f}", s.guide_clip_keyframes.size(), gc_ms));
}

void pack_request_from_encoded(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               const engine::Encoded& encoded, bool has_guide, bool is_pcrg,
                               const engine::GazeSet* gazes, double gaze_ms, std::size_t eff_budget_bytes,
                               cudaStream_t stream, RenderState& s, engine::RenderResult& out) {
  const auto mark = Clock::now();
  std::optional<engine::Encoded> augmented;
  const engine::Encoded* src_encoded = &encoded;
  if (s.canvas.active || !s.refmod_blocks.empty() || !s.guide_clip_keyframes.empty()) {
    augmented = encoded;
    if (s.canvas.active) augmented->canvas = s.canvas.encoded;
    if (!s.refmod_blocks.empty()) augmented->refmods = s.refmod_blocks;
    if (!s.guide_clip_keyframes.empty())
      augmented->keyframes.insert(augmented->keyframes.end(), s.guide_clip_keyframes.begin(),
                                  s.guide_clip_keyframes.end());
    src_encoded = &*augmented;
  }
  if (!s.geometry.standalone_audios.empty()) {
    const char* mode_name =
        s.eff_pack.audio_mode == engine::AudioMode::generate
            ? "generate"
            : (s.eff_pack.audio_mode == engine::AudioMode::forced
                   ? "forced"
                   : (s.eff_pack.audio_mode == engine::AudioMode::locked_latent ? "locked_latent" : "none"));
    log("audio_refs", std::format("count={} mode={} ref_t={}", s.geometry.standalone_audios.size(), mode_name,
                                  s.geometry.total_ref_audio_t()));
  }
  if (!s.wplan.is_windowed()) {
    if (opts.window_frames > 0) {
      warn("window", std::format("--window-frames {} collapses to a single pass for this {}-frame clip (window covers "
                                 "the full clip); rendering single-pass.",
                                 opts.window_frames, s.geometry.frames));
    }
    model::Options pack_opts = opts;
    pack_opts.pack = s.eff_pack;
    s.request = is_pcrg ? pack_pcrg(*src_encoded, s.eff, s.geometry, pack_opts)
                        : (gazes ? pack_gaze(*src_encoded, *gazes, gaze_ms, s.eff, s.geometry, pack_opts)
                                 : engine::pack(*src_encoded, s.eff, s.eff_pack));
    s.request.control_latent = std::move(s.control_latent);
    s.request.control = opts.controlnet.schedule;
    s.request.spectral = opts.spectral;
    model::coarse::check_request(s.request);
    out.pack_ms += since_ms(mark);
    return;
  }
  if (opts.spectral.active()) throw engine::ValidationError("spectral: is incompatible with windowed mode", "spectral");

  const std::vector<engine::Prompt> win_prompts = window_prompts(opts, model, codecs, s, stream, out);
  s.wpacked = engine::pack_windows(*src_encoded, s.eff, s.eff_pack, s.wplan, opts.is_window_rope_global, win_prompts);
  const int steps = std::max(1, int(s.wpacked.base_request.sigmas.size()) - 1);
  s.window_schedule = engine::resolve_window_schedule(opts.window_blend, steps, has_guide);
  const std::string blend_label = format_window_blend(opts.window_blend);
  const int carry_tok = s.window_schedule.seq_steps <= 0
                            ? 0
                            : (s.window_schedule.carry_tokens > 0 ? s.window_schedule.carry_tokens : s.wplan.overlap_t);
  const int carry_f = carry_tok > 0 ? engine::window_pixel_frames(carry_tok) : 0;
  log("context_window",
      std::format("mode={} total_t={} ({}f) W={} ({}f) S={} O={} windows={} rope={} blend={} seq_steps={}/{} carry={}({}f)",
                  s.wplan.auto_windowed ? "auto" : "explicit", s.geometry.video_t, s.geometry.frames,
                  s.wplan.window_t, engine::window_pixel_frames(s.wplan.window_t), s.wplan.stride_t, s.wplan.overlap_t,
                  s.wplan.windows.size(), opts.is_window_rope_global ? "global" : "local", blend_label,
                  s.window_schedule.seq_steps, steps, carry_tok, carry_f));
  if (s.wplan.auto_windowed) {
    const double need_gib = double(s.wplan.est_single_pass_bytes) / double(std::size_t(1) << 30);
    const double bud_gib = double(eff_budget_bytes) / double(std::size_t(1) << 30);
    const bool is_int4 = model.profile.precision.weights == linear::Format::int4 ||
                         model.profile.precision.weights == linear::Format::nvfp4;
    warn("context_window",
         std::format("auto-windowing enabled (single-pass needs ~{:.1f} GiB > {:.1f} GiB VRAM budget; {} windows of "
                     "{}f, blend={}). Tip: separate per-window prompt beats with `||` (or `|`) so each window gets "
                     "its own prompt.{}",
                     need_gib, bud_gib, s.wplan.windows.size(), engine::window_pixel_frames(s.wplan.window_t),
                     blend_label,
                     is_int4 ? " Lower --size/--frames or raise --vram-budget for single-pass."
                             : " Consider --quant dit=w4a8 with an INT4/W4A4 checkpoint (~11.0 GiB) or lower "
                               "--size/--frames for single-pass."));
  }

  const std::vector<engine::WindowPins> pins = engine::plan_window_pins(s.wplan, s.window_schedule);
  s.ctx_windows.clear();
  s.ctx_windows.reserve(s.wplan.windows.size());
  for (std::size_t wi = 0; wi < s.wplan.windows.size(); ++wi) {
    const auto& w = s.wplan.windows[wi];
    s.ctx_windows.push_back({std::move(s.wpacked.windows[wi].layout), std::move(s.wpacked.windows[wi].cond_video),
                             std::move(s.wpacked.windows[wi].cond_audio), w.video_begin, w.video_len,
                             w.audio_begin, w.audio_len, w.video_weights, w.audio_weights,
                             std::move(s.wpacked.windows[wi].text), pins[wi].video, pins[wi].audio});
  }
  const auto& br = s.wpacked.base_request;
  s.request.video_t = br.video_t, s.request.video_h = br.video_h, s.request.video_w = br.video_w;
  s.request.audio_t = br.audio_t, s.request.audio_scale = br.audio_scale;
  out.pack_ms += since_ms(mark);
}

namespace {

void pack_request(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                  const ConditioningResult& cond, std::size_t eff_budget_bytes, cudaStream_t stream, RenderState& s,
                  engine::RenderResult& out) {
  pack_request_from_encoded(opts, model, codecs, cond.source(), cond.has_guide, cond.is_pcrg,
                            cond.gazes ? &*cond.gazes : nullptr, cond.gaze_ms, eff_budget_bytes, stream, s, out);
  const bool stage1_two = s.two_stage.active;
  const int stop_step = stage1_two ? s.two_stage.stage1_stop_after_step : opts.stop_after_step;
  if (!s.wplan.is_windowed()) {
    s.request.dwd_adapter = stage1_two ? std::filesystem::path{} : opts.dwd_adapter;
    s.request.stop_after_step = stop_step;
  } else {
    s.wpacked.base_request.dwd_adapter = stage1_two ? std::filesystem::path{} : opts.dwd_adapter;
    s.wpacked.base_request.stop_after_step = stop_step;
  }
}

void check_audio_fields(const float* audio, int samples, int rate, int channels) {
  if (audio && (samples <= 0 || rate <= 0 || channels <= 0))
    throw std::runtime_error("inputs: the audio has no samples, rate or channels");
}

}

void check_inputs(const tela_inputs& in) {
  if (in.request) return;
  const std::vector<tela_video> guides = engine::input_guides(in);
  for (std::size_t i = 0; i < guides.size(); ++i) {
    const tela_video& g = guides[i];
    if (!g.rgb || g.frames <= 0 || g.width <= 0 || g.height <= 0)
      throw std::runtime_error(guides.size() == 1 ? "inputs: the guide is missing or empty"
                                                  : "inputs: guide " + std::to_string(i + 1) + " is missing or empty");
    check_audio_fields(g.audio, g.audio_samples, g.audio_rate, g.audio_channels);
  }
  if (in.sheet_count < 0) throw std::runtime_error("inputs: sheet_count must be non-negative");
  if (in.sheet_count > 0 || in.sheet || in.sheet_width > 0 || in.sheet_height > 0) {
    if (in.sheet_count > 0 && !in.sheets) throw std::runtime_error("inputs: sheets pointer is null");
    const std::vector<tela_picture> sheets = engine::input_sheets(in);
    for (std::size_t i = 0; i < sheets.size(); ++i)
      if (!sheets[i].rgb || sheets[i].width <= 0 || sheets[i].height <= 0)
        throw std::runtime_error(sheets.size() == 1 ? "inputs: the sheet is missing or empty"
                                                    : "inputs: sheet " + std::to_string(i + 1) + " is missing or empty");
  }
  if (!in.prompt) throw std::runtime_error("inputs: the prompt is missing");
  const std::vector<tela_audio_ref> audios = engine::input_audios(in);
  for (std::size_t i = 0; i < audios.size(); ++i) {
    const tela_audio_ref& a = audios[i];
    if (!a.pcm || a.samples <= 0 || a.rate <= 0 || a.channels <= 0)
      throw std::runtime_error(audios.size() == 1
                                   ? "inputs: the audio has no samples, rate or channels"
                                   : "inputs: audio ref " + std::to_string(i + 1) + " has no samples, rate or channels");
  }
  if (!std::isfinite(in.cfg_scale) || in.cfg_scale < 0.f)
    throw std::runtime_error("inputs: cfg_scale must be finite and >= 0");
}

engine::WindowPlan plan_h3_windows(const model::Options& opts, const model::Model& model, const engine::Geometry& g,
                                   std::span<const engine::RefModBlock> refmods, const plan::Settings& attn, int steps,
                                   float cfg_scale, bool has_dwd) {
  return engine::plan_windows(
      g.video_t, g.audio_t, g.total_ref_audio_t(), opts.window_frames, opts.window_overlap,
      [&](int win_t) -> engine::WindowFit {
        const engine::WindowTokenEstimate est =
            engine::estimate_window_tokens(g, refmods, win_t, opts.guide_clips);
        if (!engine::window_tokens_fit_int(est, 1024)) return {false, 0};
        const model::FitEstimate fe = model::estimate_fit(
            model, int(1024 + est.media_tokens), 1024, int(est.ref_video_tokens), int(est.media_tokens),
            est.latent_floats, steps, attn, cfg_scale > 1.0f, has_dwd, !opts.controlnet.path.empty(),
            model::guidance::workspace_bytes(opts.pack.guidance, est.latent_floats, cfg_scale > 1.0f));
        return {fe.fits, fe.peak_bytes};
      });
}

void resolve_inputs(const model::Options& opts, const model::Model& model, RenderState& s) {
  if (!opts.first_frame.empty()) {
    engine::check_file(opts.first_frame, "first_frame");
    s.first_frame_pic = engine::read_picture(opts.first_frame);
    s.keyframes.first = {s.first_frame_pic.rgb.data(), s.first_frame_pic.width, s.first_frame_pic.height, 0.0};
  }
  if (!opts.last_frame.empty()) {
    engine::check_file(opts.last_frame, "last_frame");
    if (!opts.first_frame.empty() && same_file_path(opts.first_frame, opts.last_frame)) {
      s.keyframes.last = s.keyframes.first;
    } else {
      s.last_frame_pic = engine::read_picture(opts.last_frame);
      s.keyframes.last = {s.last_frame_pic.rgb.data(), s.last_frame_pic.width, s.last_frame_pic.height, 0.0};
    }
  }
  for (const engine::GuideClipSpec& gc : opts.guide_clips) engine::check_file(gc.path, "extend");
  if (!opts.guide_clips.empty()) {
    // --extend canvas = clip 1
    // unless --size/--megapixels/--canvas override
    const engine::ClipProbe probe = engine::probe_clip(opts.guide_clips.front().path);
    s.eff_pack.extend_width = probe.width, s.eff_pack.extend_height = probe.height;
  }
  engine::inpaint::CanvasMedia cm;
  prepare_canvas(opts, s.eff_pack, s.eff, s.canvas, cm);
  if (s.canvas.active &&
      std::any_of(opts.guide_clips.begin(), opts.guide_clips.end(),
                  [](const engine::GuideClipSpec& gc) { return gc.mode == engine::AnchorMode::mask; }))
    throw engine::ValidationError("--extend cannot be combined with --canvas (use --extend <clip>:soft)", "extend");
  engine::resolve_render_audio(s.eff, s.eff_pack, opts.has_explicit_audio_mode, s.canvas.audio, cm, s.canvas.frames,
                               !s.canvas.encoded.audio_latent.empty());
  if (s.eff_pack.audio_mode == engine::AudioMode::none) strip_audio(s);
  if (!opts.refmods.empty()) {
    const bool allow_audio =
        model.weights.has_audio && s.eff_pack.audio_mode != engine::AudioMode::none && s.eff.frames != 1;
    s.refmod_blocks = open_refmod_blocks(opts.refmods, allow_audio);
    s.eff_pack.visual_refmod_count = int(std::count_if(
        s.refmod_blocks.begin(), s.refmod_blocks.end(),
        [](const engine::RefModBlock& b) { return b.kind != refmod::Kind::audio; }));
  }
  if (!s.eff_pack.pins.empty()) {
    const std::vector<tela_picture> sheets = engine::input_sheets(s.eff);
    for (std::size_t i = 0; i < std::min(sheets.size(), s.eff_pack.pins.size()); ++i)
      if (s.eff_pack.pins[i] >= 0) s.keyframes.pinned.push_back(sheets[i]);
  }
  s.geometry = engine::geometry(s.eff, s.eff_pack, s.keyframes.empty() ? nullptr : &s.keyframes);
  // inherited branch only:
  // no other branch can claim it
  if (s.geometry.extend_canvas_inherited)
    log("extend", std::format("geometry source={}x{} (pass --size to override)", s.geometry.width,
                              s.geometry.height));
  if (s.eff_pack.is_lock_video) {
    if (!model.weights.has_audio)
      throw engine::ValidationError("dub: --dub is not supported on image-only checkpoints without audio", "dub");
    if (s.geometry.frames <= 1 || s.geometry.audio_t <= 0)
      throw engine::ValidationError("dub: --dub requires a multi-frame video (--frames >= 5)", "dub");
  }
  if (s.eff_pack.guidance.needs_cfg() && s.eff.cfg_scale <= 1.0f)
    throw engine::ValidationError(
        "guidance: --guidance stages (zero-star, apg, tcfg, norm) require --cfg > 1.0", "guidance");
  if (s.eff_pack.guidance.has_slg() && !opts.controlnet.path.empty())
    throw engine::ValidationError(
        "guidance: --slg cannot be combined with --controlnet (skipped layers have no residual to inject into)",
        "slg");
  if (s.geometry.frames == 1) {
    if (!opts.guide_clips.empty())
      throw engine::ValidationError("--extend requires video generation (--frames >= 5)", "extend");
    s.eff_pack.audio_mode = engine::AudioMode::none;
    strip_audio(s);
  }
  if (opts.latent_upscaler.active()) check_two_stage_upfront(opts, model, s);
  const int steps = std::max(1, int(s.eff_pack.knots.size()) - 1);
  const int stop_step = s.two_stage.active ? s.two_stage.stage1_stop_after_step : opts.stop_after_step;
  if (stop_step > 0 && stop_step >= steps)
    throw engine::ValidationError(std::format("stop-after-step={} must be < total steps ({})", stop_step, steps),
                                  "stop-after-step");
  if (s.eff_pack.resume_step > 0 && s.eff_pack.resume_step >= steps)
    throw engine::ValidationError(
        std::format("resume-step={} must be < total steps ({})", s.eff_pack.resume_step, steps), "resume-step");
  s.wplan = plan_h3_windows(opts, model, s.geometry, s.refmod_blocks, s.eff_attn, steps, s.eff.cfg_scale,
                            !opts.dwd_adapter.empty() && !s.two_stage.active);
  if (opts.spectral.active()) {
    if (s.wplan.is_windowed()) throw engine::ValidationError("spectral: is incompatible with windowed mode", "spectral");
    model::coarse::check_shape(opts.spectral, s.geometry.video_t, s.geometry.height / model::latent_pixels,
                               s.geometry.width / model::latent_pixels, steps);
  }
  if (!opts.controlnet.path.empty() && s.wplan.is_windowed())
    throw std::runtime_error("controlnet: this render needs context windowing, which --controlnet does not support yet; "
                             "lower --frames or --size, or raise --vram-budget");
  if (s.wplan.is_windowed() && opts.latent_upscaler.active() &&
      opts.latent_upscaler.mode == model::LatentUpscaleMode::split)
    throw engine::ValidationError(
        "latent-upscaler: split mode (:<S1>+<S2>) holds stage 1 at step S1 via --stop-after-step and cannot run with "
        "context windowing; use --window-frames 0, or :denoise=<d> / upscale-only with windows",
        "latent-upscaler");
  engine::check_render_compat(
      s.geometry, s.wplan,
      {.has_dwd_adapter = !opts.dwd_adapter.empty() && !s.two_stage.active,
       .cfg_scale = s.eff.cfg_scale,
       .keyframe_until = s.eff_pack.keyframe_until,
       .ref_tokens_mode = opts.codec_opsd.mode,
       .has_ref_mask = !opts.codec_opsd.ref_mask.empty(),
       .audio_mode = s.eff_pack.audio_mode,
       .audio_window = s.eff_pack.audio_window,
       .sampler = s.eff_pack.sampler,
       .window_blend = opts.window_blend,
       .steps = steps,
       .stop_after_step = stop_step,
       .has_guidance = !s.eff_pack.guidance.is_default(),
       .guide_clips = opts.guide_clips});
  if (s.relay.fn) {
    s.relay.base.frames = s.geometry.frames, s.relay.base.width = s.geometry.width, s.relay.base.height = s.geometry.height;
    s.relay.base.video_t = s.geometry.video_t, s.relay.base.video_h = s.geometry.height / 16,
    s.relay.base.video_w = s.geometry.width / 16;
    s.relay.emit(TELA_STAGE_ENCODE_START);
  }
}

void run_conditioning_and_pack(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               engine::Cache& cache, cudaStream_t stream, RenderState& s, engine::RenderResult& out) {
  const bool need_video_enc = s.geometry.has_any_vae_sheet() || s.geometry.has_any_vae_guide() ||
                              s.geometry.has_keyframes() || (s.canvas.active && s.canvas.encoded.latent.empty()) ||
                              !opts.controlnet.path.empty() || !opts.guide_clips.empty();
  const bool skip_decode = !opts.is_decode || opts.stop_after_step > 0;
  const bool use_dwd = !opts.dwd_adapter.empty();
  const bool need_image_dec = !skip_decode && !use_dwd && s.geometry.video_t == 1 && !opts.image_vae.empty();
  const bool guide_audio_possible = model.weights.has_audio && s.eff_pack.audio_mode != engine::AudioMode::none;
  const bool need_guide_clip_audio =
      guide_audio_possible && s.geometry.audio_t > 0 &&
      std::any_of(opts.guide_clips.begin(), opts.guide_clips.end(),
                  [](const engine::GuideClipSpec& gc) { return gc.include_audio; });
  const bool need_audio = s.geometry.has_any_vae_audio() ||
                          (!skip_decode && s.eff_pack.needs_audio_decode() && s.geometry.audio_t > 0) ||
                          (s.geometry.is_remake && s.geometry.audio_t > 0 && s.geometry.target_audio_samples > 0) ||
                          need_guide_clip_audio;
  codecs.check_required(need_video_enc, !skip_decode && !use_dwd && !need_image_dec && !s.eff_pack.is_lock_video,
                        need_image_dec, need_audio);

  ScopeGuard finish_codecs{[&] { codecs.finish_encode(); }};
  const std::size_t enc_need =
      codecs.has_resident_text() ? 0 : text_encoder::estimate_host_bytes(opts.text_encoder, opts.text_precision);
  if (enc_need > 0 &&
      os::plan_host_tier(enc_need, enc_need, vram::probe_host_budget(opts.device)) != os::HostTier::host_pinned)
    release_dit_host_pins(model, stream);

  const std::size_t eff_budget_bytes = effective_budget_bytes(model, opts.device, opts.vram_budget_bytes);
  const ConditioningResult cond = run_conditioning(opts, model, codecs, cache, stream, s, out);
  encode_canvas(opts, model, codecs, s.geometry, s.canvas, stream, out);
  if (s.two_stage.active && opts.latent_upscaler.mode != model::LatentUpscaleMode::upscale_only) {
    s.stage2_encoded = cond.source();
    s.stage2_gazes = cond.gazes;
    s.stage2_gaze_ms = cond.gaze_ms;
    s.stage2_has_guide = cond.has_guide;
    s.stage2_is_pcrg = cond.is_pcrg;
  }
  encode_control(opts, model, codecs, s, stream, out);
  encode_guide_clips(opts, model, codecs, s, stream, out);
  pack_request(opts, model, codecs, cond, eff_budget_bytes, stream, s, out);
}

}
