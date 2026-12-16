#include "models/h3/options.h"

#include "core/fetch.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/inpaint.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::model {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::named;
using parse::number;
using parse::positive;
using parse::set_opt_path;
using parse::set_path;
using parse::split;
using parse::split_pair;
using parse::toggle;
using parse::trim;

float parse_drop(std::string_view key, std::string_view value, std::string_view text) {
  const float drop = number<float>(key, value, text);
  if (!(drop > 0.f && drop < 1.f)) fail(key, value, "drop must be in (0, 1)");
  return drop;
}

struct ParseState {
  engine::RepeatState seen;
  bool has_knots = false;
  bool has_refmods = false;
  bool in_auto_preset = false;
};

int parse_nonneg_int(std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "auto" || low == "off") return 0;
  const int n = number<int>(key, value, value);
  if (n < 0) fail(key, value, "must be 0 or more");
  return n;
}

std::vector<float> parse_knots(std::string_view key, std::string_view value) {
  std::vector<float> out;
  for (const std::string_view piece : split(value, ',')) out.push_back(number<float>(key, value, piece));
  if (out.size() < 2) fail(key, value, "needs at least 2 values");
  if (out.front() > 1.f || out.back() < 0.f) fail(key, value, "every knot must be in [0, 1]");
  for (std::size_t i = 1; i < out.size(); ++i)
    if (!(out[i] < out[i - 1])) fail(key, value, "knots must strictly decrease");
  return out;
}

void apply_guidance(model::GuidanceConfig& dst, std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  if (low.empty())
    fail(key, value, "wanted off, linear, zero-star[:zero-init], apg[:eta[:norm_thresh[:momentum]]], tcfg, or norm=<f>[:pre|:post]");
  model::GuidanceConfig parsed;
  const std::vector<std::string_view> tokens = split(low, ',');
  bool has_mode = false, has_tcfg = false, has_norm = false;
  for (const std::string_view raw_tok : tokens) {
    const std::string_view tok = trim(raw_tok);
    if (tok.empty()) fail(key, value, "empty stage token");
    if (tok == "off" || tok == "none") {
      if (tokens.size() > 1) fail(key, value, "'off' cannot be combined with other stages");
      break;
    }
    if (tok == "tcfg") {
      if (has_tcfg) fail(key, value, "duplicate 'tcfg' stage");
      parsed.tcfg = true;
      has_tcfg = true;
    } else if (tok.starts_with("norm=")) {
      if (has_norm) fail(key, value, "duplicate 'norm' stage");
      const std::vector<std::string_view> parts = split(tok.substr(5), ':');
      if (parts.empty() || parts.size() > 2 || parts[0].empty()) fail(key, value, "wanted norm=<strength>[:pre|:post]");
      const float s = number<float>(key, value, parts[0]);
      if (!(s >= 0.f)) fail(key, value, "norm strength must be >= 0");
      if (parts.size() == 2) {
        if (parts[1] == "pre") parsed.cfg_norm_pre = true;
        else if (parts[1] != "post") fail(key, value, "norm modifier must be :pre or :post");
      }
      parsed.cfg_norm_strength = s;
      has_norm = true;
    } else {
      const std::vector<std::string_view> parts = split(tok, ':');
      if (parts[0] == "linear") {
        if (has_mode) fail(key, value, "duplicate CFG combine mode");
        if (parts.size() > 1) fail(key, value, "linear takes no modifiers");
        parsed.mode = model::CfgMode::linear;
        has_mode = true;
      } else if (parts[0] == "zero-star" || parts[0] == "zero_star") {
        if (has_mode) fail(key, value, "duplicate CFG combine mode");
        if (parts.size() > 2) fail(key, value, "too many modifiers for zero-star");
        if (parts.size() == 2 && parts[1] != "zero-init" && parts[1] != "zero_init")
          fail(key, value, "unknown zero-star modifier (wanted :zero-init)");
        parsed.mode = model::CfgMode::zero_star;
        parsed.zero_star_init_zero = parts.size() == 2;
        has_mode = true;
      } else if (parts[0] == "apg") {
        if (has_mode) fail(key, value, "duplicate CFG combine mode");
        if (parts.size() > 4) fail(key, value, "wanted apg[:eta[:norm_thresh[:momentum]]]");
        parsed.mode = model::CfgMode::apg;
        parsed.apg_eta = parts.size() >= 2 ? number<float>(key, value, parts[1]) : 1.f;
        parsed.apg_norm_threshold = parts.size() >= 3 ? number<float>(key, value, parts[2]) : 5.f;
        parsed.apg_momentum = parts.size() >= 4 ? number<float>(key, value, parts[3]) : 0.f;
        if (parsed.apg_norm_threshold < 0.f) fail(key, value, "apg norm_threshold must be >= 0");
        has_mode = true;
      } else {
        fail(key, value, "unknown stage '" + std::string(tok) + "'");
      }
    }
  }
  dst.mode = parsed.mode;
  dst.zero_star_init_zero = parsed.zero_star_init_zero;
  dst.apg_eta = parsed.apg_eta;
  dst.apg_norm_threshold = parsed.apg_norm_threshold;
  dst.apg_momentum = parsed.apg_momentum;
  dst.tcfg = parsed.tcfg;
  dst.cfg_norm_strength = parsed.cfg_norm_strength;
  dst.cfg_norm_pre = parsed.cfg_norm_pre;
}

std::uint64_t parse_slg_blocks(std::string_view key, std::string_view value, std::string_view blocks_sv) {
  if (blocks_sv.empty()) fail(key, value, "missing block indices before ':'");
  if (blocks_sv == "off" || blocks_sv == "none") fail(key, value, "'off' takes no modifiers");
  std::uint64_t mask = 0;
  for (const std::string_view raw_tok : split(blocks_sv, ',')) {
    const std::string_view tok = trim(raw_tok);
    if (tok.empty()) fail(key, value, "empty block index");
    const std::size_t dots = tok.find("..");
    int lo = 0, hi = 0;
    if (dots == std::string_view::npos) {
      lo = hi = number<int>(key, value, tok);
    } else {
      if (tok.find("..", dots + 2) != std::string_view::npos) fail(key, value, "invalid block range");
      lo = number<int>(key, value, trim(tok.substr(0, dots)));
      hi = number<int>(key, value, trim(tok.substr(dots + 2)));
      if (lo > hi) fail(key, value, "block range must satisfy start <= end");
    }
    if (lo < 0 || hi >= block_count)
      fail(key, value, "block index must be in [0, " + std::to_string(block_count - 1) + "]");
    for (int b = lo; b <= hi; ++b) mask |= (std::uint64_t(1) << b);
  }
  return mask;
}

void apply_slg(model::GuidanceConfig& dst, std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  if (low.empty()) fail(key, value, "wanted off or <blocks>[:scale=<f>][:range=<a..b>][:rescale=<0..1>]");
  model::GuidanceConfig parsed;
  if (low != "off" && low != "none") {
    const std::vector<std::string_view> parts = split(low, ':');
    parsed.slg_block_mask = parse_slg_blocks(key, value, trim(parts[0]));
    parsed.slg_scale = 3.f;
    bool has_scale = false, has_range = false, has_rescale = false;
    for (std::size_t i = 1; i < parts.size(); ++i) {
      const std::string_view mod = trim(parts[i]);
      const std::size_t eq = mod.find('=');
      if (mod.empty() || eq == std::string_view::npos || eq == 0 || eq + 1 == mod.size())
        fail(key, value, "wanted key=value modifier (scale, range, rescale)");
      const std::string_view mk = trim(mod.substr(0, eq)), mv = trim(mod.substr(eq + 1));
      if (mk == "scale") {
        if (has_scale) fail(key, value, "duplicate 'scale' modifier");
        const float s = number<float>(key, value, mv);
        if (!(s >= 0.f)) fail(key, value, "scale must be >= 0");
        parsed.slg_scale = s;
        has_scale = true;
      } else if (mk == "range") {
        if (has_range) fail(key, value, "duplicate 'range' modifier");
        const std::size_t sep = mv.find("..");
        if (sep == std::string_view::npos || mv.find("..", sep + 2) != std::string_view::npos)
          fail(key, value, "range must be <start>..<end> in [0, 1]");
        const float a = number<float>(key, value, trim(mv.substr(0, sep)));
        const float b = number<float>(key, value, trim(mv.substr(sep + 2)));
        if (!(a >= 0.f && b <= 1.f && a <= b)) fail(key, value, "range must satisfy 0 <= start <= end <= 1");
        parsed.slg_start = a;
        parsed.slg_end = b;
        has_range = true;
      } else if (mk == "rescale") {
        if (has_rescale) fail(key, value, "duplicate 'rescale' modifier");
        const float r = number<float>(key, value, mv);
        if (!(r >= 0.f && r <= 1.f)) fail(key, value, "rescale must be in [0, 1]");
        parsed.slg_rescale = r;
        has_rescale = true;
      } else {
        fail(key, value, "unknown slg modifier '" + std::string(mk) + "' (wanted scale, range, rescale)");
      }
    }
  }
  dst.slg_block_mask = parsed.slg_block_mask;
  dst.slg_scale = parsed.slg_scale;
  dst.slg_start = parsed.slg_start;
  dst.slg_end = parsed.slg_end;
  dst.slg_rescale = parsed.slg_rescale;
}

void apply_sampler(Options& options, std::string_view key, std::string_view value, const ParseState& state) {
  const std::string low = ascii_lower(value);
  const Sampler val = named(key, value, sampler_names, low);
  if (val != options.pack.sampler && !state.has_knots) options.pack.knots.clear();
  options.pack.sampler = val;
  options.sampler_name = low;
  options.has_explicit_sampler = true;
}

void apply_text_quant(Options& options, std::string_view raw_value, std::string_view type) {
  struct TextQuantSpec {
    std::string_view name;
    text_encoder::WeightPrecision precision;
    std::string_view default_file;
    bool is_explicit;
  };
  static constexpr TextQuantSpec k_specs[] = {
      {"auto", text_encoder::WeightPrecision::int8, k_text_int8_file, false},
      {"int8", text_encoder::WeightPrecision::int8, k_text_int8_file, true},
      {"int4", text_encoder::WeightPrecision::w4a8, k_text_w4a8_file, true},
      {"w4a8", text_encoder::WeightPrecision::w4a8, k_text_w4a8_file, true},
      {"w4a16", text_encoder::WeightPrecision::int4, k_text_int8_file, true},
      {"nvfp4", text_encoder::WeightPrecision::nvfp4, k_text_nvfp4_file, true},
      {"nvfp4a8", text_encoder::WeightPrecision::nvfp4a8, k_text_nvfp4_file, true},
      {"bf16", text_encoder::WeightPrecision::bf16, k_text_bf16_file, true},
  };
  for (const TextQuantSpec& sp : k_specs) {
    if (type != sp.name) continue;
    options.has_explicit_text_precision = sp.is_explicit;
    options.text_precision = sp.precision;
    if (!options.has_explicit_text_encoder) options.text_encoder = sp.default_file;
    return;
  }
  fail("quant", raw_value, "text must be one of auto int8 int4 w4a8 w4a16 nvfp4 nvfp4a8 bf16");
}

void apply_h3_quant(Options& options, std::string_view value) {
  const std::size_t eq = value.find('=');
  if (eq == std::string_view::npos || eq == 0 || eq + 1 == value.size() || value.find('=', eq + 1) != std::string_view::npos)
    fail("quant", value, "wanted <part>=<type> (parts: dit, attn, attn-dense, attn-sparse, vae-video-enc, vae-video-dec, text)");
  const std::string part = ascii_lower(value.substr(0, eq)), type = ascii_lower(value.substr(eq + 1));

  if (part == "vae-video-enc") {
    static constexpr std::pair<std::string_view, bool> k_enc[] = {{"int8", true}, {"fp16", false}};
    options.is_vae_encode_int8 = named("quant", value, k_enc, type);
  } else if (part == "vae-video-dec") {
    static constexpr std::pair<std::string_view, vae::DecodePrecision> k_dec[] = {
        {"int8", vae::DecodePrecision::int8},
        {"int8:bf16", vae::DecodePrecision::int8_bf16},
        {"int4", vae::DecodePrecision::int4},
        {"fp16", vae::DecodePrecision::fp16},
    };
    options.vae_decode_precision = named("quant", value, k_dec, type);
    options.has_explicit_vae_decode_precision = true;
    if (!options.has_explicit_video_vae_decode)
      options.video_vae_decode =
          (options.vae_decode_precision == vae::DecodePrecision::fp16) ? k_vae_fp16_file : k_vae_int8_file;
  } else if (part == "text") {
    apply_text_quant(options, value, type);
  } else {
    fail("quant", value, "unknown part '" + part + "' (must be one of dit attn attn-dense attn-sparse vae-video-enc vae-video-dec text)");
  }
}

void apply_ref_tokens(Options& options, std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "wanted full, codec[:drop], or pcrg[:drop[:sigma]]");
  const std::vector<std::string_view> parts = split(value, ':');
  const std::string mode = ascii_lower(parts[0]);
  auto& co = options.codec_opsd;
  if (mode == "full" || mode == "off") {
    if (parts.size() > 1) fail(key, value, "full takes no parameters");
    co.mode = engine::RefTokensMode::full, co.is_enabled = false, co.video_drop.reset();
  } else if (mode == "codec") {
    if (parts.size() > 2) fail(key, value, "wanted codec[:drop|threshold]");
    co.mode = engine::RefTokensMode::codec, co.is_enabled = true;
    if (parts.size() == 1 || parts[1].empty()) co.video_drop = 0.70f;
    else if (ascii_lower(parts[1]) == "threshold") co.video_drop.reset();
    else co.video_drop = parse_drop(key, value, parts[1]);
  } else if (mode == "pcrg") {
    if (parts.size() > 3) fail(key, value, "wanted pcrg[:drop[:sigma]]");
    co.mode = engine::RefTokensMode::pcrg, co.is_enabled = true, co.video_drop = 0.70f, co.pcrg_sigma = 0.40f;
    if (parts.size() >= 2 && !parts[1].empty()) co.video_drop = parse_drop(key, value, parts[1]);
    if (parts.size() == 3 && !parts[2].empty()) {
      const float sigma = number<float>(key, value, parts[2]);
      if (!(sigma >= 0.f && sigma <= 1.f)) fail(key, value, "sigma must be in [0, 1]");
      co.pcrg_sigma = sigma;
    }
  } else {
    fail(key, value, "wanted full, codec[:drop], or pcrg[:drop[:sigma]]");
  }
}

int parse_carry_frames(std::string_view key, std::string_view value, std::string_view part, bool allow_full) {
  const std::string low = ascii_lower(part);
  if (low == "auto" || (allow_full && low == "full")) return 0;
  const int carry = number<int>(key, value, part);
  if (carry < 5) fail(key, value, "carry_frames must be >= 5");
  return carry;
}

void apply_window_blend(Options& options, std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "wanted auto, average, pin[:carry_frames], or warmup[:steps[:carry_frames]]");
  const std::vector<std::string_view> parts = split(value, ':');
  const std::string mode = ascii_lower(parts[0]);
  engine::WindowBlend wb{};
  if (mode == "auto" || mode == "average") {
    if (parts.size() > 1) fail(key, value, mode + " takes no parameters");
    wb.mode = mode == "auto" ? engine::WindowBlendMode::auto_ : engine::WindowBlendMode::average;
  } else if (mode == "pin") {
    if (parts.size() > 2) fail(key, value, "wanted pin[:carry_frames]");
    wb.mode = engine::WindowBlendMode::pin;
    if (parts.size() == 2 && !parts[1].empty()) wb.carry_frames = parse_carry_frames(key, value, parts[1], true);
  } else if (mode == "warmup") {
    if (parts.size() > 3) fail(key, value, "wanted warmup[:steps[:carry_frames]]");
    wb.mode = engine::WindowBlendMode::warmup;
    if (parts.size() >= 2 && !parts[1].empty() && ascii_lower(parts[1]) != "auto") {
      const int st = number<int>(key, value, parts[1]);
      if (st == 0) fail(key, value, "use --window-blend average for 0 sequential steps");
      if (st < 0) fail(key, value, "steps must be >= 1");
      wb.seq_steps = st;
    }
    if (parts.size() == 3 && !parts[2].empty()) wb.carry_frames = parse_carry_frames(key, value, parts[2], false);
  } else {
    fail(key, value, "wanted auto, average, pin[:carry_frames], or warmup[:steps[:carry_frames]]");
  }
  options.window_blend = wb;
}

void apply_ref_lora(Options& options, std::string_view key, std::string_view value) {
  if (value == "none" || value == "off") {
    options.codec_opsd.lora.clear();
    return;
  }
  const std::size_t base_start = parse::path_modifier_start(value);
  const std::vector<std::string_view> tail = split(value.substr(base_start), ':');
  if (tail[0].empty() || tail.size() != 3 || ascii_lower(tail[2]) != "ref")
    fail(key, value, "wanted file[:strength[:fold|branch|ref]]");
  options.codec_opsd.lora = parse::path_from_utf8(value.substr(0, base_start + tail[0].size()));
  options.codec_opsd.lora_strength = !tail[1].empty() ? number<float>(key, value, tail[1]) : 1.f;
}

void apply_refmod(Options& options, std::string_view value, ParseState& state) {
  const std::string low = ascii_lower(value);
  if (low == "none" || low == "off") {
    options.refmods.clear();
    state.has_refmods = true;
    return;
  }
  const refmod::Spec spec = refmod::parse_spec(value);
  if (!state.has_refmods) options.refmods.clear();
  state.has_refmods = true;
  options.refmods.push_back(spec);
}

void apply_audio(Options& options, std::string_view key, std::string_view value) {
  static constexpr std::pair<std::string_view, engine::AudioMode> k_audio[] = {
      {"forced", engine::AudioMode::forced},
      {"generate", engine::AudioMode::generate},
      {"none", engine::AudioMode::none},
  };
  const std::string_view trimmed = trim(value);
  const std::size_t colon = trimmed.find(':');
  if (colon == std::string_view::npos) {
    options.pack.audio_mode = named(key, value, k_audio, ascii_lower(trimmed));
    options.pack.audio_window = {};
    options.has_explicit_audio_mode = true;
    return;
  }
  const engine::AudioMode mode = named(key, value, k_audio, ascii_lower(trimmed.substr(0, colon)));
  if (mode != engine::AudioMode::forced)
    fail(key, value, "audio window is only valid with forced audio (use forced:START-END or <path>:START-END)");
  const parse::TimeWindowMs win = parse::time_window_ms(key, value, trimmed.substr(colon + 1));
  options.pack.audio_mode = engine::AudioMode::forced;
  options.pack.audio_window = {win.start_ms, win.end_ms};
  options.has_explicit_audio_mode = true;
}

bool apply_h3_only_option(Options& options, std::string_view key, std::string_view value, ParseState& state) {
  if (key == "video-vae") {
    set_path(options.video_vae, key, value);
    options.has_explicit_video_vae = true;
  } else if (key == "video-vae-decode") {
    set_path(options.video_vae_decode, key, value);
    options.has_explicit_video_vae_decode = true;
    options.has_explicit_vae_decode_precision = false;
    if (options.vae_decode_precision == vae::DecodePrecision::int4 ||
        options.vae_decode_precision == vae::DecodePrecision::fp16)
      options.vae_decode_precision = vae::DecodePrecision::int8;
  } else if (key == "image-vae") {
    const std::string low = ascii_lower(value);
    if (low == "off" || low == "none" || low == "0" || low == "false") options.image_vae.clear();
    else if (low.empty() || low == "auto") options.image_vae = "auto";
    else set_path(options.image_vae, key, value);
    options.has_explicit_image_vae = true;
  } else if (key == "audio-vae") {
    set_path(options.audio_vae, key, value);
  } else if (key == "refmod") {
    apply_refmod(options, value, state);
  } else if (key == "dwd-adapter") {
    set_opt_path(options.dwd_adapter, key, value);
  } else if (key == "latent-upscaler") {
    const std::string low = ascii_lower(value);
    if (low == "off" || low == "none") options.latent_upscaler = {};
    else options.latent_upscaler = parse_latent_upscaler_spec(key, value);
  } else if (key == "stop-after-step") {
    options.stop_after_step = parse_nonneg_int(key, value);
  } else if (key == "resume-step") {
    options.pack.resume_step = parse_nonneg_int(key, value);
  } else if (key == "plato-key") {
    set_opt_path(options.plato_key, key, value);
  } else if (key == "refiner-residency") {
    static constexpr std::pair<std::string_view, bool> k_residency[] = {{"auto", false}, {"host", true}};
    options.force_host_refiner = named(key, value, k_residency, ascii_lower(value));
  } else if (key == "window-frames") {
    options.window_frames = parse_nonneg_int(key, value);
  } else if (key == "window-overlap") {
    options.window_overlap = parse_nonneg_int(key, value);
  } else if (key == "window-rope") {
    const std::string mode = ascii_lower(value);
    if (mode == "local" || mode == "global") options.is_window_rope_global = (mode == "global");
    else fail(key, value, "wanted local or global");
  } else if (key == "window-blend") {
    apply_window_blend(options, key, value);
  } else if (key == "audio") {
    apply_audio(options, key, value);
  } else if (key == "knots") {
    options.pack.knots = parse_knots(key, value);
    options.steps = 0, state.has_knots = true;
    if (!state.in_auto_preset) options.has_explicit_knots = true;
  } else if (key == "shift") {
    const std::vector<std::string_view> parts = split(value, '/');
    if (parts.size() != 2) fail(key, value, "wanted video/audio");
    const float sv = positive(key, value, parts[0]), sa = positive(key, value, parts[1]);
    if ((sv != options.pack.shift_video || sa != options.pack.shift_audio) && !state.has_knots)
      options.pack.knots.clear();
    options.pack.shift_video = sv, options.pack.shift_audio = sa;
  } else if (key == "guide-megapixels") {
    options.pack.guide_megapixels = positive<double>(key, value, value);
    options.pack.has_explicit_guide_megapixels = true;
  } else if (key == "sheet-megapixels") {
    options.pack.sheet_megapixels = positive<double>(key, value, value);
  } else if (key == "ref-tokens") {
    apply_ref_tokens(options, key, value);
  } else if (key == "ref-mask") {
    set_opt_path(options.codec_opsd.ref_mask, key, value);
  } else if (key == "first-frame") {
    set_opt_path(options.first_frame, key, value);
  } else if (key == "last-frame") {
    set_opt_path(options.last_frame, key, value);
  } else if (key == "extend") {
    const std::string low_full = ascii_lower(trim(value));
    if (low_full == "none" || low_full == "off") {
      options.guide_clips.clear();
    } else {
      const std::vector<std::string_view> tokens = parse::split_colon_modifiers(value);
      if (tokens.empty() || tokens[0].empty())
        fail(key, value, "wanted <path>[:<frames>][:at=<idx>][:no-audio][:soft]");
      engine::GuideClipSpec spec;
      spec.path = parse::path_from_utf8(tokens[0]);
      bool seen_audio = false, seen_soft = false, seen_frames = false, seen_at = false;
      for (std::size_t ti = 1; ti < tokens.size(); ++ti) {
        const std::string_view tok = tokens[ti];
        if (tok.empty()) fail(key, value, "empty modifier after ':'");
        const std::string low_tok = ascii_lower(tok);
        if (low_tok == "audio") {
          if (seen_audio) fail(key, value, "duplicate audio modifier");
          seen_audio = true;
          spec.include_audio = true;
        } else if (low_tok == "no-audio" || low_tok == "no_audio") {
          if (seen_audio) fail(key, value, "duplicate audio modifier");
          seen_audio = true;
          spec.include_audio = false;
        } else if (low_tok == "soft") {
          if (seen_soft) fail(key, value, "duplicate :soft modifier");
          seen_soft = true;
          spec.mode = engine::AnchorMode::cond;
        } else if (low_tok.starts_with("at=")) {
          if (seen_at) fail(key, value, "duplicate :at=<idx> modifier");
          seen_at = true;
          spec.frame_index = number<int>(key, value, tok.substr(3));
        } else {
          int f = 0;
          const char* end = tok.data() + tok.size();
          const auto [stop, ec] = std::from_chars(tok.data(), end, f);
          if (ec != std::errc{} || stop != end)
            fail(key, value,
                 "unknown modifier '" + std::string(tok) + "' (expected :<frames>, :at=<idx>, :no-audio, or :soft)");
          if (seen_frames) fail(key, value, "duplicate frames modifier");
          if (f <= 0) fail(key, value, "frames must be positive");
          spec.max_frames = f;
          seen_frames = true;
        }
      }
      options.guide_clips.push_back(std::move(spec));
    }
  } else if (key == "ref-vlm-drop") {
    options.codec_opsd.is_vlm_drop = toggle(key, value);
  } else if (key == "remake") {
    options.pack.is_remake = toggle(key, value);
  } else if (key == "pins") {
    options.pack.pins.clear();
    std::string low = ascii_lower(trim(value));
    if (!low.empty() && low != "none" && low != "off") {
      std::replace(low.begin(), low.end(), ',', ' ');
      for (const std::string_view tok : split(low, ' ')) {
        const std::string_view t = trim(tok);
        if (t.empty()) continue;
        if (t == "none" || t == "off" || t == "-" || t == "x") {
          options.pack.pins.push_back(-1);
          continue;
        }
        const int p = number<int>(key, value, t);
        if (p < 0) fail(key, value, "pin frame indices must be 0 or more, or none to leave that reference unpinned");
        options.pack.pins.push_back(p);
      }
    }
  } else if (key == "keyframe-until") {
    const float ku = number<float>(key, value, value);
    if (!(ku >= 0.f && ku <= 1.f)) fail(key, value, "must be in [0, 1]");
    options.pack.keyframe_until = ku;
  } else if (key == "canvas") {
    set_opt_path(options.canvas, key, value);
  } else if (key == "mask") {
    options.mask = engine::inpaint::parse_mask_spec(key, value);
  } else if (key == "denoise") {
    const float d = number<float>(key, value, value);
    if (!(d > 0.f && d <= 1.f)) fail(key, value, "must be in (0, 1]");
    options.pack.denoise = d;
  } else if (key == "diff-diffusion") {
    static constexpr std::pair<std::string_view, engine::DiffDiffusion> k_diff[] = {
        {"auto", engine::DiffDiffusion::auto_}, {"on", engine::DiffDiffusion::on}, {"1", engine::DiffDiffusion::on},
        {"true", engine::DiffDiffusion::on}, {"off", engine::DiffDiffusion::off}, {"0", engine::DiffDiffusion::off},
        {"false", engine::DiffDiffusion::off},
    };
    options.pack.diff_diffusion = named(key, value, k_diff, ascii_lower(value));
  } else if (key == "facefix") {
    options.pack.is_facefix = toggle(key, value);
  } else if (key == "dub") {
    set_opt_path(options.dub, key, value);
    options.pack.is_lock_video = !options.dub.empty();
  } else if (key == "guidance") {
    apply_guidance(options.pack.guidance, key, value);
  } else if (key == "slg") {
    apply_slg(options.pack.guidance, key, value);
  } else if (key == "av-lambda") {
    const float lam = number<float>(key, value, value);
    if (!(std::isfinite(lam) && lam >= 0.f)) fail(key, value, "must be a finite number >= 0");
    options.av_lambda = lam;
  } else if (key == "keep-int8-blocks") {
    options.keep_int8_blocks_mask = parse_keep_int8_blocks(value, block_count);
  } else if (plan::set(options.attention, key, value, block_count)) {
    return true;
  } else {
    return false;
  }
  return true;
}

void apply_h3_extra(Options& opts, std::string_view raw, ParseState& state) {
  const auto [norm, value, _] = split_pair(raw);
  if (norm == "lora") { apply_ref_lora(opts, norm, value); return; }
  if (norm == "quant") { apply_h3_quant(opts, value); return; }
  if (!apply_h3_only_option(opts, norm, value, state)) throw engine::ValidationError("unknown option '" + norm + "'", norm);
}

void apply_h3_pair(Options& options, std::string_view pair, ParseState& state) {
  const auto [norm, value, _] = split_pair(pair);

  if (norm == "reset") {
    if (value.empty() || value == "on" || value == "1" || value == "true") {
      options = Options{};
      state = {};
    } else {
      fail(norm, value, "on");
    }
    return;
  }
  if (norm == "preset") {
    const bool saved_has_knots = state.has_knots;
    const std::filesystem::path preset_path = engine::resolve_preset_path(value);
    for (const auto& [line, p] : engine::read_preset_lines(value)) {
      try {
        apply_h3_pair(options, p, state);
      } catch (const std::runtime_error& error) {
        throw std::runtime_error(std::string(value) + ":" + std::to_string(line) + ": " + error.what());
      }
    }
    options.preset = preset_path;
    options.is_auto_preset = false;
    options.auto_preset_lora_count = 0;
    state.has_knots = saved_has_knots;
    return;
  }
  if (apply_h3_only_option(options, norm, value, state)) return;

  const std::filesystem::path prev_ckpt = options.checkpoint;
  const std::size_t extra_before = options.extra.size();
  if (engine::apply_option(options, norm, value, state.seen)) {
    const bool pushed_extra = options.extra.size() > extra_before;
    if (pushed_extra) {
      for (std::size_t i = extra_before; i < options.extra.size(); ++i) apply_h3_extra(options, options.extra[i], state);
      options.extra.resize(extra_before);
    }
    if (norm == "lora") {
      const std::string low = ascii_lower(value);
      if (low == "none" || low == "off") options.codec_opsd.lora.clear();
    } else if (norm == "cuda-graph" && options.cuda_graph) {
      options.attention.cuda_graph = *options.cuda_graph;
    } else if (norm == "checkpoint" && !prev_ckpt.empty() && options.checkpoint != prev_ckpt && !state.has_knots) {
      options.pack.knots.clear();
      if (options.steps == 0) options.has_explicit_knots = false;
    } else if (norm == "quant" && !pushed_extra && ascii_lower(value).starts_with("text="))
      apply_text_quant(options, value, options.text_quant);
    else if (norm == "sampler")
      apply_sampler(options, norm, options.sampler_name, state);
    else if (norm == "steps") {
      options.pack.knots.clear();
      state.has_knots = false;
      if (!state.in_auto_preset) options.has_explicit_knots = true;
    } else if (norm == "megapixels") {
      options.pack.megapixels = options.megapixels;
      options.pack.has_explicit_megapixels = options.has_explicit_megapixels;
    } else if (norm == "prompt-refs") {
      options.pack.prompt_refs = options.prompt_refs;
    }
    return;
  }
  throw engine::ValidationError("unknown option '" + norm + "'", norm);
}

}


std::span<const engine::OptionDef> option_defs() noexcept {
  using K = engine::OptionKind;
  using H = engine::HttpPolicy;
  using R = engine::OptionRole;
  static constexpr engine::OptionDef k_defs[] = {
      {"video-vae", K::model_asset, H::deny, R::none, "vae"},
      {"video-vae-decode", K::model_asset, H::deny, R::none, "vae"},
      {"image-vae", K::model_asset, H::deny, R::none, "vae"},
      {"audio-vae", K::model_asset, H::deny, R::none, "vae"},
      {"refmod", K::model_asset, H::bare_model_id, R::none, "refmods", true},
      {"dwd-adapter", K::model_asset, H::deny, R::none, "diffusion_models"},
      {"latent-upscaler", K::model_asset, H::bare_model_id, R::none, "latent_upscale_models", false, false, true},
      {"stop-after-step", K::integer, H::deny, R::latent_only},
      {"resume-step", K::integer, H::allow},
      {"plato-key", K::model_asset, H::deny, R::none, "plato_keys"},
      {"window-frames", K::integer, H::allow},
      {"window-overlap", K::integer, H::allow},
      {"window-rope", K::text, H::allow},
      {"window-blend", K::text, H::allow},
      {"audio", K::text, H::allow},
      {"knots", K::text, H::allow},
      {"shift", K::text, H::allow},
      {"guide-megapixels", K::number, H::allow},
      {"sheet-megapixels", K::number, H::allow},
      {"ref-tokens", K::text, H::allow},
      {"ref-mask", K::media_input, H::upload_only},
      {"first-frame", K::media_input, H::upload_only, R::first_frame},
      {"last-frame", K::media_input, H::upload_only, R::last_frame},
      {"extend", K::media_input, H::upload_only, R::none, nullptr, true},
      {"ref-vlm-drop", K::flag, H::allow},
      {"remake", K::flag, H::allow},
      {"pins", K::text, H::allow},
      {"keyframe-until", K::number, H::allow},
      {"canvas", K::media_input, H::upload_only, R::edit_canvas},
      {"mask", K::media_input, H::upload_only, R::edit_mask},
      {"denoise", K::number, H::allow},
      {"diff-diffusion", K::text, H::allow},
      {"facefix", K::flag, H::allow},
      {"dub", K::media_input, H::upload_only},
      {"guidance", K::text, H::allow},
      {"slg", K::text, H::allow},
      {"av-lambda", K::number, H::deny},
      {"keep-int8-blocks", K::text, H::deny},
      {"spark", K::flag, H::allow},
      {"spark-warmup", K::number, H::allow},
      {"spark-min-rows", K::integer, H::allow},
      {"spark-topk", K::number, H::allow},
      {"spark-tau", K::number, H::allow},
      {"spark-reblock-reuse", K::flag, H::allow},
      {"step-cache", K::text, H::allow},
      {"step-cache-thresh", K::number, H::allow},
      {"step-cache-alpha", K::number, H::allow},
      {"refiner-residency", K::text, H::deny},
      {"qkv-chunk", K::text, H::deny},
      {"swiglu-quant", K::flag, H::allow},
      {"reuse-schedule", K::text, H::allow},
      {"reuse", K::flag, H::allow},
      {"reuse-blocks", K::integer, H::allow},
      {"reuse-anchor", K::integer, H::allow},
      {"ref-cache", K::text, H::allow},
  };
  return k_defs;
}

LatentUpscalerSpec parse_latent_upscaler_spec(std::string_view key, std::string_view value) {
  if (value.empty())
    fail(key, value, "wanted <name|path|off>[:<S1>+<S2>][:split=<sigma>][:size=<WxH>|x<scale>][:denoise=<d>]");
  const std::vector<std::string_view> tokens = parse::split_colon_modifiers(value);
  if (tokens.empty() || tokens[0].empty()) fail(key, value, "missing latent upscaler checkpoint before ':'");

  LatentUpscalerSpec spec;
  spec.checkpoint = parse::path_from_utf8(tokens[0]);
  bool has_split_steps = false, has_split_sigma = false, has_denoise = false, has_scale = false, has_size = false;

  for (std::size_t i = 1; i < tokens.size(); ++i) {
    const std::string_view tok = tokens[i];
    if (tok.empty()) fail(key, value, "empty modifier after ':'");
    const std::size_t eq = tok.find('=');
    if (eq == std::string_view::npos) {
      const std::size_t plus = tok.find('+');
      if (plus != std::string_view::npos) {
        if (has_split_steps) fail(key, value, "duplicate <S1>+<S2> modifier");
        if (plus == 0 || plus + 1 == tok.size() || tok.find('+', plus + 1) != std::string_view::npos)
          fail(key, value, "wanted <S1>+<S2> with positive integers (e.g. :2+1 or :3+1)");
        const int s1 = number<int>(key, value, tok.substr(0, plus));
        const int s2 = number<int>(key, value, tok.substr(plus + 1));
        if (s1 < 1 || s2 < 1) fail(key, value, "stage steps <S1>+<S2> must both be >= 1");
        spec.stage1_steps = s1;
        spec.stage2_steps = s2;
        has_split_steps = true;
        continue;
      }
      if ((tok[0] == 'x' || tok[0] == 'X') && tok.size() > 1) {
        if (has_scale || has_size) fail(key, value, "cannot specify multiple scale/size modifiers");
        spec.scale = positive<float>(key, value, tok.substr(1));
        has_scale = true;
        continue;
      }
      fail(key, value,
           "unknown modifier '" + std::string(tok) +
               "' (expected :<S1>+<S2>, :x<scale>, :size=WxH, :split=<sigma>, or :denoise=<d>)");
    }
    if (eq == 0 || eq + 1 == tok.size())
      fail(key, value, "modifier '" + std::string(tok) + "' must have non-empty key and value");
    std::string mk = ascii_lower(tok.substr(0, eq));
    std::replace(mk.begin(), mk.end(), '_', '-');
    const std::string_view mv = tok.substr(eq + 1);
    if (mk == "split") {
      if (has_split_sigma) fail(key, value, "duplicate split modifier");
      const float s = number<float>(key, value, mv);
      if (!(s > 0.f && s < 1.f)) fail(key, value, "split sigma must be in (0, 1)");
      spec.split_sigma = s;
      has_split_sigma = true;
    } else if (mk == "denoise") {
      if (has_denoise) fail(key, value, "duplicate denoise modifier");
      const float d = number<float>(key, value, mv);
      if (!(d > 0.f && d <= 1.f)) fail(key, value, "denoise must be in (0, 1]");
      spec.denoise = d;
      has_denoise = true;
    } else if (mk == "size") {
      if (has_size || has_scale) fail(key, value, "cannot specify multiple scale/size modifiers");
      const std::size_t x = mv.find_first_of("xX");
      if (x == std::string_view::npos || x == 0 || x + 1 == mv.size() || mv.find_first_of("xX", x + 1) != std::string_view::npos)
        fail(key, value, "size must be WxH (e.g. :size=2560x1440)");
      const int w = number<int>(key, value, mv.substr(0, x));
      const int h = number<int>(key, value, mv.substr(x + 1));
      if (w <= 0 || h <= 0 || (w % 32) != 0 || (h % 32) != 0)
        fail(key, value, "size WxH must be positive multiples of 32");
      spec.width = w;
      spec.height = h;
      has_size = true;
    } else {
      fail(key, value, "unknown modifier '" + mk + "' (expected split, denoise, or size)");
    }
  }
  if (has_split_steps && has_denoise) fail(key, value, "cannot combine :<S1>+<S2> with :denoise=<d>");
  if (has_split_sigma && !has_split_steps) fail(key, value, ":split=<sigma> requires :<S1>+<S2>");
  if (has_split_steps) spec.mode = LatentUpscaleMode::split;
  else if (has_denoise) spec.mode = LatentUpscaleMode::refine;
  else spec.mode = LatentUpscaleMode::upscale_only;
  return spec;
}

std::filesystem::path find_default_checkpoint(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4) {
  namespace fs = std::filesystem;
  std::vector<fs::path> int8, nvfp4, int4, others;
  std::set<std::string> seen;
  for (const parse::ModelRoot& rt : roots) {
    if (rt.dir.empty()) continue;
    const fs::path dir = rt.dir / "diffusion_models";
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) continue;
    std::vector<fs::path> entries;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
      std::error_code f_ec;
      if (fs::is_regular_file(entry.path(), f_ec)) entries.push_back(entry.path());
    }
    std::sort(entries.begin(), entries.end());
    for (const fs::path& p : entries) {
      const std::string fname = p.filename().string();
      const std::string name = ascii_lower(fname);
      if (!name.ends_with(".safetensors")) continue;
      if (name.find("minimax") == std::string::npos || name.find("h3") == std::string::npos) continue;
      if (!seen.insert(fname).second) continue;
      if (name.find("int8") != std::string::npos) {
        int8.push_back(p);
      } else if (name.find("nvfp4") != std::string::npos) {
        if (prefer_nvfp4) nvfp4.push_back(p);
      } else if (name.find("w4a4") != std::string::npos || name.find("int4") != std::string::npos) {
        int4.push_back(p);
      } else {
        others.push_back(p);
      }
    }
  }
  if (!int8.empty()) return int8.front();
  if (!nvfp4.empty()) return nvfp4.front();
  if (!int4.empty()) return int4.front();
  if (!others.empty()) return others.front();
  return {};
}

std::filesystem::path find_default_text_encoder(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4) {
  static constexpr std::string_view k_blackwell_order[5] = {
      k_text_nvfp4_awq_file, k_text_nvfp4_file, k_text_w4a8_file, k_text_int8_file, k_text_bf16_file};
  static constexpr std::string_view k_fallback_order[5] = {
      k_text_w4a8_file, k_text_int8_file, k_text_nvfp4_awq_file, k_text_nvfp4_file, k_text_bf16_file};
  const auto order = prefer_nvfp4 ? std::span<const std::string_view>(k_blackwell_order)
                                  : std::span<const std::string_view>(k_fallback_order);
  const auto hit = parse::find_first_file(roots, "text_encoders", order);
  return hit.empty() ? parse::path_from_utf8(k_text_int8_file) : hit;
}

text_encoder::WeightPrecision resolve_text_precision(const Options& options, bool has_fp4) {
  std::error_code ec;
  if (!options.text_encoder.empty() && std::filesystem::exists(options.text_encoder, ec) && !ec) {
    std::optional<Safetensors> st;
    try {
      st.emplace(options.text_encoder);
    } catch (const std::exception&) {
      return options.text_precision;
    }
    if (options.has_explicit_text_precision) {
      if (!text_encoder::is_nvfp4_precision(options.text_precision) && text_encoder::is_w4a8_checkpoint(*st))
        return text_encoder::WeightPrecision::w4a8;
      return options.text_precision;
    }
    if (text_encoder::is_nvfp4_checkpoint(*st)) {
      return has_fp4 ? text_encoder::WeightPrecision::nvfp4a8 : text_encoder::WeightPrecision::nvfp4;
    }
    if (text_encoder::is_w4a8_checkpoint(*st)) return text_encoder::WeightPrecision::w4a8;
    if (text_encoder::is_bf16_checkpoint(*st)) return text_encoder::WeightPrecision::bf16;
    return text_encoder::WeightPrecision::int8;
  }
  return options.text_precision;
}

void resolve_text_encoder(Options& opts, std::span<const parse::ModelRoot> roots, bool has_fp4, bool emit_log) {
  namespace fs = std::filesystem;
  if (!opts.has_explicit_text_encoder) {
    if (!opts.has_explicit_text_precision) {
      opts.text_encoder = find_default_text_encoder(roots, has_fp4);
    } else if (text_encoder::is_nvfp4_precision(opts.text_precision)) {
      std::error_code ec;
      if (!fs::is_regular_file(parse::resolve_model(opts.text_encoder, "text_encoders", roots, "text_encoder", false, false),
                               ec)) {
        const fs::path awq = parse::resolve_model(k_text_nvfp4_awq_file, "text_encoders", roots, "text_encoder", false, false);
        if (fs::is_regular_file(awq, ec)) opts.text_encoder = awq;
      }
    }
  }
  opts.text_encoder = parse::resolve_model(opts.text_encoder, "text_encoders", roots, "text_encoder", false, emit_log);
  opts.text_precision = resolve_text_precision(opts, has_fp4);
}

std::filesystem::path find_default_image_vae(std::span<const parse::ModelRoot> roots) {
  static constexpr std::string_view k_order[2] = {k_ostris_image_vae_file, k_minimax_image_vae_file};
  return parse::find_first_file(roots, "vae", k_order);
}

std::filesystem::path find_default_preview_tae(std::span<const parse::ModelRoot> roots) {
  static constexpr std::string_view k_order[2] = {k_taeh3_int8_file, k_taeh3_file};
  if (const auto hit = parse::find_first_file(roots, "vae_approx", k_order); !hit.empty()) return hit;
  return parse::find_first_file(roots, "vae", k_order);
}

std::filesystem::path resolve_preview_vae(const engine::PreviewVaeSpec& spec, std::span<const parse::ModelRoot> roots,
                                          bool allow_download, bool emit_log) {
  namespace fs = std::filesystem;
  switch (spec.mode) {
    case engine::PreviewVaeMode::off: return {};
    case engine::PreviewVaeMode::auto_: return find_default_preview_tae(roots);
    case engine::PreviewVaeMode::required: {
      if (const fs::path hit = find_default_preview_tae(roots); !hit.empty()) return hit;
      if (!allow_download) return {};
      if (fetch::is_offline())
        throw engine::ValidationError(
            "preview=vae: TAEH3 not found in vae_approx/ or vae/ and remote downloads are disabled (--offline / "
            "TELA_OFFLINE=1); download taeh3_decoder_int8.safetensors to $TELA_MODELS/vae_approx/ or use --preview linear",
            "preview");
      try {
        return fetch::resolve_url(k_taeh3_url, "vae_approx", roots, "preview_vae", emit_log);
      } catch (const std::exception& err) {
        throw std::runtime_error(std::format(
            "preview=vae: failed to download taeh3_decoder_int8.safetensors ({}); place it in "
            "$TELA_MODELS/vae_approx/ or use --preview linear",
            err.what()));
      }
    }
    case engine::PreviewVaeMode::explicit_path: {
      const std::string raw = parse::utf8_from_path(spec.path);
      if (fetch::is_url(raw)) {
        if (!allow_download) return {};
        return fetch::resolve_url(raw, "vae_approx", roots, "preview_vae", emit_log);
      }
      if (!parse::is_bare_filename(spec.path))
        return parse::resolve_model(spec.path, "vae_approx", roots, "preview_vae", true, emit_log);
      const fs::path approx = parse::resolve_model(spec.path, "vae_approx", roots, "preview_vae", false, emit_log);
      std::error_code ec;
      if (fs::exists(approx, ec) && !ec) return approx;
      return parse::resolve_model(spec.path, "vae", roots, "preview_vae", true, emit_log);
    }
  }
  return {};
}

void resolve_vae_paths(Options& opts, std::span<const parse::ModelRoot> roots, bool include_image_vae, bool emit_log,
                       bool allow_preview_download) {
  namespace fs = std::filesystem;
  opts.video_vae = parse::resolve_model(opts.video_vae, "vae", roots, "video_vae", false, emit_log);
  opts.video_vae_decode = parse::resolve_model(opts.video_vae_decode, "vae", roots, "video_vae_decode", false, emit_log);
  if (!opts.has_explicit_video_vae && !fs::exists(opts.video_vae) && fs::exists(opts.video_vae_decode))
    opts.video_vae = opts.video_vae_decode;
  std::error_code dec_ec;
  if (!opts.has_explicit_vae_decode_precision && fs::is_regular_file(opts.video_vae_decode, dec_ec) && !dec_ec) {
    try {
      if (vae::Decoder::is_float_checkpoint(Safetensors(opts.video_vae_decode)))
        opts.vae_decode_precision = vae::DecodePrecision::fp16;
    } catch (const std::exception&) {
    }
  }
  if (include_image_vae) {
    if (opts.image_vae == "auto") opts.image_vae = find_default_image_vae(roots);
    else if (!opts.image_vae.empty())
      opts.image_vae = parse::resolve_model(opts.image_vae, "vae", roots, "image_vae", true, emit_log);
  }
  opts.audio_vae = parse::resolve_model(opts.audio_vae, "vae", roots, "audio_vae", false, emit_log);
  const bool can_dl_preview = allow_preview_download && opts.dub.empty() &&
                              opts.preview_vae.mode != engine::PreviewVaeMode::auto_;
  opts.preview_vae.path = resolve_preview_vae(opts.preview_vae, roots, can_dl_preview, emit_log);
}

engine::CodecPaths make_codec_paths(const Options& o, bool refmod_only) {
  return {
      .text_encoder = refmod_only ? std::filesystem::path{} : o.text_encoder,
      .plato_key = refmod_only ? std::filesystem::path{} : o.plato_key,
      .video_vae = o.video_vae,
      .video_vae_decode = o.video_vae_decode,
      .image_vae = refmod_only ? std::filesystem::path{} : o.image_vae,
      .audio_vae = o.audio_vae,
      .tokenizer = refmod_only ? std::filesystem::path{} : o.tokenizer,
      .models = o.models,
      .has_explicit_models = o.has_explicit_models,
      .is_vae_encode_int8 = o.is_vae_encode_int8,
      .vae_decode_precision = o.vae_decode_precision,
      .text_precision = o.text_precision,
      .vram_budget = o.vram_budget_bytes,
      .is_preload_codecs = o.is_preload_codecs,
      .device = o.device,
      .spill_dir = o.spill_dir,
      .prompt_dir = refmod_only ? std::filesystem::path{} : (parse::default_cache_dir() / "prompts"),
      .is_oneshot = o.is_oneshot,
  };
}

void check_spectral(const Options& options) {
  const spectral::Config& cfg = options.spectral;
  if (!cfg.active()) return;
  const auto conflict = [](const char* flag) {
    throw engine::ValidationError(std::string("spectral: cannot be combined with --") + flag, flag);
  };
  if (options.window_frames > 0) conflict("window-frames");
  if (options.pack.is_lock_video) conflict("dub");
  if (!options.guide_clips.empty()) conflict("extend");
  if (options.pack.guidance.needs_cfg()) conflict("guidance");
  if (options.pack.guidance.has_slg()) conflict("slg");
  if (options.pack.is_remake) conflict("remake");
  if (options.pack.diff_diffusion == engine::DiffDiffusion::on) conflict("diff-diffusion");
  if (!options.canvas.empty()) conflict("canvas");
  if (!options.mask.empty()) conflict("mask");
  if (options.pack.is_facefix) conflict("facefix");
  if (options.stop_after_step > 0) conflict("stop-after-step");
  if (options.pack.resume_step > 0) conflict("resume-step");
  if (!options.controlnet.empty()) conflict("controlnet");
  if (options.latent_upscaler.active()) conflict("latent-upscaler");
  if (options.pack.keyframe_until > 0.f) conflict("keyframe-until");
  if (options.pack.denoise < 1.f) conflict("denoise");
  if (!supports_spectral_trace(options.pack.sampler))
    throw engine::ValidationError(
        "spectral: needs a supported single-stage sampler (lcm, euler, piflow, res_multistep or dpmpp_2m), got --sampler " +
            options.sampler_name,
        "sampler");
}

Options parse(const engine::Options& common, bool dedupe_loras) {
  Options opts;
  ParseState state;
  bool saved_has_knots = false;
  for (const engine::OptionEvent& ev : common.history) {
    if (ev.kind == engine::OptionEvent::Kind::call_break) {
      state.seen = {};
      state.has_knots = false;
      state.has_refmods = false;
    } else if (ev.kind == engine::OptionEvent::Kind::preset_begin) {
      saved_has_knots = state.has_knots;
      opts.preset = parse::path_from_utf8(ev.text);
      opts.is_auto_preset = false;
    } else if (ev.kind == engine::OptionEvent::Kind::preset_end) {
      state.has_knots = saved_has_knots;
      opts.auto_preset_lora_count = 0;
    } else if (ev.kind == engine::OptionEvent::Kind::auto_preset_begin) {
      saved_has_knots = state.has_knots;
      state.in_auto_preset = true;
      opts.preset = parse::path_from_utf8(ev.text);
      opts.is_auto_preset = true;
    } else if (ev.kind == engine::OptionEvent::Kind::auto_preset_end) {
      state.has_knots = saved_has_knots;
      state.in_auto_preset = false;
      opts.auto_preset_lora_count = opts.loras.size();
    } else {
      apply_h3_pair(opts, ev.text, state);
    }
  }
  if (dedupe_loras) engine::dedupe_loras(opts.loras, opts.auto_preset_lora_count, false);
  opts.has_reset = common.has_reset;
  if (!common.checkpoint.empty()) opts.checkpoint = common.checkpoint;
  if (!common.has_explicit_models && !common.models.empty()) opts.models = common.models;
  if (!common.has_explicit_vram_budget && common.vram_budget_bytes != 0) opts.vram_budget_bytes = common.vram_budget_bytes;
  if (!common.has_explicit_ram_budget && common.ram_budget_bytes != 0) opts.ram_budget_bytes = common.ram_budget_bytes;
  if (!common.has_explicit_spill_dir && !common.spill_dir.empty()) opts.spill_dir = common.spill_dir;
  if (!common.has_explicit_gpu_limit) opts.gpu_limit = common.gpu_limit;
  if (!common.has_explicit_preload_codecs) opts.is_preload_codecs = common.is_preload_codecs;
  opts.is_oneshot = common.is_oneshot;
  if (!opts.has_explicit_asym) opts.overrides.asym = common.overrides.asym;
  check_spectral(opts);
  return opts;
}

Options parse(std::span<const std::string_view> pairs, Options options) {
  ParseState state;
  for (const std::string_view pair : pairs) apply_h3_pair(options, pair, state);
  engine::dedupe_loras(options.loras, options.auto_preset_lora_count, false);
  return options;
}

const char* apply_head_defaults(Options& options, const StepHead& head, bool has_audio) {
  options.pack.is_image_model = !has_audio;
  if (!has_audio && !options.has_explicit_audio_mode && !options.pack.is_lock_video)
    options.pack.audio_mode = engine::AudioMode::none;
  if (head.kind == HeadKind::plain) return nullptr;
  if (!options.has_explicit_sampler) {
    options.pack.sampler = Sampler::euler;
    options.sampler_name = "euler";
  }
  if (!options.has_explicit_cfg) options.cfg_scale = 1.0f;

  if (head.kind == HeadKind::horizon_basis) {
    if (options.pack.knots.empty() || (!options.has_explicit_knots && options.steps == 0)) {
      const int n = options.steps > 0 ? options.steps : head.default_steps;
      options.pack.knots = shifted_schedule(n, options.pack.shift_video, 1.f, head.default_final_step_scale);
      return "anyflow2";
    }
    return nullptr;
  }

  const char* src = nullptr;
  if (!options.has_explicit_knots && options.steps == 0 && !head.pdd_sigmas.empty()) {
    options.pack.knots.assign(head.pdd_sigmas.begin(), head.pdd_sigmas.end());
    src = "pdd";
  }
  if (!has_audio && !options.has_explicit_image_vae && (options.image_vae.empty() || options.image_vae == "auto")) {
    auto roots = parse::model_search_roots(options.has_explicit_models ? options.models : std::filesystem::path{});
    if (!options.has_explicit_models && !options.models.empty()) {
      std::error_code ec;
      if (std::filesystem::is_directory(options.models, ec) &&
          std::none_of(roots.begin(), roots.end(), [&](const parse::ModelRoot& r) {
            return std::filesystem::equivalent(r.dir, options.models, ec) && !ec;
          }))
        roots.insert(roots.begin(), {options.models, "tela"});
    }
    options.image_vae = find_default_image_vae(roots);
  }
  if (!has_audio && !options.has_explicit_megapixels) options.pack.megapixels = 16.0;
  return src;
}

std::string low_step_no_lora_warning(const Options& options, const StepHead& head) {
  const int steps = options.pack.knots.size() > 1 ? int(options.pack.knots.size()) - 1 : options.steps;
  if (steps <= 0 || steps > 10) return {};
  if (!options.dwd_adapter.empty() || options.pack.denoise < 0.999f || !options.dub.empty() ||
      options.pack.is_lock_video || options.pack.is_remake)
    return {};
  if (head.kind != HeadKind::plain) return {};
  if (std::any_of(options.loras.begin(), options.loras.end(), [](const lora::File& f) { return f.strength != 0.f; }))
    return {};
  const std::string fname = ascii_lower(options.checkpoint.filename().string());
  static constexpr std::string_view k_fast_tags[] = {
      "fasth3", "fast_h3", "fast-h3", "pdd", "turbo", "pika", "4step", "4_step", "4-step",
      "6step",  "6_step",  "6-step",  "8step", "8_step", "8-step", "distill"};
  for (const std::string_view tag : k_fast_tags)
    if (fname.find(tag) != std::string::npos) return {};
  const std::string ckpt =
      options.checkpoint.empty() ? std::string("base H3 checkpoint") : options.checkpoint.filename().string();
  return std::format(
      "running {} steps on {} with no LoRA can produce under-denoised video and quiet audio; "
      "pair with a turbo/distilled LoRA (or --dwd-adapter / FastH3-Omni), or raise --steps to 20-30 with --cfg.",
      steps, ckpt);
}

gpu::Profile pick_profile(const gpu::Facts& facts, const Options& options) {
  if (options.vae_decode_precision == vae::DecodePrecision::int4 &&
      !gpu::supported(linear::Format::int4, linear::Path::base, facts)) {
    throw std::runtime_error("vae-video-dec=int4 is unsupported on compute capability " +
                             std::to_string(facts.cc / 10) + "." + std::to_string(facts.cc % 10) +
                             " (s4x4 MMA removed on sm_90+); use --quant vae-video-dec=int8");
  }
  gpu::Overrides overrides = options.overrides;
  if (!overrides.weights) {
    std::error_code ec;
    if (!options.checkpoint.empty() && std::filesystem::is_regular_file(options.checkpoint, ec) && !ec) {
      const Safetensors st(options.checkpoint);
      if (is_self_contained_nvfp4(st)) {
        overrides.weights = linear::Format::nvfp4;
        if (!overrides.linear) overrides.linear = linear::Path::base;
      } else if (is_self_contained_w4a4(st)) {
        overrides.weights = linear::Format::int4;
      }
    }
  }
  return gpu::pick(facts, overrides);
}

}
