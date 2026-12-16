#pragma once

#include "core/parse.h"
#include "engine/pipeline.h"
#include "gpu/profile.h"
#include "lora/lora.h"
#include "models/common/dial.h"
#include "models/common/spectral.h"
#include "plan/plan.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::engine {

enum class PreviewMode : std::uint8_t { auto_, on, off };
enum class PreviewVaeMode : std::uint8_t { auto_, required, explicit_path, off };

struct PreviewVaeSpec {
  PreviewVaeMode mode = PreviewVaeMode::auto_;
  std::filesystem::path path;
  float fps = 0.f;
  bool operator==(const PreviewVaeSpec&) const = default;
};

struct PreviewSpec {
  PreviewMode hud = PreviewMode::auto_;
  PreviewVaeSpec vae{};
  bool operator==(const PreviewSpec&) const = default;
};

struct UpscalerSpec {
  std::filesystem::path checkpoint;
  std::filesystem::path vae;
  std::optional<float> scale;
  std::vector<std::pair<std::string, std::string>> params;
  bool operator==(const UpscalerSpec&) const = default;
};

struct ControlSchedule {
  float strength = 1.f;
  float start = 0.f;
  float end = 1.f;
  bool operator==(const ControlSchedule&) const = default;
};

struct ControlSpec {
  std::filesystem::path path;
  ControlSchedule schedule;
  bool empty() const noexcept { return path.empty(); }
  bool operator==(const ControlSpec&) const = default;
};

struct PromptRefs {
  std::vector<int> sheets;
  std::vector<int> guides;
  bool empty() const noexcept { return sheets.empty() && guides.empty(); }
  bool operator==(const PromptRefs&) const = default;
};

inline void validate_control_schedule(const ControlSchedule& s) {
  if (!(std::isfinite(s.strength) && s.strength >= 0.f))
    throw parse::ValidationError("controlnet: strength must be finite and 0 or more", "controlnet");
  if (!(s.start >= 0.f && s.start <= s.end && s.end <= 1.f))
    throw parse::ValidationError("controlnet: wanted 0 <= start <= end <= 1, got start=" + std::to_string(s.start) +
                                     " end=" + std::to_string(s.end),
                                 "controlnet");
}

struct OptionEvent {
  enum class Kind : std::uint8_t { pair, call_break, preset_begin, preset_end, auto_preset_begin, auto_preset_end };
  Kind kind = Kind::pair;
  std::string text;
};

struct Options {
  std::filesystem::path checkpoint;
  std::filesystem::path models;
  std::filesystem::path text_encoder;
  std::filesystem::path tokenizer;
  std::filesystem::path act_scales;
  std::filesystem::path hessians;
  std::filesystem::path capture_hessians;
  std::vector<lora::File> loras;
  std::vector<dial::Spec> dials;
  int device = 0;
  std::size_t vram_budget_bytes = 0;
  std::size_t ram_budget_bytes = 0;
  std::filesystem::path spill_dir;
  int gpu_limit = 100;
  PreviewMode preview = PreviewMode::auto_;
  PreviewVaeSpec preview_vae;
  bool is_cache = true;
  bool is_preload_codecs = false;
  bool is_oneshot = false;
  bool is_decode = true;
  int steps = 0;
  float cfg_scale = 0.0f;
  std::string prompt_neg;
  std::string sampler_name;
  double megapixels = 0.0;
  linear::Format quantize_format = linear::Format::int4;
  bool is_nvfp4_hadamard = false;
  std::optional<plan::CudaGraph> cuda_graph;
  gpu::Overrides overrides;
  std::string text_quant;
  std::optional<UpscalerSpec> upscaler;
  ControlSpec controlnet;
  tela::spectral::Config spectral;
  std::filesystem::path control;
  PromptRefs prompt_refs;
  std::vector<std::string> extra;
  std::vector<OptionEvent> history;
  bool has_reset = false;
  bool has_explicit_models = false;
  bool has_explicit_vram_budget = false;
  bool has_explicit_ram_budget = false;
  bool has_explicit_spill_dir = false;
  bool has_explicit_gpu_limit = false;
  bool has_explicit_preload_codecs = false;
  bool has_explicit_text_encoder = false;
  bool has_explicit_text_quant = false;
  bool has_explicit_asym = false;
  bool has_explicit_cfg = false;
  bool has_explicit_sampler = false;
  bool has_explicit_megapixels = false;
  std::filesystem::path preset;
  bool is_auto_preset = false;
  std::size_t auto_preset_lora_count = 0;
};

void apply_env_defaults(Options& opts);
std::filesystem::path resolve_preset_path(std::string_view value);
std::vector<std::pair<int, std::string>> read_preset_lines(std::string_view value);
std::string preset_label(const Options& opts);
struct RepeatState {
  bool has_loras = false;
  bool has_dials = false;
};

bool apply_option(Options& opts, std::string_view normalized_key, std::string_view value, RepeatState& seen);
void apply_pairs(Options& opts, std::span<const std::string_view> pairs, RepeatState& seen);
void dedupe_loras(std::vector<lora::File>& loras, std::size_t& auto_preset_lora_count, bool emit_warnings = true);
void resolve_loras(Options& opts, std::span<const parse::ModelRoot> roots, bool emit_warnings = true,
                   bool emit_log = true);
Options parse(std::span<const std::string_view> pairs, Options base = {});
Options parse_with_auto_preset(std::span<const std::string_view> pairs, Options base = {},
                               bool allow_auto_preset = true,
                               const std::filesystem::path& default_preset = {});
PreviewSpec parse_preview_spec(std::string_view key, std::string_view value);
UpscalerSpec parse_upscaler_spec(std::string_view key, std::string_view value);
ControlSpec parse_control_spec(std::string_view key, std::string_view value);
void validate_control(const Options& opts, const ModelSpec& spec, bool require_media = true);
void validate_dials(const Options& opts, const ModelSpec& spec);
void validate_prompt_refs(const Options& opts, const ModelSpec& spec);
void validate_spectral_trace(const Options& opts, const ModelSpec& spec);
using parse::ValidationError;

std::span<const OptionDef> option_defs() noexcept;
const OptionDef* find_option(std::string_view normalized_key, const Family* family = nullptr) noexcept;
const OptionDef* find_option_by_role(OptionRole role, const Family* family = nullptr) noexcept;
bool is_engine_option_key(std::string_view normalized_key) noexcept;
std::filesystem::path find_preset(std::string_view name, const std::filesystem::path& exe_dir = {});
std::filesystem::path find_default_preset(const std::filesystem::path& exe_dir = {});
std::vector<std::string> list_presets(const std::filesystem::path& exe_dir = {});
gpu::Profile pick_profile(const gpu::Facts& facts, const Options& opts);
RenderMeta render_meta(const tela_engine* engine);
ResidencyStatus residency_status(const tela_engine* engine) noexcept;
std::filesystem::path resolved_checkpoint(const tela_engine* engine);
std::string resolved_preset_label(const tela_engine* engine);
enum class RefModKind : std::uint8_t { image, video, audio };

struct RefModSource {
  RefModKind kind = RefModKind::image;
  std::filesystem::path path;
  double megapixels = 0.0;
  int short_edge = 0;
};

struct RefModBuild {
  std::vector<RefModSource> sources;
  std::string output;
  std::string name;
  std::string concept_type;
  std::string description;
  std::filesystem::path mask;
  float retention = 1.0f;
  double max_seconds = 30.0;
  int max_frames = 0;
  Dtype dtype = Dtype::f32;
  std::vector<std::string> options;
};

struct RefModSummary {
  std::filesystem::path path;
  int format_version = 4;
  int item_count = 0;
  int token_count = 0;
  Dtype dtype = Dtype::f32;
  double elapsed_ms = 0.0;
};

std::optional<float> parse_refmod_retention(std::string_view text);
RefModSummary build_refmod(const RefModBuild& req);

}
