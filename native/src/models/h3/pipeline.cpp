#include "models/h3/pipeline.h"
#include "models/h3/pipeline/internal.h"

#include "core/check.h"
#include "core/fetch.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "engine/banner.h"
#include "engine/media.h"
#include "engine/options.h"
#include "kernels/common/l2.h"
#include "lora/lora.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"
#include "models/h3/adaln_prune.h"
#include "models/h3/controlnet.h"
#include "models/h3/dit_graph.h"
#include "models/h3/dit_spectral.h"
#include "models/h3/dwd_head.h"
#include "models/h3/hessian_h3.h"
#include "models/h3/latent_upscaler.h"
#include "models/h3/lora_policy.h"
#include "models/h3/ref_lora.h"
#include "models/h3/refmod.h"
#include "models/h3/request.h"
#include "models/h3/video_vae.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela {
namespace {

namespace fs = std::filesystem;
using models::h3::Clock;
using models::h3::CodecAction;
using models::h3::ConfigurePlan;
using models::h3::ConfigureSnapshot;
using models::h3::ProgressRelay;
using models::h3::RenderState;
using models::h3::WeightAction;
using models::h3::since_ms;

struct ConfigureStage {
  model::Options next_options;
  gpu::Profile next_profile;
  std::string next_gpu_name;
  std::optional<plan::Resources> next_plan;
  std::optional<lora::Stack> lora_stack;
  std::optional<std::unique_ptr<model::RefLora>> next_ref_lora;
  std::optional<std::unique_ptr<engine::Codecs>> next_codecs;
  std::optional<engine::Cache> next_cache;
  std::optional<std::unique_ptr<model::ControlNet>> next_controlnet;
};

std::string meta_quant_name(const gpu::Precision& p) {
  return p.weights == linear::Format::int8 ? "int8" : parse::ascii_lower(model::quant_label(p));
}

std::vector<lora::File> effective_loras(const model::Options& options, bool dwd_has_dit) {
  std::vector<lora::File> files = options.loras;
  if (dwd_has_dit && std::none_of(files.begin(), files.end(), [&](const lora::File& f) {
        return models::h3::same_file_path(f.path, options.dwd_adapter);
      }))
    files.push_back({.path = options.dwd_adapter, .strength = 1.f, .apply = lora::Apply::fold});
  return files;
}

std::vector<lora::File> loras_with(std::span<const lora::File> all, lora::Apply apply) {
  std::vector<lora::File> files;
  for (const lora::File& f : all)
    if (f.apply == apply) files.push_back(f);
  return files;
}

bool same_loras(const std::vector<lora::File>& a, const std::vector<lora::File>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].path != b[i].path || a[i].strength != b[i].strength) return false;
  return true;
}

bool same_codecs(const model::Options& a, const model::Options& b) {
  return a.text_encoder == b.text_encoder && a.plato_key == b.plato_key && a.video_vae == b.video_vae &&
         a.video_vae_decode == b.video_vae_decode && a.image_vae == b.image_vae && a.audio_vae == b.audio_vae &&
         a.tokenizer == b.tokenizer && a.is_vae_encode_int8 == b.is_vae_encode_int8 &&
         a.vae_decode_precision == b.vae_decode_precision && a.text_precision == b.text_precision &&
         a.vram_budget_bytes == b.vram_budget_bytes && a.ram_budget_bytes == b.ram_budget_bytes &&
         a.spill_dir == b.spill_dir;
}

plan::Settings effective_attention(const model::Options& options) {
  plan::Settings s = options.attention;
  if (options.codec_opsd.mode == engine::RefTokensMode::pcrg && s.reuse_blocks == 0 && !s.reuse_explicit) {
    s.step_cache = plan::StepCache::reuse, s.reuse_blocks = model::block_count, s.reuse_anchor = 0, s.reuse_adaptive = false;
  }
  return s;
}

std::string identity_of(const model::Options& o) {
  std::string id = o.checkpoint.string() + "|" + o.models.string() + "|" + o.text_encoder.string() + "|" +
                   o.video_vae.string() + "|" + o.video_vae_decode.string() + "|" + o.image_vae.string() + "|" +
                   o.audio_vae.string() + "|" + o.tokenizer.string();
  if (o.is_vae_encode_int8) id += "|vae_enc_int8=1";
  if (o.vae_decode_precision == vae::DecodePrecision::int4) id += "|vae_dec=int4";
  else if (o.vae_decode_precision == vae::DecodePrecision::int8_bf16) id += "|vae_dec=int8_bf16";
  else if (o.vae_decode_precision == vae::DecodePrecision::fp16) id += "|vae_dec=fp16";
  static constexpr const char* k_text_tags[] = {"", "|text_int4=1", "|text=w4a8", "|text=nvfp4", "|text=nvfp4a8", "|text=bf16"};
  id += k_text_tags[static_cast<std::size_t>(o.text_precision)];
  if (!o.plato_key.empty()) id += "|plato_key=" + o.plato_key.string();
  if (o.window_frames != 0) id += "|wf=" + std::to_string(o.window_frames);
  if (o.window_overlap != 0) id += "|wo=" + std::to_string(o.window_overlap);
  if (!o.codec_opsd.ref_mask.empty()) id += "|ref_mask=" + o.codec_opsd.ref_mask.string();
  if (o.codec_opsd.mode == engine::RefTokensMode::pcrg) id += "|pcrg=1";
  else if (o.codec_opsd.is_enabled) {
    id += "|codec_opsd=" + (o.codec_opsd.video_drop ? std::to_string(*o.codec_opsd.video_drop) : std::string("threshold")) +
          (o.codec_opsd.is_vlm_drop ? "|vlm=1" : "|vlm=0");
  }
  if (o.pack.is_remake) id += "|remake=1";
  return id;
}

void check_control_compat(const model::Options& opts) {
  if (opts.controlnet.empty()) return;
  const plan::Settings& a = opts.attention;
  if (a.step_cache != plan::StepCache::off || a.reuse_blocks > 0 || a.ref_cache != plan::RefCache::off)
    throw engine::ValidationError("controlnet: --step-cache, --reuse and --ref-cache are not supported with --controlnet yet",
                                  "controlnet");
  if (opts.window_frames > 0)
    throw engine::ValidationError("controlnet: --window-frames is not supported with --controlnet yet", "window-frames");
  if (opts.codec_opsd.mode == engine::RefTokensMode::pcrg)
    throw engine::ValidationError("controlnet: --ref-tokens pcrg (block reuse) is not supported with --controlnet yet",
                                  "ref-tokens");
  if (!opts.canvas.empty())
    throw engine::ValidationError("controlnet: --canvas, --mask and --facefix are not supported with --controlnet yet",
                                  "canvas");
  if (!opts.dub.empty())
    throw engine::ValidationError("controlnet: --dub is not supported with --controlnet", "dub");
  if (!opts.codec_opsd.lora.empty())
    throw engine::ValidationError("controlnet: the CodecOPSD :ref LoRA is not supported with --controlnet yet", "lora");
  if (!opts.capture_hessians.empty())
    throw engine::ValidationError("controlnet: --capture-hessians is not supported with --controlnet", "controlnet");
  if (opts.pack.guidance.has_slg())
    throw engine::ValidationError(
        "guidance: --slg cannot be combined with --controlnet (skipped layers have no residual to inject into)",
        "slg");
}

void check_control_options(const model::Options& opts, bool check_render_inputs) {
  const engine::ModelSpec h3_spec{.family = "h3", .supports_controlnet = true};
  engine::validate_control(opts, h3_spec, check_render_inputs);
  if (opts.controlnet.empty()) return;
  engine::check_file(opts.controlnet.path, "ControlNet");
  (void)model::controlnet::probe(Safetensors(opts.controlnet.path), opts.controlnet.path);
  check_control_compat(opts);
  if (check_render_inputs) engine::check_file(opts.control, "control");
}

void check_files(const model::Options& opts, bool check_render_inputs = false) {
  engine::check_file(opts.checkpoint, "checkpoint");
  for (const lora::File& f : opts.loras) engine::check_file(f.path, "LoRA");
  if (!opts.dwd_adapter.empty()) {
    engine::check_file(opts.dwd_adapter, "DWD adapter");
    model::SolH3DWDHead::validate(opts.dwd_adapter);
  }
  if (opts.latent_upscaler.active()) {
    engine::check_file(opts.latent_upscaler.checkpoint, "latent_upscaler");
    model::LatentUpscaler::probe(opts.latent_upscaler.checkpoint);
  }
  if ((opts.preview_vae.mode == engine::PreviewVaeMode::required ||
       opts.preview_vae.mode == engine::PreviewVaeMode::explicit_path) &&
      !opts.preview_vae.path.empty()) {
    engine::check_file(opts.preview_vae.path, "preview");
    if (!tae::Decoder::is_taeh3_file(opts.preview_vae.path))
      throw engine::ValidationError(
          "preview: " + parse::utf8_from_path(opts.preview_vae.path) + " is not a valid TAEH3 checkpoint", "preview");
  }
  if (!opts.plato_key.empty()) engine::check_file(opts.plato_key, "PlatoKey");
  check_control_options(opts, check_render_inputs);
  if (!check_render_inputs) return;
  if (!opts.codec_opsd.lora.empty()) engine::check_file(opts.codec_opsd.lora, "Ref LoRA");
  if (!opts.codec_opsd.ref_mask.empty()) engine::check_file(opts.codec_opsd.ref_mask, "ref_mask");
  if (!opts.first_frame.empty()) engine::check_file(opts.first_frame, "first_frame");
  if (!opts.last_frame.empty()) engine::check_file(opts.last_frame, "last_frame");
  for (const refmod::Spec& rm : opts.refmods) engine::check_file(rm.path, "RefMod");
  models::h3::check_canvas_options(opts);
}

model::W4A4LoadOptions make_w4a4_opts(const model::Options& o, const fs::path& overlay,
                                      model::CalibrateProgress on_cal = {}) {
  return {.act_scales = o.act_scales, .hessians_dir = o.hessians, .adapter_overlay = overlay,
          .explicit_models_dir = o.has_explicit_models ? o.models : fs::path{}, .spill_dir = o.spill_dir,
          .vram_budget = o.vram_budget_bytes, .force_host_refiner = o.force_host_refiner,
          .nvfp4_hadamard = o.is_nvfp4_hadamard, .av_lambda = o.av_lambda.value_or(-1.f),
          .keep_int8_blocks_mask = o.keep_int8_blocks_mask, .on_calibrate = std::move(on_cal),
          .dial_condition_bias = o.dial_condition_bias};
}

void build_default_knots(model::Options& options, const char* head_source = nullptr) {
  const char* source = head_source ? head_source : "explicit --knots";
  if (options.pack.knots.empty()) {
    if (options.pack.sampler == model::Sampler::piflow) {
      source = "--steps + --shift";
      options.pack.knots = model::shifted_schedule(options.steps > 0 ? options.steps : 4, options.pack.shift_video);
    } else if (options.steps > 0) {
      source = "--steps + --shift";
      options.pack.knots.reserve(std::size_t(options.steps) + 1);
      const float s = options.pack.shift_video;
      for (int i = 0; i < options.steps; ++i) {
        const float t = 1.f - float(i) / float(options.steps);
        options.pack.knots.push_back((s * t) / (1.f + (s - 1.f) * t));
      }
      options.pack.knots.push_back(0.f);
    } else {
      source = "default";
      options.pack.knots = {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
    }
  }
  if (options.pack.knots.size() >= 2) {
    const float sv = options.pack.shift_video, sa = options.pack.shift_audio;
    const float s0 = options.pack.knots[0], s1 = options.pack.knots[1];
    log("schedule", std::format("source={} steps={} shift={:g}/{:g} s0=({:.4f},{:.4f}) s1=({:.4f},{:.4f})",
                                source, options.pack.knots.size() - 1, sv, sa,
                                s0, model::shift_sigma(s0, sv, sa), s1, model::shift_sigma(s1, sv, sa)));
  }
}

model::Options resolve_options(model::Options options, bool query_gpu = true, bool emit_log = true,
                               bool allow_preview_download = false) {
  engine::apply_env_defaults(options);
  const auto roots = parse::model_search_roots(options.has_explicit_models ? options.models : fs::path{});
  const bool has_fp4 = query_gpu ? gpu::has_fp4_device(options.device) : false;
  if (options.checkpoint.empty() && !options.pack.is_remake)
    options.checkpoint = model::find_default_checkpoint(roots, has_fp4);
  if (options.checkpoint.empty())
    throw std::runtime_error(options.pack.is_remake
                                 ? "remake mode requires an explicit --checkpoint (e.g. viggle_remake_swap_*)"
                                 : "the checkpoint is not set (--checkpoint, or a preset that names it)");
  options.checkpoint = parse::resolve_model(options.checkpoint, "diffusion_models", roots, "checkpoint", true, emit_log);
  model::resolve_text_encoder(options, roots, has_fp4, emit_log);
  if (!options.plato_key.empty())
    options.plato_key = parse::resolve_model(options.plato_key, "plato_keys", roots, "plato_key", true, emit_log);
  model::resolve_vae_paths(options, roots, true, emit_log, allow_preview_download);
  if (!options.tokenizer.empty())
    options.tokenizer = parse::resolve_model(options.tokenizer, "text_encoders", roots, "tokenizer", true, emit_log);
  if (!options.dwd_adapter.empty()) {
    const fs::path dm = parse::resolve_model(options.dwd_adapter, "diffusion_models", roots, "dwd_adapter",
                                             !parse::is_bare_filename(options.dwd_adapter), emit_log);
    std::error_code ec;
    options.dwd_adapter = (!parse::is_bare_filename(options.dwd_adapter) || (fs::exists(dm, ec) && !ec))
                              ? dm
                              : parse::resolve_model(options.dwd_adapter, "loras", roots, "dwd_adapter", true, emit_log);
  }
  if (options.latent_upscaler.active()) {
    options.latent_upscaler.checkpoint = parse::resolve_model(
        options.latent_upscaler.checkpoint, "latent_upscale_models", roots, "latent_upscaler", true, emit_log);
  }
  engine::resolve_loras(options, roots, query_gpu, emit_log);
  if (options.auto_preset_lora_count > 0 && options.auto_preset_lora_count <= options.loras.size()) {
    bool user_has_basis = false;
    for (std::size_t i = options.auto_preset_lora_count; i < options.loras.size(); ++i)
      if (options.loras[i].strength != 0.f && model::has_h3_basis_head(options.loras[i].path)) { user_has_basis = true; break; }
    if (user_has_basis) {
      options.loras.erase(options.loras.begin(),
                          options.loras.begin() + static_cast<std::ptrdiff_t>(options.auto_preset_lora_count));
      if (!options.has_explicit_knots) options.pack.knots.clear();
      options.auto_preset_lora_count = 0;
      if (emit_log) log("anyflow2", "replaced implicit default preset LoRA with AnyFlow 2.0 adapter");
    }
  }
  for (refmod::Spec& rm : options.refmods) rm.path = refmod::resolve_path(rm.path.string(), roots, emit_log);
  dial::Result dials = dial::build(options.dials, roots, model::k_h3_dial_schema, emit_log);
  options.pack.dial_shift = std::move(dials.shift);
  options.dial_condition_bias = std::move(dials.condition_bias);
  options.dial_bias_key = std::move(dials.bias_key);
  if (!options.controlnet.path.empty())
    options.controlnet.path =
        parse::resolve_model(options.controlnet.path, "model_patches", roots, "controlnet", true, emit_log);
  if (options.codec_opsd.mode == engine::RefTokensMode::codec &&
      (options.codec_opsd.lora.empty() || options.codec_opsd.lora_strength <= 0.f))
    throw std::runtime_error(
        "--ref-tokens codec needs the CodecOPSD :ref LoRA. Download it once: huggingface-cli download "
        "HikariDawn/CodecOPSD-H3-Ref2VA codecopsd_minimax_h3_ref2va.safetensors --local-dir \"$TELA_MODELS/loras\" "
        "then add --lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref");
  if (!options.codec_opsd.lora.empty())
    options.codec_opsd.lora = parse::resolve_model(options.codec_opsd.lora, "loras", roots, "ref_lora", true, emit_log);
  return options;
}

model::CalibrateProgress make_calibrate_cb(tela_progress_fn fn, void* ctx, int cc, std::string gpu_name,
                                           const char* quant, std::size_t vram_budget, cudaStream_t stream,
                                           std::string fallback_label) {
  if (!fn) return {};
  return [fn, ctx, cc, gpu_name = std::move(gpu_name), quant, vram_budget, stream,
          fallback_label = std::move(fallback_label)](int done, int total, double elapsed_ms, std::string_view label) {
    const std::string lbl = label.empty() ? fallback_label : std::string(label);
    tela_progress_event ev{};
    ev.stage = TELA_STAGE_CALIBRATE, ev.block = done, ev.blocks = ev.total_blocks = total, ev.cc = cc;
    ev.gpu_name = gpu_name.c_str(), ev.quant = quant, ev.vram_budget = vram_budget, ev.stage_ms = elapsed_ms;
    ev.encode_ms = ev.dit_ms = ev.decode_ms = -1.0, ev.cuda_stream = stream;
    ev.label = lbl.empty() ? nullptr : lbl.c_str();
    fn(ctx, &ev);
  };
}

std::unique_ptr<model::RefLora> open_ref_lora(const model::Options& options) {
  if (options.codec_opsd.lora.empty()) return nullptr;
  engine::check_file(options.codec_opsd.lora, "Ref LoRA");
  auto ref = model::RefLora::open(options.codec_opsd.lora,
                                  {model::block_count, model::hidden, model::ffn, model::heads, model::head_dim},
                                  options.codec_opsd.lora_strength);
  log("codec_opsd", std::format("ref_lora={} pinned_mib={:.1f}", options.codec_opsd.lora.filename().string(),
                                double(ref->host_bytes()) / (1024.0 * 1024.0)));
  return ref;
}

void clear_model_state(model::Model& model, bool release_va) noexcept {
  model.graph_cache.reset();
  if (release_va) plan::close(model.plan);
  else plan::release_caches(model.plan);
  model.arena.release();
  if (release_va) model.branch_heap.release_va(), model.heap.release_va();
  else model.branch_heap.reset_nothrow(), model.heap.reset_nothrow();
  model.ref_lora.reset(), model.refiner_pinned.reset(), model.controlnet.reset();
  model.stream_pieces = {}, model.weights.reset(), model.buffers = {}, model.resident_blocks = 0;
}

std::size_t mapped_vram_bytes(const model::Model& model) noexcept {
  return model.heap.mapped() + model.branch_heap.mapped() + model::controlnet::mapped_bytes(model) + model.arena.capacity();
}

void unpin_dit_hosts(model::Model& model) noexcept {
  model.heap.unpin_host(), model.branch_heap.unpin_host();
  if (model.controlnet) model.controlnet->heap.unpin_host();
}

void park_heaps(model::Model& model, cudaStream_t stream, const char* reason = nullptr) {
  if (stream) gpu::sync_setup(stream);
  plan::release_caches(model.plan);
  model.arena.release();
  bool parked = false;
  if (model.heap.used() > 0 && !model.heap.is_parked()) model.heap.park(stream, HostPin::unpinned), parked = true;
  if (model.branch_heap.used() > 0 && !model.branch_heap.is_parked())
    model.branch_heap.park(stream, HostPin::unpinned), parked = true;
  if (model.controlnet && model.controlnet->heap.used() > 0 && !model.controlnet->heap.is_parked())
    model.controlnet->heap.park(stream, HostPin::unpinned), parked = true;
  unpin_dit_hosts(model);
  if (parked && reason) {
    model.heap_parks.fetch_add(1, std::memory_order_relaxed);
    perf::state().record_heap_park(reason);
  }
}

void warn_multistage_sampler_compat(const model::Options& opts, const model::Weights& weights) {
  if (model::stage_count(opts.pack.sampler) <= 1) return;
  const std::string_view name = parse::name_of(model::sampler_names, opts.pack.sampler);
  if (weights.head.kind != model::HeadKind::plain) {
    const char* head_label = weights.head.kind == model::HeadKind::pdd ? "PDD" : "AnyFlow 2.0 / horizon-basis";
    warn("", std::format(
                 "--sampler {} is a 2-stage RK solver (2 NFEs/step) paired with a single-stage {} head; "
                 "prefer --sampler euler or --sampler lcm unless explicitly testing.",
                 name, head_label));
    return;
  }
  static constexpr std::string_view k_single_stage_tags[] = {"turbo", "distill", "piflow", "pi_flow", "pi-flow",
                                                             "anyflow", "lcm"};
  for (const lora::File& lf : opts.loras) {
    if (lf.strength == 0.f) continue;
    const std::string fname = parse::ascii_lower(lf.path.filename().string());
    for (const std::string_view tag : k_single_stage_tags) {
      if (fname.find(tag) != std::string::npos) {
        warn("", std::format(
                     "--sampler {} is a 2-stage RK solver (2 NFEs/step) paired with single-stage distilled/turbo "
                     "LoRA {}; prefer --sampler euler or --sampler lcm unless explicitly testing.",
                     name, lf.path.filename().string()));
        return;
      }
    }
  }
}

void log_head_config(const ConfigurePlan& plan, const model::Options& opts, const model::Weights& weights) {
  const int steps = opts.pack.knots.size() > 1 ? int(opts.pack.knots.size()) - 1 : 0;
  if (weights.head.kind == model::HeadKind::pdd && plan.reloads_weights()) {
    log("pdd", std::format("active config: steps={} sampler={} cfg={:.1f} mp={:.2f} audio={} image_vae={}",
                           steps, opts.sampler_name, opts.cfg_scale, opts.pack.megapixels,
                           opts.pack.audio_mode == engine::AudioMode::none ? "none" : "on",
                           opts.image_vae.empty() ? "off" : opts.image_vae.filename().string()));
    if (!weights.has_audio && opts.image_vae.empty() && !opts.has_explicit_image_vae)
      notice("tela: hint: no 2D Image VAE found in models/vae/ (falling back to 3D video VAE); "
             "download minimax_h3_image_vae_fp16.safetensors from Comfy-Org/MiniMax-H3-Image "
             "(vae/minimax_h3_image_vae_fp16.safetensors)");
  } else if (weights.head.kind == model::HeadKind::horizon_basis &&
             (plan.reloads_weights() || plan.weights == WeightAction::rebranch)) {
    log("anyflow2", std::format("active config: steps={} sampler={} cfg={:.1f} shift={:g}/{:g} final_step={:g}",
                                steps, opts.sampler_name, opts.cfg_scale, opts.pack.shift_video, opts.pack.shift_audio,
                                weights.head.default_final_step_scale));
  }
}

std::size_t streamed_bytes(const model::Model& m) {
  if (m.resident_blocks >= model::block_count) return 0;
  std::size_t total = 0;
  for (const auto& copies : m.stream_pieces.copies)
    for (const Copy& c : copies) total += c.bytes;
  return total;
}

bool has_any_key(const Safetensors& st, std::initializer_list<std::string_view> keys) {
  return std::any_of(keys.begin(), keys.end(), [&](std::string_view k) { return st.has(k); });
}

void attach_dit_progress(model::Model& model, RenderState& s, model::Progress& dit_progress, int packed_rows, int steps) {
  if (!s.relay.fn && !s.relay.cancel) return;
  auto& b = s.relay.base;
  b.steps = steps, b.frames = vae::Decoder::output_frames(s.request.video_t);
  b.width = s.request.video_w * 16, b.height = s.request.video_h * 16;
  b.video_t = s.request.video_t, b.video_h = s.request.video_h, b.video_w = s.request.video_w;
  b.packed_rows = packed_rows, b.resident_blocks = model.resident_blocks, b.stream_bytes = streamed_bytes(model);
  s.relay.emit(TELA_STAGE_SAMPLE_START);
  dit_progress.ctx = &s.relay;
  dit_progress.on_block = [](void* ctx, int step, int steps_, int block, int blocks, cudaStream_t st) {
    auto* r = static_cast<ProgressRelay*>(ctx);
    if (r->cancel && r->cancel->load(std::memory_order_acquire)) throw std::runtime_error("render cancelled");
    if (!r->fn) return;
    tela_progress_event ev = r->base;
    ev.stage = TELA_STAGE_BLOCK, ev.step = step, ev.steps = steps_, ev.block = block, ev.blocks = blocks, ev.cuda_stream = st;
    r->fn(r->ctx, &ev);
  };
  dit_progress.on_step_x0 = [](void* ctx, int step, int steps_, const float* denoised, bool is_device,
                               int vt, int vh, int vw, double step_ms, cudaStream_t st) {
    auto* r = static_cast<ProgressRelay*>(ctx);
    if (r->cancel && r->cancel->load(std::memory_order_acquire)) throw std::runtime_error("render cancelled");
    if (!r->fn) return;
    r->base.dit_ms = (r->base.dit_ms < 0.0 ? 0.0 : r->base.dit_ms) + step_ms;
    tela_progress_event ev = r->base;
    ev.stage = TELA_STAGE_STEP_X0, ev.step = step, ev.steps = steps_, ev.video_t = vt, ev.video_h = vh, ev.video_w = vw;
    ev.stage_ms = step_ms, ev.denoised = denoised, ev.is_device = is_device ? 1 : 0, ev.cuda_stream = st;
    if (!r->tae && r->try_upgrade_tae) {
      r->tae = r->try_upgrade_tae(r->upgrade_ctx);
      if (r->tae) r->try_upgrade_tae = nullptr;
    }
    if (r->tae && denoised && vt > 0 && vh > 0 && vw > 0) {
      try {
        const tae::DecodeOptions opts{.allow_cuda_graph = r->tae_allow_graph, .max_vram_bytes = r->tae_vram_budget};
        const tae::VideoResult vr = r->tae->decode_video(denoised, is_device, vt, vh, vw, r->tae_fps, st, opts);
        if (vr.rgb && vr.frame_count > 0 && vr.width > 0 && vr.height > 0) {
          const int mid = vr.frame_count / 2;
          const std::size_t fbytes = std::size_t(vr.width) * std::size_t(vr.height) * 3;
          ev.decoded_rgb = vr.rgb + std::size_t(mid) * fbytes;
          ev.decoded_w = vr.width, ev.decoded_h = vr.height;
          if (r->tae_view)
            *r->tae_view = {.rgb = vr.rgb, .frame_count = vr.frame_count, .width = vr.width,
                            .height = vr.height, .fps = vr.fps};
        }
      } catch (const std::exception& err) {
        log("preview", std::format("disabling TAE preview for this render: {}", err.what()));
        if (st) gpu::drain_teardown(st);
        if (r->tae_view) *r->tae_view = {};
        r->tae->release_gpu();
        r->tae = nullptr;
      }
    }
    r->fn(r->ctx, &ev);
  };
  model.progress = &dit_progress;
}

void emit_summary(const model::Model& model, const tela_inputs& in, RenderState& s, const engine::Decoded& decoded,
                  const engine::RenderResult& out, double dit_ms, double total_ms) {
  if (!in.request && !s.relay.fn) {
    const std::string up_str = s.upscale_ms > 0.0 ? std::format(" upscale_ms={:.1f}", s.upscale_ms) : std::string{};
    log("stages", std::format("prompt_ms={:.1f} sheet_ms={:.1f} keyframe_ms={:.1f} guide_ms={:.1f} sound_ms={:.1f} pack_ms={:.1f} "
                              "restore_ms={:.1f}{} sample_ms={:.1f} decode_ms={:.1f}",
                              s.prompt_ms, s.sheet_ms, s.keyframe_ms, s.guide_ms, s.sound_ms, out.pack_ms,
                              out.restore_ms, up_str, out.sample_ms, out.decode_ms));
  }
  if (s.relay.fn) s.relay.base.dit_ms = dit_ms, s.relay.emit(TELA_STAGE_DONE, total_ms);
  const int frames = vae::Decoder::output_frames(s.request.video_t);
  engine::RenderLine line{.name = s.name, .output_s = frames <= 1 ? 0.0 : frames / 24.0,
                          .megapixels = double(s.request.video_h) * 16 * s.request.video_w * 16 / (1024.0 * 1024.0),
                          .total_s = total_ms / 1000.0, .dit_s = dit_ms / 1000.0, .frames = frames};
  if (!in.request) line.encode_s = out.encode_ms / 1000.0, line.decode_s = out.decode_ms / 1000.0, line.vae = decoded.vae_label;
  notice(engine::render_line(line));
  perf::state().emit({
      .streamed_blocks = model::block_count - model.resident_blocks,
      .total_blocks = model::block_count,
      .cc = model.profile.facts.cc,
      .enc_ms = in.request ? 0.0 : out.encode_ms,
      .dit_ms = dit_ms,
      .vae_ms = in.request ? 0.0 : out.decode_ms,
      .total_ms = total_ms,
      .load_ms = out.restore_ms,
      .peak_vram_bytes = out.peak_bytes,
  });
}

class H3Pipeline final : public engine::Pipeline {
 public:
  H3Pipeline() = default;
  ~H3Pipeline() override {
    if (configured_) {
      if (cudaSetDevice(options_.device) != cudaSuccess) (void)cudaGetLastError();
    }
    release_resources(nullptr);
  }

  engine::ModelSpec spec() const override {
    const bool has_audio = model_.weights.has_audio;
    return {.family = "h3",
            .total_blocks = model::block_count,
            .spatial_multiple = 32,
            .latent_channels = model::latent_channels,
            .default_fps = has_audio ? 24.f : 0.f,
            .supports_video = has_audio,
            .supports_audio = has_audio,
            .supports_controlnet = has_audio,
            .supports_dials = true,
            .supports_prompt_refs = true,
            .supports_spectral_trace = true};
  }

  engine::RenderMeta meta() const override {
    return {.family = "h3",
            .model = options_.checkpoint.empty() ? std::string{} : options_.checkpoint.stem().string(),
            .quant = meta_quant_name(model_.profile.precision)};
  }

  void configure(const engine::Options& common, const gpu::Profile&, cudaStream_t stream, tela_progress_fn fn,
                 void* ctx) override {
    const auto start = Clock::now();
    model::Options next = resolve_options(model::parse(common, false), true, true, true);
    const gpu::Profile profile = model::pick_profile(gpu::read(next.device), next);
    if (!next.controlnet.path.empty() && profile.precision.weights != linear::Format::int8 &&
        profile.precision.weights != linear::Format::bf16)
      throw engine::ValidationError("controlnet: --controlnet needs --quant dit=int8 or dit=bf16", "controlnet");
    const std::vector<lora::File> next_eff = effective_loras(next, model::has_dit_adapter_tensors(next.dwd_adapter));
    const std::vector<lora::File> cur_eff =
        configured_ ? effective_loras(options_, model::has_dit_adapter_tensors(options_.dwd_adapter))
                    : std::vector<lora::File>{};
    const fs::path next_overlay = model::resolve_adapter_overlay(next);
    check_files(next);
    std::size_t cn_bytes = 0;
    if (!next.controlnet.empty()) {
      cn_bytes = model::controlnet::estimate_bytes(next.controlnet.path, profile.precision.weights);
      const std::size_t avail = vram::usable_bytes(next.device, mapped_vram_bytes(model_), next.vram_budget_bytes);
      if (cn_bytes > avail)
        throw engine::ValidationError(
            std::format("controlnet: {} requires {:.2f} GiB VRAM ({}) which exceeds the {:.2f} GiB usable VRAM budget; "
                        "raise --vram-budget or drop --controlnet",
                        parse::utf8_from_path(next.controlnet.path.filename()),
                        double(cn_bytes) / double(std::size_t(1) << 30),
                        profile.precision.weights == linear::Format::int8 ? "int8" : "bf16",
                        double(avail) / double(std::size_t(1) << 30)),
            "vram-budget");
    }
    const Safetensors ckpt_probe(next.checkpoint);
    model::validate_head_compat(ckpt_probe, next.checkpoint, next_eff, next.dwd_adapter, next_overlay);
    if (!next.controlnet.empty() && model::is_unpruned_adaln_checkpoint(ckpt_probe))
      throw engine::ValidationError(
          "controlnet: --controlnet requires a pruned H3 checkpoint whose adaln_t_table matches the ControlNet's "
          "adaln_basis; use a pruned checkpoint or convert via `tela quantize`",
          "controlnet");

    const ConfigurePlan plan = plan_configure(next, profile.precision, cur_eff, next_eff);
    next.image_vae = plan.effective_image_vae;

    const int next_device = next.device;
    ConfigureStage stage{.next_options = std::move(next), .next_profile = profile,
                         .next_gpu_name = gpu::device_name(next_device)};
    if (plan.reopen_plan) stage.next_plan.emplace(plan::open(effective_attention(stage.next_options)));
    if (plan.weights != WeightAction::keep)
      stage.lora_stack.emplace(lora::open(next_eff, model::linears_for(ckpt_probe).all, model::lora_policy()));
    if (plan.reload_ref_lora) stage.next_ref_lora.emplace(open_ref_lora(stage.next_options));

    const gpu::Profile prev_profile = model_.profile;
    const std::size_t prev_vram_budget = model_.vram_budget;
    bool committed = false, weights_released = false, rebranch_started = false, controlnet_released = false;
    ScopeGuard on_abort{[&] {
      if (committed) return;
      if (controlnet_released) is_ready_ = false;
      if (weights_released) {
        release_resources(stream);
        model_.profile = prev_profile, model_.vram_budget = prev_vram_budget;
      } else if (rebranch_started) {
        model::clear_branches(model_, true);
        if (plan.had_prev_branches) is_ready_ = false;
      }
    }};

    stage_weights(plan, next_overlay, next_eff, stage, stream, fn, ctx, weights_released, rebranch_started);
    stage_controlnet(stage, cn_bytes, stream, controlnet_released);
    const char* head_src = model::apply_head_defaults(stage.next_options, model_.weights.head, model_.weights.has_audio);
    build_default_knots(stage.next_options, head_src);
    log_head_config(plan, stage.next_options, model_.weights);
    warn_multistage_sampler_compat(stage.next_options, model_.weights);
    if (const std::string msg = model::low_step_no_lora_warning(stage.next_options, model_.weights.head); !msg.empty())
      warn("", msg);
    if (plan.reset_cache) stage.next_cache.emplace(identity_of(stage.next_options));
    stage_codecs(plan, stage, stream);

    commit_configure(plan, stage);
    committed = true;
    if (plan.first_configure && options_.preview != engine::PreviewMode::on && !fn)
      write_banner(since_ms(start) / 1000.0);
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    if (!is_ready_)
      throw std::runtime_error("the engine has no weights loaded: the last tela_set failed, set valid options again");
    models::h3::check_inputs(in);
    const auto start = Clock::now();
    engine::RenderResult out;
    if (cancel_flag_ && cancel_flag_->load(std::memory_order_acquire)) throw std::runtime_error("render cancelled");

    RenderState s;
    s.eff = in, s.relay.cancel = cancel_flag_, s.eff_pack = options_.pack, s.eff_attn = effective_attention(options_);
    if (s.eff.frames == 0 && !model_.weights.has_audio) s.eff.frames = 1;
    if (!model_.weights.has_audio && s.eff.frames > 1)
      throw std::runtime_error("inputs: image-only checkpoint only supports single-frame rendering (--frames 1)");
    if (s.eff.cfg_scale <= 0.f && options_.cfg_scale > 0.f) s.eff.cfg_scale = options_.cfg_scale;
    if (!s.eff.prompt_neg && !options_.prompt_neg.empty()) s.eff.prompt_neg = options_.prompt_neg.c_str();
    if (fn) {
      s.relay.fn = fn, s.relay.ctx = ctx;
      auto& b = s.relay.base;
      b.steps = options_.pack.knots.size() > 1 ? model::nfe_count(options_.pack.sampler, options_.pack.knots) : 6;
      b.blocks = b.total_blocks = model::block_count, b.resident_blocks = model_.resident_blocks;
      b.is_spark = s.eff_attn.variant == plan::Variant::spark ? 1 : 0, b.spark_topk = s.eff_attn.topk;
      b.cc = model_.profile.facts.cc, b.gpu_name = gpu_name_.c_str(), b.quant = model::quant_label(model_.profile.precision);
      b.vram_budget = options_.vram_budget_bytes, b.encode_ms = b.dit_ms = b.decode_ms = -1.0, b.cuda_stream = stream;
      preview_tae_view_ = {};
      start_auto_preview_fetch(s.relay.fn != nullptr, s.eff_pack.is_lock_video);
    }
    ScopeGuard cancel_preview_fetch{[&] {
      if (cancel_flag_ && cancel_flag_->load(std::memory_order_acquire)) preview_fetch_.reset();
    }};

    {
      perf::Range nvtx_encode("encode");
      if (s.eff.request) {
        s.request = engine::request::read(s.eff.request);
        s.request.spectral = options_.spectral;
        model::coarse::check_request(s.request);
        s.name = parse::utf8_from_path(parse::path_from_utf8(s.eff.request).parent_path().filename());
      } else {
        models::h3::resolve_inputs(options_, model_, s);
        engine::Codecs& codecs = ensure_codecs(stream);
        stop_text_prefault();
        models::h3::run_conditioning_and_pack(options_, model_, codecs, cache_, stream, s, out);
        s.dit_peak_bytes = std::max(s.dit_peak_bytes, engine::current_vram_used_bytes(options_.device));
      }
    }

    const bool skip_decode = !options_.is_decode || options_.stop_after_step > 0;
    auto start_decode_prefetch = [&]() -> engine::Codecs::PrefetchGuard {
      if (in.request || skip_decode) return {};
      std::vector<engine::Stage> stages;
      if (!s.eff_pack.is_lock_video && s.request.dwd_adapter.empty() && options_.dwd_adapter.empty())
        stages.push_back((s.request.video_t == 1 && !options_.image_vae.empty()) ? engine::Stage::image_dec
                                                                                : engine::Stage::video_dec);
      if (s.eff_pack.needs_audio_decode() && s.request.audio_t > 0) stages.push_back(engine::Stage::audio_dec);
      return stages.empty() ? engine::Codecs::PrefetchGuard{}
                            : ensure_codecs().prefetch(stages, model_.resident_blocks < model::block_count ? 2 : 4);
    };

    engine::Codecs::PrefetchGuard prep_guard;
    if (!s.two_stage.active) prep_guard = start_decode_prefetch();

    model::Result dit_result = run_dit(s, in, stream, out);
    if (s.two_stage.active) {
      const bool run_stage2 =
          models::h3::run_latent_upscale_handoff(options_, model_, ensure_codecs(), dit_result, stream, s, out);
      s.two_stage.active = false;
      prep_guard = start_decode_prefetch();
      if (run_stage2) {
        const double s1_refiner = dit_result.refiner_ms, s1_sample = out.sample_ms, s1_restore = out.restore_ms;
        std::vector<double> s1_steps = std::move(dit_result.step_ms);
        dit_result = run_dit(s, in, stream, out);
        out.sample_ms += s1_sample, out.restore_ms += s1_restore, dit_result.refiner_ms += s1_refiner;
        s1_steps.insert(s1_steps.end(), dit_result.step_ms.begin(), dit_result.step_ms.end());
        dit_result.step_ms = std::move(s1_steps);
      }
    }
    engine::Decoded decoded;
    if (!in.request && !skip_decode) decoded = decode_outputs(s, dit_result, stream, out);

    out.peak_bytes = std::max({s.dit_peak_bytes, mapped_vram_bytes(model_), engine::current_vram_used_bytes(options_.device)});
    if (!options_.is_oneshot && model_.profile.residency == gpu::Residency::park) park_heaps(model_, stream);

    out.frames = std::move(decoded.frames), out.frame_count = decoded.frame_count;
    out.width = decoded.width, out.height = decoded.height;
    out.fps = (out.frame_count > 1 || model_.weights.has_audio) ? 24.f : 0.f;
    out.audio = std::move(decoded.audio), out.audio_rate = decoded.audio_rate;
    out.latent = std::move(dit_result.video), out.latent_c = model::latent_channels;
    out.latent_t = s.request.video_t, out.latent_h = s.request.video_h, out.latent_w = s.request.video_w;
    if (!dit_result.audio.empty() && s.request.audio_t > 0 && s.eff_pack.audio_mode != engine::AudioMode::none) {
      out.audio_latent = std::move(dit_result.audio);
      if (s.request.audio_scale != 1.f && s.request.audio_scale != 0.f) {
        const float inv = 1.f / s.request.audio_scale;
        for (float& v : out.audio_latent) v *= inv;
      }
      out.audio_latent_shape = {model::audio_in, model::audio_streams, s.request.audio_t, 0};
      out.audio_latent_ndim = 3;
    }
    out.step_ms = std::move(dit_result.step_ms);

    const double dit_ms = dit_result.refiner_ms + std::accumulate(out.step_ms.begin(), out.step_ms.end(), 0.0);
    emit_summary(model_, in, s, decoded, out, dit_ms, since_ms(start));
    return out;
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_flag_ = flag; }

  void free_vram(cudaStream_t stream) override {
    if (stream) gpu::sync_setup(stream);
    model_.graph_cache.reset();
    park_heaps(model_, stream);
    codecs_.reset();
    preview_tae_view_ = {};
    if (preview_tae_) preview_tae_->release_gpu();
    if (stream) gpu::sync_setup(stream);
  }

  engine::PreviewFramesView preview_frames() const noexcept override { return preview_tae_view_; }

  void release_vram(cudaStream_t stream) noexcept override { release_resources(stream); }

  std::size_t vram_mapped_bytes() const noexcept override {
    return mapped_vram_bytes(model_);
  }

  engine::ResidencyStatus residency_status() const noexcept override {
    engine::ResidencyStatus st{};
    if (codecs_) {
      st = codecs_->residency_status();
    } else {
      st.has_aux_stages = true;
      st.preload_requested = options_.is_preload_codecs;
      st.aux_tier = os::HostTier::disk;
      st.degraded_reason = (options_.is_preload_codecs || options_.is_oneshot) ? "" : "preload_disabled";
    }
    st.host_resident_bytes += model_.heap.host_shadow_bytes() + model_.branch_heap.host_shadow_bytes() +
                              (model_.refiner_pinned ? model_.refiner_pinned->size() : 0) +
                              (model_.controlnet ? model_.controlnet->heap.host_shadow_bytes() : 0);
    st.spill_bytes += model_.heap.spill_bytes() + model_.branch_heap.spill_bytes() +
                      (model_.controlnet ? model_.controlnet->heap.spill_bytes() : 0);
    st.heap_parks = model_.heap_parks.load(std::memory_order_relaxed);
    return st;
  }

 private:
  ConfigurePlan plan_configure(const model::Options& next, const gpu::Precision& next_precision,
                               const std::vector<lora::File>& cur_eff, const std::vector<lora::File>& next_eff) const {
    return models::h3::plan_configure(
        {.configured = configured_,
         .is_ready = is_ready_,
         .has_audio = model_.weights.has_audio,
         .head_kind = model_.weights.head.kind,
         .precision = model_.profile.precision,
         .options = &options_},
        next, next_precision, cur_eff, next_eff);
  }

  void release_resources(cudaStream_t stream) noexcept {
    stop_text_prefault();
    if (stream) gpu::drain_teardown(stream);
    cache_ = engine::Cache{}, codecs_.reset();
    preview_fetch_.reset();
    preview_tae_view_ = {};
    preview_tae_.reset();
    preview_tae_failed_ = false;
    clear_model_state(model_, true);
    is_ready_ = false;
  }

  void stop_text_prefault() noexcept { text_prefaulter_.stop(), prefault_text_.reset(); }

  void start_text_prefault(const fs::path& text_encoder, int device) {
    stop_text_prefault();
    if (text_encoder.empty()) return;
    std::error_code ec;
    if (!fs::is_regular_file(text_encoder, ec) || ec) return;
    try {
      Safetensors st(text_encoder);
      const std::size_t total = st.total_bytes();
      if (total == 0 || os::plan_host_tier(total, 0, vram::probe_host_budget(device)) == os::HostTier::disk) return;
      std::vector<os::PrefaultRange> ranges;
      ranges.reserve(st.shard_count());
      for (std::size_t i = 0; i < st.shard_count(); ++i) {
        const os::MappedFile& shard = st.shard(i);
        if (!shard.empty() && !shard.is_cached(0, shard.size())) ranges.push_back({shard.data(), shard.size()});
      }
      if (ranges.empty()) return;
      prefault_text_.emplace(std::move(st));
      text_prefaulter_.start(std::move(ranges));
    } catch (...) {
      stop_text_prefault();
    }
  }

  std::size_t dit_peer_host_need(const model::Options& opts) const noexcept {
    if (model_.heap.used() > 0) return 0;
    std::error_code ec;
    std::size_t dit_est =
        (!opts.checkpoint.empty() && fs::is_regular_file(opts.checkpoint, ec) && !ec)
            ? static_cast<std::size_t>(fs::file_size(opts.checkpoint, ec))
            : 0;
    if (!opts.controlnet.empty() && fs::is_regular_file(opts.controlnet.path, ec) && !ec)
      dit_est = vram::sat_add(dit_est, static_cast<std::size_t>(fs::file_size(opts.controlnet.path, ec)));
    const std::size_t vram_avail = vram::usable_bytes_or_fallback(opts.device, 0, opts.vram_budget_bytes);
    return vram::sat_sub(dit_est, vram_avail);
  }

  engine::CodecPaths codec_paths_for(const model::Options& opts) const {
    engine::CodecPaths paths = model::make_codec_paths(opts);
    paths.peer_host_need_bytes = dit_peer_host_need(opts);
    return paths;
  }

  engine::Codecs& ensure_codecs(cudaStream_t stream = nullptr) {
    if (!codecs_) {
      const engine::CodecPaths paths = codec_paths_for(options_);
      if (options_.is_preload_codecs && !options_.is_oneshot && stream && engine::Codecs::host_fits_codecs(paths))
        models::h3::ensure_vram(model_, options_.device, options_.vram_budget_bytes, stream,
                                engine::k_codec_preload_vram_bytes, std::size_t(512) << 20, "preload_codecs");
      codecs_ = std::make_unique<engine::Codecs>(paths);
    }
    return *codecs_;
  }

  void stage_weights(const ConfigurePlan& plan, const fs::path& overlay, std::span<const lora::File> next_eff,
                     ConfigureStage& stage, cudaStream_t stream, tela_progress_fn fn, void* ctx,
                     bool& weights_released, bool& rebranch_started) {
    if (plan.weights == WeightAction::keep) return;
    if (plan.weights == WeightAction::rebranch) {
      rebranch_started = true;
      model::attach_branches(model_, *stage.lora_stack, stream);
      return;
    }
    const model::Options& next = stage.next_options;
    const bool dwd_has_dit = model::has_dit_adapter_tensors(next.dwd_adapter);
    model::W4A4LoadOptions w4a4_opts = make_w4a4_opts(next, overlay);
    if (dwd_has_dit)
      log("dwd_adapter", std::format("folding DiT adapter overlay + LoRA from {}", next.dwd_adapter.filename().string()));
    else if (!overlay.empty())
      log("adapter_overlay", std::format("folding DiT adapter overlay + LoRA from {}{}", overlay.filename().string(),
                                         next.dwd_adapter.empty() ? " (Video VAE mode)" : ""));
    if (fn) {
      w4a4_opts.on_calibrate = make_calibrate_cb(fn, ctx, stage.next_profile.facts.cc, stage.next_gpu_name,
                                                 model::quant_label(stage.next_profile.precision),
                                                 next.vram_budget_bytes, stream, {});
      w4a4_opts.on_calibrate(0, model::block_count, 0.0, "load:" + next.checkpoint.filename().string());
    }
    weights_released = true;
    if (plan.weights == WeightAction::reload_new_device) {
      release_resources(stream);
    } else {
      stop_text_prefault();
      if (stream) gpu::sync_setup(stream);
      if (plan.codecs == CodecAction::reset) codecs_.reset();
      clear_model_state(model_, false);
      is_ready_ = false;
    }
    model_.profile = stage.next_profile, model_.vram_budget = next.vram_budget_bytes;
    model_.heap.set_spill_dir(next.spill_dir), model_.branch_heap.set_spill_dir(next.spill_dir);
    if (!codecs_) start_text_prefault(next.text_encoder, next.device);
    model::load(model_, next.checkpoint, *stage.lora_stack, stream, w4a4_opts);
    if (!loras_with(next_eff, lora::Apply::branch).empty()) model::attach_branches(model_, *stage.lora_stack, stream);
    else model_.branch_heap.reset();
  }

  void stage_controlnet(ConfigureStage& stage, std::size_t cn_bytes, cudaStream_t stream, bool& controlnet_released) {
    const std::filesystem::path& path = stage.next_options.controlnet.path;
    const linear::Format format = stage.next_profile.precision.weights;
    if (path.empty()) {
      if (model_.controlnet) stage.next_controlnet.emplace(nullptr);
      return;
    }
    if (model_.controlnet && model_.controlnet->path == path && model_.controlnet->format == format) return;
    if (model_.controlnet) {
      if (stream) gpu::sync_setup(stream);
      controlnet_released = true;
      model_.controlnet.reset();
    }
    const std::size_t headroom_bytes =
        model::controlnet::needs_conversion(path, format) ? (std::size_t(1024) << 20) : (std::size_t(512) << 20);
    models::h3::ensure_vram(model_, stage.next_options.device, stage.next_options.vram_budget_bytes, stream,
                            cn_bytes, headroom_bytes, nullptr);
    stage.next_controlnet.emplace(model::controlnet::load(path, format, stream, stage.next_options.spill_dir));
  }

  void stage_codecs(const ConfigurePlan& plan, ConfigureStage& stage, cudaStream_t stream) {
    const model::Options& next = stage.next_options;
    if (plan.codecs == CodecAction::reset) codecs_.reset();
    const bool preload = next.is_preload_codecs;
    const bool want_preload = preload && !next.is_oneshot;
    const engine::CodecPaths paths = codec_paths_for(next);
    const bool want_new = want_preload && (plan.codecs == CodecAction::reset ||
                                           (plan.codecs == CodecAction::reconfigure_retention && !codecs_) ||
                                           (plan.codecs == CodecAction::keep && (plan.first_configure || (plan.reloads_weights() && !codecs_))));
    if (want_preload && stream && (want_new || plan.codecs == CodecAction::reconfigure_retention) &&
        engine::Codecs::host_fits_codecs(paths))
      models::h3::ensure_vram(model_, next.device, next.vram_budget_bytes, stream,
                              engine::k_codec_preload_vram_bytes, std::size_t(512) << 20, "preload_codecs");
    if (plan.codecs == CodecAction::reconfigure_retention && codecs_)
      codecs_->configure(next.vram_budget_bytes, preload, paths.peer_host_need_bytes, next.is_oneshot);
    else if (want_new)
      stage.next_codecs = std::make_unique<engine::Codecs>(paths);
    else if (codecs_)
      codecs_->set_peer_host_need(paths.peer_host_need_bytes);
  }

  void commit_configure(const ConfigurePlan& plan, ConfigureStage& stage) noexcept {
    const bool tae_changed = !configured_ || stage.next_options.preview_vae.mode != options_.preview_vae.mode ||
                             stage.next_options.preview_vae.path != options_.preview_vae.path ||
                             stage.next_options.device != options_.device;
    options_ = std::move(stage.next_options), model_.profile = stage.next_profile;
    model_.vram_budget = options_.vram_budget_bytes, model_.is_oneshot = options_.is_oneshot;
    gpu_name_ = std::move(stage.next_gpu_name);
    if (stage.next_plan) model_.plan = std::move(*stage.next_plan);
    if (stage.next_ref_lora) model_.ref_lora = std::move(*stage.next_ref_lora);
    if (stage.next_codecs) codecs_ = std::move(*stage.next_codecs);
    else if (plan.codecs == CodecAction::reset) codecs_.reset();
    if (tae_changed) {
      preview_fetch_.reset();
      preview_tae_view_ = {};
      preview_tae_.reset();
      preview_tae_failed_ = false;
    }
    if (stage.next_cache) cache_ = std::move(*stage.next_cache);
    if (stage.next_controlnet) model_.controlnet = std::move(*stage.next_controlnet);
    configured_ = true, is_ready_ = true;
  }

  void write_banner(double ready_s) const {
    const engine::PackSettings& pack = options_.pack;
    const plan::Settings attn = effective_attention(options_);
    const std::size_t weights_bytes =
        model_.heap.used() + model_.branch_heap.used() + model::controlnet::used_bytes(model_);
    notice(engine::banner({.model = options_.checkpoint.stem().string(),
                           .preset = engine::preset_label(options_),
                           .ready_s = ready_s,
                           .gpu = gpu_name_,
                           .profile = model_.profile,
                           .power_limit_w = {},
                           .loras = effective_loras(options_, model::has_dit_adapter_tensors(options_.dwd_adapter)),
                           .attention = attn,
                           .dense_steps = pack.knots.size() > 1
                                              ? plan::warmup_steps(attn, model::nfe_count(pack.sampler, pack.knots))
                                              : 0,
                           .weights_bytes = weights_bytes,
                           .arena_bytes = model_.arena.capacity(),
                           .peak_bytes = mapped_vram_bytes(model_),
                           .vram_bytes = model_.profile.facts.vram,
                           .is_colour = engine::has_colour(2),
                           .kernel_image_ok = l2::probe_kernel_image(options_.device).ok,
                           .resident_blocks = model_.resident_blocks,
                           .total_blocks = model::block_count}));
  }

  model::Result run_dit(RenderState& s, const tela_inputs& in, cudaStream_t stream, engine::RenderResult& out) {
    auto mark = Clock::now();
    model::Progress dit_progress{};
    ScopeGuard detach_progress{[&] { model_.progress = nullptr; }};
    std::unique_ptr<model::hessian::Capture> hessian_cap;
    if (!options_.capture_hessians.empty()) {
      model::hessian::CaptureConfig hcfg{
          .out_dir = options_.capture_hessians,
          .layers = model::default_dit_layers(model::block_count),
          .group_names = model_.weights.has_audio ? model::hessian::av_group_names()
                                                  : std::vector<std::string>{"video"},
          .max_dim = model::ffn,
          .scales_filename = "h3-act-scales.safetensors"};
      hessian_cap = std::make_unique<model::hessian::Capture>(hcfg);
      model_.hessian_capture = hessian_cap.get();
      log("hessian", std::format("capturing 200 DiT layers -> {} (vram={:.0f} MiB)", options_.capture_hessians.string(),
                                 double(hessian_cap->vram_bytes()) / (1024.0 * 1024.0)));
    }
    ScopeGuard detach_hessian{[&] { model_.hessian_capture = nullptr; }};

    const plan::Settings win_attn = s.wplan.is_windowed() ? model::windowed_attention(s.eff_attn) : s.eff_attn;
    if (s.wplan.is_windowed() && !(win_attn == s.eff_attn))
      log("[tela:perf]", "event=windowed_cache_disable reason=windowed impact=reuse_ref_and_step_cache_off");
    const std::size_t stage_bytes =
        (s.wplan.is_windowed() || in.request || !s.request.dwd_adapter.empty() || !options_.is_decode ||
         options_.stop_after_step > 0 || s.two_stage.active)
            ? 0
            : ensure_codecs().decode_scratch_bytes(s.request.video_t, s.request.video_h, s.request.video_w,
                                                   s.request.audio_t, s.eff_pack.audio_mode, s.eff_pack.audio_window,
                                                   s.eff_pack.is_lock_video);
    if (!s.wplan.is_windowed())
      model::prepare(model_, s.request, s.eff_attn, stage_bytes, stream);
    else
      model::prepare(model_, model::make_window_request(s.wpacked.base_request, s.ctx_windows, s.window_schedule.seq_steps),
                     win_attn, 0, stream);
    gpu::sync_setup(stream);
    out.restore_ms = since_ms(mark);
    s.relay.tae = nullptr;
    s.relay.try_upgrade_tae = nullptr;
    s.relay.upgrade_ctx = nullptr;
    preview_tae_view_ = {};
    if (s.relay.fn && options_.preview != engine::PreviewMode::off &&
        options_.preview_vae.mode != engine::PreviewVaeMode::off && !s.eff_pack.is_lock_video) {
      const std::size_t usable =
          vram::usable_bytes(options_.device, mapped_vram_bytes(model_), options_.vram_budget_bytes);
      const std::size_t tae_headroom = vram::sat_sub(usable, mapped_vram_bytes(model_));
      if (tae_headroom > 0) {
        s.relay.tae_view = &preview_tae_view_;
        s.relay.tae_fps = options_.preview_vae.fps;
        s.relay.tae_allow_graph = options_.cuda_graph != plan::CudaGraph::off;
        s.relay.tae_vram_budget = tae_headroom;
        if (tae::Decoder* tae = ensure_preview_tae()) {
          s.relay.tae = tae;
        } else if (preview_fetch_.is_active()) {
          s.relay.try_upgrade_tae = [](void* p) { return static_cast<H3Pipeline*>(p)->ensure_preview_tae(); };
          s.relay.upgrade_ctx = this;
        }
      }
    }
    ScopeGuard release_tae{[&] {
      s.relay.tae = nullptr;
      s.relay.try_upgrade_tae = nullptr;
      s.relay.upgrade_ctx = nullptr;
      preview_tae_view_ = {};
      if (preview_tae_) {
        if (stream) gpu::drain_teardown(stream);
        preview_tae_->release_gpu();
      }
    }};
    const auto& base_req = s.wplan.is_windowed() ? s.wpacked.base_request : s.request;
    std::span<const float> prog_sigmas(base_req.sigmas);
    if (!s.wplan.is_windowed() && base_req.stop_after_step > 0 &&
        base_req.stop_after_step + 1 < int(prog_sigmas.size()))
      prog_sigmas = prog_sigmas.first(std::size_t(base_req.stop_after_step + 1));
    const int base_nfes = prog_sigmas.size() >= 2 ? model::nfe_count(base_req.sampler, prog_sigmas) : 1;
    attach_dit_progress(model_, s, dit_progress, s.wplan.is_windowed() ? s.ctx_windows[0].layout.rows : s.request.layout.rows,
                        s.wplan.is_windowed() ? int(s.ctx_windows.size()) * base_nfes : base_nfes);
    mark = Clock::now();
    model::Result dit_res =
        s.wplan.is_windowed()
            ? model::render_windowed(model_, s.wpacked.base_request, s.ctx_windows, win_attn, stream,
                                     s.window_schedule.seq_steps)
            : model::render(model_, s.request, s.eff_attn, stream);
    out.sample_ms = since_ms(mark);
    if (model_.is_oneshot && model_.heap.used() == 0) is_ready_ = false;
    if (hessian_cap) {
      gpu::sync_download(stream);
      hessian_cap->finalize(stream);
      log("hessian", std::format("finalized Hessians in {}", options_.capture_hessians.string()));
    }
    s.dit_peak_bytes = std::max({s.dit_peak_bytes, mapped_vram_bytes(model_), engine::current_vram_used_bytes(options_.device)});
    return dit_res;
  }

  engine::Decoded decode_outputs(RenderState& s, const model::Result& dit_res, cudaStream_t stream,
                                 engine::RenderResult& out) {
    engine::Codecs& codecs = ensure_codecs();
    ScopeGuard finish_decode{[&] { codecs.finish_decode(); }};
    const std::size_t decode_scratch =
        dit_res.dwd_frames.empty()
            ? codecs.decode_scratch_bytes(s.request.video_t, s.request.video_h, s.request.video_w, s.request.audio_t,
                                          s.eff_pack.audio_mode, s.eff_pack.audio_window, s.eff_pack.is_lock_video)
            : ((s.eff_pack.needs_audio_decode() && s.request.audio_t > 0) ? (std::size_t(512) << 20) : 0);
    if (decode_scratch > model_.arena.capacity()) {
      const std::size_t budget = models::h3::effective_budget_bytes(model_, options_.device, options_.vram_budget_bytes);
      const std::size_t mapped = model_.heap.mapped() + model_.branch_heap.mapped();
      if (options_.is_oneshot && mapped + decode_scratch + (std::size_t(256) << 20) > budget) {
        if (stream) gpu::sync_setup(stream);
        model_.graph_cache.reset();
        plan::release_caches(model_.plan);
        model_.arena.release(), model_.branch_heap.release(), model_.heap.release();
        model_.controlnet.reset();
        is_ready_ = false;
      } else {
        models::h3::ensure_vram(model_, options_.device, options_.vram_budget_bytes, stream, decode_scratch,
                                std::size_t(256) << 20, "decode_vram");
      }
    }
    models::h3::release_dit_host_pins(model_, stream);
    if (s.relay.fn) {
      s.relay.base.dit_ms = dit_res.refiner_ms + std::accumulate(dit_res.step_ms.begin(), dit_res.step_ms.end(), 0.0);
      s.relay.emit(TELA_STAGE_DECODE_START);
    }
    const auto mark = Clock::now();
    engine::Decoded decoded;
    {
      perf::Range nvtx_vae("vae_decode");
      decoded = codecs.decode(dit_res, s.request, s.eff, s.geometry, model_.arena, stream, s.eff_pack.audio_mode,
                              s.eff_pack.audio_window, s.eff_pack.is_lock_video);
    }
    s.dit_peak_bytes = std::max(s.dit_peak_bytes, engine::current_vram_used_bytes(options_.device));
    if (!s.eff_pack.is_lock_video) models::h3::composite_canvas(s.canvas, options_.mask, decoded);
    out.decode_ms = since_ms(mark);
    if (s.relay.fn) {
      s.relay.base.decode_ms = out.decode_ms;
      if (!decoded.frames.empty() && decoded.frame_count > 0 && decoded.width > 0 && decoded.height > 0) {
        const int idx = decoded.frame_count / 2;
        const std::size_t fbytes = std::size_t(decoded.width) * std::size_t(decoded.height) * 3;
        if (std::size_t(idx + 1) * fbytes <= decoded.frames.size()) {
          s.relay.base.decoded_rgb = decoded.frames.data() + std::size_t(idx) * fbytes;
          s.relay.base.decoded_w = decoded.width, s.relay.base.decoded_h = decoded.height;
        }
      }
      s.relay.emit(TELA_STAGE_DECODE_DONE, out.decode_ms);
    }
    return decoded;
  }

  void start_auto_preview_fetch(bool has_progress, bool is_lock_video) {
    if (!has_progress || is_lock_video || !options_.dub.empty() || options_.preview == engine::PreviewMode::off ||
        options_.preview_vae.mode != engine::PreviewVaeMode::auto_ || !options_.preview_vae.path.empty() ||
        preview_tae_ || preview_tae_failed_ || preview_fetch_.is_active())
      return;
    if (cancel_flag_ && cancel_flag_->load(std::memory_order_acquire)) return;
    if (fetch::is_offline()) {
      log("preview", "TAEH3 not found locally (offline); using linear preview");
      preview_tae_failed_ = true;
      return;
    }
    auto roots = parse::model_search_roots(options_.has_explicit_models ? options_.models : fs::path{});
    preview_fetch_.start([roots = std::move(roots)](const std::atomic<bool>& stop) {
      if (stop.load(std::memory_order_acquire)) return fs::path{};
      const fetch::ScopedOffline allow_online(false);
      return fetch::resolve_url(model::k_taeh3_url, "vae_approx", roots, "preview_vae", true, 30, &stop);
    });
  }

  void poll_preview_fetch() {
    if (!preview_fetch_.is_active()) return;
    fs::path path;
    std::string err;
    if (!preview_fetch_.try_take(path, &err)) return;
    if (path.empty()) {
      log("preview", std::format("TAEH3 preview unavailable ({}); using linear preview",
                                 err.empty() ? "download failed" : err));
      preview_tae_failed_ = true;
      return;
    }
    options_.preview_vae.path = std::move(path);
  }

  tae::Decoder* ensure_preview_tae() {
    if (options_.preview_vae.mode == engine::PreviewVaeMode::off) return nullptr;
    if (preview_tae_) return preview_tae_.get();
    if (preview_tae_failed_) return nullptr;
    poll_preview_fetch();
    const bool required = options_.preview_vae.mode == engine::PreviewVaeMode::required ||
                          options_.preview_vae.mode == engine::PreviewVaeMode::explicit_path;
    if (options_.preview_vae.path.empty()) {
      if (!required) return nullptr;
      const auto roots = parse::model_search_roots(options_.has_explicit_models ? options_.models : fs::path{});
      options_.preview_vae.path = model::resolve_preview_vae(options_.preview_vae, roots, true, true);
      if (options_.preview_vae.path.empty()) {
        preview_tae_failed_ = true;
        return nullptr;
      }
    }
    if (!required && !tae::Decoder::is_taeh3_file(options_.preview_vae.path)) {
      log("preview", std::format("ignoring invalid auto TAE {}; using linear preview",
                                 parse::utf8_from_path(options_.preview_vae.path.filename())));
      preview_tae_failed_ = true;
      return nullptr;
    }
    try {
      preview_tae_ = tae::Decoder::load(options_.preview_vae.path, options_.device);
      log("preview", std::format("loaded {}", parse::utf8_from_path(options_.preview_vae.path.filename())));
      return preview_tae_.get();
    } catch (const std::exception& err) {
      if (required) throw;
      log("preview", std::format("ignoring invalid auto TAE {} ({}); using linear preview",
                                 parse::utf8_from_path(options_.preview_vae.path.filename()), err.what()));
      preview_tae_failed_ = true;
      return nullptr;
    }
  }

  model::Options options_;
  model::Model model_;
  std::unique_ptr<engine::Codecs> codecs_;
  std::unique_ptr<tae::Decoder> preview_tae_;
  engine::PreviewFramesView preview_tae_view_{};
  bool preview_tae_failed_ = false;
  model::AsyncPreviewFetch preview_fetch_;
  engine::Cache cache_;
  std::optional<Safetensors> prefault_text_;
  os::AsyncPrefaulter text_prefaulter_;
  std::string gpu_name_;
  bool configured_ = false;
  bool is_ready_ = false;
  const std::atomic<bool>* cancel_flag_ = nullptr;
};

void validate_options(const engine::Options& common) {
  const model::Options parsed = model::parse(common, false);
  models::h3::check_latent_upscaler_guards(parsed, common);
  if (parsed.checkpoint.empty()) {
    models::h3::check_canvas_options(parsed);
    check_control_compat(parsed);
    return;
  }
  const model::Options opts = resolve_options(parsed, false, false);
  check_files(opts, true);
  std::error_code ec;
  if (fs::file_size(opts.checkpoint, ec) >= 8 && !ec) {
    const Safetensors ckpt_probe(opts.checkpoint);
    const std::vector<lora::File> eff_loras = effective_loras(opts, model::has_dit_adapter_tensors(opts.dwd_adapter));
    model::validate_head_compat(ckpt_probe, opts.checkpoint, eff_loras, opts.dwd_adapter,
                                model::resolve_adapter_overlay(opts));
    if (!opts.controlnet.empty() && model::is_unpruned_adaln_checkpoint(ckpt_probe))
      throw engine::ValidationError(
          "controlnet: --controlnet requires a pruned H3 checkpoint whose adaln_t_table matches the ControlNet's "
          "adaln_basis; use a pruned checkpoint or convert via `tela quantize`",
          "controlnet");
  }
}

void quantize_model(const engine::Options& common, const fs::path& out_path, cudaStream_t stream, tela_progress_fn fn,
                    void* ctx) {
  const model::Options opts = resolve_options(model::parse(common, false));
  check_files(opts);
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, opts.device));
  const fs::path overlay = model::resolve_adapter_overlay(opts);
  const std::vector<lora::File> eff_loras = effective_loras(opts, model::has_dit_adapter_tensors(opts.dwd_adapter));
  const Safetensors ckpt_probe(opts.checkpoint);
  model::validate_head_compat(ckpt_probe, opts.checkpoint, eff_loras, opts.dwd_adapter, overlay);
  for (const lora::File& lf : eff_loras)
    if (lf.apply == lora::Apply::branch)
      throw std::runtime_error("tela quantize folds LoRAs into exported weights; drop :branch from --lora " +
                               lf.path.filename().string());
  if (opts.quantize_format != linear::Format::int4 && opts.quantize_format != linear::Format::nvfp4)
    throw std::runtime_error("tela quantize: H3 checkpoints support --format int4 or --format nvfp4");
  const lora::Stack stack = lora::open(eff_loras, model::linears_for(ckpt_probe).all, model::lora_policy());
  const model::W4A4LoadOptions w4a4_opts = make_w4a4_opts(
      opts, overlay,
      make_calibrate_cb(fn, ctx, prop.major * 10 + prop.minor, parse::clean_gpu_name(prop.name),
                        opts.quantize_format == linear::Format::nvfp4 ? "NVFP4" : "W4A4",
                        opts.vram_budget_bytes, stream, out_path.filename().string()));
  if (opts.quantize_format == linear::Format::nvfp4)
    model::export_self_contained_nvfp4(opts.checkpoint, stack, out_path, stream, w4a4_opts);
  else
    model::export_self_contained_w4a4(opts.checkpoint, stack, out_path, stream, w4a4_opts);
}

}

namespace models::h3 {

bool same_file_path(const fs::path& a, const fs::path& b) {
  if (a == b) return true;
  std::error_code ec;
  return fs::equivalent(a, b, ec) && !ec;
}

std::size_t effective_budget_bytes(const model::Model& model, int device, std::size_t vram_budget_bytes) {
  return vram::usable_bytes(device, mapped_vram_bytes(model), vram_budget_bytes, model::controlnet::mapped_bytes(model));
}

void release_dit_host_pins(model::Model& model, cudaStream_t stream) {
  if (stream) gpu::sync_setup(stream);
  plan::release_caches(model.plan);
  unpin_dit_hosts(model);
}

void ensure_vram(model::Model& model, int device, std::size_t vram_budget_bytes, cudaStream_t stream,
                 std::size_t need_bytes, std::size_t headroom_bytes, const char* reason) {
  const std::size_t budget = effective_budget_bytes(model, device, vram_budget_bytes);
  const std::size_t mapped = model.heap.mapped() + model.branch_heap.mapped();
  if (mapped + need_bytes + headroom_bytes <= budget) {
    if (model.arena.capacity() > need_bytes) model.arena.release();
    return;
  }
  model.arena.release();
  const std::size_t keep_budget_bytes = budget > need_bytes + headroom_bytes ? budget - need_bytes - headroom_bytes : 0;
  bool evicted = false;
  if (model.branch_heap.mapped() > 0 && mapped > keep_budget_bytes && !model.branch_heap.is_parked())
    model.branch_heap.park(stream, HostPin::unpinned), evicted = true;
  const std::size_t branch_mapped = model.branch_heap.mapped();
  const std::size_t heap_budget_bytes = keep_budget_bytes > branch_mapped ? keep_budget_bytes - branch_mapped : 0;
  if (model.heap.mapped() > heap_budget_bytes) {
    const auto& w = model.weights;
    std::size_t keep_bytes = 0;
    if (heap_budget_bytes > 0 && model.heap.used() > 0) {
      for (int r = model::block_count - 1; r >= 1; --r)
        if (w.block_offset[r] > 0 && w.block_offset[r] <= heap_budget_bytes) { keep_bytes = w.block_offset[r]; break; }
      if (keep_bytes == 0 && w.non_block_bytes > 0 && w.non_block_bytes <= heap_budget_bytes)
        keep_bytes = w.non_block_bytes;
    }
    model.heap.set_resident(keep_bytes, stream, HostPin::unpinned);
    evicted = true;
  }
  if (need_bytes + headroom_bytes > budget && model.controlnet && model.controlnet->heap.mapped() > 0 &&
      !model.controlnet->heap.is_parked()) {
    model.controlnet->heap.park(stream, HostPin::unpinned);
    evicted = true;
  }
  if (evicted && reason) {
    model.heap_parks.fetch_add(1, std::memory_order_relaxed);
    perf::state().record_heap_park(reason);
  }
}

const engine::Family& family() {
  static const engine::Family k_h3_family{
      .name = "h3",
      .probe = [](const Safetensors& st) -> std::optional<engine::ModelSpec> {
        if (!has_any_key(st, {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
                              "model.diffusion_model.blocks.0.attn.qkv_proj.q_weight",
                              "diffusion_model.blocks.0.attn.qkv_proj.weight",
                              "diffusion_model.blocks.0.attn.qkv_proj.q_weight", "blocks.0.attn.qkv_proj.weight",
                              "blocks.0.attn.qkv_proj.q_weight", "transformer_blocks.0.attn.to_qkv.weight",
                              "transformer.transformer_blocks.0.attn.to_qkv.weight"}))
          return std::nullopt;
        const bool has_audio =
            has_any_key(st, {"model.diffusion_model.audio_patch_proj.weight", "diffusion_model.audio_patch_proj.weight",
                             "audio_patch_proj.weight", "transformer.audio_proj_in.weight", "audio_proj_in.weight",
                             "model.diffusion_model.audio_proj_in.weight"});
        return engine::ModelSpec{.family = "h3",
                                 .total_blocks = model::block_count,
                                 .spatial_multiple = 32,
                                 .latent_channels = model::latent_channels,
                                 .default_fps = has_audio ? 24.f : 0.f,
                                 .supports_video = has_audio,
                                 .supports_audio = has_audio,
                                 .supports_controlnet = has_audio,
                                 .supports_dials = true,
                                 .supports_prompt_refs = true,
                                 .supports_spectral_trace = true};
      },
      .options = &model::option_defs,
      .validate = &validate_options,
      .find_default_ckpt = [](std::span<const parse::ModelRoot> roots, bool prefer_nvfp4) {
        return model::find_default_checkpoint(roots, prefer_nvfp4);
      },
      .create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<H3Pipeline>(); },
      .quantize = &quantize_model,
  };
  return k_h3_family;
}

}

namespace model {

const char* quant_label(const gpu::Precision& p) noexcept {
  switch (p.weights) {
    case linear::Format::int4: return p.linear == linear::Path::w4a8 ? "W4A8" : "W4A4";
    case linear::Format::int8: return "W8A8";
    case linear::Format::int8_cb4: return "W4A8CB";
    case linear::Format::bf16: return "BF16";
    case linear::Format::nvfp4: return p.linear == linear::Path::w4a8 ? "NVFP4A8" : "NVFP4";
  }
  return "INT8";
}

std::filesystem::path resolve_adapter_overlay(const Options& options) {
  std::filesystem::path overlay;
  if (has_dit_overlay_tensors(options.dwd_adapter)) overlay = options.dwd_adapter;
  for (const lora::File& f : options.loras) {
    if (!has_dit_overlay_tensors(f.path)) continue;
    if (!overlay.empty() && models::h3::same_file_path(overlay, f.path)) continue;
    if (f.apply != lora::Apply::fold)
      throw std::runtime_error(f.path.filename().string() +
                               ": contains DiT adapter weight overrides (such as pi-H3) and requires :fold on an INT8/BF16 base checkpoint");
    if (!overlay.empty())
      throw std::runtime_error("conflicting DiT adapter overlays: " + overlay.filename().string() + " and " +
                               f.path.filename().string());
    overlay = f.path;
  }
  return overlay;
}

bool needs_weight_reload(bool is_ready, const Options& cur, const Options& next, const gpu::Precision& cur_precision,
                         const gpu::Precision& next_precision, const std::vector<lora::File>& cur_eff,
                         const std::vector<lora::File>& next_eff) {
  return !is_ready || next.checkpoint != cur.checkpoint || next.device != cur.device ||
         next.dwd_adapter != cur.dwd_adapter || resolve_adapter_overlay(next) != resolve_adapter_overlay(cur) ||
         next.vram_budget_bytes != cur.vram_budget_bytes || next.ram_budget_bytes != cur.ram_budget_bytes ||
         next.force_host_refiner != cur.force_host_refiner ||
         next.spill_dir != cur.spill_dir || next.act_scales != cur.act_scales ||
         next.hessians != cur.hessians || next.is_nvfp4_hadamard != cur.is_nvfp4_hadamard ||
         next.av_lambda != cur.av_lambda || next.keep_int8_blocks_mask != cur.keep_int8_blocks_mask ||
         next.dial_bias_key != cur.dial_bias_key || next_precision.weights != cur_precision.weights ||
         !same_loras(loras_with(next_eff, lora::Apply::fold), loras_with(cur_eff, lora::Apply::fold));
}

}

namespace models::h3 {

ConfigurePlan plan_configure(const ConfigureSnapshot& cur, const model::Options& next,
                             const gpu::Precision& next_precision, const std::vector<lora::File>& cur_eff,
                             const std::vector<lora::File>& next_eff) {
  const model::Options& cur_opts = *cur.options;
  ConfigurePlan plan;
  plan.first_configure = !cur.configured;
  const std::vector<lora::File> cur_branches =
      cur.configured ? loras_with(cur_eff, lora::Apply::branch) : std::vector<lora::File>{};
  plan.had_prev_branches = !cur_branches.empty();
  if (cur.configured && next.device != cur_opts.device) plan.weights = WeightAction::reload_new_device;
  else if (!cur.configured || model::needs_weight_reload(cur.is_ready, cur_opts, next, cur.precision, next_precision,
                                                         cur_eff, next_eff))
    plan.weights = WeightAction::reload_same_device;
  else if (!same_loras(loras_with(next_eff, lora::Apply::branch), cur_branches))
    plan.weights = WeightAction::rebranch;

  model::Options normalized = next;
  if (!plan.reloads_weights() && !cur.has_audio && cur.head_kind == model::HeadKind::pdd &&
      !normalized.has_explicit_image_vae && normalized.image_vae == "auto")
    normalized.image_vae = cur_opts.image_vae;
  plan.effective_image_vae = normalized.image_vae;

  plan.reopen_plan = !cur.configured || !cur.is_ready || plan.weights == WeightAction::reload_new_device ||
                     !(effective_attention(normalized) == effective_attention(cur_opts));
  if (cur.configured && (plan.weights == WeightAction::reload_new_device || !same_codecs(normalized, cur_opts)))
    plan.codecs = CodecAction::reset;
  else if (cur.configured && (normalized.is_preload_codecs != cur_opts.is_preload_codecs ||
                              normalized.is_oneshot != cur_opts.is_oneshot))
    plan.codecs = CodecAction::reconfigure_retention;
  const bool ref_lora_changed =
      cur.configured && (normalized.codec_opsd.is_enabled != cur_opts.codec_opsd.is_enabled ||
                         normalized.codec_opsd.lora != cur_opts.codec_opsd.lora ||
                         normalized.codec_opsd.lora_strength != cur_opts.codec_opsd.lora_strength);
  plan.reload_ref_lora = plan.reloads_weights() || ref_lora_changed;
  plan.reset_cache = !cur.configured || plan.reloads_weights() || plan.codecs == CodecAction::reset ||
                     identity_of(normalized) != identity_of(cur_opts);
  return plan;
}

}

}
