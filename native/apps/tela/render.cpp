#include "cli.h"
#include "core/fetch.h"
#include "core/log.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "tela/engine.h"
#include "output_name.h"
#include "preview.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::cli {
namespace {

namespace fs = std::filesystem;

struct RenderCli {
  RenderSpec spec;
  RefBundle refs;
  std::vector<fs::path> batch_guides;
  fs::path output;
  std::string request, name, shots, from;
  bool has_prompt = false;
  bool has_name = false;
  bool dry_run = false;
  MetadataMode metadata = MetadataMode::embed;
  float preview_scale = 1.0f;
};

struct ShotEntry {
  RenderSpec spec;
  RefBundle refs;
  bool has_refs = false;
  std::optional<bool> chain;
  bool has_seed = false;
  bool has_cfg = false;
};

int resolve_frames_for_fps(const RenderSpec& spec, double fps) {
  if (spec.frames > 0) return spec.frames;
  if (spec.seconds) return std::max(1, int(std::nearbyint(*spec.seconds * (fps > 0.0 ? fps : 24.0))));
  return 0;
}

bool is_off_token(std::string_view s) {
  const std::string low = ascii_lower(s);
  return low.empty() || low == "none" || low == "off";
}

bool is_latent_output_ext(const fs::path& path) {
  return !path.empty() && ascii_lower(path.extension().string()) == ".safetensors";
}

bool is_inactive_latent_only_val(std::string_view v) {
  const std::string low = ascii_lower(parse::trim(v));
  return low.empty() || low == "0" || low == "off" || low == "none" || low == "false";
}

std::string active_latent_only_key(std::span<const std::string> opts) {
  std::vector<std::pair<std::string, std::string>> last;
  for (const std::string& o : opts) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    const engine::OptionDef* def = find_known_option(k);
    if (!def || def->role != engine::OptionRole::latent_only) continue;
    const std::string val = has_eq ? std::string(v) : std::string("1");
    auto it = std::find_if(last.begin(), last.end(), [&](const auto& p) { return p.first == k; });
    if (it != last.end()) it->second = val;
    else last.emplace_back(k, val);
  }
  for (const auto& [k, v] : last)
    if (!is_inactive_latent_only_val(v)) return k;
  return {};
}

bool is_decode_disabled(std::span<const std::string> opts) {
  const std::string v = find_option_value(opts, "decode");
  return !v.empty() && is_inactive_latent_only_val(v);
}

void write_latent_output(const tela_engine* eng, const tela_outputs& out, const tela_output_spec& spec,
                         const fs::path& dst, std::string_view metadata_json = {}) {
  if (!out.latent || out.latent_floats == 0 || spec.latent_c <= 0 || spec.latent_t <= 0 || spec.latent_h <= 0 ||
      spec.latent_w <= 0)
    throw std::runtime_error("render produced no latent tensor for " + parse::utf8_from_path(dst));
  std::vector<std::pair<std::string, TensorView>> tensors;
  tensors.emplace_back(
      "video", TensorView{Dtype::f32, {spec.latent_c, spec.latent_t, spec.latent_h, spec.latent_w},
                          reinterpret_cast<const std::byte*>(out.latent), out.latent_floats * sizeof(float)});
  const float* audio_data = nullptr;
  std::size_t audio_floats = 0;
  int audio_shape[4]{};
  int audio_ndim = 0;
  if (tela_get_audio_latent(eng, &audio_data, &audio_floats, audio_shape, &audio_ndim) == 0 && audio_data != nullptr &&
      audio_floats > 0 && audio_ndim > 0) {
    std::vector<std::int64_t> ashape(audio_shape, audio_shape + audio_ndim);
    tensors.emplace_back("audio", TensorView{Dtype::f32, std::move(ashape),
                                             reinterpret_cast<const std::byte*>(audio_data),
                                             audio_floats * sizeof(float)});
  }
  std::vector<std::pair<std::string, std::string>> meta = {{"format", "tela_av_latent_v1"}};
  if (spec.family && *spec.family) meta.emplace_back("family", spec.family);
  if (!metadata_json.empty()) meta.emplace_back("tela", std::string(metadata_json));
  write_safetensors(dst, tensors, meta);
}

RenderSpec make_resolved_spec(const RenderSpec& base, const engine::RenderMeta& meta, const tela_engine* eng,
                              int w, int h, int frames, const fs::path* batch_guide = nullptr) {
  RenderSpec s = base;
  if (!has_option_key(s.options, "preset") && !has_option_key(s.options, "checkpoint") && s.model.empty()) {
    if (engine::resolved_preset_label(eng).ends_with(" (auto)")) s.options.insert(s.options.begin(), "preset=default");
  }
  const fs::path ckpt = engine::resolved_checkpoint(eng);
  if (!ckpt.empty()) s.model = parse::utf8_from_path(ckpt.filename());
  else if (!meta.model.empty()) s.model = meta.model;
  if (w > 0 && h > 0) { s.width = w; s.height = h; s.size = std::to_string(w) + "x" + std::to_string(h); }
  if (frames > 0) { s.frames = frames; s.seconds.reset(); }
  if (batch_guide) s.refs.push_back(parse::utf8_from_path(*batch_guide));
  return s;
}

struct ShotFrames {
  std::string first = "off";
  std::string last = "off";
  bool chains_prev = false;
};

ShotFrames resolve_shot_frames(const ShotEntry& sh, std::string_view cli_ff, std::string_view cli_lf,
                               std::string_view ff_key, std::string_view lf_key, std::size_t idx, std::size_t total) {
  ShotFrames out;
  const std::string sh_ff = ff_key.empty() ? std::string{} : find_option_value(sh.spec.options, ff_key);
  const std::string sh_lf = lf_key.empty() ? std::string{} : find_option_value(sh.spec.options, lf_key);
  if (!sh_ff.empty()) {
    const std::string low = ascii_lower(sh_ff);
    if (low == "prev" || low == "chain") out.chains_prev = (idx > 0);
    else if (!is_off_token(low)) out.first = sh_ff;
  } else if (idx == 0 && !is_off_token(cli_ff)) {
    out.first = std::string(cli_ff);
  } else if (idx > 0 && sh.chain.value_or(true)) {
    out.chains_prev = true;
  }
  if (!sh_lf.empty()) {
    if (!is_off_token(sh_lf)) out.last = sh_lf;
  } else if (idx + 1 == total && !is_off_token(cli_lf)) {
    out.last = std::string(cli_lf);
  }
  return out;
}

std::string role_key(engine::OptionRole role) {
  const engine::OptionDef* def = find_known_role(role);
  return def ? std::string(def->key) : std::string{};
}

std::string role_value(std::span<const std::string> opts, engine::OptionRole role) {
  const std::string k = role_key(role);
  return k.empty() ? std::string{} : find_option_value(opts, k);
}

std::vector<std::string> collect_asset_values(std::span<const std::string> opts, std::string_view subdir) {
  std::vector<std::string> out;
  for (const std::string& o : opts) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    if (!has_eq) continue;
    const engine::OptionDef* def = find_known_option(k);
    if (!def || def->kind != engine::OptionKind::model_asset || !def->model_subdir || def->model_subdir != subdir)
      continue;
    const std::string low = ascii_lower(v);
    if (low == "none" || low == "off") out.clear();
    else out.emplace_back(v);
  }
  return out;
}

RenderCli parse_args(const std::vector<std::string>& args) {
  RenderCli cli;
  for (FlagCursor pre{args, 0, true}; !pre.done();) {
    auto [key, eq] = pre.next();
    std::string norm = ascii_lower(key);
    std::replace(norm.begin(), norm.end(), '_', '-');
    if (norm == "from") {
      if (!cli.from.empty()) usage("--from may only be specified once");
      cli.from = pre.need(key, eq);
    } else if (!eq && pre.peek()) {
      (void)pre.need(key, eq);
    }
  }
  if (!cli.from.empty()) {
    cli.spec = load_spec_file(path_from_utf8(cli.from));
    cli.has_prompt = !cli.spec.prompt.empty();
    cli.refs = parse_refs(cli.spec.refs);
  }
  bool cli_has_refs = false, cli_has_frames = false, cli_has_seconds = false, cli_has_model = false;
  auto begin_ref_override = [&] {
    if (!cli.from.empty() && !cli_has_refs) {
      cli.spec.refs.clear();
      cli.refs = {};
    }
    cli_has_refs = true;
  };
  std::vector<fs::path> guide_lists;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    std::string norm = ascii_lower(key);
    std::replace(norm.begin(), norm.end(), '_', '-');

    if (norm == "from") {
      (void)cur.need(key, eq);
    } else if (norm == "ref" || norm == "input") {
      begin_ref_override();
      const std::string val = cur.need(key, eq);
      cli.spec.refs.push_back(val);
      cli.refs.add(val);
    } else if (norm == "shots") {
      cli.shots = cur.need(key, eq);
    } else if (norm == "prompt") {
      apply_spec_field(cli.spec, "prompt", cur.need(key, eq), SpecPolicy::local_fs);
      cli.has_prompt = true;
    } else if (norm == "prompt-neg") {
      apply_spec_field(cli.spec, "prompt-neg", cur.need(key, eq), SpecPolicy::local_fs);
    } else if (norm == "guide") {
      begin_ref_override();
      const std::string val = cur.need(key, eq);
      cli.spec.refs.push_back(val);
      cli.refs.guides.push_back({val, 0.0, 0});
    } else if (norm == "guides") {
      guide_lists.push_back(cur.need(key, eq));
    } else if (norm == "sheet") {
      begin_ref_override();
      const std::string val = cur.need(key, eq);
      cli.spec.refs.push_back(val);
      cli.refs.sheets.push_back({val, 0.0, 0});
    } else if (norm == "audio") {
      try {
        const AudioSpec parsed = parse_audio_spec(cur.need(key, eq));
        if (parsed.is_mode) {
          apply_spec_field(cli.spec, "audio", parsed.option_value, SpecPolicy::local_fs);
        } else {
          cli.spec.refs.push_back(parsed.path);
          cli.refs.audios.push_back(parsed.path);
          if (!parsed.option_value.empty())
            apply_spec_field(cli.spec, "audio", parsed.option_value, SpecPolicy::local_fs);
        }
      } catch (const std::exception& e) {
        usage(e.what());
      }
    } else if (norm == "output") {
      cli.output = cur.need(key, eq);
    } else if (norm == "name") {
      cli.name = cur.need(key, eq);
      cli.has_name = true;
    } else if (norm == "request") {
      cli.request = cur.need(key, eq);
    } else if (norm == "preview-scale") {
      cli.preview_scale = parse_flag_float(key, cur.need(key, eq));
      if (cli.preview_scale < 0.5f || cli.preview_scale > 4.0f) usage("--preview-scale must be in [0.5, 4]");
    } else if (norm == "metadata") {
      try { cli.metadata = parse_metadata_mode(cur.need(key, eq)); }
      catch (const std::exception& e) { usage(e.what()); }
    } else if (norm == "dry-run" || norm == "explain") {
      cli.dry_run = eq ? parse::toggle(key, *eq) : true;
    } else if (norm == "offline") {
      fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    } else if (norm == "cfg" || norm == "size" || norm == "seed" || norm == "width" || norm == "height" ||
               norm == "frames" || norm == "seconds" || norm == "crf" || norm == "pix-fmt" || norm == "model") {
      try {
        if (norm == "frames") { if (!cli_has_seconds) cli.spec.seconds.reset(); cli_has_frames = true; }
        else if (norm == "seconds") { if (!cli_has_frames) cli.spec.frames = 0; cli_has_seconds = true; }
        else if (norm == "width" || norm == "height") { cli.spec.size.clear(); }
        else if (norm == "model") { cli_has_model = true; }
        apply_spec_field(cli.spec, norm, cur.need(key, eq), SpecPolicy::local_fs);
      } catch (const std::exception& e) {
        usage(e.what());
      }
    } else {
      const engine::OptionDef* def = find_known_option(norm);
      if (!def) usage("unknown option '" + norm + "'");
      const std::string val = (def->kind == engine::OptionKind::flag) ? cur.opt(eq) : cur.need(key, eq);
      try {
        apply_spec_field(cli.spec, norm, val, SpecPolicy::local_fs);
      } catch (const std::exception& e) {
        usage(e.what());
      }
    }
  }
  resolve_video_encode(cli.spec.video_encode, cli.spec.has_crf);
  if (!cli.spec.model.empty() && (cli_has_model || !has_option_key(cli.spec.options, "checkpoint")))
    cli.spec.options.push_back("checkpoint=" + cli.spec.model);

  for (const fs::path& list : guide_lists) {
    std::ifstream in(list);
    if (!in) throw std::runtime_error("cannot read " + list.string());
    bool first_line = true;
    for (std::string line; std::getline(in, line); first_line = false) {
      if (first_line && line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);
      const std::string_view t = parse::trim(line);
      if (!t.empty() && t.front() != '#') cli.batch_guides.emplace_back(t);
    }
  }
  if (!cli.batch_guides.empty() && !cli.refs.guides.empty()) usage("--guides cannot be combined with video --ref");
  if (cli.spec.width > 0 && cli.spec.height == 0) usage("--width requires --height");
  if (cli.spec.height > 0 && cli.spec.width == 0) usage("--height requires --width");
  if (!cli.request.empty() && cli.output.empty()) usage("--request requires -o <latent.safetensors>");
  if (!cli.shots.empty() && !cli.batch_guides.empty()) usage("--shots cannot be combined with --guides");
  if (!cli.shots.empty() && !cli.request.empty()) usage("--shots cannot be combined with --request");
  if (!cli.from.empty() && !cli.request.empty()) usage("--from cannot be combined with --request");
  if (!cli.from.empty() && !cli.shots.empty()) usage("--from cannot be combined with --shots");
  if (cli.spec.frames > 0 && cli.spec.seconds) usage("--frames and --seconds cannot both be set");
  if (cli.spec.seed == 0) cli.spec.seed = random_seed();
  return cli;
}

std::vector<ShotEntry> load_shots_json(const std::string& raw) {
  std::string text;
  if (!raw.empty() && raw.front() == '@') {
    text = resolve_prompt_text(raw);
  } else if (raw.empty() || raw.front() == '[' || raw.front() == '{' ||
             raw.find('\n') != std::string::npos || raw.find('\r') != std::string::npos ||
             raw.find('\0') != std::string::npos) {
    text = raw;
  } else {
    std::error_code ec;
    text = fs::is_regular_file(path_from_utf8(raw), ec) ? resolve_prompt_text("@" + raw) : raw;
  }
  const nlohmann::json doc = nlohmann::json::parse(text);
  const nlohmann::json* arr = doc.is_array() ? &doc
                                             : (doc.is_object() && doc.contains("shots") && doc["shots"].is_array()
                                                    ? &doc["shots"]
                                                    : nullptr);
  if (!arr || arr->empty()) throw std::runtime_error("--shots: expected a non-empty JSON array of shots");
  std::vector<ShotEntry> shots;
  shots.reserve(arr->size());
  for (std::size_t i = 0; i < arr->size(); ++i) {
    const nlohmann::json& obj = (*arr)[i];
    if (!obj.is_object() || !obj.contains("prompt") || !obj["prompt"].is_string())
      throw std::runtime_error("--shots: shot " + std::to_string(i + 1) + " is missing a string 'prompt'");
    nlohmann::json spec_obj = obj;
    ShotEntry entry;
    if (spec_obj.contains("chain") && spec_obj["chain"].is_boolean()) {
      entry.chain = spec_obj["chain"].get<bool>();
      spec_obj.erase("chain");
    }
    if (spec_obj.contains("continue") && spec_obj["continue"].is_boolean()) {
      entry.chain = spec_obj["continue"].get<bool>();
      spec_obj.erase("continue");
    }
    entry.has_refs = spec_obj.contains("ref") || spec_obj.contains("refs");
    entry.has_seed = spec_obj.contains("seed") && !spec_obj["seed"].is_null();
    entry.has_cfg = spec_obj.contains("cfg") && !spec_obj["cfg"].is_null();
    parse_spec_json(spec_obj, entry.spec, SpecPolicy::local_fs, nullptr, nullptr, true);
    if (entry.spec.frames > 0 && entry.spec.seconds)
      throw std::runtime_error("--shots: shot " + std::to_string(i + 1) + " cannot set both 'frames' and 'seconds'");
    entry.refs = parse_refs(entry.spec.refs);
    shots.push_back(std::move(entry));
  }
  return shots;
}

void validate_shot_media_upfront(const std::vector<ShotEntry>& shots) {
  const std::string ff_key = role_key(engine::OptionRole::first_frame);
  for (const ShotEntry& sh : shots) {
    RenderSpec filtered = sh.spec;
    filtered.options.erase(std::remove_if(filtered.options.begin(), filtered.options.end(), [&](const std::string& o) {
                             const auto [k, v, has_eq] = parse::split_pair(o, true);
                             if (!has_eq || k != ff_key) return false;
                             const std::string low = ascii_lower(v);
                             return low == "prev" || low == "chain";
                           }),
                           filtered.options.end());
    validate_local_media_inputs(filtered);
  }
}

struct ProbedCliTarget {
  engine::Options parsed;
  fs::path checkpoint;
  std::optional<engine::ProbedModel> probed;
  bool standalone_upscaler = false;
};

ProbedCliTarget probe_cli_target(const std::vector<std::string>& options) {
  const fetch::ScopedOffline no_fetch;
  ProbedCliTarget out;
  std::vector<std::string_view> views;
  views.reserve(options.size());
  for (const std::string& o : options) views.emplace_back(o);
  try {
    out.parsed = engine::parse_with_auto_preset(views);
  } catch (...) {
    return out;
  }
  const auto roots = parse::model_search_roots(out.parsed.has_explicit_models ? out.parsed.models : fs::path{});
  if (!out.parsed.checkpoint.empty()) {
    out.checkpoint = out.parsed.checkpoint;
    try {
      out.checkpoint = parse::resolve_model(out.checkpoint, "diffusion_models", roots, "checkpoint", true, false);
    } catch (...) {}
  } else if (out.parsed.upscaler) {
    out.standalone_upscaler = true;
    try {
      out.checkpoint = engine::resolve_upscaler_path(out.parsed.upscaler->checkpoint, roots, false);
    } catch (...) {}
  } else {
    for (const engine::Family& f : engine::families()) {
      if (f.find_default_ckpt) {
        if (const fs::path cand = f.find_default_ckpt(roots, false); !cand.empty()) {
          out.checkpoint = cand;
          break;
        }
      }
    }
  }
  if (!out.checkpoint.empty()) out.probed = probe_cached(out.checkpoint);
  return out;
}

void run_dry_run(const RenderCli& cli) {
  const fetch::ScopedOffline no_fetch;
  const ProbedCliTarget target = probe_cli_target(cli.spec.options);
  const bool need_prompt = target.probed ? target.probed->spec.requires_prompt : !target.standalone_upscaler;

  std::vector<ShotEntry> shots;
  if (!cli.shots.empty()) {
    shots = load_shots_json(cli.shots);
    validate_shot_media_upfront(shots);
  } else if (cli.request.empty()) {
    if (need_prompt && (!cli.has_prompt || cli.spec.prompt.empty()) && !has_prompt_source(cli.spec.options))
      usage("--prompt is missing");
    for (const fs::path& g : cli.batch_guides) engine::check_file(g, "guide");
    validate_local_media_inputs(cli.spec);
  } else {
    engine::check_file(cli.request, "request");
  }

  std::vector<std::string> dry_opts = cli.spec.options;
  if (cli.refs.has_prompt_refs()) dry_opts.push_back("prompt-refs=" + prompt_refs_value(cli.refs));
  std::vector<std::string_view> views;
  views.reserve(dry_opts.size());
  for (const std::string& o : dry_opts) views.emplace_back(o);
  engine::Options parsed = engine::parse_with_auto_preset(views);

  const fs::path& resolved_ckpt = target.checkpoint;
  const auto& probed = target.probed;
  if (probed) {
    engine::validate_prompt_refs(parsed, probed->spec);
    for (const ShotEntry& shot : shots) {
      const RefBundle& eff_refs = shot.has_refs ? shot.refs : cli.refs;
      if (!eff_refs.has_prompt_refs()) continue;
      const std::string pr = "prompt-refs=" + prompt_refs_value(eff_refs);
      const std::string_view pv(pr);
      engine::validate_prompt_refs(engine::parse(std::span(&pv, 1)), probed->spec);
    }
    if (probed->family && probed->family->validate) {
      engine::Options check_opts = parsed;
      check_opts.checkpoint = resolved_ckpt;
      probed->family->validate(check_opts);
    }
  }

  const double dry_fps = (probed && probed->spec.default_fps > 0.f) ? double(probed->spec.default_fps) : 24.0;
  nlohmann::json plan = {
      {"dry_run", true},
      {"version", TELA_VERSION},
      {"preset", parse::utf8_from_path(parsed.preset)},
      {"preset_auto", parsed.is_auto_preset},
      {"checkpoint", resolved_ckpt.string()},
      {"family", probed && probed->family ? std::string(probed->family->name) : std::string{}},
      {"format", checkpoint_format_label(resolved_ckpt.filename().string())},
      {"device", parsed.device},
      {"vram_budget_bytes", parsed.vram_budget_bytes},
      {"ram_budget_bytes", parsed.ram_budget_bytes},
      {"prompt", cli.spec.prompt},
      {"prompt_neg", cli.spec.prompt_neg},
      {"width", cli.spec.width},
      {"height", cli.spec.height},
      {"frames", resolve_frames_for_fps(cli.spec, dry_fps)},
      {"seed", cli.spec.seed},
      {"cfg", cli.spec.cfg},
      {"refs", cli.spec.refs},
      {"options", cli.spec.options},
      {"output", cli.output.string()},
      {"metadata", metadata_mode_name(cli.metadata)},
      {"shots_count", shots.size()},
  };

  // #242: echo the parsed per-shot text so a dry run can prove that non-ASCII
  // prompts survived CLI parsing byte-for-byte. Before the path_from_utf8()
  // probe fix, hosts whose ANSI code page cannot represent the prompt bytes
  // threw while probing for a file path (Win32 error 1113 on zh-CN ACP=936).
  if (!shots.empty()) {
    nlohmann::json shot_plans = nlohmann::json::array();
    for (const ShotEntry& shot : shots) {
      nlohmann::json item = {
          {"prompt", shot.spec.prompt},
          {"frames", resolve_frames_for_fps(shot.spec, dry_fps)},
      };
      if (shot.spec.seconds) item["seconds"] = *shot.spec.seconds;
      if (shot.has_seed) item["seed"] = shot.spec.seed;
      if (shot.has_cfg) item["cfg"] = shot.spec.cfg;
      if (shot.chain) item["chain"] = *shot.chain;
      shot_plans.push_back(std::move(item));
    }
    plan["shots"] = std::move(shot_plans);
  }
  const std::string out = plan.dump(2) + "\n";
  std::fwrite(out.data(), 1, out.size(), stdout);
}

struct Engine {
  tela_engine* handle = nullptr;
  explicit Engine(const std::vector<std::string>& options, tela_progress_fn fn = nullptr, void* ctx = nullptr) {
    std::vector<const char*> pairs;
    pairs.reserve(options.size());
    for (const std::string& o : options) pairs.push_back(o.c_str());
    handle = tela_open_ex(pairs.data(), int(pairs.size()), fn, ctx);
    if (!handle) throw std::runtime_error(tela_error(nullptr));
  }
  ~Engine() { tela_close(handle); }
  Engine(const Engine&) = delete;
  void set(const std::vector<std::string>& options) const {
    std::vector<const char*> pairs;
    pairs.reserve(options.size());
    for (const std::string& o : options) pairs.push_back(o.c_str());
    if (tela_set(handle, pairs.data(), int(pairs.size()))) throw std::runtime_error(tela_error(handle));
  }
  tela_outputs render(const tela_inputs& inputs) const {
    tela_outputs outputs{};
    if (tela_render(handle, &inputs, &outputs)) throw std::runtime_error(tela_error(handle));
    return outputs;
  }
};

struct HudDetachGuard {
  tela_engine* handle = nullptr;
  std::unique_ptr<PreviewHud>& hud;
  ~HudDetachGuard() { finish(); }
  void finish() {
    if (!hud) return;
    if (handle) tela_set_progress(handle, nullptr, nullptr);
    hud->finish();
    hud.reset();
  }
};

struct HudRelay {
  PreviewHud* hud = nullptr;
  const output_name::Spec* spec = nullptr;
  output_name::Fields fields;

  static void callback(void* ctx, const tela_progress_event* ev) {
    if (!ctx || !ev) return;
    auto* r = static_cast<HudRelay*>(ctx);
    if (ev->stage == TELA_STAGE_ENCODE_START && r->spec && ev->width > 0 && ev->height > 0) {
      try {
        r->fields.width = ev->width;
        r->fields.height = ev->height;
        r->fields.frames = ev->frames;
        r->hud->set_output_name(output_name::preview(*r->spec, r->fields).filename().string());
      } catch (...) {}
    }
    PreviewHud::callback(r->hud, ev);
  }
};

struct RelayDetach {
  tela_engine* handle = nullptr;
  ~RelayDetach() { if (handle) tela_set_progress(handle, nullptr, nullptr); }
};

tela_outputs render_with_hud(const Engine& engine, const tela_inputs& inputs, const std::string& name, float preview_scale,
                           HudDetachGuard& open_guard, bool& had_preview,
                           const output_name::Spec* out_spec = nullptr,
                           const output_name::Fields* preview_fields = nullptr) {
  if (open_guard.hud) {
    had_preview = true;
    open_guard.hud->set_engine(engine.handle);
    open_guard.hud->set_output_name(name);
    HudRelay relay{open_guard.hud.get(), out_spec, preview_fields ? *preview_fields : output_name::Fields{}};
    if (out_spec && preview_fields) tela_set_progress(engine.handle, HudRelay::callback, &relay);
    const RelayDetach detach_relay{out_spec && preview_fields ? engine.handle : nullptr};
    const tela_outputs out = engine.render(inputs);
    open_guard.finish();
    return out;
  }
  std::unique_ptr<PreviewHud> clip_hud;
  HudRelay relay{nullptr, out_spec, preview_fields ? *preview_fields : output_name::Fields{}};
  if (is_preview_enabled(tela_preview_mode(engine.handle), 2)) {
    clip_hud = std::make_unique<PreviewHud>(name, preview_scale);
    clip_hud->set_engine(engine.handle);
    relay.hud = clip_hud.get();
    if (out_spec && preview_fields) tela_set_progress(engine.handle, HudRelay::callback, &relay);
    else tela_set_progress(engine.handle, PreviewHud::callback, clip_hud.get());
  }
  HudDetachGuard clip_guard{engine.handle, clip_hud};
  had_preview = clip_hud != nullptr;
  return engine.render(inputs);
}

std::string asset_stem(std::string_view spec) {
  const std::size_t sep = spec.find_last_of("/\\");
  const std::size_t base_start = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::size_t colon = spec.find(':', base_start);
  return parse::utf8_from_path(parse::path_from_utf8(spec.substr(0, colon)).stem());
}

void run_request(const RenderCli& cli) {
  const Safetensors request(parse::path_from_utf8(cli.request));
  const auto scalar = [&](const char* name) { return *reinterpret_cast<const std::int32_t*>(request.at(name).data); };
  std::unique_ptr<PreviewHud> open_hud;
  if (is_preview_enabled(requested_preview_mode(cli.spec.options), 2))
    open_hud = std::make_unique<PreviewHud>(cli.output.filename().string(), cli.preview_scale);
  const Engine engine(cli.spec.options, open_hud ? PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  tela_inputs inputs{};
  inputs.request = cli.request.c_str();
  bool had_preview = false;
  const tela_outputs out = render_with_hud(engine, inputs, cli.output.filename().string(), cli.preview_scale, detach, had_preview);
  tela_output_spec spec{};
  tela_get_output_spec(engine.handle, &spec);
  const std::vector<std::int64_t> shape = {
      spec.latent_c > 0 ? spec.latent_c : 24,
      spec.latent_t > 0 ? spec.latent_t : scalar("video_t"),
      spec.latent_h > 0 ? spec.latent_h : scalar("video_h"),
      spec.latent_w > 0 ? spec.latent_w : scalar("video_w"),
  };
  const TensorView latent{Dtype::f32, shape, reinterpret_cast<const std::byte*>(out.latent),
                          out.latent_floats * sizeof(float)};
  std::vector<std::pair<std::string, std::string>> meta;
  if (cli.metadata == MetadataMode::embed) meta.emplace_back("tela", spec_to_json(cli.spec).dump());
  write_safetensors(cli.output, std::vector<std::pair<std::string, TensorView>>{{"video", latent}}, meta);
  if (cli.metadata == MetadataMode::sidecar) write_metadata_sidecar(cli.output, cli.spec);
}

void run_clips(const RenderCli& cli) {
  const ProbedCliTarget pre_target = probe_cli_target(cli.spec.options);
  const auto& pre_probed = pre_target.probed;
  const bool need_prompt = pre_probed ? pre_probed->spec.requires_prompt : !pre_target.standalone_upscaler;
  if (need_prompt && (!cli.has_prompt || cli.spec.prompt.empty()) && !has_prompt_source(cli.spec.options))
    usage("--prompt is missing");
  for (const fs::path& g : cli.batch_guides) engine::check_file(g, "guide");
  validate_local_media_inputs(cli.spec);

  const std::string ff_val = role_value(cli.spec.options, engine::OptionRole::first_frame);
  const std::string lf_val = role_value(cli.spec.options, engine::OptionRole::last_frame);
  if ((!is_off_token(ff_val) || !is_off_token(lf_val)) && !cli.batch_guides.empty())
    throw std::runtime_error("--first-frame/--last-frame cannot be combined with batch --guides");

  check_audio_ref_mode(cli.refs.audios.size(), cli.spec.options);

  const bool is_batch = !cli.batch_guides.empty();
  const std::size_t run_count = is_batch ? cli.batch_guides.size() : 1;
  const bool is_image_out = !cli.output.empty() && is_image_output_ext(cli.output);
  const bool is_latent_out = is_latent_output_ext(cli.output);
  if (const std::string lkey = active_latent_only_key(cli.spec.options); !lkey.empty() && !is_latent_out)
    throw std::runtime_error("--" + lkey + " outputs latents and requires -o <path.safetensors>");
  if (is_decode_disabled(cli.spec.options) && !is_latent_out)
    throw std::runtime_error("--decode=off outputs latents and requires -o <path.safetensors>");
  const bool is_upscaler = pre_target.standalone_upscaler || (pre_probed && pre_probed->spec.is_upscaler);
  const bool image_only_model = pre_probed && !pre_probed->spec.supports_video;
  const bool upscaler_image_in = is_upscaler && cli.refs.guides.empty() && !is_batch && !cli.refs.sheets.empty();
  if (is_image_out && !dub_source_video(cli.spec.options).empty())
    throw std::runtime_error("dub: --dub cannot write to image output " + parse::utf8_from_path(cli.output));
  if (is_image_out && (!cli.refs.guides.empty() || is_batch))
    throw std::runtime_error("video --ref/--guide requires --frames >= 5 (image output " + cli.output.string() +
                             " is not allowed; use an .mp4 output)");
  const int est_frames = (cli.spec.frames == 0 && !cli.spec.seconds &&
                          (is_image_out || image_only_model || upscaler_image_in))
                             ? 1
                             : resolve_frames_for_fps(cli.spec, 24.0);
  if (is_image_out && est_frames > 1)
    throw std::runtime_error("image output " + cli.output.string() + " requires --frames 1");
  const int max_clip_frames = cli.spec.frames > 0 ? cli.spec.frames + 32 : 0;
  const double clip_target_fps = is_upscaler ? 0.0 : 24.0;

  const std::string eff_name = cli.has_name ? cli.name : output_name::default_template();
  const output_name::Spec out_spec{cli.output, eff_name, {}, is_batch, output_name::overwrite_enabled()};
  const fs::path planned_out = output_name::preview(out_spec, output_name::Fields{.frames = est_frames});
  if (output_needs_ffmpeg(planned_out))
    engine::require_media_tool("ffmpeg", cli.output.empty()
                                             ? "output " + parse::utf8_from_path(planned_out.filename())
                                             : "-o " + parse::utf8_from_path(cli.output));
  const std::vector<std::string> refmods = collect_asset_values(cli.spec.options, "refmods");

  auto make_fields = [&](std::size_t idx, const engine::RenderMeta& meta, int w, int h, int frames) {
    output_name::Fields f;
    f.prompt = cli.spec.prompt;
    f.model = meta.model;
    f.quant = meta.quant;
    f.seed = cli.spec.seed;
    f.width = w;
    f.height = h;
    f.frames = frames;
    if (!refmods.empty()) f.ref = asset_stem(refmods[0]);
    else if (!cli.refs.sheets.empty()) f.ref = cli.refs.sheets[0].path.stem().string();
    if (is_batch) f.guide = cli.batch_guides[idx].stem().string();
    else if (!cli.refs.guides.empty()) f.guide = cli.refs.guides[0].path.stem().string();
    return f;
  };

  RefBundle init_refs = cli.refs;
  if (is_batch) init_refs.guides = {{cli.batch_guides[0], 0.0, 0}};
  std::future<LoadedRefs> init_fut = std::async(std::launch::async, [init_refs, max_clip_frames, clip_target_fps] {
    return load_refs(init_refs, max_clip_frames, clip_target_fps);
  });

  std::vector<std::string> engine_options = cli.spec.options;
  if (init_refs.has_prompt_refs()) engine_options.push_back("prompt-refs=" + prompt_refs_value(init_refs));
  if (run_count == 1 && !has_option_key(engine_options, "one-shot") && !has_option_key(engine_options, "oneshot"))
    engine_options.push_back("one-shot=on");
  if (is_latent_out && !has_option_key(engine_options, "decode")) engine_options.push_back("decode=off");

  std::unique_ptr<PreviewHud> open_hud;
  if (is_preview_enabled(requested_preview_mode(engine_options), 2))
    open_hud = std::make_unique<PreviewHud>(cli.output.empty() ? std::string("render") : cli.output.filename().string(),
                                            cli.preview_scale);
  const Engine engine(engine_options, open_hud ? PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  const engine::RenderMeta meta = engine::render_meta(engine.handle);
  tela_output_spec init_spec{};
  tela_get_output_spec(engine.handle, &init_spec);
  const double model_fps = init_spec.fps > 0.f ? double(init_spec.fps) : 24.0;
  const int eff_frames = (cli.spec.frames == 0 && !cli.spec.seconds &&
                          (is_image_out || image_only_model || upscaler_image_in))
                             ? 1
                             : resolve_frames_for_fps(cli.spec, model_fps);
  if (is_image_out && eff_frames > 1)
    throw std::runtime_error("image output " + cli.output.string() + " requires --frames 1");

  LoadedRefs init = init_fut.get();
  std::future<void> pending_write;
  std::future<engine::Clip> next_clip_fut;
  auto flush_write = [&] { if (pending_write.valid()) pending_write.get(); };
  try {
    for (std::size_t i = 0; i < run_count; ++i) {
      const auto start = std::chrono::steady_clock::now();
      std::vector<engine::Clip> run_clips_vec;
      if (i == 0) run_clips_vec = std::move(init.clips);
      else run_clips_vec.push_back(next_clip_fut.get());
      if (is_batch && i + 1 < cli.batch_guides.size()) {
        const fs::path next_guide = cli.batch_guides[i + 1];
        next_clip_fut = std::async(std::launch::async, [next_guide, max_clip_frames, clip_target_fps] {
          return engine::read_clip(next_guide, max_clip_frames, clip_target_fps);
        });
      }
      const std::vector<tela_video> guide_views =
          is_batch ? make_guide_views(run_clips_vec, {}) : make_guide_views(run_clips_vec, cli.refs.guides);
      const output_name::Fields pre_fields = make_fields(i, meta, cli.spec.width, cli.spec.height, eff_frames);
      const std::string hud_name = output_name::preview(out_spec, pre_fields).filename().string();
      const tela_inputs inputs = build_inputs(guide_views, init.sheet_views, init.audio_views, cli.spec.prompt,
                                            cli.spec.width, cli.spec.height, eff_frames, cli.spec.seed,
                                            cli.spec.prompt_neg, cli.spec.cfg);
      bool had_preview = false;
      const tela_outputs out = render_with_hud(engine, inputs, hud_name, cli.preview_scale, detach, had_preview, &out_spec, &pre_fields);
      tela_output_spec out_meta{};
      tela_get_output_spec(engine.handle, &out_meta);
      const double fps = out_meta.fps > 0.f ? double(out_meta.fps) : 24.0;
      flush_write();
      const output_name::Fields post_fields =
          is_latent_out ? pre_fields : make_fields(i, meta, out.width, out.height, out.frame_count);
      auto reserved = std::make_shared<output_name::ReservedPath>(output_name::reserve(out_spec, post_fields));
      const fs::path dst = reserved->path();
      const RenderSpec resolved = make_resolved_spec(
          cli.spec, meta, engine.handle, is_latent_out ? cli.spec.width : out.width,
          is_latent_out ? cli.spec.height : out.height, is_latent_out ? eff_frames : out.frame_count,
          is_batch ? &cli.batch_guides[i] : nullptr);
      const std::string embed_json = cli.metadata == MetadataMode::embed ? spec_to_json(resolved).dump() : std::string{};
      if (is_latent_out) {
        write_latent_output(engine.handle, out, out_meta, dst, embed_json);
        reserved->commit();
        if (cli.metadata == MetadataMode::sidecar) write_metadata_sidecar(dst, resolved);
      } else {
        if (!out.frames && !(out.audio && out.audio_samples > 0) && out.latent)
          throw std::runtime_error(
              "render produced latents without decoded frames; pass -o <path.safetensors> or remove --decode=off");
        const fs::path remux_src = dub_source_video(cli.spec.options);
        if (i + 1 < run_count) {
          auto owned = std::make_shared<OwnedOutput>(copy_output(out));
          const engine::VideoEncodeOptions encode = cli.spec.video_encode;
          const MetadataMode meta_mode = cli.metadata;
          pending_write = std::async(std::launch::async, [owned, reserved, encode, fps, embed_json, remux_src, meta_mode, resolved] {
            write_output_media(owned->view(), reserved->path(), encode, fps, embed_json, remux_src);
            reserved->commit();
            if (meta_mode == MetadataMode::sidecar) write_metadata_sidecar(reserved->path(), resolved);
          });
        } else {
          write_output_media(out, dst, cli.spec.video_encode, fps, embed_json, remux_src);
          reserved->commit();
          if (cli.metadata == MetadataMode::sidecar) write_metadata_sidecar(dst, resolved);
        }
      }
      if (!had_preview) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const std::string guide_str = is_batch ? cli.batch_guides[i].string()
                                               : (!cli.refs.guides.empty() ? cli.refs.guides[0].path.string() : "none");
        log("clip", "i=" + std::to_string(i + 1) + "/" + std::to_string(run_count) + " guide=" + guide_str +
                        " out=" + dst.string() + " hit=" + std::to_string(out.is_cache_hit) +
                        " encode_ms=" + std::to_string(out.encode_ms) + " sample_ms=" + std::to_string(out.sample_ms) +
                        " decode_ms=" + std::to_string(out.decode_ms) + " s=" + std::to_string(seconds));
      } else {
        log("saved", dst.string());
      }
    }
    flush_write();
  } catch (...) {
    if (next_clip_fut.valid()) { try { next_clip_fut.wait(); } catch (...) {} }
    if (pending_write.valid()) { try { pending_write.wait(); } catch (...) {} }
    throw;
  }
}

void run_shots(const RenderCli& cli) {
  if (!cli.batch_guides.empty()) throw std::runtime_error("--shots cannot be combined with --guides");
  if (cli.has_prompt) throw std::runtime_error("--shots cannot be combined with --prompt");
  if (is_latent_output_ext(cli.output))
    throw std::runtime_error("--shots cannot be combined with .safetensors latent output");
  if (const std::string lkey = active_latent_only_key(cli.spec.options); !lkey.empty())
    throw std::runtime_error("--shots cannot be combined with --" + lkey);
  if (is_decode_disabled(cli.spec.options))
    throw std::runtime_error("--shots cannot be combined with --decode=off");
  if (!dub_source_video(cli.spec.options).empty())
    throw std::runtime_error("--shots cannot be combined with --dub");
  engine::require_media_tool("ffmpeg", "--shots");
  check_refs_exist(cli.refs);
  validate_local_media_inputs(cli.spec);

  const std::string ff_key = role_key(engine::OptionRole::first_frame);
  const std::string lf_key = role_key(engine::OptionRole::last_frame);
  const std::string cli_ff = role_value(cli.spec.options, engine::OptionRole::first_frame);
  const std::string cli_lf = role_value(cli.spec.options, engine::OptionRole::last_frame);

  const std::vector<ShotEntry> shots = load_shots_json(cli.shots);
  for (std::size_t i = 0; i < shots.size(); ++i) {
    const ShotEntry& sh = shots[i];
    const std::string tag = "--shots: shot " + std::to_string(i + 1) + ": ";
    if (const std::string lkey = active_latent_only_key(sh.spec.options); !lkey.empty())
      throw std::runtime_error(tag + "cannot use --" + lkey + " in --shots");
    if (is_decode_disabled(sh.spec.options))
      throw std::runtime_error(tag + "cannot use --decode=off in --shots");
    const RefBundle& eff_refs = sh.has_refs ? sh.refs : cli.refs;
    check_refs_exist(eff_refs, tag);
    const ShotFrames sf = resolve_shot_frames(sh, cli_ff, cli_lf, ff_key, lf_key, i, shots.size());
    if (sf.first != "off" && !fs::exists(sf.first))
      throw std::runtime_error(tag + "no such first frame " + sf.first);
    if (sf.last != "off" && !fs::exists(sf.last))
      throw std::runtime_error(tag + "no such last frame " + sf.last);
    std::vector<std::string> check_opts;
    for (const auto& list : {cli.spec.options, sh.spec.options})
      for (const std::string& o : list)
        if (const std::string k = parse::split_pair(o, true).key; k != "checkpoint" && k != "preset")
          check_opts.push_back(o);
    check_audio_ref_mode(eff_refs.audios.size(), check_opts);
    if (!ff_key.empty() && (sf.chains_prev || sf.first != "off"))
      check_opts.push_back(ff_key + "=" + (sf.chains_prev ? "chain" : sf.first));
    if (!lf_key.empty() && sf.last != "off") check_opts.push_back(lf_key + "=" + sf.last);
    if (eff_refs.has_prompt_refs()) check_opts.push_back("prompt-refs=" + prompt_refs_value(eff_refs));
    if (!dub_source_video(check_opts).empty())
      throw std::runtime_error(tag + "cannot use --dub in --shots");
    preflight_validate_options(check_opts);
  }
  validate_shot_media_upfront(shots);

  const std::string eff_name = cli.has_name ? cli.name : output_name::default_template();
  const output_name::Spec out_spec{cli.output, eff_name, {}, false, output_name::overwrite_enabled()};

  std::unique_ptr<PreviewHud> open_hud;
  if (is_preview_enabled(requested_preview_mode(cli.spec.options), 2))
    open_hud = std::make_unique<PreviewHud>("storyboard", cli.preview_scale);
  const Engine engine(cli.spec.options, open_hud ? PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  const engine::RenderMeta meta = engine::render_meta(engine.handle);
  tela_output_spec init_spec{};
  tela_get_output_spec(engine.handle, &init_spec);
  const double shot_fps = init_spec.fps > 0.f ? double(init_spec.fps) : 24.0;
  const int cli_default_frames = resolve_frames_for_fps(cli.spec, shot_fps);

  const fs::path tmp_dir = fs::temp_directory_path() /
                           ("tela-shots-" + std::to_string(os::process_id()) + "-" + std::to_string(random_seed()));
  fs::create_directories(tmp_dir);
  struct DirCleanup {
    fs::path dir;
    ~DirCleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{tmp_dir};

  std::vector<fs::path> shot_mp4s;
  shot_mp4s.reserve(shots.size());
  fs::path prev_last_frame;
  const int req_w = cli.spec.width, req_h = cli.spec.height;
  int final_w = cli.spec.width, final_h = cli.spec.height, total_frames = 0;

  for (std::size_t i = 0; i < shots.size(); ++i) {
    const ShotEntry& sh = shots[i];
    const ShotFrames sf = resolve_shot_frames(sh, cli_ff, cli_lf, ff_key, lf_key, i, shots.size());
    const std::string ff =
        sf.chains_prev ? (prev_last_frame.empty() ? "off" : parse::utf8_from_path(prev_last_frame)) : sf.first;
    const RefBundle& eff_refs = sh.has_refs ? sh.refs : cli.refs;
    engine.set(build_shot_options(cli.spec.options, sh.spec.options, ff_key, ff, lf_key, sf.last,
                                  prompt_refs_value(eff_refs)));

    const int eff_frames =
        (sh.spec.frames > 0 || sh.spec.seconds) ? resolve_frames_for_fps(sh.spec, shot_fps) : cli_default_frames;
    const LoadedRefs media = load_refs(eff_refs, eff_frames <= 0 ? 0 : eff_frames + 32);
    const std::uint64_t seed = sh.has_seed ? sh.spec.seed : (cli.spec.seed + i);
    const float cfg = sh.has_cfg ? sh.spec.cfg : cli.spec.cfg;
    const std::string& pneg = sh.spec.prompt_neg.empty() ? cli.spec.prompt_neg : sh.spec.prompt_neg;
    const tela_inputs inputs = build_inputs(media.guide_views, media.sheet_views, media.audio_views, sh.spec.prompt,
                                          req_w, req_h, eff_frames, seed, pneg, cfg);
    bool had_preview = false;
    const std::string label = "shot_" + std::to_string(i + 1) + "_" + std::to_string(shots.size());
    const tela_outputs out = render_with_hud(engine, inputs, label, cli.preview_scale, detach, had_preview);
    final_w = out.width;
    final_h = out.height;
    total_frames += out.frame_count;

    const fs::path shot_mp4 = tmp_dir / (label + ".mp4");
    tela_output_spec out_spec_v{};
    tela_get_output_spec(engine.handle, &out_spec_v);
    engine::write_clip(out, shot_mp4, cli.spec.video_encode, out_spec_v.fps > 0.f ? double(out_spec_v.fps) : shot_fps);
    shot_mp4s.push_back(shot_mp4);

    if (out.frames && out.frame_count > 0) {
      prev_last_frame = tmp_dir / (label + "_last.png");
      tela_outputs last_view = out;
      last_view.frames = out.frames + std::size_t(out.frame_count - 1) * out.width * out.height * 3;
      last_view.frame_count = 1;
      engine::write_image(last_view, prev_last_frame);
    }
    log("shot", std::string("i=") + std::to_string(i + 1) + "/" + std::to_string(shots.size()) +
                    " frames=" + std::to_string(out.frame_count) + " encode_ms=" + std::to_string(out.encode_ms) +
                    " sample_ms=" + std::to_string(out.sample_ms) + " decode_ms=" + std::to_string(out.decode_ms));
  }

  output_name::Fields fields;
  fields.prompt = shots[0].spec.prompt;
  fields.model = meta.model;
  fields.quant = meta.quant;
  fields.seed = cli.spec.seed;
  fields.width = final_w;
  fields.height = final_h;
  fields.frames = total_frames;
  auto reserved = output_name::reserve(out_spec, fields);
  RenderSpec resolved = make_resolved_spec(cli.spec, meta, engine.handle, final_w, final_h, total_frames);
  if (resolved.prompt.empty() && !shots.empty()) resolved.prompt = shots[0].spec.prompt;
  const std::string embed_json = cli.metadata == MetadataMode::embed ? spec_to_json(resolved).dump() : std::string{};
  engine::concat_clips(shot_mp4s, reserved.path(), cli.spec.video_encode, embed_json);
  reserved.commit();
  if (cli.metadata == MetadataMode::sidecar) write_metadata_sidecar(reserved.path(), resolved);
  log("saved", reserved.path().string());
}

}

namespace render {

int run(const std::vector<std::string>& args) {
  if (!args.empty() && (args[0] == "--help" || args[0] == "-h")) {
    std::printf("sfumato tela %s (abi v%u)\n%s\n", TELA_VERSION, tela_abi_version(), usage_text().c_str());
    return 0;
  }
  const RenderCli cli = parse_args(args);
  if (cli.dry_run) {
    run_dry_run(cli);
    return 0;
  }
  if (!cli.request.empty()) run_request(cli);
  else if (!cli.shots.empty()) run_shots(cli);
  else run_clips(cli);
  return 0;
}

}

}
