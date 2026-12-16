#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/stages.h"
#include "serve.h"
#include <httplib.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace engine = tela::engine;
namespace model = tela::model;
namespace layout = tela::layout;
namespace refmod = tela::refmod;
namespace cli = tela::cli;
namespace fs = std::filesystem;
using check::require;

namespace {

engine::Encoded make_encoded(const engine::Geometry& g) {
  engine::Encoded e;
  e.prompt.states.resize(std::size_t(4) * model::text_dim);
  e.prompt.tags.assign(4, 0);
  e.sheets.reserve(g.sheets.size());
  for (const engine::SheetGeometry& sh : g.sheets) {
    const int lh = sh.height / 16, lw = sh.width / 16;
    e.sheets.push_back({std::vector<float>(std::size_t(24) * lh * lw, 0.1f), lh, lw, {}});
  }
  e.guides.reserve(g.guides.size());
  for (const engine::GuideGeometry& gg : g.guides) {
    const int lt = engine::latent_frames(gg.frames), lh = gg.height / 16, lw = gg.width / 16;
    e.guides.push_back({std::vector<float>(std::size_t(24) * lt * lh * lw, 0.2f), lt, lh, lw, {}, {}});
  }
  e.sound.guide_refs.resize(g.guides.size());
  for (std::size_t i = 0; i < g.guides.size(); ++i) {
    const int rt = g.guides[i].audio.reference_t;
    if (rt > 0) e.sound.guide_refs[i] = {std::vector<float>(std::size_t(64) * rt, 0.3f), rt};
  }
  e.sound.standalone_refs.resize(g.standalone_audios.size());
  for (std::size_t i = 0; i < g.standalone_audios.size(); ++i) {
    const int rt = g.standalone_audios[i].reference_t;
    if (rt > 0) e.sound.standalone_refs[i] = {std::vector<float>(std::size_t(64) * rt, 0.4f), rt};
  }
  if (g.audio_t > 0 && (g.forced_audio().reference_t > 0 || g.target_audio_samples > 0))
    e.sound.target = {std::vector<float>(std::size_t(64) * g.audio_t, 0.5f), g.audio_t};

  auto push_kf = [&](int frame_idx) {
    const int lh = g.height / 16, lw = g.width / 16;
    e.keyframes.push_back({frame_idx, std::vector<float>(std::size_t(24) * lh * lw, 0.6f), 1, lh, lw});
  };
  for (int pin : g.pins) push_kf(pin);
  if (g.has_first_frame) push_kf(0);
  if (g.has_last_frame) push_kf(g.frames - 1);
  return e;
}

int count_kind(const layout::Layout& lay, layout::Kind kind) {
  int n = 0;
  for (const layout::Segment& seg : lay.segments)
    if (seg.kind == kind) ++n;
  return n;
}

double first_time_of(const layout::Layout& lay, layout::Kind kind, int nth = 0) {
  int seen = 0;
  for (const layout::Segment& seg : lay.segments) {
    if (seg.kind != kind) continue;
    if (seen++ == nth) return lay.positions[std::size_t(seg.begin) * 3];
  }
  require(false, "missing expected layout segment");
  return 0.0;
}

model::Options parse_model_opts(const std::vector<std::string>& opts) {
  std::vector<std::string_view> views(opts.begin(), opts.end());
  return model::parse(engine::parse(views));
}

void require_err(const std::string& label, const std::string& err, std::string_view needle) {
  require(!err.empty(), label + ": expected error, got none");
  require(err.find(needle) != std::string::npos,
          label + ": expected '" + std::string(needle) + "' in '" + err + "'");
}

void write_bmp(const fs::path& path) {
  std::array<std::uint8_t, 54> hdr = {0x42, 0x4D, 0x36, 0x0C, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0,
                                      40,  0,   0,    0,    32, 0, 0, 0, 32, 0, 0, 0, 1, 0, 24};
  std::vector<std::uint8_t> rgb(32 * 32 * 3, 96);
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(hdr.data()), hdr.size());
  out.write(reinterpret_cast<const char*>(rgb.data()), rgb.size());
}

void write_stub_ckpt(const fs::path& path) {
  std::array<std::uint16_t, 4> w = {0x3f80, 0x3f80, 0x3f80, 0x3f80};
  const tela::TensorView tv{tela::Dtype::bf16, {1, 4}, reinterpret_cast<const std::byte*>(w.data()), sizeof(w)};
  tela::write_safetensors(path, std::vector<std::pair<std::string, tela::TensorView>>{
                                  {"blocks.0.attn.qkv_proj.weight", tv},
                                  {"audio_patch_proj.weight", tv},
                              });
}

std::pair<int, std::string> run_tela(const fs::path& bin, const std::vector<std::string>& args) {
  std::vector<std::string> argv;
  argv.reserve(args.size() + 1);
  argv.push_back(bin.string());
  argv.insert(argv.end(), args.begin(), args.end());
  tela::os::Process proc(argv, false, true, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  const int code = proc.finish();
  return {code, std::string(raw.begin(), raw.end())};
}

void test_hybrid_keyframes_and_pins() {
  const std::uint8_t px[12]{};
  const float pcm[4]{0.1f, -0.1f, 0.2f, -0.2f};
  const tela_picture sheets2[2] = {{px, 512, 512, 0.0, 0}, {px, 640, 640, 0.0, 0}};
  const tela_video guide1 = {px, 73, 720, 1280, 24.f, 0.0, pcm, 146000, 48000, 2, 0};

  engine::PackSettings ps;
  ps.knots = {1.0f, 0.5f, 0.0f};
  ps.audio_mode = engine::AudioMode::generate;

  engine::KeyframeInputs kf_both{.first = {px, 736, 1312, 0.0, 0}, .last = {px, 736, 1312, 0.0, 0}};

  tela_inputs in_sheet{};
  in_sheet.frames = 73;
  in_sheet.sheets = sheets2;
  in_sheet.sheet_count = 2;
  const engine::Geometry g_sheet = engine::geometry(in_sheet, ps, &kf_both);
  require(g_sheet.has_first_frame && g_sheet.has_last_frame && g_sheet.sheets.size() == 2,
          "first+last frame accepted with multi-sheet refs");
  const model::Request r_sheet = engine::pack(make_encoded(g_sheet), in_sheet, ps);
  require(count_kind(r_sheet.layout, layout::Kind::cond) == 2 &&
              count_kind(r_sheet.layout, layout::Kind::ref_img) == 2,
          "pack emits both keyframes and both ref sheets");

  tela_inputs in_vid = in_sheet;
  in_vid.guides = &guide1;
  in_vid.guide_count = 1;
  const engine::Geometry g_vid = engine::geometry(in_vid, ps, &kf_both);
  require(g_vid.has_first_frame && g_vid.has_last_frame && g_vid.guides.size() == 1 && g_vid.sheets.size() == 2,
          "first+last frame accepted with guide video and ref sheets");
  const model::Request r_vid = engine::pack(make_encoded(g_vid), in_vid, ps);
  require(count_kind(r_vid.layout, layout::Kind::cond) == 2 &&
              count_kind(r_vid.layout, layout::Kind::ref_img) == 3,
          "pack emits keyframes + sheets + guide video");

  engine::PackSettings ps_pins = ps;
  ps_pins.pins = {24, -1};
  const engine::Geometry g_pins = engine::geometry(in_vid, ps_pins, &kf_both);
  require(g_pins.has_first_frame && g_pins.has_last_frame && g_pins.pins == std::vector<int>{24},
          "non-colliding pins accepted alongside first+last frame");
  const model::Request r_pins = engine::pack(make_encoded(g_pins), in_vid, ps_pins);
  require(count_kind(r_pins.layout, layout::Kind::cond) == 3,
          "pack emits all 3 non-colliding keyframes (pin 24, first 0, last 72)");

  engine::PackSettings ps_remake = ps;
  ps_remake.is_remake = true;
  ps_remake.audio_mode = engine::AudioMode::forced;
  ps_remake.pins = {36, -1};
  const engine::Geometry g_rm = engine::geometry(in_vid, ps_remake, &kf_both);
  require(g_rm.is_remake && g_rm.has_first_frame && g_rm.has_last_frame && g_rm.pins == std::vector<int>{36},
          "remake accepts first+last frame + non-colliding pins");
  const model::Request r_rm = engine::pack(make_encoded(g_rm), in_vid, ps_remake);
  require(count_kind(r_rm.layout, layout::Kind::cond) == 3,
          "remake pack emits all 3 keyframes");

  engine::PackSettings ps_col = ps;
  ps_col.pins = {0, -1};
  require_err("pin 0 collides with first_frame",
              check::error_of([&] { (void)engine::geometry(in_sheet, ps_col, &kf_both); }), "collides");
  ps_col.pins = {-1, 72};
  require_err("pin last collides with last_frame",
              check::error_of([&] { (void)engine::geometry(in_sheet, ps_col, &kf_both); }), "collides");
  ps_col.pins = {12, 12};
  require_err("duplicate pins",
              check::error_of([&] { (void)engine::geometry(in_sheet, ps_col); }), "duplicate");
  std::printf("hybrid keyframes + non-colliding pins + remake + collision guards ok\n");
}

void test_serve_default_preset_and_lora_order() {
  const check::ScratchDir tmp("cli_combos_serve");
  const fs::path def_preset = tmp.dir / "default.txt";
  std::ofstream(def_preset)
      << "checkpoint=Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors\n"
      << "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1\n"
      << "knots=1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0\n"
      << "spark=on\n";

  cli::ServeOptionPolicy policy;
  cli::partition_startup_options({}, policy, def_preset);
  policy.startup_checkpoint = "/models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors";
  policy.startup_family = "h3";

  const model::Options o_delta = parse_model_opts(
      cli::build_effective_options(policy, policy.startup_checkpoint, "h3", std::vector<std::string>{"first-frame=/a.png"}));
  require(o_delta.loras.size() == 1 && o_delta.loras[0].path == "pika_h3_flex_ref2va_v1_bf16.safetensors" &&
              o_delta.pack.knots.size() == 7 && o_delta.attention.variant == tela::plan::Variant::spark && o_delta.first_frame == "/a.png",
          "P0-1: serve preserves default.txt lora/knots/spark across per-request option deltas");

  const model::Options o_other_ckpt = parse_model_opts(
      cli::build_effective_options(policy, "/models/other_h3_image.safetensors", "h3", {}));
  require(o_other_ckpt.loras.empty() && o_other_ckpt.pack.knots.empty(),
          "P0-1: switching to another checkpoint drops default.txt lora/knots");

  auto resolve_startup = [](const std::vector<std::string>& startup,
                            const std::vector<std::string>& job = {}) {
    cli::ServeOptionPolicy pol;
    cli::partition_startup_options(startup, pol);
    pol.startup_checkpoint = "/models/a.safetensors";
    pol.startup_family = "h3";
    return parse_model_opts(cli::build_effective_options(pol, pol.startup_checkpoint, "h3", job));
  };

  const model::Options o_lora =
      resolve_startup({"checkpoint=/models/a.safetensors", "lora=none", "lora=my.safetensors:0.9"}, {"cfg=1.5"});
  require(o_lora.loras.size() == 1 && o_lora.loras[0].path == "my.safetensors" &&
              std::fabs(o_lora.loras[0].strength - 0.9f) < 1e-6f,
          "P0-2: serve --lora none --lora X preserves X across tela_set");

  const model::Options o_ref_clr = resolve_startup(
      {"checkpoint=/models/a.safetensors", "lora=old_ref.safetensors:1:ref", "lora=none", "lora=my.safetensors:1.0"});
  require(o_ref_clr.loras.size() == 1 && o_ref_clr.loras[0].path == "my.safetensors" &&
              o_ref_clr.codec_opsd.lora.empty(),
          "P0-2: lora=none clears earlier :ref lora without wiping subsequent regular lora");

  const model::Options o_both = resolve_startup(
      {"checkpoint=/models/a.safetensors", "lora=none", "lora=my.safetensors:1.0", "lora=new_ref.safetensors:0.75:ref"});
  require(o_both.loras.size() == 1 && o_both.loras[0].path == "my.safetensors" &&
              o_both.codec_opsd.lora == "new_ref.safetensors",
          "P0-2: lora=none followed by regular + :ref lora preserves both");
  std::printf("P0-1 default.txt preservation & P0-2 lora=none ordering ok\n");
}

void test_serve_videos_canvas_mask() {
  const check::ScratchDir tmp("cli_combos_canvas");
  const fs::path diff_dir = tmp.dir / "models" / "diffusion_models";
  fs::create_directories(diff_dir);
  write_stub_ckpt(diff_dir / "h3_stub.safetensors");

  const fs::path in_clip = tmp.dir / "clip.mp4";
  const fs::path in_mask = tmp.dir / "mask.png";
  auto write_bin = [](const fs::path& p, std::string_view data) {
    std::FILE* fp = tela::os::open_file_write(p);
    require(fp != nullptr, "open_file_write failed");
    const bool ok = data.empty() || std::fwrite(data.data(), 1, data.size(), fp) == data.size();
    require(ok && std::fclose(fp) == 0, "write_bin failed");
  };
  write_bin(in_clip, "mp4");
  const std::string fake_png("\x89PNG\r\n\x1a\n\x00\x00\x00\x0d" "IHDR", 16);
  write_bin(in_mask, fake_png);

  std::mutex mu;
  std::condition_variable cv;
  int completed = 0;
  cli::RenderSpec captured;
  cli::RenderBackend backend;
  backend.default_model = "h3_stub.safetensors";
  backend.models_dir = tmp.dir / "models";
  backend.work_dir = tmp.dir / "work";
  backend.allow_local_paths = true;
  backend.render = [&](const cli::RenderSpec& job, const cli::ProgressFn&) -> cli::RenderResult {
    {
      std::lock_guard<std::mutex> lk(mu);
      captured = job;
      ++completed;
    }
    cv.notify_all();
    write_bin(job.out, "mp4");
    return {.out = job.out, .frames = 22, .width = 512, .height = 512};
  };
  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client http("127.0.0.1", server.port());

  auto wait_for_render = [&](int target) -> cli::RenderSpec {
    std::unique_lock<std::mutex> lk(mu);
    require(cv.wait_for(lk, std::chrono::seconds(5), [&] { return completed >= target; }),
            "P0-3: timed out waiting for /v1/videos worker");
    return captured;
  };

  auto post_videos = [&](const std::string& content_type, const std::string& body, const char* label) {
    const auto res = http.Post("/v1/videos", body, content_type);
    require(res && (res->status == 200 || res->status == 202), label);
  };

  post_videos("application/json",
              nlohmann::json{{"prompt", "edit sky"}, {"canvas", in_clip.string()}, {"mask", in_mask.string()}}.dump(),
              "POST /v1/videos JSON canvas+mask accepted");
  const cli::RenderSpec got_json = wait_for_render(1);
  const model::Options parsed = parse_model_opts(got_json.options);
  require(parsed.canvas == in_clip && parsed.mask.path == in_mask && parsed.codec_opsd.ref_mask.empty(),
          "P0-3: POST /v1/videos JSON parses canvas and routes mask to inpaint mask, never ref_mask");

  const std::string b = "telaCanvasBoundary";
  post_videos("multipart/form-data; boundary=" + b,
              "--" + b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nedit\r\n" +
                  "--" + b + "\r\nContent-Disposition: form-data; name=\"canvas\"; filename=\"base.png\"\r\nContent-Type: image/png\r\n\r\n" +
                  fake_png + "\r\n" +
                  "--" + b + "\r\nContent-Disposition: form-data; name=\"mask\"; filename=\"m.png\"\r\nContent-Type: image/png\r\n\r\n" +
                  fake_png + "\r\n--" + b + "--\r\n",
              "POST /v1/videos multipart canvas+mask accepted");
  const cli::RenderSpec got_mp = wait_for_render(2);
  const model::Options parsed_mp = parse_model_opts(got_mp.options);
  require(!parsed_mp.canvas.empty() && !parsed_mp.mask.empty() && parsed_mp.codec_opsd.ref_mask.empty(),
          "P0-3: POST /v1/videos multipart routes canvas+mask to inpaint, never ref_mask");
  server.stop();

  cli::RenderSpec rj;
  cli::parse_spec_json(nlohmann::json::parse(R"({"prompt":"inpaint","out":"/o.mp4","canvas":"/c.mp4"})"), rj,
                       cli::SpecPolicy::local_fs);
  require(std::find(rj.options.begin(), rj.options.end(), "canvas=/c.mp4") != rj.options.end(),
          "P0-3: parse_spec_json forwards canvas");
  std::printf("P0-3 POST /v1/videos canvas+mask routing ok\n");
}

void test_facefix_remake_and_dwd_cfg_guards() {
  const std::uint8_t px[12]{};
  tela_inputs in{};
  in.guide = px, in.guide_frames = 73, in.guide_width = 512, in.guide_height = 512, in.guide_fps = 24.f;
  in.sheet = px, in.sheet_width = 512, in.sheet_height = 512;

  engine::PackSettings ps;
  ps.is_remake = true;
  ps.is_facefix = true;
  require_err("P0-5 geometry remake+facefix", check::error_of([&] { (void)engine::geometry(in, ps); }), "--remake");

  engine::Geometry g_t2v;
  g_t2v.frames = 73, g_t2v.video_t = 22, g_t2v.audio_t = 122, g_t2v.width = 512, g_t2v.height = 512;
  const engine::WindowPlan single = engine::plan_windows(22, 122, 0, 0, 0);
  require_err("P0-6 dwd+cfg>1",
              check::error_of([&] {
                engine::check_render_compat(
                    g_t2v, single, {.has_dwd_adapter = true, .cfg_scale = 2.0f, .audio_mode = engine::AudioMode::generate});
              }),
              "--dwd-adapter");
  engine::check_render_compat(
      g_t2v, single, {.has_dwd_adapter = true, .cfg_scale = 1.0f, .audio_mode = engine::AudioMode::generate});
  std::printf("P0-5 remake+facefix & P0-6 dwd+cfg fail-fast ok\n");
}

void test_single_guide_plus_voice_audio_generate() {
  const std::uint8_t px[12]{};
  const float guide_pcm[4]{0.1f, 0.2f, 0.3f, 0.4f};
  const float voice_pcm[4]{-0.5f, -0.4f, -0.3f, -0.2f};
  const tela_video guide1 = {px, 73, 720, 1280, 24.f, 0.0, guide_pcm, 146000, 48000, 2, 0};
  const tela_audio_ref voice1 = {voice_pcm, 96000, 48000, 2};

  tela_inputs in{};
  in.guides = &guide1, in.guide_count = 1;
  in.audio_refs = &voice1, in.audio_ref_count = 1;
  in.sheet = px, in.sheet_width = 512, in.sheet_height = 512;

  const std::vector<tela_video> g_gen = engine::input_guides(in, engine::AudioMode::generate);
  const std::vector<tela_audio_ref> sa_gen = engine::standalone_audios(in, engine::AudioMode::generate);
  require(g_gen.size() == 1 && g_gen[0].audio == guide_pcm && sa_gen.size() == 1 && sa_gen[0].pcm == voice_pcm,
          "P0-7: generate mode preserves guide soundtrack AND keeps voice ref as standalone audio");

  engine::PackSettings ps_gen;
  ps_gen.knots = {1.0f, 0.5f, 0.0f};
  ps_gen.audio_mode = engine::AudioMode::generate;
  const engine::Geometry geom_gen = engine::geometry(in, ps_gen);
  require(geom_gen.guides.size() == 1 && geom_gen.guides[0].audio.reference_t > 0 &&
              geom_gen.standalone_audios.size() == 1 && geom_gen.standalone_audios[0].reference_t > 0,
          "P0-7: geometry retains both guide audio and standalone voice track in generate mode");
  const model::Request req_gen = engine::pack(make_encoded(geom_gen), in, ps_gen);
  require(count_kind(req_gen.layout, layout::Kind::ref_audio) == 2,
          "P0-7: pack emits both ref_audio tracks in generate mode");

  const std::vector<tela_video> g_forced = engine::input_guides(in, engine::AudioMode::forced);
  const std::vector<tela_audio_ref> sa_forced = engine::standalone_audios(in, engine::AudioMode::forced);
  require(g_forced.size() == 1 && g_forced[0].audio == voice_pcm && sa_forced.empty(),
          "P0-7: forced mode still overrides guide soundtrack with explicit audio track");
  std::printf("P0-7 guide+voice --audio generate preservation ok\n");
}

void test_remake_windowed_rope_and_token_estimator() {
  const std::uint8_t px[12]{};
  const tela_video guide1 = {px, 124, 832, 480, 24.f, 0.0, nullptr, 0, 0, 0, 0};
  tela_inputs in{};
  in.guides = &guide1, in.guide_count = 1;
  in.sheet = px, in.sheet_width = 512, in.sheet_height = 512;

  engine::PackSettings ps;
  ps.knots = {1.0f, 0.5f, 0.0f};
  ps.is_remake = true;
  ps.audio_mode = engine::AudioMode::forced;
  ps.megapixels = 0.38;

  const engine::Geometry g = engine::geometry(in, ps);
  const engine::WindowPlan wp = engine::plan_windows(g.video_t, g.audio_t, 0, 73, 0);
  require(wp.is_windowed() && wp.windows.size() >= 2, "P0-8: 124f remake splits into multiple 73f windows");
  const engine::WindowPackContext wctx = engine::pack_windows(make_encoded(g), in, ps, wp, true);
  const double d0 = first_time_of(wctx.windows[0].layout, layout::Kind::video) -
                    first_time_of(wctx.windows[0].layout, layout::Kind::ref_img, 0);
  const double d1 = first_time_of(wctx.windows[1].layout, layout::Kind::video) -
                    first_time_of(wctx.windows[1].layout, layout::Kind::ref_img, 0);
  const double g0 = first_time_of(wctx.windows[0].layout, layout::Kind::ref_img, 0);
  const double g1 = first_time_of(wctx.windows[1].layout, layout::Kind::ref_img, 0);
  require(std::fabs(d1 - d0) < 1e-6 && std::fabs((g1 - g0) - wp.windows[1].time_origin) < 1e-6,
          "P0-8: remake global RoPE shifts guide and target identically");

  engine::Geometry g_long;
  g_long.width = 768, g_long.height = 768, g_long.frames = 243, g_long.video_t = 72, g_long.audio_t = 405;
  g_long.guides.push_back({.frames = 243, .width = 384, .height = 640});
  const engine::WindowTokenEstimate est_12 = engine::estimate_window_tokens(g_long, {}, 12);
  const engine::WindowTokenEstimate est_72 = engine::estimate_window_tokens(g_long, {}, 72);
  require(est_12.ref_video_tokens * 6 == est_72.ref_video_tokens,
          "P0-9: ref_video_tokens scales with min(win_t, guide_t)");

  const std::array<engine::RefModBlock, 2> rms = {{
      {.kind = refmod::Kind::image, .t = 1, .h = 32, .w = 32},
      {.kind = refmod::Kind::audio, .t = 50},
  }};
  const engine::WindowTokenEstimate est_rm = engine::estimate_window_tokens(g_long, rms, 12);
  require(est_rm.media_tokens - est_12.media_tokens == (16 * 16 + 50 * model::audio_streams),
          "P0-9: auto-window estimator accounts for RefMod visual + audio tokens");

  engine::Geometry g_kf = g_long;
  g_kf.has_first_frame = true;
  g_kf.has_last_frame = true;
  g_kf.pins = {10};
  const std::size_t frame_tok = std::size_t(g_kf.height / 32) * (g_kf.width / 32);
  const engine::WindowTokenEstimate est_kf_full = engine::estimate_window_tokens(g_kf, {}, 72);
  const engine::WindowTokenEstimate est_kf_win = engine::estimate_window_tokens(g_kf, {}, 12);
  require(est_kf_full.media_tokens - est_72.media_tokens == 3 * frame_tok,
          "P0-9: single-pass estimate counts all 3 keyframes");
  require(est_kf_win.media_tokens - est_12.media_tokens == 2 * frame_tok,
          "P0-9: windowed estimate counts max keyframes fitting inside one window (0 and 10, not 242)");
  std::printf("P0-8 remake global RoPE & P0-9 auto-window token estimator ok\n");
}

void test_shots_upfront_cli_guards() {
#ifdef _WIN32
  const fs::path bin = tela::os::executable_dir() / "tela.exe";
#else
  const fs::path bin = tela::os::executable_dir() / "tela";
#endif
  require(fs::exists(bin), "missing tela binary at " + bin.string());

  const check::ScratchDir tmp("cli_combos_shots");
  const fs::path img = tmp.dir / "ref.bmp";
  const fs::path mask = tmp.dir / "mask.bmp";
  write_bmp(img);
  write_bmp(mask);

  const fs::path batch = tmp.dir / "guides.txt";
  std::ofstream(batch) << img.string() << "\n";

  const fs::path shots_ok = tmp.dir / "shots_ok.json";
  std::ofstream(shots_ok)
      << nlohmann::json::array({{{"prompt", "shot 1"}, {"last_frame", "NONE"}},
                                {{"prompt", "shot 2"}, {"ref", img.string()}}})
             .dump();

  const fs::path shots_miss = tmp.dir / "shots_miss.json";
  std::ofstream(shots_miss)
      << R"([{"prompt":"shot 1"},{"prompt":"shot 2","ref":"/no/such/shot2_ref.png"}])";

  auto expect_fail = [&](const std::vector<std::string>& args, std::string_view needle, const std::string& label) {
    const auto [code, out] = run_tela(bin, args);
    require(code == 1, label + ": expected exit 1, got " + std::to_string(code) + " out=" + out);
    require_err(label, out, needle);
  };

  expect_fail({"render", "--shots", "@" + shots_ok.string(), "--guides", batch.string()},
              "cannot be combined with --guides", "P0-4: --shots + --guides rejected");
  expect_fail({"render", "--shots", "@" + shots_ok.string(), "--prompt", "hi"},
              "cannot be combined with --prompt", "P0-4: --shots + --prompt rejected");
  expect_fail({"render", "--shots", "@" + shots_ok.string(), "--ref", "/no/such/top_ref.png"},
              "no such reference image", "P0-4: missing top-level --ref fails upfront");
  expect_fail({"render", "--shots", "@" + shots_miss.string()},
              "shot 2: no such reference image", "P0-4: missing shot 2 ref fails upfront before Shot 1");
  expect_fail({"render", "--shots", "@" + shots_ok.string(), "--canvas", img.string(), "--mask", mask.string(),
               "--facefix"},
              "--facefix cannot be combined", "P0-4: --shots + --facefix with chaining fails upfront");
  expect_fail({"render", "--shots", "@" + shots_ok.string(), "--models", tmp.dir.string()},
              "checkpoint", "P0-4: case-insensitive last_frame NONE does not fail as missing file");
  std::printf("P0-4 --shots upfront CLI guards ok\n");
}

std::string path_to_utf8(const fs::path& p) {
  const std::u8string u8 = p.u8string();
  std::string out;
  out.reserve(u8.size());
  for (char8_t c : u8) out.push_back(static_cast<char>(c));
  return out;
}

void write_raw_file(const fs::path& p, std::string_view bytes) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  require(bool(out), "cannot open scratch file for write");
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  require(bool(out), "failed writing scratch file");
}

void test_utf8_multilingual_cli_and_prompt_files() {
#ifdef _WIN32
  const fs::path bin = tela::os::executable_dir() / "tela.exe";
#else
  const fs::path bin = tela::os::executable_dir() / "tela";
#endif
  require(fs::exists(bin), "missing tela binary at " + bin.string());

  const check::ScratchDir tmp("cli_utf8_multilingual");
  const fs::path empty_models = tmp.dir / "empty_models";
  fs::create_directories(empty_models);
  const std::string models_utf8 = path_to_utf8(empty_models);

  const std::string multi_prompt =
      "(S1) says: <d>[English] Hello!</d> "
      "\xe7\xac\x91\xe7\x9d\x80\xe8\xaf\xb4\xef\xbc\x9a<d>[Chinese] "
      "\xe4\xbd\xa0\xe5\xa5\xbd\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x81"
      "\xe2\x80\x9c\xe4\xbb\x8a\xe5\xa4\xa9\xe5\xa4\xa9\xe6\xb0\x94\xe7\x9c\x9f\xe5\xa5\xbd\xef\xbc\x9f\xe2\x80\x9d</d> "
      "<d>[Japanese] \xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x81</d> "
      "<d>[Korean] \xec\x95\x88\xeb\x85\x95\xed\x95\x98\xec\x84\xb8\xec\x9a\x94!</d> "
      "<d>[Italian] Caff\xc3\xa8 \xc3\xa0\xc3\xa8\xc3\xa9\xc3\xac\xc3\xb2\xc3\xb9 \xc3\xb1 \xc3\xa7 \xc3\xbc!</d> "
      "<d>[Russian] \xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82, \xd0\xbc\xd0\xb8\xd1\x80!</d> "
      "<d>[Arabic] \xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 \xd8\xa8\xd8\xa7\xd9\x84\xd8\xb9\xd8\xa7\xd9\x84\xd9\x85\xd8\x9f</d> "
      "<d>[Hindi] \xe0\xa4\xa8\xe0\xa4\xae\xe0\xa4\xb8\xe0\xa5\x8d\xe0\xa4\xa4\xe0\xa5\x87 "
      "\xe0\xa4\xa6\xe0\xa5\x81\xe0\xa4\xa8\xe0\xa4\xbf\xe0\xa4\xaf\xe0\xa4\xbe!</d>";
  const std::string multi_neg =
      "\xe6\xa8\xa1\xe7\xb3\x8a\xef\xbc\x8c\xe4\xbd\x8e\xe7\x94\xbb\xe8\xb4\xa8 / "
      "\xd1\x80\xd0\xb0\xd0\xb7\xd0\xbc\xd1\x8b\xd1\x82\xd0\xbe / \xc3\xbc" "berbelichtet";

  {
    const auto [code, out] = run_tela(
        bin, {"render", "--prompt", multi_prompt, "--prompt-neg", multi_neg, "--models", models_utf8, "--dry-run"});
    require(code == 0, "inline multilingual --prompt --dry-run failed: " + out);
    const nlohmann::json doc = nlohmann::json::parse(out);
    require(doc.at("prompt").get<std::string>() == multi_prompt, "inline multilingual prompt corrupted in dry-run JSON");
    require(doc.at("prompt_neg").get<std::string>() == multi_neg,
            "inline multilingual prompt_neg corrupted in dry-run JSON");
  }

  {
    const fs::path plain_file = tmp.dir / "multilingual_utf8.txt";
    write_raw_file(plain_file, multi_prompt + "\n");
    const auto [code, out] =
        run_tela(bin, {"render", "--prompt", "@" + path_to_utf8(plain_file), "--models", models_utf8, "--dry-run"});
    require(code == 0, "UTF-8 @multilingual_utf8.txt --dry-run failed: " + out);
    require(nlohmann::json::parse(out).at("prompt").get<std::string>() == multi_prompt,
            "plain UTF-8 multilingual prompt file mismatch");
  }

  {
    const fs::path uni_file =
        tmp.dir / cli::path_from_utf8("\xe6\x8f\x90\xe7\xa4\xba\xe8\xaf\x8d_\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e_"
                                      "\xed\x95\x9c\xea\xb5\xad\xec\x96\xb4.txt");
    const fs::path uni_out = tmp.dir / cli::path_from_utf8("\xe8\xbe\x93\xe5\x87\xba_caf\xc3\xa9.mp4");
    const std::string bom_crlf = "\xEF\xBB\xBF" + multi_prompt + "\r\n[Shot 2]\r\n" + multi_neg + "\r\n";
    write_raw_file(uni_file, bom_crlf);
    const auto [code, out] = run_tela(
        bin, {"render", "--prompt", "@" + path_to_utf8(uni_file), "-o", path_to_utf8(uni_out), "--models", models_utf8,
              "--dry-run"});
    require(code == 0, "UTF-8 BOM @Unicode-filename --dry-run failed: " + out);
    const nlohmann::json doc = nlohmann::json::parse(out);
    const std::string want = multi_prompt + "\n[Shot 2]\n" + multi_neg;
    require(doc.at("prompt").get<std::string>() == want, "UTF-8 BOM / CRLF multilingual prompt file mismatch");
    const std::string got_out = doc.at("output").get<std::string>();
    require(got_out.ends_with("\xe8\xbe\x93\xe5\x87\xba_caf\xc3\xa9.mp4"),
            "UTF-8 Unicode -o output path corrupted: " + got_out);
  }

  {
    const fs::path u16_le = tmp.dir / "prompt_utf16le.txt";
    const fs::path u16_be = tmp.dir / "prompt_utf16be.txt";
    write_raw_file(u16_le, std::string_view("\xFF\xFE\x60\x4F\x7D\x59", 6));
    write_raw_file(u16_be, std::string_view("\xFE\xFF\x4F\x60\x59\x7D", 6));
    require_err("UTF-16 LE BOM rejected",
                check::error_of([&] { (void)tela::cli::resolve_prompt_text("@" + u16_le.string()); }),
                "UTF-16; save as UTF-8");
    require_err("UTF-16 BE BOM rejected",
                check::error_of([&] { (void)tela::cli::resolve_prompt_text("@" + u16_be.string()); }),
                "UTF-16; save as UTF-8");
    const auto [code, out] =
        run_tela(bin, {"render", "--prompt", "@" + path_to_utf8(u16_le), "--models", models_utf8, "--dry-run"});
    require(code == 1, "UTF-16 LE BOM @prompt must fail fast");
    require_err("UTF-16 CLI error message", out, "UTF-16; save as UTF-8");
  }

  {
    const fs::path shots_bom = tmp.dir / "shots_bom.json";
    write_raw_file(shots_bom, "\xEF\xBB\xBF" + nlohmann::json::array({{{"prompt", multi_prompt}}}).dump() + "\r\n");
    const auto [code, out] =
        run_tela(bin, {"render", "--shots", "@" + path_to_utf8(shots_bom), "--models", models_utf8, "--dry-run"});
    require(code == 0, "UTF-8 BOM --shots --dry-run failed: " + out);
    require(nlohmann::json::parse(out).at("shots_count").get<std::size_t>() == 1, "BOM --shots count mismatch");
  }

  {
    const fs::path gbk_file = tmp.dir / "prompt_gbk.txt";
    write_raw_file(gbk_file, std::string_view("\xC4\xE3\xBA\xC3", 4));
    const std::string err = check::error_of([&] { (void)tela::cli::resolve_prompt_text("@" + gbk_file.string()); });
    require_err("GBK prompt file rejected", err, "not valid UTF-8");
    const auto [code, out] =
        run_tela(bin, {"render", "--prompt", "@" + path_to_utf8(gbk_file), "--models", models_utf8, "--dry-run"});
    require(code == 1, "GBK @prompt must fail fast");
    require_err("GBK CLI error message", out, "not valid UTF-8");
  }

  std::printf("UTF-8 multilingual CLI & prompt file tests ok\n");
}

void test_chinese_shots_inline_and_ref_help() {
#ifdef _WIN32
  const fs::path bin = tela::os::executable_dir() / "tela.exe";
#else
  const fs::path bin = tela::os::executable_dir() / "tela";
#endif
  require(fs::exists(bin), "missing tela binary at " + bin.string());

  const check::ScratchDir tmp("cli_cn_shots_help");
  const fs::path empty_models = tmp.dir / "empty_models";
  fs::create_directories(empty_models);
  const std::string models_utf8 = path_to_utf8(empty_models);

  const std::string cn_single = "\xe4\xbb\x8a\xe5\xa4\xa9\xe5\xa4\xa9\xe6\xb0\x94\xe5\xbe\x88\xe5\xa5\xbd";
  const std::string cn_multi =
      "\xe7\xac\xac\xe4\xb8\x80\xe8\xa1\x8c\xef\xbc\x9a\xe6\xb8\x85\xe6\x99\xa8\xe7\x9a\x84\xe8\xa1\x97\xe9\x81\x93\xe3\x80\x82\n"
      "\xe7\xac\xac\xe4\xba\x8c\xe8\xa1\x8c\xef\xbc\x9a\xe5\xa5\xb9\xe5\xbe\xae\xe7\xac\x91\xe7\x9d\x80\xe7\x9c\x8b\xe5\x90\x91\xe9\x95\x9c\xe5\xa4\xb4\xe3\x80\x82";

  {
    const fs::path board = tmp.dir / "board_cn.json";
    write_raw_file(board, nlohmann::json::array({{{"prompt", cn_multi}, {"frames", 25}, {"seed", 1}},
                                                 {{"prompt", cn_single}, {"frames", 25}, {"seed", 2}}})
                              .dump());
    const auto [code, out] =
        run_tela(bin, {"render", "--shots", "@" + path_to_utf8(board), "--models", models_utf8, "--dry-run"});
    require(code == 0, "--shots @board_cn.json --dry-run failed: " + out);
    require(nlohmann::json::parse(out).at("shots_count").get<std::size_t>() == 2,
            "--shots @board_cn.json shots_count mismatch");
    // #242: shots_count alone passes even when the shot text is mojibaked or
    // dropped, so the parsed prompt is compared byte-for-byte.
    const auto cn_doc = nlohmann::json::parse(out);
    require(cn_doc.contains("shots") && cn_doc.at("shots").is_array() && cn_doc.at("shots").size() == 2,
            "--shots @board_cn.json dry-run did not echo per-shot prompts");
    require(cn_doc.at("shots").at(0).at("prompt").get<std::string>() == cn_multi,
            "--shots @board_cn.json shot 1 prompt corrupted in dry-run JSON");
    require(cn_doc.at("shots").at(1).at("prompt").get<std::string>() == cn_single,
            "--shots @board_cn.json shot 2 prompt corrupted in dry-run JSON");
  }

  {
    // #242: a single-line UTF-8 prompt carrying a byte the host ANSI code page
    // cannot decode. 0x81 / 0x8D / 0x8F / 0x90 / 0x9D are undefined in CP1252 and
    // the last byte of U+4E0D is 0x8D, so the pre-fix fs::path(std::string) probe
    // throws here on Windows CI (ACP=1252) as well as on zh-CN (ACP=936) hosts.
    // This case therefore fails before the path_from_utf8() fix and passes after.
    const std::string cn_acp = "\xe4\xb8\x8d\xe5\xbc\x80\xe5\xbf\x83";  // U+4E0D U+5F00 U+5FC3
    const fs::path board_acp = tmp.dir / "board_cn_acp.json";
    write_raw_file(board_acp,
                   nlohmann::json::array({{{"prompt", cn_acp}, {"frames", 25}}}).dump());
    const auto [code, out] =
        run_tela(bin, {"render", "--shots", "@" + path_to_utf8(board_acp), "--models", models_utf8, "--dry-run"});
    require(code == 0, "--shots @board_cn_acp.json (ACP-undecodable UTF-8) --dry-run failed: " + out);
    const auto acp_doc = nlohmann::json::parse(out);
    require(acp_doc.contains("shots") && acp_doc.at("shots").size() == 1,
            "ACP-undecodable UTF-8 --shots dry-run did not echo the shot prompt");
    require(acp_doc.at("shots").at(0).at("prompt").get<std::string>() == cn_acp,
            "ACP-undecodable UTF-8 prompt corrupted in dry-run JSON");
  }

  {
    const std::string inline_shots =
        nlohmann::json::array({{{"prompt", cn_single}, {"frames", 25}, {"seed", 1}}}).dump();
    const auto [code, out] =
        run_tela(bin, {"render", "--shots", inline_shots, "--models", models_utf8, "--dry-run"});
    require(code == 0, "inline JSON --shots Chinese --dry-run failed: " + out);
    require(nlohmann::json::parse(out).at("shots_count").get<std::size_t>() == 1,
            "inline JSON --shots shots_count mismatch");
    const auto inline_doc = nlohmann::json::parse(out);
    require(inline_doc.contains("shots") && inline_doc.at("shots").size() == 1,
            "inline JSON --shots Chinese dry-run did not echo the shot prompt");
    require(inline_doc.at("shots").at(0).at("prompt").get<std::string>() == cn_single,
            "inline JSON --shots Chinese prompt corrupted in dry-run JSON");
  }

  {
    const auto [code, out] =
        run_tela(bin, {"render", "--prompt", cn_single, "--models", models_utf8, "--dry-run"});
    require(code == 0, "single-line Chinese --prompt --dry-run failed: " + out);
    require(nlohmann::json::parse(out).at("prompt").get<std::string>() == cn_single,
            "single-line Chinese --prompt corrupted in dry-run JSON");
  }

  {
    const fs::path bare_uni = tmp.dir / cli::path_from_utf8("\xe6\x8f\x90\xe7\xa4\xba\xe8\xaf\x8d_\xe5\x8d\x95\xe8\xa1\x8c.txt");
    write_raw_file(bare_uni, cn_single + "\n");
    require(cli::resolve_prompt_text(path_to_utf8(bare_uni)) == cn_single,
            "bare Unicode prompt path failed to resolve");
    const std::string with_nul = cn_single + std::string("\0tail", 5);
    require(cli::resolve_prompt_text(with_nul) == with_nul, "NUL-containing prompt must not probe filesystem");
  }

  {
    const auto [code, out] = run_tela(bin, {"render", "--help"});
    require(code == 0, "tela render --help failed: " + out);
    require(out.find("--ref <path>[:<size>|:match|:max][:w<range>]") != std::string::npos &&
                out.find(":w<n>") != std::string::npos && out.find(":w<a>-<b>") != std::string::npos &&
                out.find(":w<a>,<b>") != std::string::npos &&
                out.find("--spectral [off|on[:<delta>[:<min_scale>]]|fixed:<schedule>]") != std::string::npos &&
                out.find("speed: --spark") != std::string::npos,
            "tela render --help missing --ref :w<range> or --spectral docs: " + out);
    const auto [sp_code, sp_out] = run_tela(bin, {"render", "--dry-run", "--spectral", "--prompt", "test"});
    require(sp_code == 0 || sp_out.find("missing value for --spectral") == std::string::npos,
            "bare --spectral must parse as on, got: " + sp_out);
  }

  std::printf("Chinese --shots/inline prompt and --ref :w<range> help tests ok\n");
}

void test_shots_option_isolation() {
  const std::vector<std::string> base = {"checkpoint=/models/a.safetensors", "steps=6", "lora=base.safetensors:1.0"};
  const std::vector<std::string> shot1 = {
      "steps=12", "lora=styleA.safetensors:0.8:branch", "controlnet=cn.safetensors", "control=depth.mp4",
      "refmod=r1.safetensors", "extend=clip1.mp4", "canvas=c1.png", "mask=m1.png",
  };
  const std::vector<std::string> shot2 = {};
  const std::vector<std::string> shot3 = {
      "lora=styleB.safetensors:0.5:branch", "refmod=r2.safetensors", "extend=clip2.mp4",
  };

  auto apply_shot = [](const std::vector<std::string>& opts, engine::Options prev) {
    std::vector<std::string_view> views(opts.begin(), opts.end());
    return engine::parse_with_auto_preset(views, std::move(prev), false);
  };

  engine::Options cur = apply_shot(base, {});
  cur = apply_shot(cli::build_shot_options(base, shot1, "first-frame", "off", "last-frame", "off", "none"), cur);
  const model::Options m1 = model::parse(cur);
  require(m1.steps == 12 && m1.loras.size() == 2 && !m1.controlnet.empty() && !m1.control.empty() &&
              m1.refmods.size() == 1 && m1.guide_clips.size() == 1 && !m1.canvas.empty() && !m1.mask.empty(),
          "shot 1 applies its per-shot overrides");

  cur = apply_shot(cli::build_shot_options(base, shot2, "first-frame", "shot1_last.png", "last-frame", "off", "none"), cur);
  const model::Options m2 = model::parse(cur);
  require(m2.steps == 6 && m2.loras.size() == 1 && m2.loras[0].path == "base.safetensors" && m2.controlnet.empty() &&
              m2.control.empty() && m2.refmods.empty() && m2.guide_clips.empty() && m2.canvas.empty() &&
              m2.mask.empty() && m2.first_frame == "shot1_last.png",
          "shot 2 resets cleanly to CLI base without leaking shot 1 options");

  cur = apply_shot(cli::build_shot_options(base, shot3, "first-frame", "shot2_last.png", "last-frame", "off", "none"), cur);
  const model::Options m3 = model::parse(cur);
  require(m3.steps == 6 && m3.loras.size() == 2 && m3.loras[0].path == "base.safetensors" &&
              m3.loras[1].path == "styleB.safetensors" && m3.refmods.size() == 1 &&
              m3.refmods[0].path == "r2.safetensors" && m3.guide_clips.size() == 1 &&
              m3.guide_clips[0].path == "clip2.mp4",
          "shot 3 does not accumulate repeatable options from shot 1");
  std::printf("shots 3-shot option isolation ok\n");
}

}

int main() {
  return check::run("cli_combinations", [] {
    test_hybrid_keyframes_and_pins();
    test_serve_default_preset_and_lora_order();
    test_serve_videos_canvas_mask();
    test_facefix_remake_and_dwd_cfg_guards();
    test_single_guide_plus_voice_audio_generate();
    test_remake_windowed_rope_and_token_estimator();
    test_shots_upfront_cli_guards();
    test_utf8_multilingual_cli_and_prompt_files();
    test_chinese_shots_inline_and_ref_help();
    test_shots_option_isolation();
  });
}
