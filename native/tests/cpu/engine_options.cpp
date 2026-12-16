#include "check.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "doctor.h"
#include "render_spec.h"
#include "tela/engine.h"
#include "models/common/quantize.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/h3/dit.h"
#include "models/h3/options.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace engine = tela::engine;
namespace model = tela::model;
namespace cli = tela::cli;
namespace plan = tela::plan;
namespace lora = tela::lora;
namespace linear = tela::linear;
namespace attn = tela::attn;
namespace gpu = tela::gpu;
using check::require;
namespace fs = std::filesystem;

namespace {

#ifdef _MSC_VER
#define TEST_NOINLINE __declspec(noinline)
#else
#define TEST_NOINLINE [[gnu::noinline]]
#endif

TEST_NOINLINE model::Options parse(std::vector<std::string_view> pairs) { return model::parse(pairs, {}); }

TEST_NOINLINE model::Options parse(std::vector<std::string_view> pairs, model::Options options) {
  return model::parse(pairs, std::move(options));
}

void expect_rejected(const char* pair, const char* key) {
  const std::string message = check::error_of([&] { parse({pair}); });
  require(message.find(key) != std::string::npos, std::string(pair) + " must throw naming " + key + ", got \"" + message + "\"");
}

std::string preset_error(const std::string& text) {
  check::ScratchDir scratch("engine_options_preset");
  const fs::path file = scratch.dir / "engine_options_preset.txt";
  {
    std::ofstream out(file);
    out << text;
  }
  return check::error_of([&] { parse({"preset=" + file.string()}); });
}

struct CliResult {
  int code = -1;
  std::string output;
};

CliResult run_h3(const fs::path& bin, const std::vector<std::string>& args) {
  std::vector<std::string> argv;
  argv.reserve(args.size() + 1);
  argv.push_back(bin.string());
  argv.insert(argv.end(), args.begin(), args.end());
  tela::os::Process proc(argv, false, true, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  const int code = proc.finish();
  return {code, std::string(raw.begin(), raw.end())};
}

void expect_cli(const fs::path& bin, const std::vector<std::string>& args, const std::vector<std::string>& needles) {
  const CliResult res = run_h3(bin, args);
  require(res.code == 1, "expected exit 1, got " + std::to_string(res.code) + " output: " + res.output);
  for (const std::string& needle : needles)
    require(res.output.find(needle) != std::string::npos, "expected '" + needle + "' in: " + res.output);
}

void write_bmp32(const fs::path& path) {
  std::array<std::uint8_t, 54> hdr = {'B', 'M', 0x36, 0x0C, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0,
                                      40,  0,   0,    0,    32, 0, 0, 0, 32, 0, 0, 0, 1, 0, 24};
  std::vector<std::uint8_t> pixels(32 * 32 * 3, 127);
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(hdr.data()), hdr.size());
  out.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
}

void write_h3_stub(const fs::path& path, bool with_audio = true, std::size_t elems = 4) {
  std::vector<std::uint16_t> w(elems, 0x3f80);
  const tela::TensorView tv{tela::Dtype::bf16, {1, static_cast<std::int64_t>(elems)},
                          reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  std::vector<std::pair<std::string, tela::TensorView>> tensors = {{"blocks.0.attn.qkv_proj.weight", tv}};
  if (with_audio) tensors.emplace_back("audio_patch_proj.weight", tv);
  tela::write_safetensors(path, tensors);
}

}

namespace capability_tests {

using namespace tela;

struct TempFiles {
  fs::path dir;
  explicit TempFiles(const std::string& tag)
      : dir(fs::temp_directory_path() / (tag + "_" + std::to_string(os::process_id()))) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempFiles() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

engine::Options parse_eng(std::initializer_list<std::string_view> pairs, engine::Options base = {}) {
  std::vector<std::string_view> v(pairs);
  return engine::parse(v, std::move(base));
}

const engine::Family* find_h3_family() {
  for (const engine::Family& f : engine::families()) {
    if (std::string_view(f.name) == "h3") return &f;
  }
  return nullptr;
}


void run() {
  const engine::Family* h3_fam = find_h3_family();
  require(h3_fam != nullptr && h3_fam->validate != nullptr, "h3 family registered with validate");
  const auto* residency = engine::find_option("refiner-residency", h3_fam);
  require(residency && residency->kind == engine::OptionKind::text && residency->http == engine::HttpPolicy::deny,
          "H3 refiner placement is a local load option");
  const auto host = parse_eng({"refiner-residency=host"});
  require(model::parse(host).force_host_refiner && !model::parse(parse_eng({"reset=on"}, host)).force_host_refiner,
          "engine reset restores automatic refiner placement");
  const auto* av_lam_opt = engine::find_option("av-lambda", h3_fam);
  require(av_lam_opt && av_lam_opt->kind == engine::OptionKind::number && av_lam_opt->http == engine::HttpPolicy::deny,
          "H3 av-lambda is a local quant option");
  const auto* keep_i8_opt = engine::find_option("keep-int8-blocks", h3_fam);
  require(keep_i8_opt && keep_i8_opt->kind == engine::OptionKind::text && keep_i8_opt->http == engine::HttpPolicy::deny,
          "H3 keep-int8-blocks is a local quant option");
  const auto qopts = parse_eng({"av-lambda=0.4", "keep-int8-blocks=0,1,48,49"});
  const auto qparsed = model::parse(qopts);
  const auto qreset = model::parse(parse_eng({"reset=on"}, qopts));
  require(qparsed.av_lambda.has_value() && std::fabs(*qparsed.av_lambda - 0.4f) < 1e-6f &&
              qparsed.keep_int8_blocks_mask ==
                  ((std::uint64_t(1) << 0) | (std::uint64_t(1) << 1) | (std::uint64_t(1) << 48) | (std::uint64_t(1) << 49)) &&
              !qreset.av_lambda.has_value() && qreset.keep_int8_blocks_mask == 0,
          "engine reset restores av-lambda and keep-int8-blocks");

  const engine::Options univ = parse_eng({
      "checkpoint=model.safetensors",
      "steps=20",
      "cfg=0.5",
      "prompt-neg=blurry",
      "sampler=flowmatch",
      "vram-budget=12gb",
      "quant=dit=nvfp4",
      "quant=text=bf16",
      "lora=a.safetensors:0.8:branch",
  });
  require(univ.checkpoint == "model.safetensors" && univ.steps == 20, "checkpoint and steps");

  {
    const engine::Options url_loras = parse_eng({
        "lora=https://huggingface.co/org/repo/resolve/main/foo.safetensors:0.7:branch",
        "lora=hf://org/repo/bar.safetensors:0.6",
        "lora=https://civitai.com/models/2890588?modelVersionId=12345:0.5",
        "lora=https://civitai.com/models/2890588/:0.4",
    });
    require(url_loras.loras.size() == 4, "4 URL LoRAs parsed");
    require(parse::utf8_from_path(url_loras.loras[0].path) ==
                "https://huggingface.co/org/repo/resolve/main/foo.safetensors" &&
                std::fabs(url_loras.loras[0].strength - 0.7f) < 1e-5f &&
                url_loras.loras[0].apply == lora::Apply::branch,
            "HF URL LoRA with strength and branch");
    require(parse::utf8_from_path(url_loras.loras[1].path) == "hf://org/repo/bar.safetensors" &&
                std::fabs(url_loras.loras[1].strength - 0.6f) < 1e-5f,
            "hf:// URL LoRA with strength");
    require(parse::utf8_from_path(url_loras.loras[2].path) ==
                "https://civitai.com/models/2890588?modelVersionId=12345" &&
                std::fabs(url_loras.loras[2].strength - 0.5f) < 1e-5f,
            "Civitai URL LoRA with query and strength");
    require(parse::utf8_from_path(url_loras.loras[3].path) == "https://civitai.com/models/2890588/" &&
                std::fabs(url_loras.loras[3].strength - 0.4f) < 1e-5f,
            "Civitai URL LoRA with trailing slash and strength");

    const engine::UpscalerSpec url_up = engine::parse_upscaler_spec(
        "upscaler",
        "https://huggingface.co/org/repo/resolve/main/up.safetensors:x2:vae=hf://org/repo/vae.safetensors");
    require(parse::utf8_from_path(url_up.checkpoint) == "https://huggingface.co/org/repo/resolve/main/up.safetensors" &&
                url_up.scale.has_value() && std::fabs(*url_up.scale - 2.0f) < 1e-5f &&
                parse::utf8_from_path(url_up.vae) == "hf://org/repo/vae.safetensors",
            "Upscaler URL with :x2 and :vae=hf://");

    TempFiles up_tmp("url_upscaler_resolve");
    const fs::path cached_up = up_tmp.dir / "diffusion_models" / "up.safetensors";
    fs::create_directories(cached_up.parent_path());
    write_h3_stub(cached_up, false);
    const std::vector<parse::ModelRoot> up_roots = {{up_tmp.dir, "explicit"}};
    const fetch::ScopedOffline offline(true);
    const fs::path resolved_up = engine::resolve_upscaler_path(url_up.checkpoint, up_roots, false);
    require(resolved_up == cached_up, "resolve_upscaler_path routes HF URL through resolve_model");
  }
  require(std::fabs(univ.cfg_scale - 0.5f) < 1e-6f && univ.has_explicit_cfg, "cfg=0.5 is NOT clamped");
  require(std::fabs(parse_eng({"cfg=1.0"}).cfg_scale - 1.0f) < 1e-6f, "cfg=1.0 is NOT clamped");
  require(univ.prompt_neg == "blurry" && univ.sampler_name == "flowmatch" && univ.has_explicit_sampler,
          "engine::parse accepts arbitrary sampler identifiers");
  require(univ.vram_budget_bytes == (std::size_t(12) << 30), "vram-budget=12gb");
  require(univ.overrides.weights == linear::Format::nvfp4, "quant=dit=nvfp4");
  require(univ.text_quant == "bf16" && univ.has_explicit_text_quant, "quant=text=bf16");
  require(univ.loras.size() == 1 && univ.loras[0].path == "a.safetensors" &&
              std::fabs(univ.loras[0].strength - 0.8f) < 1e-6f && univ.loras[0].apply == lora::Apply::branch,
          "branch lora parsed into opts.loras");
  require(univ.extra.empty(), "universal flags do not spill into opts.extra");

  const std::string bad_sampler = check::error_of([&] { h3_fam->validate(parse_eng({"sampler=flowmatch"})); });
  require(bad_sampler.find("sampler") != std::string::npos,
          "H3 validate rejects sampler=flowmatch: " + bad_sampler);

  const engine::Options with_h3 = parse_eng({
      "canvas=a.png",
      "mask=m.png",
      "denoise=0.7",
      "knots=1,0.5,0",
      "spark=on",
      "quant=vae-video-dec=int8",
      "lora=r.safetensors:0.5:ref",
  });
  const std::vector<std::string> expected_extra = {
      "canvas=a.png",
      "mask=m.png",
      "denoise=0.7",
      "knots=1,0.5,0",
      "spark=on",
      "quant=vae-video-dec=int8",
      "lora=r.safetensors:0.5:ref",
  };
  require(with_h3.extra == expected_extra, "H3-only options forwarded verbatim into opts.extra");

  TempFiles tmp("tela_cap_test");
  const fs::path dummy_ckpt = tmp.dir / "dummy_ckpt.safetensors";
  const fs::path dummy_ref_lora = tmp.dir / "r.safetensors";
  const fs::path dummy_canvas = tmp.dir / "a.png";
  const fs::path dummy_mask = tmp.dir / "m.png";
  { std::ofstream(dummy_ckpt) << "x"; }
  { std::ofstream(dummy_ref_lora) << "x"; }
  { std::ofstream(dummy_canvas) << "x"; }
  { std::ofstream(dummy_mask) << "x"; }
  const std::string ckpt_arg = "checkpoint=" + dummy_ckpt.string();
  const std::string models_arg = "models=" + tmp.dir.string();
  const std::string canvas_arg = "canvas=" + dummy_canvas.string();
  const std::string mask_arg = "mask=" + dummy_mask.string();
  const std::string ref_lora_arg = "lora=" + dummy_ref_lora.string() + ":0.5:ref";
  const engine::Options valid_h3 = parse_eng({
      ckpt_arg,
      models_arg,
      canvas_arg,
      mask_arg,
      "denoise=0.7",
      "knots=1,0.5,0",
      "spark=on",
      "quant=vae-video-dec=int8",
      ref_lora_arg,
  });
  const std::string valid_err = check::error_of([&] { h3_fam->validate(valid_h3); });
  require(valid_err.empty(), "H3 validate accepts all H3 flags, got: " + valid_err);

  const engine::Options bogus = parse_eng({"bogus-flag=1"});
  const std::string bogus_err = check::error_of([&] { h3_fam->validate(bogus); });
  require(bogus_err.find("bogus-flag") != std::string::npos,
          "H3 validate rejects unknown key bogus-flag: " + bogus_err);

  const fs::path preset_file =
      fs::temp_directory_path() / ("tela_cap_preset_" + std::to_string(os::process_id()) + ".txt");
  {
    std::ofstream out(preset_file);
    out << "checkpoint=mixed.safetensors\nsteps=8\ncfg=2.5\nspark=on\nknots=1,0.5,0\n";
  }
  const std::string preset_arg = "preset=" + preset_file.string();
  const engine::Options mixed = parse_eng({preset_arg});
  std::error_code ec;
  fs::remove(preset_file, ec);

  require(mixed.checkpoint == "mixed.safetensors" && mixed.steps == 8 &&
              std::fabs(mixed.cfg_scale - 2.5f) < 1e-6f &&
              mixed.extra == std::vector<std::string>({"spark=on", "knots=1,0.5,0"}),
          "preset splits universal and family options cleanly");

  const engine::Options cleared = parse_eng({"reset=on"}, mixed);
  require(cleared.has_reset && cleared.checkpoint.empty() && cleared.steps == 0 &&
              cleared.cfg_scale == 0.f && cleared.extra.empty(),
          "reset=on clears both universal options and opts.extra");
}

}

namespace {

TEST_NOINLINE void test_render_metadata(const fs::path& scratch, const fs::path& h3_bin) {
  require(cli::parse_metadata_mode("none") == cli::MetadataMode::none, "parse none");
  require(cli::parse_metadata_mode("NONE") == cli::MetadataMode::none, "parse NONE");
  require(cli::parse_metadata_mode(" sidecar ") == cli::MetadataMode::sidecar, "parse sidecar");
  require(cli::parse_metadata_mode("embed") == cli::MetadataMode::embed, "parse embed");
  require(cli::parse_metadata_mode("Embed") == cli::MetadataMode::embed, "parse Embed");
  require(std::string(cli::metadata_mode_name(cli::MetadataMode::none)) == "none", "mode name none");
  require(std::string(cli::metadata_mode_name(cli::MetadataMode::sidecar)) == "sidecar", "mode name sidecar");
  require(std::string(cli::metadata_mode_name(cli::MetadataMode::embed)) == "embed", "mode name embed");
  for (const char* bad : {"", "off", "both", "json", "invalid"}) {
    const std::string err = check::error_of([&] { (void)cli::parse_metadata_mode(bad); });
    require(err.find("none") != std::string::npos && err.find("sidecar") != std::string::npos &&
                err.find("embed") != std::string::npos,
            std::string("invalid metadata mode must name allowed modes: ") + bad + " -> " + err);
  }

  cli::RenderSpec full;
  full.prompt = "Sunlit Milanese cafe portrait";
  full.prompt_neg = "blurry, oversaturated";
  full.model = "minimax_h3_ref2va_pruned_int8_convrot.safetensors";
  full.size = "736x1024";
  full.width = 736;
  full.height = 1024;
  full.frames = 73;
  full.cfg = 3.5f;
  full.seed = 1489;
  full.refs = {"face.png:0.92mp", "guide.mp4"};
  full.options = {"spark=on", "steps=25", "quant=dit=int8"};
  full.video_encode = {12, "yuv444p"};
  full.has_crf = true;

  const nlohmann::json full_json = cli::spec_to_json(full);
  require(full_json.at("tela_version") == TELA_VERSION,
          "spec_to_json must embed TELA_VERSION: " + full_json.dump());
  cli::RenderSpec full_back;
  cli::parse_spec_json(full_json, full_back, cli::SpecPolicy::local_fs);
  require(full_back.prompt == full.prompt && full_back.prompt_neg == full.prompt_neg &&
              full_back.model == full.model && full_back.size == full.size &&
              full_back.width == full.width && full_back.height == full.height &&
              full_back.frames == full.frames && !full_back.seconds.has_value() &&
              std::abs(full_back.cfg - full.cfg) < 1e-6f && full_back.seed == full.seed &&
              full_back.refs == full.refs && full_back.options == full.options &&
              full_back.has_crf && full_back.video_encode.crf == 12 &&
              full_back.video_encode.pix_fmt == "yuv444p",
          "render_spec_to_json full round-trip mismatch: " + full_json.dump());

  cli::RenderSpec mp_spec;
  mp_spec.prompt = "Megapixel spec";
  cli::apply_spec_field(mp_spec, "size", "0.92mp", cli::SpecPolicy::local_fs);
  mp_spec.seconds = 3.5;
  mp_spec.seed = 7;
  const nlohmann::json mp_json = cli::spec_to_json(mp_spec);
  require(!mp_json.contains("crf") && !mp_json.contains("pix_fmt") && !mp_json.contains("width") &&
              mp_json.at("size") == "0.92mp" && mp_json.at("seconds") == 3.5,
          "megapixel RenderSpec JSON omits default video_encode and zero dims: " + mp_json.dump());
  cli::RenderSpec mp_back;
  cli::parse_spec_json(mp_json, mp_back, cli::SpecPolicy::local_fs);
  require(mp_back.size == "0.92mp" && mp_back.width == 0 && mp_back.height == 0 &&
              mp_back.seconds.has_value() && std::abs(*mp_back.seconds - 3.5) < 1e-9 &&
              mp_back.options == std::vector<std::string>{"megapixels=0.92"},
          "megapixel RenderSpec round-trip must not duplicate megapixels option");

  cli::RenderSpec mixed = mp_spec;
  mixed.width = 736;
  mixed.height = 1312;
  const nlohmann::json mixed_json = cli::spec_to_json(mixed);
  require(!mixed_json.contains("size") && mixed_json.at("width") == 736 && mixed_json.at("height") == 1312,
          "conflicting megapixel size omitted when concrete width/height are set");
  cli::RenderSpec mixed_back;
  cli::parse_spec_json(mixed_json, mixed_back, cli::SpecPolicy::local_fs);
  cli::validate_spec_geometry(mixed_back);
  require(mixed_back.width == 736 && mixed_back.height == 1312, "mixed spec round-trips valid geometry");

  const fs::path meta_dir = scratch / "render_metadata";
  fs::create_directories(meta_dir);
  require(cli::metadata_sidecar_path(meta_dir / "out.png") == meta_dir / "out.json", "png sidecar path");
  require(cli::metadata_sidecar_path(meta_dir / "clip.mp4") == meta_dir / "clip.json", "mp4 sidecar path");
  require(cli::metadata_sidecar_path(meta_dir / "lat.safetensors") == meta_dir / "lat.json", "safetensors sidecar path");
  require(cli::metadata_sidecar_path(meta_dir / "x.json") == meta_dir / "x.json.json", "json sidecar path avoids overwrite");

  const fs::path out_png = meta_dir / "shot.png";
  cli::write_metadata_sidecar(out_png, full);
  const fs::path sidecar = meta_dir / "shot.json";
  require(fs::exists(sidecar), "sidecar .json created");
  for (const auto& de : fs::directory_iterator(meta_dir))
    require(de.path().filename().string().find(".tmp.") == std::string::npos,
            "no stale temp file after atomic sidecar write");
  {
    std::ifstream in(sidecar, std::ios::binary);
    const nlohmann::json loaded = nlohmann::json::parse(in);
    cli::RenderSpec sidecar_back;
    cli::parse_spec_json(loaded, sidecar_back, cli::SpecPolicy::local_fs);
    require(sidecar_back.prompt == full.prompt && sidecar_back.seed == full.seed &&
                sidecar_back.width == full.width && sidecar_back.height == full.height &&
                sidecar_back.frames == full.frames && sidecar_back.refs == full.refs &&
                sidecar_back.options == full.options,
            "sidecar JSON parses back into exact RenderSpec");
  }

  std::vector<std::uint8_t> rgb(16 * 16 * 3, 0x5A);
  tela_outputs pout{};
  pout.frames = rgb.data();
  pout.frame_count = 1;
  pout.width = 16;
  pout.height = 16;
  const fs::path embedded_png = meta_dir / "embedded.png";
  const fs::path plain_png = meta_dir / "plain.png";
  cli::write_output_media(pout, embedded_png, {}, 24.0, full_json.dump());
  cli::write_output_media(pout, plain_png);
  {
    const cli::RenderSpec from_json = cli::load_spec_file(sidecar);
    require(from_json.prompt == full.prompt && from_json.seed == full.seed && from_json.width == full.width &&
                from_json.height == full.height && from_json.frames == full.frames && from_json.refs == full.refs &&
                from_json.options == full.options && from_json.out.empty(),
            "load_spec_file(.json) round-trips exact RenderSpec with empty out");
    const cli::RenderSpec from_png = cli::load_spec_file(embedded_png);
    require(from_png.prompt == full.prompt && from_png.seed == full.seed && from_png.width == full.width &&
                from_png.height == full.height && from_png.frames == full.frames && from_png.refs == full.refs &&
                from_png.options == full.options && from_png.out.empty(),
            "load_spec_file(.png) round-trips exact RenderSpec from tEXt chunk");

    const float dummy_val = 1.0f;
    const tela::TensorView tv{tela::Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&dummy_val), sizeof(float)};
    const fs::path meta_st = meta_dir / "latent_meta.safetensors";
    const fs::path plain_st = meta_dir / "latent_plain.safetensors";
    const std::vector<std::pair<std::string, std::string>> st_meta = {{"tela", full_json.dump()}};
    tela::write_safetensors(meta_st, std::vector<std::pair<std::string, tela::TensorView>>{{"video", tv}}, st_meta);
    tela::write_safetensors(plain_st, std::vector<std::pair<std::string, tela::TensorView>>{{"video", tv}});
    const cli::RenderSpec from_st = cli::load_spec_file(meta_st);
    require(from_st.prompt == full.prompt && from_st.seed == full.seed && from_st.width == full.width &&
                from_st.height == full.height && from_st.frames == full.frames && from_st.options == full.options,
            "load_spec_file(.safetensors) round-trips exact RenderSpec from __metadata__[tela]");

    require(check::error_of([&] { (void)cli::load_spec_file(plain_png); }).find("no embedded tela metadata") !=
                std::string::npos,
            "load_spec_file rejects plain PNG without metadata");
    require(check::error_of([&] { (void)cli::load_spec_file(plain_st); }).find("no embedded tela metadata") !=
                std::string::npos,
            "load_spec_file rejects plain safetensors without metadata");
    const fs::path bad_ext = meta_dir / "notes.txt";
    check::write_text(bad_ext, "{}");
    require(check::error_of([&] { (void)cli::load_spec_file(bad_ext); }).find("unsupported --from extension") !=
                std::string::npos,
            "load_spec_file rejects unsupported extension");
  }

  if (!h3_bin.empty()) {
    const fs::path empty_models = meta_dir / "models";
    fs::create_directories(empty_models);
    const CliResult def_dry = run_h3(h3_bin, {"render", "--prompt", "hi", "--models", empty_models.string(), "--dry-run"});
    require(def_dry.code == 0 && nlohmann::json::parse(def_dry.output).at("metadata") == "embed",
            "default --metadata is embed in dry-run: " + def_dry.output);
    const CliResult none_dry =
        run_h3(h3_bin, {"render", "--prompt", "hi", "--metadata", "none", "--models", empty_models.string(), "--dry-run"});
    require(none_dry.code == 0 && nlohmann::json::parse(none_dry.output).at("metadata") == "none",
            "--metadata none accepted in dry-run: " + none_dry.output);
    const CliResult sc_dry =
        run_h3(h3_bin, {"render", "--prompt", "hi", "--metadata", "sidecar", "--models", empty_models.string(), "--dry-run"});
    require(sc_dry.code == 0 && nlohmann::json::parse(sc_dry.output).at("metadata") == "sidecar",
            "--metadata sidecar accepted in dry-run: " + sc_dry.output);
    const CliResult em_dry =
        run_h3(h3_bin, {"render", "--prompt", "hi", "--metadata=embed", "--models", empty_models.string(), "--dry-run"});
    require(em_dry.code == 0 && nlohmann::json::parse(em_dry.output).at("metadata") == "embed",
            "--metadata=embed accepted in dry-run: " + em_dry.output);
    expect_cli(h3_bin, {"render", "--prompt", "hi", "--metadata", "bogus", "--dry-run"},
               {"--metadata", "none", "sidecar", "embed"});

    cli::RenderSpec replay_spec;
    replay_spec.prompt = "Canonical replay prompt";
    replay_spec.width = 736;
    replay_spec.height = 1024;
    replay_spec.size = "736x1024";
    replay_spec.frames = 1;
    replay_spec.cfg = 2.5f;
    replay_spec.seed = 1489;
    replay_spec.options = {"steps=6", "quant=dit=int8"};
    const fs::path replay_png = meta_dir / "replay_src.png";
    const fs::path replay_json = meta_dir / "replay_src.json";
    cli::write_output_media(pout, replay_png, {}, 24.0, cli::spec_to_json(replay_spec).dump());
    cli::write_metadata_sidecar(replay_png, replay_spec);

    const CliResult from_png_dry =
        run_h3(h3_bin, {"render", "--from", replay_png.string(), "--models", empty_models.string(), "--dry-run"});
    require(from_png_dry.code == 0, "--from PNG dry-run failed: " + from_png_dry.output);
    const nlohmann::json fpj = nlohmann::json::parse(from_png_dry.output);
    require(fpj.at("prompt") == replay_spec.prompt && fpj.at("seed") == 1489 && fpj.at("width") == 736 &&
                fpj.at("height") == 1024 && fpj.at("frames") == 1 && fpj.at("output") == "" &&
                fpj.at("metadata") == "embed",
            "--from PNG dry-run preserves RenderSpec 1:1 with empty output: " + from_png_dry.output);

    const CliResult override_dry = run_h3(
        h3_bin, {"render", "--from", replay_json.string(), "--seed", "99", "--prompt", "Remixed prompt",
                 "--models", empty_models.string(), "--dry-run"});
    require(override_dry.code == 0, "--from JSON + overrides dry-run failed: " + override_dry.output);
    const nlohmann::json ovj = nlohmann::json::parse(override_dry.output);
    require(ovj.at("prompt") == "Remixed prompt" && ovj.at("seed") == 99 && ovj.at("width") == 736 &&
                ovj.at("height") == 1024 && ovj.at("frames") == 1,
            "--from JSON overrides seed & prompt while keeping saved geometry: " + override_dry.output);

    const CliResult pre_override_dry = run_h3(
        h3_bin, {"render", "--seed", "77", "--from", replay_png.string(), "--models", empty_models.string(), "--dry-run"});
    require(pre_override_dry.code == 0 && nlohmann::json::parse(pre_override_dry.output).at("seed") == 77,
            "explicit --seed before --from still overrides loaded seed: " + pre_override_dry.output);

    expect_cli(h3_bin, {"render", "--from", plain_png.string(), "--dry-run"}, {"no embedded tela metadata"});
    expect_cli(h3_bin, {"render", "--from", replay_png.string(), "--request", "req.safetensors", "-o", "lat.safetensors"},
               {"--from", "--request"});
  }
}

TEST_NOINLINE void test_vae_fp16_decode_options() {
  {
    const model::Options fp16_dec = parse({"quant=vae-video-dec=fp16"});
    require(fp16_dec.vae_decode_precision == tela::vae::DecodePrecision::fp16 &&
                fp16_dec.has_explicit_vae_decode_precision &&
                fp16_dec.video_vae_decode == model::k_vae_fp16_file,
            "quant=vae-video-dec=fp16 selects fp16 precision and default fp16 VAE file");
    const model::Options fp16_custom = parse({"video-vae-decode=custom_vae.safetensors", "quant=vae-video-dec=fp16"});
    require(fp16_custom.vae_decode_precision == tela::vae::DecodePrecision::fp16 &&
                fp16_custom.video_vae_decode == "custom_vae.safetensors",
            "quant=vae-video-dec=fp16 preserves explicit --video-vae-decode");
    const model::Options back_to_int8 = parse({"quant=vae-video-dec=fp16", "quant=vae-video-dec=int8"});
    require(back_to_int8.vae_decode_precision == tela::vae::DecodePrecision::int8 &&
                back_to_int8.video_vae_decode == model::k_vae_int8_file,
            "switching back to quant=vae-video-dec=int8 restores default int8 VAE file");
  }
  {
    check::ScratchDir scratch("engine_options_vae_probe");
    const fs::path vae_dir = scratch.dir / "vae";
    fs::create_directories(vae_dir);
    auto write_probe_vae = [](const fs::path& dst, const char* dtype, std::size_t nbytes) {
      const std::string hdr =
          std::string(R"({"decoder.transformer_blocks.0.attn.to_qkv.weight":{"dtype":")") + dtype +
          R"(","shape":[2,2],"data_offsets":[0,)" + std::to_string(nbytes) + "]}}";
      const std::uint64_t hlen = hdr.size();
      std::ofstream out(dst, std::ios::binary);
      out.write(reinterpret_cast<const char*>(&hlen), 8);
      out.write(hdr.data(), std::streamsize(hdr.size()));
      const std::vector<char> zeros(nbytes, 0);
      out.write(zeros.data(), std::streamsize(zeros.size()));
    };
    const fs::path fp16_path = vae_dir / "custom_fp16_vae.safetensors";
    const fs::path int8_path = vae_dir / "custom_int8_vae.safetensors";
    write_probe_vae(fp16_path, "F16", 8);
    write_probe_vae(int8_path, "I8", 4);
    const tela::parse::ModelRoot root{scratch.dir, "test"};

    model::Options auto_fp16 = parse({"video-vae-decode=" + tela::parse::utf8_from_path(fp16_path)});
    require(!auto_fp16.has_explicit_vae_decode_precision &&
                auto_fp16.vae_decode_precision == tela::vae::DecodePrecision::int8,
            "before resolve_vae_paths precision starts at default int8");
    model::resolve_vae_paths(auto_fp16, std::span(&root, 1), false, false);
    require(auto_fp16.vae_decode_precision == tela::vae::DecodePrecision::fp16,
            "resolve_vae_paths auto-detects fp16 precision from floating-point video VAE checkpoint");

    model::Options int4_then_fp16 =
        parse({"quant=vae-video-dec=int4", "video-vae-decode=" + tela::parse::utf8_from_path(fp16_path)});
    model::resolve_vae_paths(int4_then_fp16, std::span(&root, 1), false, false);
    require(int4_then_fp16.vae_decode_precision == tela::vae::DecodePrecision::fp16,
            "--quant vae-video-dec=int4 --video-vae-decode <fp16> re-probes to fp16");

    model::Options fp16_then_int8 =
        parse({"quant=vae-video-dec=fp16", "video-vae-decode=" + tela::parse::utf8_from_path(int8_path)});
    model::resolve_vae_paths(fp16_then_int8, std::span(&root, 1), false, false);
    require(fp16_then_int8.vae_decode_precision == tela::vae::DecodePrecision::int8,
            "--quant vae-video-dec=fp16 --video-vae-decode <int8> re-probes to int8");
  }
}

TEST_NOINLINE void test_low_step_no_lora_warning() {
  model::StepHead plain_head{};
  plain_head.kind = model::HeadKind::plain;
  model::StepHead pdd_head{};
  pdd_head.kind = model::HeadKind::pdd;
  model::StepHead basis_head{};
  basis_head.kind = model::HeadKind::horizon_basis;

  model::Options low_base = parse({"checkpoint=minimax_h3_ref2va_pruned_int8_convrot.safetensors", "steps=6"});
  require(!model::low_step_no_lora_warning(low_base, plain_head).empty(),
          "low-step no-LoRA warning fires for 6 steps on base checkpoint");
  model::Options low_knots = parse({"checkpoint=minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                                    "knots=1.0,0.8,0.5,0.2,0.0"});
  require(!model::low_step_no_lora_warning(low_knots, plain_head).empty(),
          "low-step no-LoRA warning fires for 4-step knots on base checkpoint");
  model::Options low_10 = parse({"checkpoint=minimax_h3_ref2va_pruned_int8_convrot.safetensors", "steps=10"});
  require(!model::low_step_no_lora_warning(low_10, plain_head).empty(),
          "low-step no-LoRA warning fires at 10 steps boundary");
  model::Options zero_lora =
      parse({"checkpoint=minimax_h3_ref2va_pruned_int8_convrot.safetensors", "steps=6", "lora=foo.safetensors:0.0"});
  require(!model::low_step_no_lora_warning(zero_lora, plain_head).empty(),
          "low-step no-LoRA warning fires when only zero-strength LoRA is given");

  model::Options high_11 = parse({"checkpoint=minimax_h3_ref2va_pruned_int8_convrot.safetensors", "steps=11"});
  require(model::low_step_no_lora_warning(high_11, plain_head).empty(),
          "low-step no-LoRA warning stays silent for steps > 10");
  model::Options with_lora =
      parse({"checkpoint=minimax_h3_ref2va_pruned_int8_convrot.safetensors", "steps=6", "lora=turbo.safetensors:1.0"});
  require(model::low_step_no_lora_warning(with_lora, plain_head).empty(),
          "low-step no-LoRA warning stays silent when LoRA is present");
  model::Options with_dwd =
      parse({"checkpoint=minimax_h3_ref2va_pruned_int8_convrot.safetensors", "steps=4", "dwd-adapter=pi.safetensors"});
  require(model::low_step_no_lora_warning(with_dwd, plain_head).empty(),
          "low-step no-LoRA warning stays silent with --dwd-adapter");
  model::Options partial_denoise =
      parse({"checkpoint=minimax_h3_ref2va_pruned_int8_convrot.safetensors", "steps=6", "denoise=0.7"});
  require(model::low_step_no_lora_warning(partial_denoise, plain_head).empty(),
          "low-step no-LoRA warning stays silent for partial denoise");
  model::Options dub_mode =
      parse({"checkpoint=minimax_h3_ref2va_pruned_int8_convrot.safetensors", "steps=6", "dub=clip.mp4"});
  require(model::low_step_no_lora_warning(dub_mode, plain_head).empty(),
          "low-step no-LoRA warning stays silent for --dub");
  model::Options remake_mode =
      parse({"checkpoint=minimax_h3_ref2va_pruned_int8_convrot.safetensors", "steps=6", "remake=on"});
  require(model::low_step_no_lora_warning(remake_mode, plain_head).empty(),
          "low-step no-LoRA warning stays silent for --remake");
  require(model::low_step_no_lora_warning(low_base, pdd_head).empty() &&
              model::low_step_no_lora_warning(low_base, basis_head).empty(),
          "low-step no-LoRA warning stays silent for PDD and AnyFlow 2.0 heads");
  for (const char* fast_ckpt : {"fasth3_omniref_8step_pruned_int8_convrot.safetensors",
                                "minimax_h3_turbo_int8.safetensors", "minimax_h3_pdd_4step.safetensors",
                                "minimax_h3_6step_baked.safetensors", "minimax_h3_pika_baked.safetensors"}) {
    model::Options fast_opt = parse({std::string("checkpoint=") + fast_ckpt, "steps=8"});
    require(model::low_step_no_lora_warning(fast_opt, plain_head).empty(),
            std::string("low-step no-LoRA warning stays silent for distilled checkpoint ") + fast_ckpt);
  }
}

TEST_NOINLINE void test_doctor_diagnostics(const fs::path& scratch, const fs::path& h3_bin, int argc, char** argv) {
  const fs::path doc_cache = scratch / "doc_cache";
  const fs::path doc_spill = scratch / "doc_spill";
  fs::create_directories(doc_cache / "w4a4");
  fs::create_directories(doc_cache / "nvfp4");
  fs::create_directories(doc_cache / "text-w4a16");
  fs::create_directories(doc_cache / "prompts");
  fs::create_directories(doc_spill);
  std::ofstream(doc_cache / "nvfp4" / "k1.safetensors") << std::string(1024, 'a');
  std::ofstream(doc_cache / "text-w4a16" / "t1.bin") << std::string(2048, 'b');
  std::ofstream(doc_cache / "prompts" / "p1.bin") << std::string(512, 'c');

  check::EnvGuard g_tc("TELA_CACHE", doc_cache.string()),
                  g_sd("TELA_SPILL_DIR", doc_spill.string()),
                  g_rb("TELA_RAM_BUDGET", "12gb"),
                  g_vb("TELA_VRAM_BUDGET", "16gb"),
                  g_pc("TELA_PRELOAD_CODECS", "on");

  const cli::DoctorReport drep = cli::collect_doctor_report(0, scratch / "no_models_here");
  require(drep.os_name == (tela::os::k_is_windows ? "windows" : "linux"), "doctor reports OS");
  {
    const fs::path bad_ff = scratch / "no_such_ffmpeg";
    check::EnvGuard g_bad_ff("TELA_FFMPEG", bad_ff.string()), g_bad_fp("TELA_FFPROBE", bad_ff.string());
    const cli::DoctorReport bad_doc = cli::collect_doctor_report(0, scratch / "no_models_here");
    require(!bad_doc.ffmpeg_ok && bad_doc.ffmpeg_version.empty() && !bad_doc.ffprobe_ok,
            "doctor handles invalid TELA_FFMPEG/TELA_FFPROBE without crashing");
    require(bad_doc.env_overrides.count("TELA_FFMPEG") == 1 && bad_doc.env_overrides.count("TELA_FFPROBE") == 1,
            "doctor records TELA_FFMPEG/TELA_FFPROBE overrides");
    {
      const fs::path space_dir = scratch / "bin with spaces";
      fs::create_directories(space_dir);
      const fs::path copied_ff = space_dir / (tela::os::k_is_windows ? "ffmpeg.exe" : "ffmpeg");
      fs::path self_exe = tela::os::executable_dir() /
                          (tela::os::k_is_windows ? "test_engine_options.exe" : "test_engine_options");
      if (!fs::is_regular_file(self_exe) && argc > 0 && argv[0]) self_exe = tela::parse::path_from_utf8(argv[0]);
      fs::copy_file(self_exe, copied_ff, fs::copy_options::overwrite_existing);
      const std::string sep = tela::os::k_is_windows ? ";" : ":";
      const std::string cur_path = tela::os::env_var("PATH");
      const std::string exe_dir_str = tela::parse::utf8_from_path(tela::os::executable_dir());
      check::EnvGuard g_path("PATH", cur_path.empty() ? exe_dir_str : (exe_dir_str + sep + cur_path));
      check::EnvGuard g_sp_ff("TELA_FFMPEG", tela::parse::utf8_from_path(copied_ff));
      const cli::DoctorReport sp_doc = cli::collect_doctor_report(0, scratch / "no_models_here");
      require(sp_doc.ffmpeg_ok && sp_doc.ffmpeg_version.find("ffmpeg version stub") != std::string::npos,
              "doctor probes TELA_FFMPEG with spaces via os::Process directly");
    }
  }
  require(drep.spill_dir == doc_spill && drep.spill_writable && drep.spill_free_bytes > 0,
          "doctor probes spill_dir writable and free bytes");
  require(drep.ram_budget_bytes == (std::size_t(12) << 30), "doctor reports TELA_RAM_BUDGET");
  require(drep.env_overrides.count("TELA_RAM_BUDGET") == 1 &&
              drep.env_overrides.count("TELA_VRAM_BUDGET") == 1 &&
              drep.env_overrides.count("TELA_SPILL_DIR") == 1 &&
              drep.env_overrides.count("TELA_PRELOAD_CODECS") == 1,
          "doctor captures all active env overrides");
  require(drep.cache_subdirs.size() >= 3, "doctor scans additional cache subdirs");
  const auto djson = cli::doctor::to_json(drep);
  require(djson["host"]["os"] == drep.os_name &&
              djson["host"].contains("effective_available_bytes") &&
              djson["host"].contains("pin_free_bytes") &&
              djson["host"].contains("allow_pin") &&
              djson["host"]["ram_budget_bytes"] == (std::size_t(12) << 30) &&
              djson["host"].contains("unified") &&
              djson["host"]["env"]["TELA_RAM_BUDGET"] == "12gb" &&
              djson["spill"]["dir"] == doc_spill.string() &&
              djson["spill"]["writable"] == true &&
              djson["assets"].contains("presets") &&
              djson["cache"].contains("subdirs") &&
              djson["gpu"].contains("unified"),
          "doctor JSON includes all upgraded diagnostics");

  cli::DoctorReport rich = drep;
  rich.cuda_ok = true;
  rich.gpu_name = "RTX 4090";
  rich.cc = 89;
  rich.driver_version = 12080;
  rich.runtime_version = 12080;
  rich.support_status = "supported";
  rich.vram_free_bytes = 20ull << 30;
  rich.vram_total_bytes = 24ull << 30;
  rich.models_dir = scratch;
  rich.models_free_bytes = 50ull << 30;
  rich.roots = {{scratch, "explicit", true}};
  rich.missing_components = {"text_encoders", "vae"};
  rich.presets = {"default.txt", "viggle-remake.txt"};
  rich.codec_gazer = true;
  const std::string rich_txt = cli::format_doctor_text(rich, false);
  require(rich_txt.find("driver=12.8/rt=12.8") != std::string::npos &&
              rich_txt.find("te=0 vae=0 lora=0") != std::string::npos &&
              rich_txt.find("missing=text_encoders,vae") != std::string::npos &&
              rich_txt.find("free=50.0 GiB") != std::string::npos &&
              rich_txt.find("codec_gazer=on") != std::string::npos &&
              rich_txt.find("os=" + rich.os_name) != std::string::npos &&
              rich_txt.find("TELA_RAM_BUDGET=12.0 GiB") != std::string::npos &&
              rich_txt.find("spill") != std::string::npos &&
              rich_txt.find("presets=[default.txt, viggle-remake.txt]") != std::string::npos &&
              rich_txt.find("nvfp4=1") != std::string::npos,
          "doctor text renders all upgraded diagnostics cleanly:\n" + rich_txt);

  {
    cli::DoctorReport no_img = rich;
    no_img.kernel_image_ok = false;
    no_img.kernel_image_error = "cudaErrorNoKernelImageForDevice";
    no_img.compiled_archs = "86,89";
    no_img.cc = 120;
    no_img.support_status = "no_kernel_image";
    no_img.checkpoints = {{"m.safetensors", "h3", "INT4", 1, "", {}, true, true}};
    require(!no_img.is_healthy(), "no_kernel_image marks doctor unhealthy");
    const std::string no_img_txt = cli::format_doctor_text(no_img, false);
    require(no_img_txt.find("no_kernel_image (built for [86,89]; rebuild with -DCMAKE_CUDA_ARCHITECTURES=120)") !=
                std::string::npos &&
                no_img_txt.find("archs=86,89") != std::string::npos,
            "no_kernel_image doctor text explains arch mismatch: " + no_img_txt);
    const auto no_img_j = cli::doctor::to_json(no_img);
    require(no_img_j["gpu"]["kernel_image_ok"] == false &&
                no_img_j["gpu"]["kernel_image_error"] == "cudaErrorNoKernelImageForDevice" &&
                no_img_j["gpu"]["support"] == "no_kernel_image" &&
                no_img_j["build"]["cuda_architectures"] == "86,89",
            "doctor json exposes kernel_image_ok, kernel_image_error, and cuda_architectures");

    cli::DoctorReport cuda_err{};
    cuda_err.cuda_ok = false;
    cuda_err.kernel_image_error = "cudaErrorInsufficientDriver";
    require(cli::format_doctor_text(cuda_err, false).find("cudaErrorInsufficientDriver") != std::string::npos,
            "doctor text prints exact CUDA error name when device probe fails");
  }

#ifndef _WIN32
  if (::geteuid() != 0) {
    const fs::path ro_cache = scratch / "ro_cache";
    fs::create_directories(ro_cache / "w4a4");
    fs::permissions(ro_cache / "w4a4", fs::perms::owner_read | fs::perms::owner_exec,
                    fs::perm_options::replace);
    const tela::ScopeGuard restore_ro{[&] {
      std::error_code pec;
      fs::permissions(ro_cache / "w4a4", fs::perms::owner_all, fs::perm_options::replace, pec);
    }};
    check::EnvGuard g_ro_cache("TELA_CACHE", ro_cache.string());
    const cli::DoctorReport ro_doc = cli::collect_doctor_report(0, scratch / "no_models_here");
    require(!ro_doc.cache_writable && !ro_doc.is_healthy(),
            "read-only w4a4 cache is detected as non-writable and unhealthy");
    require(cli::doctor::to_json(ro_doc)["cache"]["writable"] == false &&
                cli::format_doctor_text(ro_doc, false).find("read-only") != std::string::npos,
            "read-only cache reported in doctor JSON and text");
  }
#endif

  {
    const fs::path diag_models = scratch / "diag_models";
    fs::create_directories(diag_models / "text_encoders" / "qwen3_sharded");
    fs::create_directories(diag_models / "loras" / "pack_a");
    fs::create_directories(diag_models / "vae");
    std::ofstream(diag_models / "text_encoders" / "qwen3_sharded" / "model.safetensors.index.json") << "{}";
    std::ofstream(diag_models / "loras" / "pack_a" / "style.safetensors") << "stub";
    std::error_code sym_ec;
    fs::create_symlink(scratch / "nonexistent_target.safetensors",
                       diag_models / "loras" / "broken_link.safetensors", sym_ec);
    const cli::DoctorReport scan_doc = cli::collect_doctor_report(0, diag_models);
    require(scan_doc.text_encoders == std::vector<std::string>{"qwen3_sharded"} &&
                scan_doc.loras == std::vector<std::string>{"pack_a/style.safetensors"},
            "doctor detects sharded text_encoders and depth-2 loras while skipping broken symlinks");
  }

  {
    const fs::path doc_home = scratch / "doc_env_home";
    const fs::path missing_models = scratch / "missing_tela_models";
    fs::create_directories(doc_home);
    check::EnvGuard g_h("HOME", doc_home.string()), g_u("USERPROFILE", doc_home.string()),
        g_tm("TELA_MODELS", missing_models.string()), g_cm("COMFYUI_MODELS", (scratch / "comfy_env").string()),
        g_c("TELA_CACHE", (scratch / "cache_env").string()), g_gl("TELA_GPU_LIMIT", "80%"),
        g_od("TELA_OUTPUT_DIR", (scratch / "out_env").string()), g_crf("TELA_CRF", "19"),
        g_pp("TELA_PREVIEW_PROTO", "halfblock"), g_key("TELA_API_KEY", "sk-secret-never-leak");
    const cli::DoctorReport env_doc = cli::collect_doctor_report(0);
    for (const char* k : {"TELA_MODELS", "COMFYUI_MODELS", "TELA_CACHE", "TELA_GPU_LIMIT",
                          "TELA_OUTPUT_DIR", "TELA_CRF", "TELA_PREVIEW_PROTO"}) {
      require(env_doc.env_overrides.count(k) == 1, std::string("doctor env_overrides includes ") + k);
    }
    require(env_doc.env_overrides.count("TELA_API_KEY") == 0, "doctor never exposes TELA_API_KEY");
    const std::string env_txt = cli::format_doctor_text(env_doc, false);
    const std::string env_j = cli::doctor::to_json(env_doc).dump();
    require(env_txt.find("sk-secret-never-leak") == std::string::npos &&
                env_txt.find("TELA_API_KEY") == std::string::npos &&
                env_j.find("sk-secret-never-leak") == std::string::npos &&
                env_j.find("TELA_API_KEY") == std::string::npos,
            "TELA_API_KEY must not leak in doctor text or JSON");
    require(env_txt.find("(missing)") != std::string::npos &&
                env_txt.find("create ~/.tela/models/") != std::string::npos,
            "missing TELA_MODELS root shows (missing) and setup hint: " + env_txt);
  }

  const CliResult hlp_env = run_h3(h3_bin, {"--help"});
  require(hlp_env.code == 0 && hlp_env.output.find("TELA_RAM_BUDGET") != std::string::npos &&
              hlp_env.output.find("TELA_SPILL_DIR") != std::string::npos,
          "--help env lists TELA_RAM_BUDGET and TELA_SPILL_DIR");
}

TEST_NOINLINE void test_ref_tokens_window_audio(const model::Options& base) {
  require(base.codec_opsd.mode == engine::RefTokensMode::full && !base.codec_opsd.is_enabled, "ref-tokens defaults to full");
  {
    const model::Options c1 = parse({"ref-tokens=codec:0.5"});
    require(c1.codec_opsd.mode == engine::RefTokensMode::codec && c1.codec_opsd.is_enabled &&
                c1.codec_opsd.video_drop == 0.5f && c1.codec_opsd.lora.empty(),
            "ref-tokens=codec:0.5 is training-free by default");
    const model::Options c2 = parse({"ref-tokens=codec:threshold"});
    require(c2.codec_opsd.mode == engine::RefTokensMode::codec && !c2.codec_opsd.video_drop.has_value(),
            "ref-tokens=codec:threshold");
    const model::Options p1 = parse({"ref-tokens=pcrg"});
    require(p1.codec_opsd.mode == engine::RefTokensMode::pcrg && p1.codec_opsd.is_enabled &&
                p1.codec_opsd.video_drop == 0.70f && p1.codec_opsd.pcrg_sigma == 0.40f && p1.codec_opsd.lora.empty(),
            "ref-tokens=pcrg defaults drop=0.70 sigma=0.40 training-free");
    const model::Options p2 = parse({"lora=pika.safetensors:1.0", "lora=opsd.safetensors:0.5:ref", "ref-tokens=pcrg:0.6:0.35"});
    require(p2.loras.size() == 1 && p2.loras[0].path == "pika.safetensors" &&
                p2.codec_opsd.mode == engine::RefTokensMode::pcrg && p2.codec_opsd.video_drop == 0.6f &&
                p2.codec_opsd.pcrg_sigma == 0.35f && p2.codec_opsd.lora == "opsd.safetensors" &&
                p2.codec_opsd.lora_strength == 0.5f,
            "lora ...:ref composes orthogonally with fold/branch loras and ref-tokens=pcrg");
    require(parse({"ref-mask=mask.png"}).codec_opsd.ref_mask == "mask.png" &&
                parse({"ref-mask=mask.png", "ref-mask=off"}).codec_opsd.ref_mask.empty(),
            "ref-mask sets and clears path");
    require(!parse({"ref-vlm-drop=off"}).codec_opsd.is_vlm_drop &&
                parse({"ref-vlm-drop=off", "ref-vlm-drop=on"}).codec_opsd.is_vlm_drop,
            "ref-vlm-drop toggles is_vlm_drop");
    const model::Options pr = parse({"prompt-refs=s2,g0,s0,s2"});
    require(pr.prompt_refs.sheets == std::vector<int>({0, 2}) && pr.prompt_refs.guides == std::vector<int>({0}) &&
                pr.pack.prompt_refs == pr.prompt_refs && parse({"prompt-refs=none"}, pr).pack.prompt_refs.empty(),
            "prompt-refs parses sorted unique sheet/guide indices and clears on none");
    expect_rejected("prompt-refs=x0", "prompt-refs");
    expect_rejected("prompt-refs=s-1", "prompt-refs");
    expect_rejected("ref-vae=off", "ref-vae");
    {
      const engine::ModelSpec unsup{.family = "seedvr2", .supports_prompt_refs = false};
      const engine::ModelSpec sup{.family = "h3", .supports_prompt_refs = true};
      require(check::error_of([&] { engine::validate_prompt_refs(pr, unsup); }).find("does not support") !=
                      std::string::npos &&
                  check::error_of([&] { engine::validate_prompt_refs(pr, sup); }).empty() &&
                  check::error_of([&] { engine::validate_prompt_refs(engine::Options{}, unsup); }).empty(),
              "validate_prompt_refs rejects unsupported families and accepts supports_prompt_refs=true");
    }
    const model::Options pf = parse({"ref-tokens=full"}, p2);
    require(pf.codec_opsd.mode == engine::RefTokensMode::full && !pf.codec_opsd.is_enabled, "ref-tokens=full disables pruning");
  }
  for (const char* bad_rt : {"ref-tokens=", "ref-tokens=bogus", "ref-tokens=full:0.5", "ref-tokens=codec:1.2",
                             "ref-tokens=codec:0", "ref-tokens=pcrg:1.0", "ref-tokens=pcrg:0.7:1.5",
                             "ref-tokens=pcrg:0.7:0.4:extra"}) {
    expect_rejected(bad_rt, "ref-tokens");
  }
  require(parse({"step-cache=tea"}).attention.step_cache == plan::StepCache::tea &&
              parse({"step_cache=taylor"}).attention.step_cache == plan::StepCache::taylor,
          "step-cache=tea and taylor parse cleanly");
  expect_rejected("step-cache=bad", "step-cache");
  require(parse({"qkv-chunk=auto"}).attention.qkv_chunk == -1 &&
              parse({"qkv-chunk=off"}).attention.qkv_chunk == 0 &&
              parse({"qkv-chunk=4096"}).attention.qkv_chunk == 4096,
          "qkv-chunk parses through engine options");
  expect_rejected("qkv-chunk=100", "qkv-chunk");
  {
    const auto host = parse({"refiner-residency=host"});
    const auto automatic = parse({"refiner-residency=auto"}, host);
    require(!base.force_host_refiner && host.force_host_refiner && !automatic.force_host_refiner,
            "H3 refiner placement defaults to auto and can be reset");
    require(host.attention.qkv_chunk == base.attention.qkv_chunk && host.vram_budget_bytes == base.vram_budget_bytes,
            "refiner placement preserves chunk and VRAM settings");
    const std::vector<lora::File> branch = {{"test.safetensors", 1.f, lora::Apply::branch}};
    require(model::needs_weight_reload(true, automatic, host, {}, {}, {}, {}) &&
                model::needs_weight_reload(true, host, automatic, {}, {}, {}, {}),
            "changing H3 refiner placement in either direction must reload weights");
    require(!model::needs_weight_reload(true, host, host, {}, {}, {}, branch),
            "same-placement branch swaps must reuse weights");
    expect_rejected("refiner-residency=gpu", "refiner-residency");
  }
  require(base.attention.swiglu_quant && !parse({"swiglu-quant=off"}).attention.swiglu_quant &&
              !parse({"swiglu_quant=off"}).attention.swiglu_quant &&
              parse({"swiglu-quant=off", "swiglu-quant=on"}).attention.swiglu_quant,
          "swiglu-quant parses through engine options and defaults to on");
  expect_rejected("swiglu-quant=auto", "swiglu-quant");
  expect_rejected("step-cache=on", "step-cache");
  {
    using engine::WindowBlend;
    using engine::WindowBlendMode;
    require(base.window_blend == WindowBlend{WindowBlendMode::auto_, -1, 0} &&
                parse({"window-blend=pin"}).window_blend == WindowBlend{WindowBlendMode::pin, -1, 0} &&
                parse({"window-blend=pin:full"}).window_blend == WindowBlend{WindowBlendMode::pin, -1, 0} &&
                parse({"window-blend=pin:auto"}).window_blend == WindowBlend{WindowBlendMode::pin, -1, 0} &&
                parse({"window-blend=pin:22"}).window_blend == WindowBlend{WindowBlendMode::pin, -1, 22} &&
                parse({"window_blend=average"}).window_blend == WindowBlend{WindowBlendMode::average, -1, 0} &&
                parse({"window-blend=auto"}).window_blend == WindowBlend{WindowBlendMode::auto_, -1, 0} &&
                parse({"window-blend=warmup"}).window_blend == WindowBlend{WindowBlendMode::warmup, -1, 0} &&
                parse({"window-blend=warmup:4"}).window_blend == WindowBlend{WindowBlendMode::warmup, 4, 0} &&
                parse({"window-blend=warmup:4:22"}).window_blend == WindowBlend{WindowBlendMode::warmup, 4, 22} &&
                parse({"window-blend=warmup:auto:22"}).window_blend == WindowBlend{WindowBlendMode::warmup, -1, 22} &&
                parse({"window-blend=warmup::22"}).window_blend == WindowBlend{WindowBlendMode::warmup, -1, 22},
            "window-blend parses auto|average|pin[:carry]|warmup[:steps[:carry]]");
    const model::Options p22 = parse({"window-blend=pin:22"});
    require(parse({"window-blend=pin"}, p22).window_blend == WindowBlend{WindowBlendMode::pin, -1, 0},
            "tela_set window-blend=pin resets carry_frames from pin:22");
    const model::Options w4 = parse({"window-blend=warmup:4:22"});
    require(parse({"window-blend=auto"}, w4).window_blend == WindowBlend{WindowBlendMode::auto_, -1, 0} &&
                parse({"reset=on"}, w4).window_blend == WindowBlend{WindowBlendMode::auto_, -1, 0},
            "tela_set window-blend=auto and reset=on converge cleanly");
    for (const char* bad_wb : {"window-blend=", "window-blend=bogus", "window-blend=average:4",
                               "window-blend=auto:1", "window-blend=pin:3", "window-blend=pin:22:extra",
                               "window-blend=warmup:0", "window-blend=warmup:-1", "window-blend=warmup:4:3",
                               "window-blend=warmup:4:5:extra"}) {
      expect_rejected(bad_wb, "window-blend");
    }
  }
  {
    using engine::AudioWindow;
    require(!base.pack.has_audio_window() && !base.pack.is_partial_audio_lock(),
            "audio window defaults to off");
    const model::Options aw_s = parse({"audio=forced:0.4s-2.8s"});
    require(aw_s.pack.audio_mode == engine::AudioMode::forced && aw_s.pack.audio_window == AudioWindow{400, 2800} &&
                aw_s.pack.has_audio_window() && aw_s.pack.is_partial_audio_lock() && aw_s.pack.needs_audio_decode(),
            "audio=forced:0.4s-2.8s parses float seconds");
    const model::Options aw_ms = parse({"audio=forced:400ms-2800ms"});
    require(aw_ms.pack.audio_window == AudioWindow{400, 2800}, "audio=forced:400ms-2800ms parses integer ms");
    const model::Options aw_mix = parse({"audio=FORCED:0s-1500ms"});
    require(aw_mix.pack.audio_window == AudioWindow{0, 1500}, "audio=FORCED:0s-1500ms accepts mixed units and case");
    require(!parse({"audio=forced"}, aw_s).pack.has_audio_window() &&
                !parse({"audio=generate"}, aw_s).pack.has_audio_window() &&
                !parse({"audio=none"}, aw_s).pack.has_audio_window() &&
                !parse({"reset=on"}, aw_s).pack.has_audio_window(),
            "audio=forced/generate/none and reset=on clear previous audio window");
    for (const char* bad_aw : {"audio=generate:0.4s-2.8s", "audio=none:0.4s-2.8s", "audio=forced:",
                               "audio=forced:300-800", "audio=forced:0.4s", "audio=forced:0.4s-0.4s",
                               "audio=forced:2.8s-0.4s", "audio=forced:400ms-400ms", "audio=forced:800ms-300ms",
                               "audio=forced:-0.4s-2.8s", "audio=forced:0.4s--2.8s", "audio=forced:400.5ms-800ms",
                               "audio=forced:0.4s-", "audio=forced:-2.8s", "audio=forced:0.1s-0.2s-0.3s",
                               "audio=forced:abc-def", "audio=forced:999999999s-1000000000s",
                               "audio=forced:999999999999ms-9999999999999ms", "audio-window=300-800"}) {
      expect_rejected(bad_aw, "audio");
    }

    const cli::AudioSpec s1 = cli::parse_audio_spec("voice.wav:0.4s-2.8s");
    require(!s1.is_mode && s1.path == "voice.wav" && s1.option_value == "forced:0.4s-2.8s",
            "parse_audio_spec splits voice.wav:0.4s-2.8s");
    const cli::AudioSpec s2 = cli::parse_audio_spec(R"(D:\audio\voice.wav:400ms-2800ms)");
    require(!s2.is_mode && s2.path == R"(D:\audio\voice.wav)" && s2.option_value == "forced:400ms-2800ms",
            "parse_audio_spec handles Windows drive path with :START-END");
    const cli::AudioSpec s3 = cli::parse_audio_spec(R"(C:\dir\voice.wav)");
    require(!s3.is_mode && s3.path == R"(C:\dir\voice.wav)" && s3.option_value.empty(),
            "parse_audio_spec preserves Windows path without range");
    const cli::AudioSpec s4 = cli::parse_audio_spec("C:voice.wav");
    require(!s4.is_mode && s4.path == "C:voice.wav" && s4.option_value.empty(),
            "parse_audio_spec preserves Windows drive-relative path without range");
    const cli::AudioSpec s5 = cli::parse_audio_spec("C:voice.wav:0.4s-2.8s");
    require(!s5.is_mode && s5.path == "C:voice.wav" && s5.option_value == "forced:0.4s-2.8s",
            "parse_audio_spec splits Windows drive-relative path with range");
    const cli::AudioSpec s6 = cli::parse_audio_spec("clip-1-2.wav");
    require(!s6.is_mode && s6.path == "clip-1-2.wav" && s6.option_value.empty(),
            "parse_audio_spec preserves hyphenated filename without range");
    const cli::AudioSpec s7 = cli::parse_audio_spec("my:clip.wav");
    require(!s7.is_mode && s7.path == "my:clip.wav" && s7.option_value.empty(),
            "parse_audio_spec preserves colon filename when suffix is not a time window");
    const cli::AudioSpec s8 = cli::parse_audio_spec("forced:0.4s-2.8s");
    require(s8.is_mode && s8.path.empty() && s8.option_value == "forced:0.4s-2.8s",
            "parse_audio_spec parses forced:0.4s-2.8s");
    for (const char* bad_spec : {"", "generate:0.4s-2.8s", "none:0.4s-2.8s", "voice.wav:300-800",
                                 "voice.wav:2.8s-0.4s", "voice.wav:0.4s-0.4s", ":0.4s-2.8s",
                                 R"(C:\dir\voice.wav:300-800)"}) {
      bool threw = false;
      try {
        (void)cli::parse_audio_spec(bad_spec);
      } catch (const std::exception&) {
        threw = true;
      }
      require(threw, std::string("parse_audio_spec rejects ") + bad_spec);
    }

    cli::RenderSpec spec;
    cli::apply_spec_field(spec, "audio", R"(D:\audio\voice.wav:0.4s-2.8s)", cli::SpecPolicy::local_fs);
    require(spec.refs.size() == 1 && spec.refs[0] == R"(D:\audio\voice.wav)" &&
                spec.options.size() == 1 && spec.options[0] == "audio=forced:0.4s-2.8s",
            "apply_spec_field splits local audio path and forced window");
  }
}

TEST_NOINLINE void test_text_int4_ux() {
  check::ScratchDir scratch("engine_options_text_int4_ux");
  const fs::path te_dir = scratch.dir / "text_encoders";
  fs::create_directories(te_dir);
  const fs::path w4_file = te_dir / model::k_text_w4a8_file;
  const fs::path i8_file = te_dir / model::k_text_int8_file;

  const std::vector<std::uint8_t> zeros(4 * 256 * 2, 0);
  const tela::TensorView tv_bf16{tela::Dtype::bf16, {4, 256}, reinterpret_cast<const std::byte*>(zeros.data()),
                                 zeros.size()};
  const tela::TensorView tv_1d{tela::Dtype::bf16, {256}, reinterpret_cast<const std::byte*>(zeros.data()), 256 * 2};
  const tela::TensorView tv_qkn{tela::Dtype::bf16, {128}, reinterpret_cast<const std::byte*>(zeros.data()), 128 * 2};
  const tela::TensorView tv_u8{tela::Dtype::u8, {4}, reinterpret_cast<const std::byte*>(zeros.data()), 4};
  const tela::TensorView tv_f16{tela::Dtype::f16, {4}, reinterpret_cast<const std::byte*>(zeros.data()), 8};
  const std::vector<std::uint8_t> qkv_buf(512 * 256, 0);
  const tela::TensorView tv_qkv{tela::Dtype::i8, {384, 256}, reinterpret_cast<const std::byte*>(qkv_buf.data()),
                                384 * 256};
  const tela::TensorView tv_o{tela::Dtype::i8, {256, 128}, reinterpret_cast<const std::byte*>(qkv_buf.data()),
                              256 * 128};
  const tela::TensorView tv_gu{tela::Dtype::i8, {512, 256}, reinterpret_cast<const std::byte*>(qkv_buf.data()),
                               512 * 256};
  const tela::TensorView tv_dn{tela::Dtype::i8, {256, 256}, reinterpret_cast<const std::byte*>(qkv_buf.data()),
                               256 * 256};
  const std::vector<std::pair<std::string, tela::TensorView>> i8_tensors = {
      {"model.embed_tokens.weight", tv_bf16},
      {"model.layers.0.input_layernorm.weight", tv_1d},
      {"model.layers.0.self_attn.q_norm.weight", tv_qkn},
      {"model.layers.0.self_attn.k_norm.weight", tv_qkn},
      {"model.layers.0.self_attn.qkv_proj.weight", tv_qkv},
      {"model.layers.0.self_attn.o_proj.weight", tv_o},
      {"model.layers.0.mlp.gate_up_proj.weight", tv_gu},
      {"model.layers.0.mlp.down_proj.weight", tv_dn},
  };
  tela::write_safetensors(i8_file, i8_tensors);
  const tela::parse::ModelRoot root{scratch.dir, "explicit"};
  const fs::path tok_dir = check::repo("native/assets/qwen2-tokenizer");

  model::Options missing_int4 = parse({"quant=text=int4"});
  model::resolve_text_encoder(missing_int4, std::span(&root, 1), false, false);
  require(missing_int4.text_precision == tela::text_encoder::WeightPrecision::w4a8 &&
              missing_int4.text_encoder == w4_file,
          "quant=text=int4 without prebuilt int4 file still targets k_text_w4a8_file instead of INT8 repack");
  const std::string miss_err = check::error_of([&] {
    (void)tela::text_encoder::open(missing_int4.text_encoder, tok_dir,
                                   {.precision = missing_int4.text_precision, .load_vision = false});
  });
  require(miss_err.find("w4a16") != std::string::npos,
          "missing prebuilt int4 file must fail fast naming w4a16 opt-in, got: " + miss_err);

  const std::string explicit_i8_arg = "text-encoder=" + i8_file.string();
  model::Options mismatch_int4 = parse({explicit_i8_arg, "quant=text=int4"});
  model::resolve_text_encoder(mismatch_int4, std::span(&root, 1), false, false);
  require(mismatch_int4.text_precision == tela::text_encoder::WeightPrecision::w4a8 &&
              mismatch_int4.text_encoder == i8_file,
          "explicit INT8 text-encoder with quant=text=int4 keeps explicit path and w4a8 precision");
  const std::string mismatch_err = check::error_of([&] {
    (void)tela::text_encoder::open(mismatch_int4.text_encoder, tok_dir,
                                   {.precision = mismatch_int4.text_precision, .load_vision = false});
  });
  require(mismatch_err.find("w4a16") != std::string::npos,
          "explicit INT8 text-encoder with quant=text=int4 must fail fast naming w4a16, got: " + mismatch_err);

  const std::vector<std::pair<std::string, tela::TensorView>> w4_tensors = {
      {"model.embed_tokens.weight", tv_u8},
      {"model.layers.0.input_layernorm.weight", tv_1d},
      {"model.layers.0.self_attn.qkv_proj.q_weight", tv_u8},
      {"model.layers.0.self_attn.qkv_proj.w_scale", tv_f16},
  };
  tela::write_safetensors(w4_file, w4_tensors);

  model::Options opt_int4 = parse({"quant=text=int4"});
  model::resolve_text_encoder(opt_int4, std::span(&root, 1), false, false);
  require(opt_int4.text_precision == tela::text_encoder::WeightPrecision::w4a8 && opt_int4.text_encoder == w4_file,
          "quant=text=int4 with prebuilt int4 file on disk selects WeightPrecision::w4a8 and int4 file");

  model::Options opt_w4a8 = parse({"quant=text=w4a8"});
  model::resolve_text_encoder(opt_w4a8, std::span(&root, 1), false, false);
  require(opt_w4a8.text_precision == tela::text_encoder::WeightPrecision::w4a8 && opt_w4a8.text_encoder == w4_file,
          "quant=text=w4a8 selects WeightPrecision::w4a8 and int4 file");

  model::Options opt_w4a16 = parse({"quant=text=w4a16"});
  model::resolve_text_encoder(opt_w4a16, std::span(&root, 1), false, false);
  require(opt_w4a16.text_precision == tela::text_encoder::WeightPrecision::int4 && opt_w4a16.text_encoder == i8_file,
          "quant=text=w4a16 selects legacy WeightPrecision::int4 repack on k_text_int8_file");

  model::Options opt_int8 = parse({"quant=text=int8"});
  model::resolve_text_encoder(opt_int8, std::span(&root, 1), false, false);
  require(opt_int8.text_precision == tela::text_encoder::WeightPrecision::int8 && opt_int8.text_encoder == i8_file,
          "quant=text=int8 selects INT8 file even when prebuilt int4 file is present");

  model::Options opt_auto = parse({"quant=text=auto"});
  model::resolve_text_encoder(opt_auto, std::span(&root, 1), false, false);
  require(opt_auto.text_precision == tela::text_encoder::WeightPrecision::w4a8 && opt_auto.text_encoder == w4_file,
          "quant=text=auto selects prebuilt int4 file as w4a8");

  const std::string explicit_w4_arg = "text-encoder=" + w4_file.string();
  model::Options w4_with_w4a16 = parse({explicit_w4_arg, "quant=text=w4a16"});
  model::resolve_text_encoder(w4_with_w4a16, std::span(&root, 1), false, false);
  require(w4_with_w4a16.text_precision == tela::text_encoder::WeightPrecision::w4a8 &&
              w4_with_w4a16.text_encoder == w4_file,
          "explicit prebuilt w4a8 file with quant=text=w4a16 resolves to w4a8 instead of CPU repack");
}

TEST_NOINLINE void test_spectral_trace() {
  namespace spec = tela::spectral;
  const model::Options defaults = parse({});
  require(defaults.spectral.mode == spec::Mode::off && !defaults.spectral.active(), "spectral defaults off");
  require(defaults.spectral.delta == 0.01f && defaults.spectral.min_scale == 0.f && defaults.spectral.schedule_spec.empty(),
          "spectral delta, min-scale and schedule defaults");
  require(parse({"spectral=off"}).spectral.mode == spec::Mode::off, "spectral=off");
  const model::Options on = parse({"spectral=on"});
  require(on.spectral.mode == spec::Mode::online && on.spectral.delta == 0.01f && on.spectral.min_scale == 0.f,
          "spectral=on maps to online with the default delta and auto min-scale");
  require(parse({"spectral=ON"}).spectral.mode == spec::Mode::online && parse({"spectral= Off "}).spectral.mode == spec::Mode::off,
          "spectral is case-insensitive and trimmed");
  require(parse({"spectral=on:0.005"}).spectral.delta == 0.005f && parse({"spectral=on:0.005"}).spectral.min_scale == 0.f,
          "spectral=on:<delta>");
  const model::Options both = parse({"spectral=on:0.01:0.5"});
  require(both.spectral.delta == 0.01f && both.spectral.min_scale == 0.5f && parse({"spectral=on:0.02:1"}).spectral.min_scale == 1.f &&
              parse({"spectral=on:0.02:0"}).spectral.min_scale == 0.f,
          "spectral=on:<delta>:<min_scale>");
  const model::Options fixed = parse({"spectral=fixed:0.65@0,1.0@2"});
  require(fixed.spectral.mode == spec::Mode::fixed && fixed.spectral.schedule_spec == "0.65@0,1.0@2",
          "spectral=fixed:<schedule> keeps the schedule verbatim");
  require(parse({"spectral=fixed:30x52@0,46x80@2"}).spectral.schedule_spec == "30x52@0,46x80@2", "spectral=fixed with HxW stages");
  require(parse({"spectral=off"}, parse({"spectral=on:0.05:0.5"})).spectral.mode == spec::Mode::off, "spectral=off overrides on");
  const model::Options replaced = parse({"spectral=on"}, parse({"spectral=fixed:0.65@0,1.0@2"}));
  require(replaced.spectral.mode == spec::Mode::online && replaced.spectral.schedule_spec.empty() && replaced.spectral.delta == 0.01f,
          "the last --spectral replaces an inherited fixed schedule atomically");
  require(parse({"spectral=fixed:0.5@0,1.0@1", "spectral=on"}).spectral.mode == spec::Mode::online, "the last repeat wins");
  for (const char* bad : {"spectral=maybe", "spectral=", "spectral=on:", "spectral=on: ", "spectral=on::0.5", "spectral=on:0.01:0.5:7", "spectral=off:0.01",
                          "spectral=fixed", "spectral=fixed:", "spectral=fixed: ", "spectral=fixed:garbage", "spectral=fixed:0.65@0,", "spectral=fixed:,0.65@0", "spectral=fixed:0.65@0,,1.0@2",
                          "spectral=fixed:0.65@4294967296", "spectral=fixed:4294967296x64@0", "spectral=fixed:0.65@-1", "spectral=fixed:0.65@1,1.0@2",
                          "spectral=fixed:0.65@0,0.65@0", "spectral=fixed:1.0@0,0.5@2", "spectral=fixed:31x64@0", "spectral=fixed:1.5@0", "spectral=onx", "spectral=0.65@0,1.0@2"})
    expect_rejected(bad, "spectral");
  for (const char* bad : {"spectral=on:0", "spectral=on:1", "spectral=on:-0.1", "spectral=on:nan", "spectral=on:abc"})
    expect_rejected(bad, "spectral");
  for (const char* bad : {"spectral=on:0.01:-0.1", "spectral=on:0.01:1.5", "spectral=on:0.01:nan", "spectral=on:0.01:x"})
    expect_rejected(bad, "spectral");

  const auto checked = [](std::vector<std::string_view> pairs) {
    return check::error_of([&] { model::check_spectral(parse(std::move(pairs))); });
  };
  require(checked({}).empty() && checked({"spectral=on"}).empty() && checked({"spectral=on:0.02:0.5"}).empty(), "off and on pass the spectral check");
  require(checked({"spectral=fixed:0.65@0,1.0@2"}).empty(), "fixed with a schedule passes");
  require(checked({"spectral=on", "window-frames=17"}).find("window-frames") != std::string::npos, "spectral + windowed is rejected");
  require(checked({"spectral=on", "dub=clip.mp4"}).find("dub") != std::string::npos, "spectral + dub is rejected");
  require(checked({"spectral=on", "extend=clip.mp4"}).find("extend") != std::string::npos, "spectral + extend is rejected");
  require(checked({"spectral=on", "guidance=zero-star", "cfg=3"}).find("guidance") != std::string::npos, "spectral + guidance stages is rejected");
  require(checked({"spectral=on", "slg=7,8,9"}).find("--slg") != std::string::npos, "spectral + slg is rejected");
  require(checked({"spectral=on", "remake=on"}).find("remake") != std::string::npos, "spectral + remake is rejected");
  require(checked({"spectral=on", "diff-diffusion=on"}).find("diff-diffusion") != std::string::npos, "spectral + diff-diffusion on is rejected");
  require(checked({"spectral=on", "diff-diffusion=auto"}).empty() && checked({"spectral=on", "diff-diffusion=off"}).empty(),
          "spectral allows diff-diffusion auto and off");
  require(checked({"spectral=on", "canvas=c.png"}).find("canvas") != std::string::npos, "spectral + canvas is rejected");
  require(checked({"spectral=on", "mask=m.png"}).find("mask") != std::string::npos, "spectral + mask is rejected");
  require(checked({"spectral=on", "facefix=on"}).find("facefix") != std::string::npos, "spectral + facefix is rejected");
  require(checked({"spectral=on", "resume-step=1"}).find("resume-step") != std::string::npos, "spectral + resume-step is rejected");
  require(checked({"spectral=on", "stop-after-step=2"}).find("stop-after-step") != std::string::npos, "spectral + stop-after-step is rejected");
  for (const char* sampler : {"res_2s", "euler_ancestral", "er_sde", "dpmpp_2m_sde", "dpmpp_3m_sde"})
    require(checked({"spectral=on", std::string("sampler=") + sampler}).find("single-stage sampler") != std::string::npos,
            std::string("spectral + ") + sampler + " is rejected upfront");
  require(checked({"spectral=on", "controlnet=union.safetensors", "control=depth.mp4"}).find("controlnet") != std::string::npos,
          "spectral + controlnet is rejected");
  require(checked({"spectral=on", "latent-upscaler=up.safetensors"}).find("latent-upscaler") != std::string::npos,
          "spectral + latent-upscaler is rejected");
  require(checked({"spectral=on", "keyframe-until=0.5"}).find("keyframe-until") != std::string::npos, "spectral + keyframe-until > 0 is rejected");
  require(checked({"spectral=on", "denoise=0.6"}).find("denoise") != std::string::npos, "spectral + denoise < 1 is rejected");
  require(checked({"spectral=on", "keyframe-until=0", "denoise=1"}).empty(), "spectral allows keyframe-until=0 and denoise=1");
  require(checked({"spectral=on", "sampler=lcm"}).empty() && checked({"spectral=on", "sampler=euler"}).empty() &&
              checked({"spectral=on", "sampler=res_multistep"}).empty(),
          "spectral allows single-stage samplers");
  require(checked({"window-frames=17", "remake=on", "canvas=c.png"}).empty(), "the spectral conflicts apply only when spectral is on");

  model::Options a, b;
  b.spectral.mode = spec::Mode::online, b.spectral.delta = 0.05f;
  const gpu::Precision w8a8{.weights = linear::Format::int8, .linear = linear::Path::base};
  const std::vector<lora::File> no_loras;
  require(!model::needs_weight_reload(true, a, b, w8a8, w8a8, no_loras, no_loras), "spectral options never reload weights");
}

TEST_NOINLINE void test_spectral_model_spec() {
  const engine::ModelSpec unsupported{.family = "seedvr2", .supports_spectral_trace = false};
  const engine::ModelSpec video_model{.family = "h3", .supports_video = true, .supports_spectral_trace = true};
  const auto validate = [](std::vector<std::string_view> pairs, const engine::ModelSpec& spec) {
    return check::error_of([&] { engine::validate_spectral_trace(engine::parse(pairs), spec); });
  };
  for (const char* pair : {"spectral=on", "spectral=on:0.005:0.5", "spectral=fixed:0.65@0,1.0@2"}) {
    require(validate({pair}, unsupported).find("does not support --spectral") != std::string::npos,
            std::string(pair) + " is rejected on a model without spectral tracing");
    require(validate({pair}, video_model).empty(), std::string(pair) + " is accepted on a model with spectral tracing");
  }
  require(validate({"spectral=on", "spectral=off"}, unsupported).empty(),
          "spectral=on then off leaves no active tracing, so a model without support accepts it");
  require(validate({"spectral=off"}, unsupported).empty() && validate({}, unsupported).empty(),
          "spectral=off and no spectral flag pass on any model");

  const engine::OptionDef* def = engine::find_option("spectral");
  require(def != nullptr && def->http == engine::HttpPolicy::allow, "spectral is a model-agnostic engine option allowed over HTTP");
  const engine::Options parsed = engine::parse(std::vector<std::string_view>{"spectral=on:0.02:0.5"});
  require(parsed.spectral.mode == tela::spectral::Mode::online && parsed.spectral.delta == 0.02f && parsed.spectral.min_scale == 0.5f &&
              parsed.extra.empty(),
          "spectral parses into engine::Options without leaking into opts.extra");
  require(check::error_of([] { engine::parse(std::vector<std::string_view>{"spectral=on:2"}); }).find("spectral") != std::string::npos,
          "an out-of-range engine-level delta names the spectral option");
}
TEST_NOINLINE void test_multi_audio_and_dry_run(const fs::path& scratch, const fs::path& h3_bin,
                                                const fs::path& custom_preset) {
  const fs::path log_models = scratch / "silent_probe_models";
  fs::create_directories(log_models / "diffusion_models");
  fs::create_directories(log_models / "vae");
  fs::create_directories(log_models / "loras");
  fs::create_directories(log_models / "refmods");
  fs::create_directories(log_models / "text_encoders");
  const fs::path ckpt_f = log_models / "diffusion_models" / "minimax-h3-test.safetensors";
  const fs::path vae_f = log_models / "vae" / model::k_vae_fp16_file;
  const fs::path vae_d = log_models / "vae" / model::k_vae_int8_file;
  const fs::path aud_f = log_models / "vae" / "minimax_h3_audio_vae_fp32.safetensors";
  const fs::path lora_f = log_models / "loras" / "test_lora.safetensors";
  const fs::path ref_f = log_models / "refmods" / "test_rm.safetensors";
  const fs::path up_f = log_models / "diffusion_models" / "seedvr2_test.safetensors";
  write_h3_stub(ckpt_f, true);
  {
    const std::uint16_t z = 0x3f80;
    const tela::TensorView tv{tela::Dtype::bf16, {1, 1}, reinterpret_cast<const std::byte*>(&z), sizeof(z)};
    const std::vector<std::pair<std::string, tela::TensorView>> lt = {
        {"blocks.0.attn.qkv_proj.lora_down.weight", tv}};
    tela::write_safetensors(lora_f, lt);
  }
  std::ofstream(vae_f) << "v";
  std::ofstream(vae_d) << "vd";
  std::ofstream(aud_f) << "a";
  std::ofstream(ref_f) << "r";
  std::ofstream(up_f) << "u";
  const tela::parse::ModelRoot lroot{log_models, "test"};
  const std::span<const tela::parse::ModelRoot> lroots(&lroot, 1);

  const auto cap_stderr = [&](auto&& fn) { return check::capture_stderr(scratch / "stderr_probe.log", fn); };
  const auto count_substr = [](std::string_view hay, std::string_view needle) {
    std::size_t n = 0;
    for (std::size_t pos = 0; (pos = hay.find(needle, pos)) != std::string_view::npos; pos += needle.size()) ++n;
    return n;
  };
  const std::string silent_rm = cap_stderr([&] {
    require(tela::parse::resolve_model("minimax-h3-test.safetensors", "diffusion_models", lroots, "checkpoint",
                                     true, false) == ckpt_f,
            "silent resolve_model resolves bare filename");
    require(engine::resolve_upscaler_path("seedvr2_test.safetensors", lroots, false) == up_f,
            "silent resolve_upscaler_path resolves bare filename");
    require(tela::refmod::resolve_path("test_rm", lroots, false) == ref_f,
            "silent refmod::resolve_path resolves bare name");
    model::Options mo{};
    model::resolve_vae_paths(mo, lroots, true, false);
    engine::Options eo{};
    eo.loras.push_back({.path = "test_lora.safetensors", .strength = 1.f});
    engine::resolve_loras(eo, lroots, true, false);
  });
  require(silent_rm.empty(), "emit_log=false must suppress all model resolution logs, got: " + silent_rm);

  const std::string loud_rm = cap_stderr([&] {
    (void)tela::parse::resolve_model("minimax-h3-test.safetensors", "diffusion_models", lroots, "checkpoint",
                                   true, true);
  });
  require(count_substr(loud_rm, "model checkpoint=") == 1,
          "emit_log=true must emit checkpoint log exactly once, got: " + loud_rm);

  const engine::Family* h3_fam = nullptr;
  for (const engine::Family& f : engine::families()) {
    if (std::string_view(f.name) == "h3") h3_fam = &f;
  }
  require(h3_fam != nullptr && h3_fam->validate != nullptr, "h3 family available");
  const std::string val_ckpt = "checkpoint=" + ckpt_f.string();
  const std::string val_models = "models=" + log_models.string();
  const std::vector<std::string_view> val_pairs = {
      val_ckpt, val_models, "lora=test_lora.safetensors:1.0", "refmod=test_rm"};
  const engine::Options val_opts = engine::parse(val_pairs);
  const std::string val_stderr = cap_stderr([&] { h3_fam->validate(val_opts); });
  require(val_stderr.find("model ") == std::string::npos && val_stderr.find("anyflow2") == std::string::npos,
          "h3 validate_options must emit zero model/anyflow2 logs, got: " + val_stderr);

  const CliResult dry_auto = run_h3(
      h3_bin, {"render", "--prompt", "hi", "--models", log_models.string(), "--dry-run"});
  require(dry_auto.code == 0, "--dry-run auto preset succeeded: " + dry_auto.output);
  require(dry_auto.output.find("model ") == std::string::npos,
          "--dry-run must not leak model logs to stderr/stdout: " + dry_auto.output);
  const auto dry_auto_j = nlohmann::json::parse(dry_auto.output);
  require(dry_auto_j.contains("preset") && dry_auto_j.contains("preset_auto") &&
              dry_auto_j["preset"].is_string() && dry_auto_j["preset_auto"].is_boolean(),
          "--dry-run JSON exposes preset and preset_auto");
  if (!engine::find_default_preset(h3_bin.parent_path()).empty()) {
    require(!dry_auto_j["preset"].get<std::string>().empty() && dry_auto_j["preset_auto"].get<bool>(),
            "--dry-run auto-loads default.txt when installed");
  }

  const CliResult dry_explicit = run_h3(
      h3_bin,
      {"render", "--prompt", "hi", "--preset", custom_preset.string(), "--models", log_models.string(),
       "--dry-run"});
  require(dry_explicit.code == 0, "--dry-run explicit preset succeeded: " + dry_explicit.output);
  const auto dry_exp_j = nlohmann::json::parse(dry_explicit.output);
  require(dry_exp_j["preset"].get<std::string>().find("custom_preset.txt") != std::string::npos &&
              !dry_exp_j["preset_auto"].get<bool>(),
          "--dry-run explicit --preset reports path with preset_auto=false");

  const CliResult dry_ckpt = run_h3(
      h3_bin,
      {"render", "--prompt", "hi", "--checkpoint", ckpt_f.string(), "--models", log_models.string(),
       "--dry-run"});
  require(dry_ckpt.code == 0, "--dry-run explicit checkpoint succeeded: " + dry_ckpt.output);
  const auto dry_ckpt_j = nlohmann::json::parse(dry_ckpt.output);
  require(dry_ckpt_j["preset"].get<std::string>().empty() && !dry_ckpt_j["preset_auto"].get<bool>(),
          "--dry-run explicit --checkpoint clears preset and preset_auto");
}

TEST_NOINLINE void test_quant_parsing() {
  require(!parse({"quant=vae-video-enc=fp16"}).is_vae_encode_int8 &&
              !parse({"quant=VAE-VIDEO-ENC=FP16"}).is_vae_encode_int8 &&
              parse({"quant=vae-video-enc=fp16", "quant=vae-video-enc=int8"}).is_vae_encode_int8,
          "quant=vae-video-enc toggles is_vae_encode_int8");
  const model::Options q = parse({"quant=dit=bf16", "quant=attn-dense=fp8", "quant=attn-sparse=int8",
                                   "quant=vae-video-enc=fp16", "quant=vae-video-dec=int8", "quant=text=int8"});
  require(q.overrides.weights == linear::Format::bf16 && q.overrides.dense == attn::Path::mma_fp8 &&
              q.overrides.sparse == attn::Path::mma_int8 && !q.is_vae_encode_int8 &&
              q.vae_decode_precision == tela::vae::DecodePrecision::int8 &&
              q.video_vae_decode == model::k_vae_int8_file,
          "repeatable quant=<part>=<type> sets all targets");
  const model::Options qa = parse({"quant=attn=fp8"});
  require(qa.overrides.dense == attn::Path::mma_fp8 && qa.overrides.sparse == attn::Path::mma_fp8,
          "quant=attn=fp8 sets both dense and sparse");
  const model::Options qaf4 = parse({"quant=attn=fp4"});
  require(qaf4.overrides.dense == attn::Path::mma_fp4 && qaf4.overrides.sparse == attn::Path::mma_fp4,
          "quant=attn=fp4 sets both dense and sparse");
  require(parse({"quant=attn-dense=fp4"}).overrides.dense == attn::Path::mma_fp4 &&
              parse({"quant=attn-sparse=fp4"}).overrides.sparse == attn::Path::mma_fp4,
          "quant=attn-dense=fp4 and quant=attn-sparse=fp4 parse cleanly");
  const model::Options qai = parse({"quant=attn=int8"});
  require(qai.overrides.dense == attn::Path::mma_int8 && qai.overrides.sparse == attn::Path::mma_int8,
          "quant=attn=int8 sets both dense and sparse");
  require(parse({"quant=attn-sparse=fp8", "quant=vae-video-dec=int4"}).overrides.sparse == attn::Path::mma_fp8 &&
              parse({"quant=vae-video-dec=int4"}).vae_decode_precision == tela::vae::DecodePrecision::int4 &&
              parse({"quant=vae-video-dec=int8:bf16"}).vae_decode_precision == tela::vae::DecodePrecision::int8_bf16 &&
              parse({"quant=VAE-VIDEO-DEC=INT8:BF16"}).vae_decode_precision == tela::vae::DecodePrecision::int8_bf16 &&
              parse({"quant=vae-video-dec=int8"}).vae_decode_precision == tela::vae::DecodePrecision::int8,
          "quant=attn-sparse=fp8 and quant=vae-video-dec=int8|int8:bf16|int4 parse cleanly");
  const model::Options q2 = parse({"quant=DIT=INT8", "quant=ATTN-DENSE=INT8", "quant=VAE-VIDEO-DEC=INT8"}, q);
  require(q2.overrides.weights == linear::Format::int8 && q2.overrides.dense == attn::Path::mma_int8 &&
              q2.video_vae_decode == model::k_vae_int8_file && !q2.is_vae_encode_int8,
          "incremental quant updates (tela_set path) and case-insensitivity");
  require(parse({"quant=attn-dense=f16"}).overrides.dense == attn::Path::mma_int8_f16, "quant=attn-dense=f16");
  require(parse({"quant=dit=w4a4"}).overrides.weights == linear::Format::int4 &&
              parse({"quant=DIT=W4A4"}).overrides.weights == linear::Format::int4 &&
              parse({"quant=dit=w4a8"}).overrides.weights == linear::Format::int4 &&
              parse({"quant=dit=w4a8"}).overrides.linear == linear::Path::w4a8 &&
              parse({"quant=dit=w4a8", "quant=dit=w4a4"}).overrides.linear == linear::Path::base,
          "quant=dit=w4a4 and quant=dit=w4a8 parse cleanly");
  require(parse({"quant=dit=asym_w4a8:int8"}).overrides.asym == linear::AsymMode::int8 &&
              parse({"quant=dit=asym_w4a8"}).overrides.asym == linear::AsymMode::int8 &&
              parse({"quant=dit=asym_w4a8:chunk"}).overrides.asym == linear::AsymMode::chunk &&
              parse({"quant=dit=asym_w4a8:fused"}).overrides.asym == linear::AsymMode::fused &&
              parse({"quant=dit=cb4"}).overrides.asym == linear::AsymMode::fused &&
              parse({"quant=dit=cb4-chunk"}).overrides.asym == linear::AsymMode::chunk &&
              parse({"quant=dit=cb4"}).overrides.weights == linear::Format::int8 &&
              parse({"quant=dit=asym_w4a8:fused", "quant=dit=int8"}).overrides.asym == linear::AsymMode::int8 &&
              parse({"quant=dit=asym_w4a8:chunk", "quant=dit=int8"}).has_explicit_asym,
          "asym_w4a8 and cb4 quant modes parse, and dit=int8 resets the mode");
  expect_rejected("quant=dit=asym_w4a8:nope", "quant");
  {
    const std::string previous = tela::os::env_var("TELA_ASYM_W4A8");
    tela::os::set_env("TELA_ASYM_W4A8", "chunk");
    const engine::Options from_env = engine::parse(std::span<const std::string_view>{});
    const engine::Options explicit_int8 = engine::parse(std::vector<std::string_view>{"quant=dit=int8"});
    const model::Options replayed = model::parse(from_env, false);
    if (previous.empty()) tela::os::unset_env("TELA_ASYM_W4A8");
    else tela::os::set_env("TELA_ASYM_W4A8", previous.c_str());
    require(from_env.overrides.asym == linear::AsymMode::chunk && replayed.overrides.asym == linear::AsymMode::chunk,
            "TELA_ASYM_W4A8 selects the mode when no dit quant flag is set");
    require(explicit_int8.overrides.asym == linear::AsymMode::int8 && explicit_int8.has_explicit_asym,
            "explicit dit=int8 ignores TELA_ASYM_W4A8");
  }
  for (const char* bad_quant : {"quant=", "quant=on", "quant=dit=", "quant==int8", "quant=dit=int8=extra",
                                "quant=foo=int8", "quant=dit=int4", "quant=dit=fp4", "quant=dit=fp4a8", "quant=dit=nvfp4-a8",
                                "quant=dense=fp8", "quant=sparse=fp8", "quant=vae-enc=fp16", "quant=vae-dec=int8",
                                "quant=audio=fp32", "quant=attn=f16", "quant=vae-video-enc=fp4", "quant=vae-video-dec=fp4",
                                "quant=vae-video-dec=fp8", "quant=dit=fp8", "quant=attn-dense=bf16",
                                "quant=attn-sparse=f16", "quant=text=fp16"}) {
    expect_rejected(bad_quant, "quant");
  }
  require(preset_error("quant=vae-video-enc=fp16\nquant=attn-dense=int8\n").empty(), "quant works in preset files");
}

}

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "-version") {
    std::puts("ffmpeg version stub");
    return 0;
  }
  return check::run("engine_options", [argc, argv] {
    capability_tests::run();
    test_spectral_trace();
    test_spectral_model_spec();
    const fs::path preset = fs::path(__FILE__).parent_path() / "../../presets/default.txt";
    const model::Options base{}, loaded = parse({"preset=" + preset.string()});
    require(loaded.checkpoint == "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors", "preset checkpoint");
    require(loaded.loras.size() == 1 && loaded.loras[0].path == "pika_h3_flex_ref2va_v1_bf16.safetensors" && loaded.loras[0].strength == 1.f,
            "preset loras, in order");
    require((loaded.pack.knots == std::vector<float>{1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f}), "preset knots");
    require(loaded.attention.variant == plan::Variant::spark, "preset turns Spark on");
    const plan::Settings plan_defaults;
    require(loaded.models == base.models && loaded.device == 0 && loaded.loras[0].apply == lora::Apply::fold &&
                !loaded.overrides.weights && !loaded.overrides.linear &&
                !loaded.overrides.dense && !loaded.overrides.sparse && !loaded.overrides.residency,
            "preset leaves models, device and the overrides alone");
    require(loaded.pack.sampler == base.pack.sampler && loaded.pack.shift_video == base.pack.shift_video &&
                loaded.pack.shift_audio == base.pack.shift_audio && loaded.pack.megapixels == base.pack.megapixels &&
                loaded.pack.guide_megapixels == base.pack.guide_megapixels && !loaded.pack.sheet_megapixels &&
                loaded.attention.warmup == plan_defaults.warmup && loaded.attention.min_rows == plan_defaults.min_rows &&
                loaded.attention.topk == plan_defaults.topk && loaded.attention.tau == plan_defaults.tau &&
                loaded.attention.reuse_blocks == plan_defaults.reuse_blocks,
            "preset leaves the pack and plan settings at their defaults");
    require(base.attention.variant == plan::Variant::dense, "without the preset attention is dense");
    require(base.pack.guide_megapixels == 0.23 && !base.pack.sheet_megapixels, "default guide and sheet megapixels");
    require(base.text_encoder == "qwen3vl_32b_minimax_h3_int8_convrot.safetensors" &&
                base.video_vae == "minimax_h3_video_vae_fp16.safetensors" &&
                base.video_vae_decode == "minimax_h3_video_vae_int8_convrot.safetensors" &&
                base.audio_vae == "minimax_h3_audio_vae_fp32.safetensors" && base.tokenizer.empty() && base.is_cache,
            "default codec filenames and cache=on");
    const model::Options codecs = parse({"text-encoder=te.safetensors", "video-vae=enc.safetensors",
                                          "video-vae-decode=dec.safetensors", "audio-vae=aud.safetensors",
                                          "tokenizer=/tmp/tok", "encode-cache=off"});
    require(codecs.text_encoder == "te.safetensors" && codecs.video_vae == "enc.safetensors" &&
                codecs.video_vae_decode == "dec.safetensors" && codecs.audio_vae == "aud.safetensors" &&
                codecs.tokenizer == "/tmp/tok" && !codecs.is_cache,
            "codec path overrides and encode-cache=off");
    expect_rejected("text-encoder=", "text-encoder");
    expect_rejected("video-vae=", "video-vae");
    expect_rejected("video-vae-decode=", "video-vae-decode");
    expect_rejected("audio-vae=", "audio-vae");
    expect_rejected("tokenizer=", "tokenizer");
    expect_rejected("cache=off", "cache");
    require(!parse({"encode_cache=off"}).is_cache && !parse({"encode-cache=0"}).is_cache &&
                parse({"encode_cache=off", "encode-cache=on"}).is_cache &&
                parse({"encode_cache=off", "encode_cache=1"}).is_cache &&
                parse({"encode_cache=off", "encode_cache"}).is_cache,
            "encode-cache toggles on and off (accepts underscore key normalization)");
    expect_rejected("encode-cache=maybe", "encode-cache");
    require(base.is_vae_encode_int8 && loaded.is_vae_encode_int8 && engine::CodecPaths{}.is_vae_encode_int8,
            "vae-video-enc defaults to int8");
    require(base.vae_decode_precision == tela::vae::DecodePrecision::int8 &&
                loaded.vae_decode_precision == tela::vae::DecodePrecision::int8 &&
                engine::CodecPaths{}.vae_decode_precision == tela::vae::DecodePrecision::int8,
            "vae-video-dec defaults to seam-free int8");
    expect_rejected("quant=vae-video-dec=int8:tile", "vae-video-dec");
    expect_rejected("quant=vae-video-dec=int4:tile", "vae-video-dec");
    expect_rejected("quant=vae-video-dec=bf16", "vae-video-dec");

    test_quant_parsing();
    {
      check::ScratchDir scratch("engine_options_quant_preset");
      const fs::path qfile = scratch.dir / "engine_options_quant_preset.txt";
      {
        std::ofstream out(qfile);
        out << "quant=vae-video-enc=fp16\nquant=attn-dense=int8\nquant=vae-video-dec=int8\n";
      }
      const model::Options qp = parse({"preset=" + qfile.string()});
      require(!qp.is_vae_encode_int8 && qp.overrides.dense == attn::Path::mma_int8 &&
                  qp.vae_decode_precision == tela::vae::DecodePrecision::int8 &&
                  qp.video_vae_decode == model::k_vae_int8_file,
              "quant lines in preset file apply cleanly");
    }
    test_vae_fp16_decode_options();
    test_low_step_no_lora_warning();
    require(parse({"step_cache=off"}).attention.step_cache == plan::StepCache::off &&
                parse({"step_cache=off"}).attention.reuse_blocks == 0,
            "step_cache=off");
    require(parse({"step-cache=reuse"}).attention.step_cache == plan::StepCache::reuse &&
                parse({"step-cache=reuse"}).attention.reuse_blocks == 30,
            "step-cache=reuse defaults reuse_blocks to 30");
    require(parse({"reuse-blocks=20", "step-cache=reuse"}).attention.reuse_blocks == 20,
            "step-cache=reuse keeps explicit reuse_blocks");
    require(parse({"step-cache=reuse", "step-cache=off"}).attention.reuse_blocks == 0,
            "step-cache=off resets reuse_blocks to 0");
    require(base.text_precision == tela::text_encoder::WeightPrecision::int8 &&
                !base.has_explicit_text_precision &&
                parse({"quant=text=int4"}).text_precision == tela::text_encoder::WeightPrecision::w4a8 &&
                parse({"quant=text=int4"}).text_encoder == model::k_text_w4a8_file &&
                parse({"quant=text=w4a8"}).text_precision == tela::text_encoder::WeightPrecision::w4a8 &&
                parse({"quant=text=w4a8"}).text_encoder == model::k_text_w4a8_file &&
                parse({"quant=text=w4a16"}).text_precision == tela::text_encoder::WeightPrecision::int4 &&
                parse({"quant=text=w4a16"}).text_encoder == model::k_text_int8_file &&
                parse({"quant=text=nvfp4"}).text_precision == tela::text_encoder::WeightPrecision::nvfp4 &&
                parse({"quant=text=nvfp4"}).text_encoder == model::k_text_nvfp4_file &&
                parse({"quant=text=nvfp4a8"}).text_precision == tela::text_encoder::WeightPrecision::nvfp4a8 &&
                parse({"quant=text=nvfp4a8"}).text_encoder == model::k_text_nvfp4_file &&
                parse({"quant=text=bf16"}).text_precision == tela::text_encoder::WeightPrecision::bf16 &&
                parse({"quant=text=bf16"}).text_encoder == model::k_text_bf16_file &&
                !parse({"quant=text=nvfp4", "quant=text=auto"}).has_explicit_text_precision &&
                parse({"text-encoder=custom.safetensors", "quant=text=int4"}).text_encoder == "custom.safetensors" &&
                parse({"text-encoder=custom.safetensors", "quant=text=w4a8"}).text_encoder == "custom.safetensors" &&
                parse({"text-encoder=custom.safetensors", "quant=text=w4a16"}).text_encoder == "custom.safetensors" &&
                parse({"text-encoder=custom.safetensors", "quant=text=nvfp4"}).text_encoder == "custom.safetensors" &&
                parse({"quant=text=int4", "quant=text=int8"}).text_precision == tela::text_encoder::WeightPrecision::int8 &&
                parse({"quant=text=w4a16", "quant=text=int8"}).text_precision == tela::text_encoder::WeightPrecision::int8,
            "quant=text=auto|int8|int4|w4a8|w4a16|nvfp4|nvfp4a8|bf16 toggles text precision and default checkpoint");
    test_text_int4_ux();
    test_ref_tokens_window_audio(base);

    {
      const cli::ParsedRef match_ref = cli::parse_ref_spec("face.png:match");
      require(match_ref.kind == cli::RefKind::image && match_ref.mp == 0.0 && match_ref.short_edge == 0,
              "parse_ref_spec maps face.png:match to the default generation area");
      const cli::ParsedRef max_ref = cli::parse_ref_spec("face.png:max");
      require(max_ref.kind == cli::RefKind::image && max_ref.mp == 0.0 && max_ref.short_edge == cli::k_ref_max_short_edge,
              "parse_ref_spec maps face.png:max to the 2048 short-edge cap");
      const cli::ParsedRef max_win = cli::parse_ref_spec("face.png:max:w1-2");
      require(max_win.short_edge == cli::k_ref_max_short_edge && max_win.window_mask != 0,
              "parse_ref_spec combines :max with a window scope");
      const cli::ParsedRef win_max = cli::parse_ref_spec("face.png:w1-2:max");
      const cli::ParsedRef win_match = cli::parse_ref_spec("face.png:w0,2:match");
      require(win_max.path == max_win.path && win_max.short_edge == max_win.short_edge &&
                  win_max.window_mask == max_win.window_mask && win_match.short_edge == 0 && win_match.window_mask == 5ull,
              "parse_ref_spec reads the size suffix on either side of :w");
      const cli::ParsedRef area_ref = cli::parse_ref_spec("face.png:0.92mp");
      require(area_ref.mp == 0.92 && area_ref.short_edge == 0, "parse_ref_spec leaves an explicit area suffix alone");
      const cli::ParsedRef drive_ref = cli::parse_ref_spec(R"(C:\refs\face.png:max)");
      require(drive_ref.short_edge == cli::k_ref_max_short_edge && drive_ref.path == R"(C:\refs\face.png)",
              "parse_ref_spec reads :max after a Windows drive path");
      const cli::RefBundle bundle = cli::parse_refs({"face.png:w0:max", "tail.mp4:0.23mp:w0"});
      require(bundle.sheets.size() == 1 && bundle.sheets[0].short_edge == cli::k_ref_max_short_edge &&
                  bundle.sheets[0].window_mask == 1ull && bundle.guides.size() == 1,
              "parse_refs keeps :max on the image sheet only");

      const cli::ParsedRef prompt_ref = cli::parse_ref_spec("mood.png:1mp:prompt");
      const cli::ParsedRef prompt_first = cli::parse_ref_spec("mood.png:prompt:1mp");
      const cli::ParsedRef prompt_max = cli::parse_ref_spec("mood.png:prompt:max");
      require(prompt_ref.prompt_only && prompt_ref.mp == 1.0 && prompt_first.prompt_only && prompt_first.mp == 1.0 &&
                  prompt_max.prompt_only && prompt_max.short_edge == cli::k_ref_max_short_edge &&
                  prompt_ref.path == "mood.png",
              ":prompt parses in any suffix order alongside :size or :max");
      const cli::ParsedRef prompt_clip = cli::parse_ref_spec("clip.mp4:0.23mp:prompt:w1");
      require(prompt_clip.prompt_only && prompt_clip.window_mask == 2ull && prompt_clip.mp == 0.23,
              ":prompt composes with a video size and window scope");
      const cli::RefBundle prompt_bundle = cli::parse_refs({"a.png", "b.png:prompt", "c.mp4:prompt"});
      require(prompt_bundle.sheets.size() == 2 && !prompt_bundle.sheets[0].prompt_only &&
                  prompt_bundle.sheets[1].prompt_only && prompt_bundle.guides.size() == 1 &&
                  prompt_bundle.guides[0].prompt_only && prompt_bundle.has_prompt_refs() &&
                  cli::prompt_refs_value(prompt_bundle) == "s1,g0" &&
                  cli::prompt_refs_value(bundle) == "none",
              "parse_refs preserves per-ref prompt_only state and formats prompt-refs indices");
      engine::Picture pic;
      pic.width = 4096, pic.height = 2304;
      const std::vector<tela_picture> views = cli::make_sheet_views({pic}, bundle.sheets);
      require(views.size() == 1 &&
                  std::abs(views[0].megapixels - 4096.0 * 2048.0 / 2304.0 * 2048.0 / (1024.0 * 1024.0)) < 1e-9,
              "make_sheet_views folds a :max short edge into the picture megapixels");
      const std::vector<tela_picture> matched = cli::make_sheet_views({pic}, {cli::SheetRef{}});
      require(matched.size() == 1 && matched[0].megapixels == 0.0,
              "make_sheet_views leaves a plain image ref at the generation area");
      const cli::ParsedRef colon_name = cli::parse_ref_spec("2026-01-01_12:30.png:prompt");
      require(colon_name.prompt_only && colon_name.path == "2026-01-01_12:30.png",
              "parse_ref_spec keeps colons before the extension while peeling :prompt");
      for (const char* bad_ref : {"face.png:max:max", "face.png:match:match", "face.png:max:match",
                                  "face.png:match:0.92mp", "clip.mp4:max", "clip.mp4:match", "voice.wav:max",
                                  "voice.wav:match", "voice.wav:prompt", "face.png:prompt:prompt",
                                  "face.png:text-only", "face.png:vlm", R"(C:\refs\face.png:text-only)"}) {
        bool threw = false;
        try {
          (void)cli::parse_ref_spec(bad_ref);
        } catch (const std::exception&) {
          threw = true;
        }
        require(threw, std::string("parse_ref_spec rejects ") + bad_ref);
      }

      {
        const std::vector<std::uint8_t> rgb(std::size_t(22) * 64 * 64 * 3, 21);
        const std::vector<float> clip_pcm(48000 * 2, 0.1f);
        const std::vector<float> voice_pcm(48000 * 2, 0.3f);
        const std::vector<tela_video> guides = {
            {rgb.data(), 22, 64, 64, 24.f, 0.0, clip_pcm.data(), 48000, 48000, 2, 0}};
        const std::vector<tela_audio_ref> voices = {{voice_pcm.data(), 48000, 48000, 2}};
        engine::inpaint::CanvasMedia no_canvas;
        std::vector<float> no_buf;

        tela_inputs alias_in = cli::build_inputs(guides, {}, {}, "p", 128, 128, 22, 1);
        require(alias_in.audio == clip_pcm.data() && engine::input_audios(alias_in).empty(),
                "input_audios ignores single-guide scalar audio alias from cli::build_inputs");
        engine::PackSettings p_auto;
        p_auto.knots = {1.f, 0.8f, 0.f};
        p_auto.prompt_refs.guides = {0};
        engine::resolve_render_audio(alias_in, p_auto, false, no_buf, no_canvas, 0);
        require(p_auto.audio_mode == engine::AudioMode::generate,
                "cli::build_inputs single :prompt guide with audio auto-switches default forced to generate");
        tela_inputs alias_explicit = cli::build_inputs(guides, {}, {}, "p", 128, 128, 22, 1);
        engine::PackSettings p_exp;
        p_exp.knots = {1.f, 0.8f, 0.f};
        p_exp.prompt_refs.guides = {0};
        require(check::error_of([&] { engine::resolve_render_audio(alias_explicit, p_exp, true, no_buf, no_canvas, 0); })
                        .find(":prompt") != std::string::npos,
                "cli::build_inputs single :prompt guide with explicit --audio forced fails fast");

        tela_inputs forced_voice = cli::build_inputs(guides, {}, voices, "p", 128, 128, 22, 1);
        engine::PackSettings p_voice_forced;
        p_voice_forced.knots = {1.f, 0.8f, 0.f};
        p_voice_forced.prompt_refs.guides = {0};
        engine::resolve_render_audio(forced_voice, p_voice_forced, false, no_buf, no_canvas, 0);
        const engine::Geometry g_vf = engine::geometry(forced_voice, p_voice_forced);
        require(p_voice_forced.audio_mode == engine::AudioMode::forced && g_vf.standalone_audios.size() == 1 &&
                    g_vf.forced_audio().reference_t > 0 &&
                    engine::forced_audio_source(forced_voice, g_vf.audio_mode, g_vf.is_guide0_prompt_only()).pcm ==
                        voice_pcm.data(),
                "cli::build_inputs :prompt guide + standalone voice keeps forced standalone audio");

        tela_inputs gen_voice = cli::build_inputs(guides, {}, voices, "p", 128, 128, 22, 1);
        engine::PackSettings p_voice_gen;
        p_voice_gen.knots = {1.f, 0.8f, 0.f};
        p_voice_gen.audio_mode = engine::AudioMode::generate;
        p_voice_gen.prompt_refs.guides = {0};
        engine::resolve_render_audio(gen_voice, p_voice_gen, true, no_buf, no_canvas, 0);
        const engine::Geometry g_vg = engine::geometry(gen_voice, p_voice_gen);
        require(g_vg.standalone_audios.size() == 1 && g_vg.has_any_vae_audio() &&
                    engine::standalone_audios(gen_voice, g_vg.audio_mode, g_vg.is_guide0_prompt_only())[0].pcm ==
                        voice_pcm.data(),
                "cli::build_inputs :prompt guide + --ref voice.wav preserves standalone voice under generate");
      }
    }

    const model::Options two = parse({"lora=a", "lora=b:0.5:branch"});
    require(two.loras.size() == 2 && two.loras[0].path == "a" && two.loras[0].strength == 1.f && two.loras[0].apply == lora::Apply::fold &&
                two.loras[1].path == "b" && two.loras[1].strength == 0.5f && two.loras[1].apply == lora::Apply::branch,
            "lora=a lora=b:0.5:branch gives two entries in order");
    require(parse({"lora=c:2"}, two).loras.size() == 1, "a second call with one lora line leaves one");
    require(parse({"device=1"}, two).loras.size() == 2, "a call with no lora line keeps the list");
    require(parse({"preset=" + preset.string(), "lora=c"}).loras.size() == 2, "lora lines after a preset add to its list");
    {
      const model::Options win1 = parse({R"(lora=E:\path\file.safetensors)"});
      require(win1.loras.size() == 1 && win1.loras[0].path == R"(E:\path\file.safetensors)" &&
                  win1.loras[0].strength == 1.f && win1.loras[0].apply == lora::Apply::fold,
              "Windows drive-letter lora path without strength");
      const model::Options win2 = parse({R"(lora=E:\path\file.safetensors:0.8)"});
      require(win2.loras.size() == 1 && win2.loras[0].path == R"(E:\path\file.safetensors)" &&
                  win2.loras[0].strength == 0.8f && win2.loras[0].apply == lora::Apply::fold,
              "Windows drive-letter lora path with strength");
      const model::Options win3 = parse({R"(lora=E:\path\file.safetensors:0.8:branch)"});
      require(win3.loras.size() == 1 && win3.loras[0].path == R"(E:\path\file.safetensors)" &&
                  win3.loras[0].strength == 0.8f && win3.loras[0].apply == lora::Apply::branch,
              "Windows drive-letter lora path with strength and branch");
      const model::Options win4 = parse({"lora=E:/path/file.safetensors:0.5:ref"});
      require(win4.loras.empty() && win4.codec_opsd.lora == "E:/path/file.safetensors" &&
                  win4.codec_opsd.lora_strength == 0.5f,
              "Windows drive-letter forward-slash lora path with ref mode");
      const model::Options win5 = parse({R"(lora=E:\path\file.safetensors::branch)"});
      require(win5.loras.size() == 1 && win5.loras[0].path == R"(E:\path\file.safetensors)" &&
                  win5.loras[0].strength == 1.f && win5.loras[0].apply == lora::Apply::branch,
              "Windows drive-letter lora path with empty strength and branch");
      const model::Options win6 = parse({"lora=dir:1/file.safetensors:0.7:branch"});
      require(win6.loras.size() == 1 && win6.loras[0].path == "dir:1/file.safetensors" &&
                  win6.loras[0].strength == 0.7f && win6.loras[0].apply == lora::Apply::branch,
              "directory colon lora path with strength and branch");
      for (const char* bad_lora : {R"(lora=E:\)", R"(lora=E:\path\file.safetensors:bad)",
                                   R"(lora=E:\path\file.safetensors:1.0:fold:extra)"})
        expect_rejected(bad_lora, "lora");

      const model::Options def_vvae = parse({});
      require(!def_vvae.has_explicit_video_vae, "default options leave has_explicit_video_vae false");
      const model::Options exp_vvae = parse({"video-vae=custom_vae.safetensors"});
      require(exp_vvae.has_explicit_video_vae && exp_vvae.video_vae == "custom_vae.safetensors",
              "explicit video-vae sets has_explicit_video_vae");
    }

    const model::Options set = parse({"checkpoint=m.safetensors", "models=/m", "device=1", "quant=dit=bf16",
                                       "quant=attn-dense=fp8", "quant=attn-sparse=int8", "residency=park", "sampler=lcm",
                                       "knots=1,0.5,0", "shift=10/2", "megapixels=0.5", "guide-megapixels=0.4",
                                       "sheet-megapixels=0.75", "spark", "spark-topk=0.1", "spark-tau=2",
                                       "spark-warmup=0.5", "spark-min-rows=100", "reuse-blocks=30"});
    require(set.checkpoint == "m.safetensors" && set.models == "/m" && set.device == 1, "checkpoint, models, device");
    require(set.overrides.weights == linear::Format::bf16 && set.overrides.linear == linear::Path::base &&
                set.overrides.dense == attn::Path::mma_fp8 &&
                set.overrides.sparse == attn::Path::mma_int8 && set.overrides.residency == gpu::Residency::park,
            "quant overrides and residency land in their fields");
    require((set.pack.knots == std::vector<float>{1.f, 0.5f, 0.f}) && set.pack.shift_video == 10.f && set.pack.shift_audio == 2.f &&
                set.pack.megapixels == 0.5 && set.pack.guide_megapixels == 0.4 && set.pack.sheet_megapixels == 0.75,
            "knots, shift, megapixels, guide-megapixels, sheet-megapixels");
    require(set.attention.variant == plan::Variant::spark && set.attention.topk == 0.1f && set.attention.tau == 2.f &&
                set.attention.warmup == 0.5f && set.attention.min_rows == 100 && set.attention.reuse_blocks == 30,
            "reuse-blocks=30 and the spark keys land in plan::Settings");
    const model::Options dashed = parse({"guide-megapixels=0.23", "sheet-megapixels=0.92"});
    require(dashed.pack.guide_megapixels == 0.23 && dashed.pack.sheet_megapixels == 0.92, "dashed ref megapixels keys");

    expect_rejected("foo=1", "foo");
    expect_rejected("topk=0", "topk");
    expect_rejected("spark-topk=0", "spark-topk");
    expect_rejected("lora=x:abc", "lora");
    expect_rejected("knots=1,2", "knots");
    for (const char* pair : {"lora=", "lora=x:1:merge", "lora=x:1:fold:1", "lora=x:inf", "device=-1", "device=x",
                             "weights=bf16", "linear=base", "dense=mma_fp8", "sparse=mma_int8", "vae-encode-int8=off",
                             "w4a4-weights=cal.safetensors", "codec-opsd=on", "codec-opsd-lora=x", "codec-opsd-vlm=off",
                             "codec-opsd-strength=1", "cfg-scale=2.0", "hessians-dir=/tmp", "cache=off", "format=w4a4",
                             "format=fp4", "residency=drop", "sampler=ddim", "shift=12", "shift=12/0", "shift=a/3",
                             "megapixels=0", "megapixels=nan", "guide-megapixels=0", "guide-megapixels=-0.5",
                             "guide-megapixels=nan", "guide-megapixels=inf", "guide-megapixels=abc", "guide-megapixels=",
                             "sheet-megapixels=0", "sheet-megapixels=-1", "sheet-megapixels=nan", "sheet-megapixels=inf",
                             "sheet-megapixels=abc", "sheet-megapixels=", "checkpoint=", "models=", "preset="}) {
      const std::string key(pair, std::string_view(pair).find('='));
      expect_rejected(pair, key.c_str());
    }
    for (const char* knots : {"knots=0.5", "knots=1,1,0", "knots=1.5,0", "knots=1,-0.5", "knots=1,,0"}) expect_rejected(knots, "knots");
    require(check::error_of([&] { parse({"foo=1"}); }).find("unknown") != std::string::npos, "an unknown key says so");

    expect_rejected("preset=/no/such/preset.txt", "preset");
    const std::string bad = preset_error("# a comment\n\nlora=a\nknots=1,2\n");
    require(bad.find("engine_options_preset.txt:4") != std::string::npos && bad.find("knots") != std::string::npos,
            "a bad preset line is reported with its file, line and key, got \"" + bad + "\"");
    require(preset_error("preset=x\n").find("preset") != std::string::npos, "a preset cannot name a preset");
    require(preset_error("# only a comment\nlora=a\n").empty(), "comments and blank lines parse");

#ifdef _WIN32
    const fs::path h3_bin = tela::os::executable_dir() / "tela.exe";
#else
    const fs::path h3_bin = tela::os::executable_dir() / "tela";
#endif
    require(fs::exists(h3_bin), "missing tela binary at " + h3_bin.string());

    const CliResult help = run_h3(h3_bin, {});
    require(help.code == 1 && help.output.find("--ref <path>[:<size>|:match|:max]") != std::string::npos &&
                help.output.find("--prompt <text|@file>") != std::string::npos &&
                help.output.find("--size <0.92mp|WxH>") != std::string::npos &&
                help.output.find("--frames") != std::string::npos && help.output.find("--seed") != std::string::npos &&
                help.output.find("--quant <part>=<type>") != std::string::npos &&
                help.output.find("-o") != std::string::npos,
            "usage shows clean --ref/--prompt/--size syntax: " + help.output);
    require(help.output.find("--sheet") == std::string::npos && help.output.find("--guide") == std::string::npos &&
                help.output.find("--sheet-megapixels") == std::string::npos && help.output.find("--guide-megapixels") == std::string::npos &&
                help.output.find("--extend") != std::string::npos,
            "usage omits legacy and internal flags and shows --extend: " + help.output);

    expect_cli(h3_bin, {"render", "--ref", "notes.txt", "-o", "out.mp4"}, {"unsupported --ref extension", ".png", ".mp4", ".wav"});
    expect_cli(h3_bin, {"render", "--ref", "noext", "-o", "out.mp4"}, {"unsupported --ref extension"});
    expect_cli(h3_bin, {"render", "--ref", "a.png", "--ref", "b.jpg", "--ref", "g.mp4", "--prompt", "hi", "-o", "out.mp4"},
               {"no such guide g.mp4"});
    expect_cli(h3_bin,
               {"render", "--ref", "face.PNG:0.5mp", "--ref", "outfit.WebP:0.25mp", "--ref", "bg.jpg:512x512", "--ref",
                "guide.mp4", "--prompt", "<Picture 1> <Picture 2> <Picture 3>", "-o", "out.mp4"},
               {"no such guide guide.mp4"});
    expect_cli(h3_bin, {"render", "--ref", "a.png", "--ref", "b.png:0x1000", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--ref", "a.png", "--ref", "b.png:0mp", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--preview-scale"}, {"missing value for --preview-scale"});
    expect_cli(h3_bin, {"render", "--preview-scale=nan"}, {"--preview-scale must be a finite number"});
    for (const char* scale : {"0.49", "4.01"})
      expect_cli(h3_bin, {"render", "--preview-scale", scale}, {"--preview-scale must be in [0.5, 4]"});
    expect_cli(h3_bin, {"render", "--size", "bad", "-o", "out.mp4"}, {"--size"});
    expect_cli(h3_bin, {"render", "--size", "-100x1000", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--size", "0mp", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--size", "-0.5mp", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--size", "0x512", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--ref", "a.png:-5x1000", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--ref", "a.png:0mp", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--ref", "a.mp4:512x512", "-o", "out.mp4"}, {"<float>mp"});
    expect_cli(h3_bin, {"render", "--ref", "a.wav:0.5mp", "-o", "out.mp4"}, {"audio"});
    expect_cli(h3_bin, {"render", "--prompt", "@/no/such/prompt.txt", "-o", "out.mp4"}, {"cannot read"});

    const fs::path scratch = fs::temp_directory_path() / ("engine_options_cli_" + std::to_string(tela::os::process_id()));
    fs::create_directories(scratch);
    const auto cleanup = [&] { fs::remove_all(scratch); };
    try {
      const fs::path prompt_file = scratch / "prompt.txt";
      std::ofstream(prompt_file) << "Prompt from file\n";
      const fs::path sheet_bmp = scratch / "sheet.bmp";
      write_bmp32(sheet_bmp);
      const fs::path vid_a = scratch / "a.mp4";
      const fs::path vid_b = scratch / "b.webm";
      std::ofstream(vid_a) << "stub";
      std::ofstream(vid_b) << "stub";

      expect_cli(h3_bin,
                 {"render", "--ref", "dir:1/char.JPG:0.92MP", "--ref", "dir:2/dance.MOV", "--prompt",
                  "The woman from <Picture 1> dances like <Video 1>", "--size", "736x1312", "-o", "out.mp4"},
                 {"no such guide dir:2/dance.MOV"});
      expect_cli(h3_bin,
                 {"render", "--ref", "a.png:736x1312", "--ref", "b.mkv:0.23mp", "--ref", "c.m4a", "--prompt",
                  "@" + prompt_file.string(), "--size", "0.5mp", "-o", "out.mp4"},
                 {"no such guide b.mkv"});
      expect_cli(h3_bin, {"render", "--ref", "a.png", "--ref", "b.avi", "--prompt", prompt_file.string(), "-o", "out.mp4"},
                 {"no such guide b.avi"});
      expect_cli(h3_bin,
                 {"render", "--sheet", "a.png", "--guide", "b.mp4", "--audio", "c.wav", "--prompt", "hi",
                  "--width", "736", "--height", "1312", "--megapixels", "0.5", "-o", "out.mp4"},
                 {"no such guide b.mp4"});
      const fs::path sheet2_bmp = scratch / "sheet2.bmp";
      const fs::path sheet3_bmp = scratch / "sheet3.bmp";
      write_bmp32(sheet2_bmp);
      write_bmp32(sheet3_bmp);
      const fs::path batch_list = scratch / "batch.txt";
      std::ofstream(batch_list) << vid_a.string() << "\n" << vid_b.string() << "\n";
      expect_cli(h3_bin,
                 {"render", "--guides", batch_list.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "-o", (scratch / "out").string()},
                 {"--guides", "cannot be combined"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string() + ":736x1312", "--ref", sheet2_bmp.string() + ":0.25mp",
                  "--ref", sheet3_bmp.string(), "--ref", vid_a.string() + ":0.23mp", "--ref", vid_b.string() + ":0.5mp",
                  "--prompt", "hi", "--size", "0.5mp", "--encode-cache", "off", "--step-cache", "reuse",
                  "-o", (scratch / "out.mp4").string(), "--unknown-opt", "1"},
                 {"unknown option 'unknown-opt'"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--step-cache", "bogus", "-o", (scratch / "out.mp4").string()},
                 {"step-cache"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--encode-cache", "bogus", "-o", (scratch / "out.mp4").string()},
                 {"encode-cache"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--quant", "vae-video-enc=fp16", "--quant", "attn=fp8", "-o", (scratch / "out.mp4").string(),
                  "--unknown-opt", "1"},
                 {"unknown option 'unknown-opt'"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--quant", "foo=int8", "-o", (scratch / "out.mp4").string()},
                 {"quant", "unknown part"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--quant", "vae-video-enc=fp4", "-o", (scratch / "out.mp4").string()},
                 {"quant", "int8 fp16"});

      {
        const model::Options d{};
        require(d.vram_budget_bytes == 0 && d.window_frames == 0 && d.window_overlap == 0 && !d.is_window_rope_global,
                "Round 8 defaults");
        const model::Options o8 = parse({"vram_budget=8gb", "window_frames=73", "window_overlap=39", "window_rope=global"});
        require(o8.vram_budget_bytes == (std::size_t(8) << 30), "vram_budget=8gb");
        require(o8.window_frames == 73 && o8.window_overlap == 39 && o8.is_window_rope_global, "window options");
        const model::Options omb = parse({"vram-budget=7230mb", "window-frames=0", "window-overlap=auto", "window-rope=local"}, o8);
        require(omb.vram_budget_bytes == (std::size_t(7230) << 20), "vram-budget=7230mb");
        require(omb.window_frames == 0 && omb.window_overlap == 0 && !omb.is_window_rope_global, "window reset to auto/local");
        const model::Options oauto = parse({"vram-budget=auto"}, omb);
        require(oauto.vram_budget_bytes == 0, "vram-budget=auto");
        const model::Options ofrac = parse({"vram-budget=7.5GiB"});
        require(ofrac.vram_budget_bytes == (std::size_t(7680) << 20), "vram-budget=7.5GiB");
        expect_rejected("vram-budget=bogus", "vram-budget");
        expect_rejected("vram-budget=-8gb", "vram-budget");
        expect_rejected("vram-budget=0gb", "vram-budget");
        const model::Options ohr = parse({"ram-budget=16gb", "spill-dir=/tmp/tela-spill-test"});
        require(ohr.ram_budget_bytes == (std::size_t(16) << 30), "ram-budget=16gb");
        require(ohr.spill_dir == fs::path("/tmp/tela-spill-test"), "spill-dir parsed");
        require(parse({"ram-budget=auto"}, ohr).ram_budget_bytes == 0, "ram-budget=auto");
        expect_rejected("ram-budget=bogus", "ram-budget");
        expect_rejected("ram-budget=-8gb", "ram-budget");
        expect_rejected("ram-budget=0gb", "ram-budget");
        expect_rejected("spill-dir=", "spill-dir");
        expect_rejected("window-frames=-1", "window-frames");
        expect_rejected("window-frames=abc", "window-frames");
        expect_rejected("window-overlap=-5", "window-overlap");
        expect_rejected("window-rope=middle", "window-rope");
      }
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--vram-budget", "8gb", "--window-frames", "73", "--window-overlap", "39", "--window-rope", "global",
                  "-o", (scratch / "out.mp4").string(), "--unknown-opt", "1"},
                 {"unknown option 'unknown-opt'"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--ram-budget", "16gb", "--spill-dir", "/tmp/tela-spill-cli",
                  "-o", (scratch / "out.mp4").string(), "--unknown-opt", "1"},
                 {"unknown option 'unknown-opt'"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--vram-budget", "bogus", "-o", (scratch / "out.mp4").string()},
                 {"vram-budget"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--ram-budget", "-8gb", "-o", (scratch / "out.mp4").string()},
                 {"ram-budget"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--window-rope", "bogus", "-o", (scratch / "out.mp4").string()},
                 {"window-rope"});
      {
        require(tela_abi_version() == 5u, "tela_abi_version == 5");
        require(tela_inputs_bytes() == sizeof(tela_inputs), "tela_inputs_bytes");
        require(tela_outputs_bytes() == sizeof(tela_outputs), "tela_outputs_bytes");
        require(tela_picture_bytes() == sizeof(tela_picture), "tela_picture_bytes");
        require(tela_video_bytes() == sizeof(tela_video), "tela_video_bytes");
        require(tela_audio_ref_bytes() == sizeof(tela_audio_ref), "tela_audio_ref_bytes");
        require(tela_output_spec_bytes() == sizeof(tela_output_spec), "tela_output_spec_bytes");
        require(tela_progress_event_bytes() == sizeof(tela_progress_event), "tela_progress_event_bytes");
        require(tela_free_vram(nullptr) == 1, "tela_free_vram(NULL) fails cleanly");

        const model::Options r10 = parse({"cfg=3.5", "prompt-neg=blurry, deformed", "sampler=euler", "dwd-adapter=pi_dwd.safetensors"});
        require(r10.cfg_scale == 3.5f && r10.prompt_neg == "blurry, deformed" &&
                    r10.sampler_name == "euler" && r10.dwd_adapter == "pi_dwd.safetensors",
                "Round 10 cfg/prompt-neg/sampler/dwd-adapter parse");
        require(parse({"sampler=piflow"}).sampler_name == "piflow", "sampler=piflow");
        require(parse({"sampler=LCM"}).sampler_name == "lcm", "sampler=LCM");
        for (const char* name : {"res_2s", "er_sde", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde"}) {
          const model::Options parsed = parse({std::string("sampler=") + name});
          require(parsed.sampler_name == name && parsed.has_explicit_sampler, std::string("sampler=") + name);
        }
        require(parse({"cfg=0", "dwd-adapter=none"}, r10).cfg_scale == 0.f &&
                    parse({"dwd-adapter=none"}, r10).dwd_adapter.empty(),
                "cfg=0 and dwd-adapter=none clear cleanly");
        expect_rejected("cfg=-0.5", "cfg");
        expect_rejected("cfg=nan", "cfg");
        expect_rejected("sampler=bogus", "sampler");

        const fs::path fake_root = scratch / "auto_root";
        fs::create_directories(fake_root / "bin");
        fs::create_directories(fake_root / "presets");
        std::ofstream(fake_root / "presets/default.txt") << "checkpoint=auto.safetensors\n";
        const fs::path found_preset = engine::find_default_preset(fake_root / "bin");
        require(!found_preset.empty() && found_preset.filename() == "default.txt",
                "find_default_preset resolves ../presets/default.txt from exe dir");

        const fs::path fake_models = scratch / "models";
        fs::create_directories(fake_models / "diffusion_models");
        std::ofstream(fake_models / "diffusion_models/unrelated.safetensors") << "x";
        std::ofstream(fake_models / "diffusion_models/minimax-h3-ref2va-bf16.safetensors") << "x";
        require(model::find_default_checkpoint(fake_models, false).filename() == "minimax-h3-ref2va-bf16.safetensors",
                "find_default_checkpoint falls back to other H3 checkpoints");
        std::ofstream(fake_models / "diffusion_models/minimax-h3-ref2va-w4a4.safetensors") << "x";
        require(model::find_default_checkpoint(fake_models, false).filename() == "minimax-h3-ref2va-w4a4.safetensors",
                "find_default_checkpoint prefers int4/w4a4 over other checkpoints");
        std::ofstream(fake_models / "diffusion_models/minimax-h3-ref2va-nvfp4.safetensors") << "x";
        require(model::find_default_checkpoint(fake_models, false).filename() == "minimax-h3-ref2va-w4a4.safetensors",
                "find_default_checkpoint skips NVFP4 outside Blackwell");
        require(model::find_default_checkpoint(fake_models, true).filename() == "minimax-h3-ref2va-nvfp4.safetensors",
                "find_default_checkpoint prefers NVFP4 over int4 on Blackwell");
        std::ofstream(fake_models / "diffusion_models/Minimax-h3_v1.3_int8.safetensors") << "x";
        require(model::find_default_checkpoint(fake_models, false).filename() == "Minimax-h3_v1.3_int8.safetensors",
                "find_default_checkpoint prefers INT8 over w4a4/nvfp4");
        require(model::find_default_checkpoint(fake_models, true).filename() == "Minimax-h3_v1.3_int8.safetensors",
                "find_default_checkpoint prefers INT8 first on Blackwell too");
        const std::string_view os_on[] = {"one-shot=on"};
        const std::string_view os_off[] = {"oneshot=off"};
        require(engine::parse(os_on).is_oneshot, "one-shot=on sets is_oneshot");
        require(!engine::parse(os_off).is_oneshot, "oneshot=off clears is_oneshot");

        cli::RenderSpec dub_spec{};
        cli::apply_spec_field(dub_spec, "dub", "clip.mp4", cli::SpecPolicy::local_fs);
        require(dub_spec.options == std::vector<std::string>{"dub=clip.mp4"},
                "--dub stores clean dub=<video> without synthetic canvas/lock-video/audio options");
        require(cli::dub_source_video(dub_spec.options) == fs::path("clip.mp4"),
                "dub_source_video resolves active --dub path");
        cli::apply_spec_field(dub_spec, "dub", "next.mp4", cli::SpecPolicy::local_fs);
        require(cli::dub_source_video(dub_spec.options) == fs::path("next.mp4"),
                "later --dub overrides earlier --dub");
        cli::apply_spec_field(dub_spec, "dub", "off", cli::SpecPolicy::local_fs);
        require(cli::dub_source_video(dub_spec.options).empty(), "dub=off clears active dub video");
        require(!check::error_of([&] {
                  cli::RenderSpec s{};
                  cli::apply_spec_field(s, "v2a", "clip.mp4", cli::SpecPolicy::local_fs);
                }).empty(),
                "--v2a is removed and rejected as unknown");
        require(!check::error_of([&] {
                  cli::RenderSpec s{};
                  cli::apply_spec_field(s, "lock-video", "on", cli::SpecPolicy::local_fs);
                }).empty(),
                "--lock-video is removed and rejected as unknown");
        require(!check::error_of([&] {
                  cli::RenderSpec s{};
                  cli::apply_spec_field(s, "dub", "/etc/passwd", cli::SpecPolicy::http_upload);
                }).empty(),
                "HTTP upload policy rejects local path for --dub");
        const fs::path dub_real = scratch / "dub_real.mp4";
        std::ofstream(dub_real) << "stub";
        cli::RenderSpec dub_override_spec{};
        cli::apply_spec_field(dub_override_spec, "dub", (scratch / "deleted_old.mp4").string(), cli::SpecPolicy::local_fs);
        cli::apply_spec_field(dub_override_spec, "dub", dub_real.string(), cli::SpecPolicy::local_fs);
        cli::validate_local_media_inputs(dub_override_spec);
        cli::apply_spec_field(dub_override_spec, "dub", "off", cli::SpecPolicy::local_fs);
        cli::validate_local_media_inputs(dub_override_spec);
        const std::vector<std::string> dub_plus_canvas = {"dub=" + dub_real.string(), "canvas=" + dub_real.string()};
        require(check::error_of([&] { cli::preflight_validate_options(dub_plus_canvas); }).find("--dub") !=
                    std::string::npos,
                "preflight rejects --dub combined with --canvas");
        const std::vector<std::string> canvas_plus_dub = {"canvas=" + dub_real.string(), "dub=" + dub_real.string()};
        require(check::error_of([&] { cli::preflight_validate_options(canvas_plus_dub); }).find("--dub") !=
                    std::string::npos,
                "preflight rejects --canvas combined with --dub");

        const std::vector<std::string> dub_plus_ext = {"dub=" + dub_real.string(), "extend=" + dub_real.string()};
        require(check::error_of([&] { cli::preflight_validate_options(dub_plus_ext); }).find("--extend") !=
                    std::string::npos,
                "preflight rejects --dub combined with --extend");

        const std::vector<std::string_view> g_zs = {
            "guidance=zero-star:zero-init,tcfg,norm=0.8:pre", "slg=7,8,9:scale=2.5:range=0.05..0.25:rescale=0.6"};
        const model::Options g_parsed = model::parse(g_zs);
        require(g_parsed.pack.guidance.mode == model::CfgMode::zero_star && g_parsed.pack.guidance.zero_star_init_zero &&
                    g_parsed.pack.guidance.tcfg && std::abs(g_parsed.pack.guidance.cfg_norm_strength - 0.8f) < 1e-6f &&
                    g_parsed.pack.guidance.cfg_norm_pre,
                "composed guidance zero-star:zero-init,tcfg,norm=0.8:pre parses cleanly");
        require(g_parsed.pack.guidance.slg_block_mask == ((1ULL << 7) | (1ULL << 8) | (1ULL << 9)) &&
                    std::abs(g_parsed.pack.guidance.slg_scale - 2.5f) < 1e-6f &&
                    std::abs(g_parsed.pack.guidance.slg_start - 0.05f) < 1e-6f &&
                    std::abs(g_parsed.pack.guidance.slg_end - 0.25f) < 1e-6f &&
                    std::abs(g_parsed.pack.guidance.slg_rescale - 0.6f) < 1e-6f,
                "composed slg spec parses cleanly");

        const model::Options g_reordered = model::parse(std::vector<std::string_view>{
            "guidance=norm=1.0:post,tcfg,apg:0.0:5.0:-0.75", "slg=7..9:rescale=0.2:range=0.1..0.5:scale=1.5"});
        require(g_reordered.pack.guidance.mode == model::CfgMode::apg &&
                    std::abs(g_reordered.pack.guidance.apg_eta - 0.0f) < 1e-6f &&
                    std::abs(g_reordered.pack.guidance.apg_norm_threshold - 5.0f) < 1e-6f &&
                    std::abs(g_reordered.pack.guidance.apg_momentum + 0.75f) < 1e-6f &&
                    g_reordered.pack.guidance.tcfg && std::abs(g_reordered.pack.guidance.cfg_norm_strength - 1.0f) < 1e-6f &&
                    !g_reordered.pack.guidance.cfg_norm_pre,
                "guidance stages parse in any order");
        require(g_reordered.pack.guidance.slg_block_mask == ((1ULL << 7) | (1ULL << 8) | (1ULL << 9)) &&
                    std::abs(g_reordered.pack.guidance.slg_scale - 1.5f) < 1e-6f &&
                    std::abs(g_reordered.pack.guidance.slg_start - 0.1f) < 1e-6f &&
                    std::abs(g_reordered.pack.guidance.slg_end - 0.5f) < 1e-6f &&
                    std::abs(g_reordered.pack.guidance.slg_rescale - 0.2f) < 1e-6f,
                "slg ranges and modifiers parse in any order");

        const model::Options g_override = model::parse(std::vector<std::string_view>{
            "guidance=zero-star:zero-init,tcfg,norm=0.8:pre", "slg=7,8,9:scale=2.5:range=0.1..0.5",
            "guidance=off", "slg=7"});
        require(!g_override.pack.guidance.needs_cfg() && g_override.pack.guidance.mode == model::CfgMode::linear &&
                    !g_override.pack.guidance.tcfg && g_override.pack.guidance.cfg_norm_strength == 0.f &&
                    g_override.pack.guidance.slg_block_mask == (1ULL << 7) && g_override.pack.guidance.slg_scale == 3.f &&
                    std::abs(g_override.pack.guidance.slg_start - 0.01f) < 1e-6f &&
                    std::abs(g_override.pack.guidance.slg_end - 0.15f) < 1e-6f,
                "repeating --guidance or --slg resets its own fields atomically without clobbering the other");
        require(!model::parse(std::vector<std::string_view>{"slg=7,8,9:scale=0"}).pack.guidance.has_slg(),
                "--slg with :scale=0 disables SLG");
        require(!model::parse(std::vector<std::string_view>{"slg=7,8,9", "slg=off"}).pack.guidance.has_slg(),
                "--slg off resets SLG");

        const auto g_defs = model::option_defs();
        auto g_has_def = [&](std::string_view key) {
          return std::any_of(g_defs.begin(), g_defs.end(), [&](const engine::OptionDef& d) { return d.key == key; });
        };
        require(g_has_def("guidance") && g_has_def("slg"), "H3 option_defs must register guidance and slg");
        for (const char* removed : {"tcfg", "cfg-norm", "slg-blocks", "slg-scale", "slg-range", "slg-rescale"}) {
          require(!g_has_def(removed), std::string("removed flag must not be registered: ") + removed);
          const std::string pair = std::string(removed) + "=1";
          const std::vector<std::string_view> one = {pair};
          require(!check::error_of([&] { (void)model::parse(one); }).empty(),
                  std::string("removed flag must be rejected: ") + removed);
        }

        auto require_param_err = [&](std::string_view pair, std::string_view want_param) {
          std::string got_param;
          try {
            const std::vector<std::string_view> one = {pair};
            (void)model::parse(one);
          } catch (const engine::ValidationError& e) {
            got_param = e.param;
          }
          require(got_param == want_param,
                  std::string("invalid option '") + std::string(pair) + "' must throw ValidationError(" +
                      std::string(want_param) + "), got '" + got_param + "'");
        };
        for (const char* bad_g : {"guidance=", "guidance=unknown", "guidance=zero-star,apg", "guidance=linear,zero-star",
                                  "guidance=tcfg,tcfg", "guidance=norm=0.5,norm=0.8", "guidance=zero-star,",
                                  "guidance=,tcfg", "guidance=off,tcfg", "guidance=apg:1:-1:0", "guidance=norm=-0.5",
                                  "guidance=norm=1.0:bad"})
          require_param_err(bad_g, "guidance");
        for (const char* bad_s : {"slg=", "slg=50", "slg=9..7", "slg=7,,8", "slg=off:scale=2", "slg=7:scale=1:scale=2",
                                  "slg=7:range=0.5..0.1", "slg=7:rescale=1.2", "slg=7:bogus=1", "slg=7:"})
          require_param_err(bad_s, "slg");

        const std::vector<std::string_view> ext_default = {"extend=prev.mp4"};
        const model::Options ext_def_parsed = model::parse(ext_default);
        require(ext_def_parsed.guide_clips.size() == 1 && ext_def_parsed.guide_clips[0].path == "prev.mp4" &&
                    ext_def_parsed.guide_clips[0].max_frames == 0 && ext_def_parsed.guide_clips[0].frame_index == 0 &&
                    ext_def_parsed.guide_clips[0].include_audio &&
                    ext_def_parsed.guide_clips[0].mode == engine::AnchorMode::mask,
                "bare --extend defaults to locked video+audio continuation at frame 0");

        const std::vector<std::string_view> ext_opts = {
            "extend=clip_a.mp4:39:at=0:audio",
            "extend=C:\\vid\\clip_b.mp4:22:at=-22:no-audio:soft",
        };
        const model::Options ext_parsed = model::parse(ext_opts);
        require(ext_parsed.guide_clips.size() == 2, "two --extend specs parse");
        require(ext_parsed.guide_clips[0].path == "clip_a.mp4" && ext_parsed.guide_clips[0].max_frames == 39 &&
                    ext_parsed.guide_clips[0].frame_index == 0 && ext_parsed.guide_clips[0].include_audio &&
                    ext_parsed.guide_clips[0].mode == engine::AnchorMode::mask,
                "first --extend spec fields match");
        require(ext_parsed.guide_clips[1].path == "C:\\vid\\clip_b.mp4" && ext_parsed.guide_clips[1].max_frames == 22 &&
                    ext_parsed.guide_clips[1].frame_index == -22 && !ext_parsed.guide_clips[1].include_audio &&
                    ext_parsed.guide_clips[1].mode == engine::AnchorMode::cond,
                "second --extend spec preserves Windows drive colon, negative :at, :no-audio, and :soft");
        const std::vector<std::string_view> ext_at_path = {
            "extend=/home/user@work/clip.mp4:39:at=0",
            "extend=/home/user@work/clip@v2.mp4",
        };
        const model::Options ext_at_parsed = model::parse(ext_at_path);
        require(ext_at_parsed.guide_clips.size() == 2 &&
                    ext_at_parsed.guide_clips[0].path == "/home/user@work/clip.mp4" &&
                    ext_at_parsed.guide_clips[0].max_frames == 39 && ext_at_parsed.guide_clips[0].frame_index == 0 &&
                    ext_at_parsed.guide_clips[1].path == "/home/user@work/clip@v2.mp4" &&
                    ext_at_parsed.guide_clips[1].frame_index == 0,
                "--extend preserves '@' in directory and file names");
        const std::vector<std::string_view> ext_clear = {"extend=clip_a.mp4:5", "extend=off"};
        require(model::parse(ext_clear).guide_clips.empty(), "extend=off clears specs");
        const std::vector<std::string_view> ext_clear_none = {"extend=clip_a.mp4:5", "extend=none"};
        require(model::parse(ext_clear_none).guide_clips.empty(), "extend=none clears specs");
        const std::vector<std::string_view> ext_none = {"audio=none", "extend=clip_a.mp4:39"};
        const model::Options ext_none_parsed = model::parse(ext_none);
        require(ext_none_parsed.pack.audio_mode == engine::AudioMode::none &&
                    ext_none_parsed.guide_clips.size() == 1 && ext_none_parsed.guide_clips[0].include_audio &&
                    ext_none_parsed.guide_clips[0].mode == engine::AnchorMode::mask,
                "--audio none keeps the --extend spec without forcing AudioVAE mode");
        for (const char* bad_ext : {"extend=clip.mp4:0", "extend=clip.mp4:-5", "extend=clip.mp4:5:mode=mask",
                                    "extend=clip.mp4:5:mode=cond", "extend=clip.mp4:39@0", "extend=clip.mp4:at=",
                                    "extend=clip.mp4:at=abc", "extend=:", "extend=clip.mp4:audio:no-audio",
                                    "extend=clip.mp4:soft:soft", "extend=clip.mp4:5:22",
                                    "extend=clip.mp4:at=0:at=-39", "extend=clip.mp4:bogus"}) {
          const std::vector<std::string_view> one = {bad_ext};
          require(!check::error_of([&] { (void)model::parse(one); }).empty(),
                  std::string("invalid --extend must throw: ") + bad_ext);
        }

        cli::DoctorReport dr{};
        dr.cuda_ok = true;
        dr.gpu_name = "RTX 4090";
        dr.cc = 89;
        dr.support_status = "supported";
        dr.cuda_toolkit = "13.4";
        dr.l2_hints = true;
        dr.vram_free_bytes = 22ull << 30;
        dr.vram_total_bytes = 24ull << 30;
        dr.cache_dir = "/cache/w4a4";
        dr.cache_writable = true;
        dr.cache_keys = {{"e38f4820c0320894", "", "W4A4", 10ull << 30}};
        const std::string doc_plain = cli::format_doctor_text(dr, false);
        require(doc_plain.find("sfumato - tela doctor") != std::string::npos && doc_plain.find("1 keys (10.0 GiB)") != std::string::npos &&
                    doc_plain.find("CUDA 13.4 | l2_hints=on") != std::string::npos && doc_plain.find('\x1b') == std::string::npos,
                "doctor plain text has no ANSI and reports build info");
        const std::string doc_col = cli::format_doctor_text(dr, true);
        require(doc_col.find("sfumato \xc2\xb7 tela doctor") != std::string::npos && doc_col.find("238;75;43") == std::string::npos,
                "doctor coloured text is monochrome Sfumato with zero cinnabar");
        const auto dj_on = cli::doctor::to_json(dr);
        require(dj_on["build"]["cuda_toolkit"] == "13.4" && dj_on["build"]["l2_hints"] == true &&
                    !dj_on["build"].contains("l2_hints_reason"),
                "doctor json reports l2_hints=true cleanly");

        cli::DoctorReport dr_off = dr;
        dr_off.cuda_toolkit = cli::format_cuda_version(12080);
        dr_off.l2_hints = false;
        dr_off.l2_hints_reason = cli::l2_hints_off_reason(12080, dr_off.cuda_toolkit);
        const std::string doc_off = cli::format_doctor_text(dr_off, false);
        require(doc_off.find("CUDA 12.8 | l2_hints=off (built with CUDA 12.8, needs 13.4+)") != std::string::npos,
                "doctor off text reports exact toolkit reason: " + doc_off);
        const auto dj_off = cli::doctor::to_json(dr_off);
        require(dj_off["build"]["cuda_toolkit"] == "12.8" && dj_off["build"]["l2_hints"] == false &&
                    dj_off["build"]["l2_hints_reason"] == "built with CUDA 12.8, needs 13.4+",
                "doctor json reports l2_hints=false reason");
      }

      {
        const CliResult ver = run_h3(h3_bin, {"--version"});
        require(ver.code == 0 && ver.output.find("sfumato tela " TELA_VERSION " (abi v5)") != std::string::npos,
                "--version output: " + ver.output);
        const CliResult hlp = run_h3(h3_bin, {"--help"});
        require(hlp.code == 0 && hlp.output.find("tela doctor") != std::string::npos &&
                    hlp.output.find("tela quantize") != std::string::npos,
                "--help output: " + hlp.output);
        expect_cli(h3_bin, {"quantize", "-o", "out.safetensors"}, {"--in"});
        expect_cli(h3_bin, {"quantize", "--in", "base.safetensors"}, {"-o"});
        expect_cli(h3_bin, {"render", "--prompt", "a sunset", "--cfg", "3.5", "--prompt-neg", "blurry",
                            "--sampler", "euler", "-o", (scratch / "t2i.png").string(), "--unknown-opt", "1"},
                   {"unknown option 'unknown-opt'"});
        expect_cli(h3_bin, {"render", "--prompt", "a sunset", "--cfg", "-1", "-o", "out.png"}, {"--cfg"});
        require(hlp.output.find("dense=bf16") == std::string::npos &&
                    hlp.output.find("vae-video-dec") != std::string::npos &&
                    hlp.output.find("attn-dense") != std::string::npos &&
                    hlp.output.find("--ref-vlm-drop") != std::string::npos &&
                    hlp.output.find("--steps") != std::string::npos && hlp.output.find("--shift") != std::string::npos &&
                    hlp.output.find("--width") != std::string::npos && hlp.output.find("--height") != std::string::npos &&
                    hlp.output.find("--knots") != std::string::npos &&
                    hlp.output.find("--crf") != std::string::npos &&
                    hlp.output.find("--pix-fmt") != std::string::npos &&
                    hlp.output.find("TELA_CRF") != std::string::npos,
                "--help updated flags: " + hlp.output);
        expect_cli(h3_bin, {"render", "--prompt=hi", "--crf=-1", "-o", "out.mp4"}, {"0..51"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--crf=52", "-o", "out.mp4"}, {"0..51"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--pix-fmt=rgb24", "-o", "out.mp4"}, {"pix-fmt", "rgb24"});
        expect_cli(h3_bin, {"render", "--prompt=a sunset", "--cfg=3.5", "--steps=4", "--seed=-1", "--size=0.5mp",
                            "--output=" + (scratch / "eq.png").string(), "--unknown-opt=1"},
                   {"unknown option 'unknown-opt'"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--width=0", "--height=704", "-o", "out.png"}, {"positive"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--width=512", "-o", "out.png"}, {"--height"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--frames=-1", "-o", "out.png"}, {"--frames"});
        expect_cli(h3_bin, {"doctor", "--device"}, {"missing value", "--device"});
        expect_cli(h3_bin, {"doctor", "--models"}, {"missing value", "--models"});
        require(cli::checkpoint_format_label("minimax-h3-ref2va-int4.safetensors") == "INT4", "int4 checkpoint tag");
        {
          cli::DoctorReport h{};
          h.cuda_ok = h.kernel_image_ok = h.ffmpeg_ok = h.ffprobe_ok = true;
          h.support_status = "supported";
          h.cache_writable = h.spill_writable = true;
          h.models_dir = "/m";
          h.checkpoints = {{"minimax-h3.safetensors", "h3", "INT4", 1, "", {}, true, true}};
          require(h.is_healthy(), "complete doctor report is healthy");
          h.kernel_image_ok = false;
          require(!h.is_healthy(), "missing kernel image is unhealthy");
          h.kernel_image_ok = true;
          h.support_status = "unsupported";
          require(!h.is_healthy(), "unsupported GPU is unhealthy");
          h.support_status = "supported";
          h.cache_writable = false;
          require(!h.is_healthy(), "read-only cache is unhealthy");
          h.cache_writable = true;
          h.spill_writable = false;
          require(!h.is_healthy(), "read-only spill is unhealthy");
          h.spill_writable = true;
          h.ffprobe_ok = false;
          require(!h.is_healthy(), "missing ffprobe is unhealthy");
          h.ffprobe_ok = true;
          h.checkpoints.clear();
          require(!h.is_healthy(), "empty checkpoints is unhealthy");
        }
        {
          const fs::path probed_dir = scratch / "models_probed";
          fs::create_directories(probed_dir / "diffusion_models");
          write_h3_stub(probed_dir / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors", true);
          cli::DoctorReport rep = cli::collect_doctor_report(0, probed_dir);
          require(rep.checkpoints.size() == 1 && rep.checkpoints[0].family == "h3" &&
                      rep.checkpoints[0].supports_video && rep.checkpoints[0].supports_audio,
                  "doctor probes checkpoint family and capabilities");
          rep.cuda_ok = rep.kernel_image_ok = rep.ffmpeg_ok = rep.ffprobe_ok = true;
          rep.support_status = "supported";
          require(rep.is_healthy(), "doctor is healthy with probed checkpoint");
        }
      }

      {
        const fs::path fake_home = scratch / "fake_home";
        fs::create_directories(fake_home);
        check::EnvGuard g_home("HOME", fake_home.string()), g_up("USERPROFILE", fake_home.string()),
                               g_tm("TELA_MODELS"), g_cm("COMFYUI_MODELS"), g_tc("TELA_CACHE"),
                               g_tv("TELA_VRAM_BUDGET"), g_gl("TELA_GPU_LIMIT"), g_tp("TELA_PRELOAD_CODECS");

        require(tela::parse::resolve_models_dir().empty(), "empty models dir when none exist");
        const std::string miss_doc = cli::format_doctor_text(cli::DoctorReport{}, false);
        require(miss_doc.find("~/.tela/models") != std::string::npos, "doctor missing-models hints ~/.tela/models: " + miss_doc);

        const fs::path comfy = fake_home / "ComfyUI" / "models";
        fs::create_directories(comfy);
        require(tela::parse::resolve_models_dir() == comfy, "fallback to ~/ComfyUI/models");

        const fs::path tela_home_dir = fake_home / ".tela" / "models";
        fs::create_directories(tela_home_dir);
        require(tela::parse::resolve_models_dir() == tela_home_dir, "~/.tela/models beats ~/ComfyUI/models");

        const fs::path tela_dir = scratch / "env_tela_models";
        tela::os::set_env("TELA_MODELS", tela_dir.string().c_str());
        require(tela::parse::resolve_models_dir() == tela_dir, "$TELA_MODELS beats ~/.tela/models");

        auto parse_eng = [](std::initializer_list<std::string_view> p, engine::Options b = {}) {
          std::vector<std::string_view> v(p);
          return engine::parse(v, std::move(b));
        };
        const fs::path cli_dir = scratch / "cli_models";
        require(tela::parse::resolve_models_dir(cli_dir) == cli_dir, "--models beats $TELA_MODELS");
        const std::string opt_cli_str = "models=" + cli_dir.string();
        engine::Options opt_cli = parse_eng({opt_cli_str});
        engine::apply_env_defaults(opt_cli);
        require(opt_cli.models == cli_dir, "apply_env_defaults preserves explicit --models");
        engine::Options opt_env = parse_eng({});
        engine::apply_env_defaults(opt_env);
        require(opt_env.models == tela_dir, "apply_env_defaults picks $TELA_MODELS when unset");

        require(tela::parse::default_cache_dir() == fake_home / ".cache" / "tela", "default cache dir is ~/.cache/tela");
        tela::os::set_env("TELA_CACHE", "/tmp/tela_cache_test");
        require(tela::parse::default_cache_dir() == fs::path("/tmp/tela_cache_test"), "$TELA_CACHE overrides default");

        tela::os::set_env("TELA_VRAM_BUDGET", "12gb");
        tela::os::set_env("TELA_RAM_BUDGET", "16gb");
        tela::os::set_env("TELA_SPILL_DIR", "/tmp/tela_spill_env");
        tela::os::set_env("TELA_GPU_LIMIT", "60%");
        tela::os::set_env("TELA_PRELOAD_CODECS", "on");
        engine::Options env_tela = parse_eng({});
        engine::apply_env_defaults(env_tela);
        require(env_tela.vram_budget_bytes == (std::size_t(12) << 30) &&
                    env_tela.ram_budget_bytes == (std::size_t(16) << 30) &&
                    env_tela.spill_dir == fs::path("/tmp/tela_spill_env") && env_tela.gpu_limit == 60 &&
                    env_tela.is_preload_codecs,
                "TELA_* env vars propagate into Options");

        engine::Options cli_override =
            parse_eng({"vram-budget=auto", "ram-budget=auto", "gpu-limit=off", "preload-codecs=off"});
        engine::apply_env_defaults(cli_override);
        require(cli_override.vram_budget_bytes == 0 && cli_override.ram_budget_bytes == 0 &&
                    cli_override.has_explicit_ram_budget && cli_override.gpu_limit == 100 &&
                    !cli_override.is_preload_codecs,
                "explicit auto/off CLI options beat env vars");
        tela::os::unset_env("TELA_RAM_BUDGET");
        tela::os::unset_env("TELA_SPILL_DIR");

        tela::os::set_env("TELA_GPU_LIMIT", "5");
        const std::string bad_env_gl = check::error_of([] { (void)tela::parse::default_gpu_limit(); });
        require(bad_env_gl.find("TELA_GPU_LIMIT") != std::string::npos, "invalid TELA_GPU_LIMIT throws naming env var: " + bad_env_gl);
        tela::os::set_env("TELA_GPU_LIMIT", "off");
        require(tela::parse::default_gpu_limit() == 100, "TELA_GPU_LIMIT=off resolves to 100");
        tela::os::set_env("TELA_GPU_LIMIT", "auto");
        require(tela::parse::default_gpu_limit() == 100, "TELA_GPU_LIMIT=auto resolves to 100");

        require(parse({}).attention.ref_cache == plan::RefCache::off, "ref-cache defaults to off");
        require(parse({"ref-cache=dna"}).attention.ref_cache == plan::RefCache::on &&
                    parse({"ref_cache=on"}).attention.ref_cache == plan::RefCache::on &&
                    parse({"ref-cache=auto"}).attention.ref_cache == plan::RefCache::auto_ &&
                    parse({"ref-cache=off"}).attention.ref_cache == plan::RefCache::off &&
                    parse({"ref-cache=dna:0,3"}).attention.ref_cache == plan::RefCache::steps &&
                    parse({"ref-cache=dna:0,3"}).attention.ref_cache_mask == ((1ULL << 0) | (1ULL << 3)) &&
                    parse({"ref-cache=0,6,12"}).attention.ref_cache == plan::RefCache::steps &&
                    parse({"ref-cache=0,6,12"}).attention.ref_cache_mask == ((1ULL << 0) | (1ULL << 6) | (1ULL << 12)),
                "ref-cache parses off, auto, dna, on, dna:<steps>, and bare <steps>");
        for (const char* bad_rc : {"ref-cache=bogus", "ref-cache=dna:", "ref-cache=dna:0,,3",
                                   "ref-cache=dna:-1", "ref-cache=dna:64", "ref-cache=off:0"})
          expect_rejected(bad_rc, "ref-cache");

        const CliResult hlp_rc = run_h3(h3_bin, {"--help"});
        require(hlp_rc.output.find("--ref-cache off|auto|dna|dna:<steps>") != std::string::npos,
                "--help lists --ref-cache");
        expect_cli(h3_bin,
                   {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                    "--ref-cache", "bogus", "-o", (scratch / "out.mp4").string()},
                   {"ref-cache"});
      }
      {
        const fs::path mr_base = fs::absolute(scratch);
        const fs::path mr_home = mr_base / "mr_home";
        const fs::path mr_tela = mr_home / ".tela" / "models";
        const fs::path mr_comfy = mr_home / "ComfyUI" / "models";
        const fs::path mr_explicit = mr_base / "mr_explicit";
        const fs::path mr_cwd = mr_base / "mr_cwd";
        fs::create_directories(mr_home);
        fs::create_directories(mr_cwd);
        check::EnvGuard g_home("HOME", mr_home.string()), g_up("USERPROFILE", mr_home.string()),
                               g_tm("TELA_MODELS"), g_cm("COMFYUI_MODELS");

        require(tela::parse::is_bare_filename("foo.safetensors") && tela::parse::is_bare_filename("qwen2-tokenizer"),
                "bare filenames detected");
        for (const char* non_bare : {"", "/abs/foo.safetensors", "./foo.safetensors", "../foo.safetensors",
                                     "sub/foo.safetensors", R"(sub\foo.safetensors)", R"(C:\foo.safetensors)",
                                     "C:foo.safetensors", ".", ".."}) {
          require(!tela::parse::is_bare_filename(non_bare),
                  std::string("non-bare path rejected: '") + non_bare + "'");
        }

        require(tela::parse::expand_env_path("  \"~/custom/models\"  ") == mr_home / "custom/models",
                "expand_env_path trims quotes/whitespace and expands ~/");
        require(tela::parse::expand_env_path(R"(  '~\win_models'  )") == mr_home / "win_models",
                "expand_env_path trims single quotes and expands ~\\");

        const fs::path comfy_root = mr_base / "comfy_root";
        fs::create_directories(comfy_root / "models" / "loras");
        require(tela::parse::normalize_comfy_models(comfy_root) == comfy_root / "models",
                "normalize_comfy_models detects ComfyUI/models");
        const fs::path comfy_port = mr_base / "comfy_portable";
        fs::create_directories(comfy_port / "ComfyUI" / "models" / "vae");
        require(tela::parse::normalize_comfy_models(comfy_port) == comfy_port / "ComfyUI" / "models",
                "normalize_comfy_models detects Windows Portable ComfyUI/models");
        require(tela::parse::normalize_comfy_models(comfy_root / "models") == comfy_root / "models",
                "normalize_comfy_models keeps direct models dir");

        fs::create_directories(mr_comfy / "diffusion_models");
        fs::create_directories(mr_comfy / "text_encoders" / "qwen2-tokenizer");
        fs::create_directories(mr_comfy / "vae");
        fs::create_directories(mr_comfy / "loras");
        require(tela::parse::writable_models_dir() == mr_tela,
                "writable_models_dir never targets ComfyUI even when ~/.tela/models does not exist yet");

        fs::create_directories(mr_tela / "diffusion_models");
        fs::create_directories(mr_tela / "loras");
        fs::create_directories(mr_tela / "vae");
        const auto roots = tela::parse::model_search_roots();
        require(roots.size() == 2 && roots[0].dir == mr_tela && std::string_view(roots[0].source) == "tela" &&
                    roots[1].dir == mr_comfy && std::string_view(roots[1].source) == "comfyui",
                "model_search_roots orders [tela, comfyui]");

        tela::os::set_env("COMFYUI_MODELS", "off");
        require(tela::parse::model_search_roots().size() == 1, "COMFYUI_MODELS=off disables ComfyUI fallback");
        tela::os::set_env("COMFYUI_MODELS", " NONE ");
        require(tela::parse::model_search_roots().size() == 1, "COMFYUI_MODELS=none disables ComfyUI fallback");
        tela::os::set_env("COMFYUI_MODELS", ("\"" + comfy_port.string() + "\"").c_str());
        const auto port_roots = tela::parse::model_search_roots();
        require(port_roots.size() == 2 && port_roots[1].dir == comfy_port / "ComfyUI" / "models",
                "COMFYUI_MODELS smart-normalizes quoted portable root");
        tela::os::unset_env("COMFYUI_MODELS");

        {
          const fs::path link_home = fs::absolute(scratch / "link_home");
          fs::create_directories(link_home / ".tela");
          fs::create_directories(link_home / "ComfyUI" / "models");
          std::error_code sym_ec;
          fs::create_directory_symlink(link_home / "ComfyUI" / "models", link_home / ".tela" / "models", sym_ec);
          if (!sym_ec) {
            check::EnvGuard g_lh("HOME", link_home.string()), g_lup("USERPROFILE", link_home.string());
            const auto dedup = tela::parse::model_search_roots();
            require(dedup.size() == 1 && std::string_view(dedup[0].source) == "tela",
                    "symlinked ~/.tela/models -> ~/ComfyUI/models deduplicates to 1 root");
          }
        }

        write_h3_stub(mr_tela / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors", true, 4);
        write_h3_stub(mr_comfy / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors", true, 8);
        write_h3_stub(mr_comfy / "diffusion_models" / "minimax-h3-fl2va-int4.safetensors", true, 4);
        { std::ofstream(mr_comfy / "loras" / "only_comfy.safetensors") << "c"; }
        { std::ofstream(mr_tela / "loras" / "shared.safetensors") << "t"; }
        { std::ofstream(mr_comfy / "loras" / "shared.safetensors") << "c"; }
        { std::ofstream(mr_comfy / "text_encoders" / model::Options{}.text_encoder) << "te"; }
        { std::ofstream(mr_comfy / "text_encoders" / "qwen2-tokenizer" / "vocab.json") << "{}"; }
        { std::ofstream(mr_comfy / "vae" / model::Options{}.video_vae_decode) << "vd"; }
        { std::ofstream(mr_comfy / "vae" / model::k_ostris_image_vae_file) << "iv"; }
        { std::ofstream(mr_comfy / "h3-act-scales.safetensors") << "sc"; }
        { std::ofstream(mr_comfy / "custom-act-scales.safetensors") << "sc2"; }

        {
          const fs::path orig_cwd = fs::current_path();
          struct CwdGuard { fs::path p; ~CwdGuard() { std::error_code ec; fs::current_path(p, ec); } } cg{orig_cwd};
          fs::current_path(mr_cwd);
          { std::ofstream(mr_cwd / "only_comfy.safetensors") << "cwd_hijack"; }
          { std::ofstream(mr_cwd / "cwd_only.safetensors") << "cwd_only"; }

          require(tela::parse::resolve_model("only_comfy.safetensors", "loras", roots, "lora") ==
                      mr_comfy / "loras" / "only_comfy.safetensors",
                  "bare filename resolves from comfyui and is never hijacked by CWD");
          require(tela::parse::resolve_model("shared.safetensors", "loras", roots, "lora") ==
                      mr_tela / "loras" / "shared.safetensors",
                  "tela root wins over comfyui on collision");
          require(tela::parse::resolve_model("qwen2-tokenizer", "text_encoders", roots, "tokenizer") ==
                      mr_comfy / "text_encoders" / "qwen2-tokenizer",
                  "resolve_model finds directory assets via fs::exists");

          const std::string miss_err = check::error_of([&] {
            (void)tela::parse::resolve_model("cwd_only.safetensors", "loras", roots, "lora");
          });
          require(miss_err.find("lora") != std::string::npos &&
                      miss_err.find("cwd_only.safetensors") != std::string::npos &&
                      miss_err.find("[tela]") != std::string::npos &&
                      miss_err.find("[comfyui]") != std::string::npos,
                  "missing bare asset throws listing role, filename, and all searched roots: " + miss_err);

          for (const char* exp_p : {"./only_comfy.safetensors", "../x.safetensors", "/abs/x.safetensors", "C:x.safetensors"}) {
            require(tela::parse::resolve_model(exp_p, "loras", roots, "lora") == fs::path(exp_p),
                    std::string("explicit path bypasses roots with zero fallback: ") + exp_p);
          }
        }

        fs::create_directories(mr_explicit / "loras");
        const auto iso_roots = tela::parse::model_search_roots(mr_explicit);
        require(iso_roots.size() == 1 && iso_roots[0].dir == mr_explicit &&
                    std::string_view(iso_roots[0].source) == "explicit",
                "--models enforces strict single-root isolation");
        const std::string iso_err = check::error_of([&] {
          (void)tela::parse::resolve_model("only_comfy.safetensors", "loras", iso_roots, "lora");
        });
        require(iso_err.find("[explicit]") != std::string::npos && iso_err.find("[comfyui]") == std::string::npos,
                "--models isolation never falls back to ComfyUI: " + iso_err);

        require(model::find_default_checkpoint(roots) == mr_tela / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors",
                "find_default_checkpoint prefers tela root on collision");
        require(model::find_default_image_vae(roots) == mr_comfy / "vae" / model::k_ostris_image_vae_file,
                "find_default_image_vae falls back to comfyui");

        require(tela::quant::resolve_act_scales({}, {}, {.primary_filename = "custom-act-scales.safetensors", .model_label = "H3"},
                                              nullptr, roots) == mr_comfy / "custom-act-scales.safetensors",
                "resolve_act_scales scans multi-root fallback");
        require(!check::error_of([&] {
                  (void)tela::quant::resolve_act_scales({}, {}, {.primary_filename = "custom-act-scales.safetensors", .model_label = "H3"},
                                                      nullptr, iso_roots);
                }).empty(),
                "resolve_act_scales respects --models isolation");

        auto parse_eng2 = [](std::initializer_list<std::string_view> p, engine::Options b = {}) {
          std::vector<std::string_view> v(p);
          return engine::parse(v, std::move(b));
        };
        engine::Options hset_base = parse_eng2({});
        require(!hset_base.has_explicit_models, "default options has_explicit_models=false");
        engine::apply_env_defaults(hset_base);
        require(hset_base.models == mr_tela && !hset_base.has_explicit_models,
                "apply_env_defaults sets models without marking has_explicit_models");
        const engine::Options hset_next = parse_eng2({"lora=only_comfy.safetensors"}, hset_base);
        require(!hset_next.has_explicit_models, "tela_set preserves ComfyUI fallback when --models was not passed");
        const std::string hset_exp_str = "models=" + mr_explicit.string();
        const engine::Options hset_exp = parse_eng2({hset_exp_str}, hset_next);
        require(hset_exp.has_explicit_models && parse_eng2({"lora=a.safetensors"}, hset_exp).has_explicit_models,
                "explicit --models sets and retains has_explicit_models across tela_set");
        require(!parse_eng2({"reset=on"}, hset_exp).has_explicit_models, "reset=on clears has_explicit_models");

        const cli::DoctorReport dr_multi = cli::collect_doctor_report(0);
        require(dr_multi.roots.size() == 2 && dr_multi.write_dir == mr_tela &&
                    dr_multi.checkpoints.size() == 2 && dr_multi.checkpoints[0].family == "h3",
                "doctor aggregates mixed tela+comfyui roots and deduplicates colliding checkpoints");
        const auto dj = cli::doctor::to_json(dr_multi);
        require(dj["models"]["dir"] == mr_tela.string() && dj["models"]["write_dir"] == mr_tela.string() &&
                    dj["models"]["roots"].size() == 2 && dj["models"]["roots"][0]["source"] == "tela" &&
                    dj["models"]["roots"][0]["exists"] == true && dj["models"]["roots"][1]["source"] == "comfyui" &&
                    dj["models"]["checkpoints"][0]["family"] == "h3" &&
                    dj["models"]["checkpoints"][0]["capabilities"]["video"] == true,
                "doctor JSON exposes roots, write_dir, family, capabilities, and backwards-compatible dir");
        const std::string dtxt = cli::format_doctor_text(dr_multi, false);
        require(dtxt.find("[tela]") != std::string::npos && dtxt.find("[comfyui]") != std::string::npos &&
                    dtxt.find("write=" + mr_tela.string()) != std::string::npos &&
                    dtxt.find("shadows ") != std::string::npos,
                "doctor text displays ordered roots, write_dir, and shadow notes: " + dtxt);
        const cli::DoctorReport dr_iso = cli::collect_doctor_report(0, mr_explicit);
        require(dr_iso.roots.size() == 1 && dr_iso.roots[0].source == "explicit" && dr_iso.checkpoints.empty(),
                "doctor --models isolates single root");
      }
      {
        const model::Options kf = parse({"first-frame=start.png", "last-frame=end.png"});
        require(kf.first_frame == "start.png" && kf.last_frame == "end.png", "first-frame and last-frame parse");
        const model::Options kf_u = parse({"first_frame=a.png", "last_frame=b.png"});
        require(kf_u.first_frame == "a.png" && kf_u.last_frame == "b.png", "underscore first_frame and last_frame parse");
        const model::Options kf_clr = parse({"first_frame=off", "last-frame=none"}, kf);
        require(kf_clr.first_frame.empty() && kf_clr.last_frame.empty(), "first_frame=off and last-frame=none clear");
        expect_rejected("first-frame=", "first-frame");
        expect_rejected("last-frame=", "last-frame");
        const CliResult hlp_kf = run_h3(h3_bin, {"--help"});
        require(hlp_kf.output.find("--first-frame <path>") != std::string::npos &&
                    hlp_kf.output.find("--last-frame <path>") != std::string::npos,
                "--help lists --first-frame and --last-frame");
        expect_cli(h3_bin, {"render", "--first-frame", "/no/such/start.png", "--prompt", "hi", "-o", "out.mp4"},
                   {"no such first frame"});
        expect_cli(h3_bin, {"render", "--last-frame", "/no/such/end.png", "--prompt", "hi", "-o", "out.mp4"},
                   {"no such last frame"});
        expect_cli(h3_bin,
                   {"render", "--first-frame", sheet_bmp.string(), "--guides", batch_list.string(), "--prompt", "hi",
                    "-o", (scratch / "out").string()},
                   {"cannot be combined"});

        const model::Options def_opts;
        require(def_opts.pack.keyframe_until == 0.f && !def_opts.pack.is_remake && def_opts.pack.pins.empty(),
                "default keyframe_until is 0.f (FL2VA never drops keyframes)");

        const model::Options preset_only = parse({"preset=viggle-remake"});
        require(preset_only.pack.is_remake && preset_only.pack.sampler == tela::model::Sampler::euler &&
                    preset_only.cfg_scale == 1.0f && preset_only.pack.knots.size() == 7 &&
                    preset_only.pack.audio_mode == engine::AudioMode::forced &&
                    std::abs(preset_only.pack.megapixels - 0.38) < 1e-6 &&
                    preset_only.pack.keyframe_until == 0.9f &&
                    preset_only.attention.variant == tela::plan::Variant::spark &&
                    preset_only.loras.empty() && preset_only.checkpoint.empty(),
                "--preset viggle-remake resolves by name and sets all remake fields");

        const model::Options preset_ckpt = parse({"preset=viggle-remake", "checkpoint=viggle_remake_swap.safetensors"});
        require(preset_ckpt.pack.knots == preset_only.pack.knots &&
                    preset_ckpt.checkpoint == "viggle_remake_swap.safetensors",
                "--preset viggle-remake --checkpoint preserves preset knots");

        const model::Options rm = parse({"remake=on", "pins=0, 45", "keyframe-until=0.85"});
        require(rm.pack.is_remake && (rm.pack.pins == std::vector<int>{0, 45}) && rm.pack.keyframe_until == 0.85f,
                "remake, pins, and keyframe-until parse");
        const model::Options rm_clr = parse({"remake=off", "pins=none", "keyframe_until=0.0"}, rm);
        require(!rm_clr.pack.is_remake && rm_clr.pack.pins.empty() && rm_clr.pack.keyframe_until == 0.f,
                "remake/pins clearing and underscore alias");
        require(parse({"pins="}, rm).pack.pins.empty() &&
                    (parse({"pins=12 184"}).pack.pins == std::vector<int>{12, 184}) &&
                    !parse({"pins=0"}).pack.is_remake,
                "empty/space pins parse and --pins does not silently toggle remake");
        require((parse({"pins=none,0"}).pack.pins == std::vector<int>{-1, 0}) &&
                    (parse({"pins=0,none"}).pack.pins == std::vector<int>{0, -1}) &&
                    (parse({"pins=OFF, 12"}).pack.pins == std::vector<int>{-1, 12}) &&
                    (parse({"pins=-,x,7"}).pack.pins == std::vector<int>{-1, -1, 7}),
                "per-entry none/off/-/x leave that --ref unpinned while a bare none still clears every pin");
        expect_rejected("remake=maybe", "remake");
        expect_rejected("pins=-1", "pins");
        expect_rejected("pins=abc", "pins");
        expect_rejected("pins=none,-2", "pins");
        expect_rejected("keyframe-until=-0.1", "keyframe-until");
        expect_rejected("keyframe-until=1.5", "keyframe-until");
        require(hlp_kf.output.find("--remake") != std::string::npos &&
                    hlp_kf.output.find("--pins") != std::string::npos &&
                    hlp_kf.output.find("--keyframe-until") != std::string::npos &&
                    hlp_kf.output.find("--gpu-limit") != std::string::npos &&
                    hlp_kf.output.find("TELA_GPU_LIMIT") != std::string::npos &&
                    hlp_kf.output.find("--short-edge") == std::string::npos,
                "--help lists remake/pins/keyframe-until/gpu-limit without short-edge");

        require(base.gpu_limit == 100 && !base.has_explicit_gpu_limit, "gpu-limit defaults to 100");
        require(parse({"gpu-limit=50"}).gpu_limit == 50 && parse({"gpu-limit=60%"}).gpu_limit == 60 &&
                    parse({"gpu_limit=10"}).gpu_limit == 10 && parse({"gpu-limit=10%"}).gpu_limit == 10 &&
                    parse({"gpu-limit=100"}).gpu_limit == 100 && parse({"gpu-limit=100%"}).gpu_limit == 100 &&
                    parse({"gpu-limit=off"}).gpu_limit == 100 && parse({"gpu-limit=AUTO"}).gpu_limit == 100 &&
                    parse({"gpu-limit=60"}).has_explicit_gpu_limit,
                "gpu-limit parses 10..100[%], off, and auto");
        const model::Options gl_reset = parse({"reset=on"}, parse({"gpu-limit=50"}));
        require(gl_reset.gpu_limit == 100 && !gl_reset.has_explicit_gpu_limit, "reset=on clears gpu_limit");
        for (const char* bad_gl : {"gpu-limit=", "gpu-limit=9", "gpu-limit=9%", "gpu-limit=0", "gpu-limit=-10",
                                   "gpu-limit=101", "gpu-limit=101%", "gpu-limit=%", "gpu-limit=60%%",
                                   "gpu-limit=off%", "gpu-limit=on", "gpu-limit=bogus"})
          expect_rejected(bad_gl, "gpu-limit");

        {
          auto capture_stderr = [&](const std::function<void()>& fn) {
            const fs::path log_file = scratch / "stderr_capture.log";
#ifdef _WIN32
            auto fd_dup = _dup;
            auto fd_dup2 = _dup2;
            auto fd_close = _close;
            auto fd_fileno = _fileno;
#else
            auto fd_dup = ::dup;
            auto fd_dup2 = ::dup2;
            auto fd_close = ::close;
            auto fd_fileno = ::fileno;
#endif
            std::fflush(stderr);
            const int saved = fd_dup(2);
            std::FILE* out = std::fopen(log_file.string().c_str(), "w");
            require(out != nullptr && saved >= 0, "stderr capture open");
            fd_dup2(fd_fileno(out), 2);
            try {
              fn();
            } catch (...) {
              std::fflush(stderr);
              fd_dup2(saved, 2), fd_close(saved), std::fclose(out);
              throw;
            }
            std::fflush(stderr);
            fd_dup2(saved, 2), fd_close(saved), std::fclose(out);
            std::string text;
            {
              std::ifstream in(log_file);
              text.assign((std::istreambuf_iterator<char>(in)), {});
            }
            fs::remove(log_file);
            return text;
          };

          auto count_substr = [](std::string_view hay, std::string_view needle) {
            std::size_t n = 0;
            for (std::size_t pos = 0; (pos = hay.find(needle, pos)) != std::string_view::npos; pos += needle.size()) ++n;
            return n;
          };

          const fs::path fake_models = scratch / "lora_dedupe_models";
          const fs::path loras_dir = fake_models / "loras";
          fs::create_directories(loras_dir);
          const fs::path pika_file = loras_dir / "pika_h3_flex_ref2va_v1_bf16.safetensors";
          const fs::path pika_link = loras_dir / "pika_alias.safetensors";
          const fs::path style_file = loras_dir / "style.safetensors";
          const fs::path def_preset = scratch / "default.txt";
          const fs::path custom_preset = scratch / "custom_preset.txt";
          std::ofstream(pika_file) << "stub";
          std::ofstream(style_file) << "stub";
          std::ofstream(def_preset)
              << "checkpoint=Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors\n"
              << "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1\n"
              << "knots=1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0\n"
              << "spark=on\n";
          std::ofstream(custom_preset)
              << "checkpoint=base.safetensors\n"
              << "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1\n"
              << "knots=1.0,0.5,0.0\n";
          std::error_code sym_ec;
          fs::create_symlink(fs::absolute(pika_file), pika_link, sym_ec);

          const tela::parse::ModelRoot root{fake_models, "test"};
          const std::span<const tela::parse::ModelRoot> roots(&root, 1);

          {
            const std::vector<std::string_view> args = {"lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1.0"};
            const engine::Options eng = engine::parse_with_auto_preset(args, {}, true, def_preset);
            require(eng.loras.size() == 1 && eng.auto_preset_lora_count == 0 && eng.is_auto_preset &&
                        engine::preset_label(eng) == "default.txt (auto)",
                    "engine::parse_with_auto_preset records default.txt (auto) and deduplicates Pika to 1 LoRA");

            const model::Options m_direct = model::parse(eng);
            require(m_direct.loras.size() == 1 && m_direct.auto_preset_lora_count == 0 &&
                        m_direct.loras[0].strength == 1.0f && m_direct.is_auto_preset &&
                        engine::preset_label(m_direct) == "default.txt (auto)" && !m_direct.has_explicit_knots,
                    "tela::model::parse replay must keep exactly 1 Pika LoRA (not 2) and preserve preset metadata");

            model::Options m_resolved = model::parse(eng, false);
            const std::string err = capture_stderr([&] { engine::resolve_loras(m_resolved, roots, true); });
            require(m_resolved.loras.size() == 1 && m_resolved.auto_preset_lora_count == 0 &&
                        err.find("warning: duplicate LoRA") == std::string::npos,
                    "resolved auto-preset override leaves 1 LoRA with zero duplicate warning");
          }

          {
            const std::string abs_arg = "lora=" + pika_file.string() + ":0.5:branch";
            const std::vector<std::string_view> args = {abs_arg};
            const engine::Options eng = engine::parse_with_auto_preset(args, {}, true, def_preset);
            model::Options m = model::parse(eng, false);
            const std::string err = capture_stderr([&] { engine::resolve_loras(m, roots, true); });
            require(m.loras.size() == 1 && m.auto_preset_lora_count == 0 && m.loras[0].strength == 0.5f &&
                        m.loras[0].apply == lora::Apply::branch &&
                        err.find("warning: duplicate LoRA") == std::string::npos,
                    "auto-preset bare Pika overridden by explicit full path keeps user strength/mode silently");
          }
          if (!sym_ec) {
            const std::string sym_arg = "lora=" + pika_link.string() + ":0.75";
            const std::vector<std::string_view> args = {sym_arg};
            const engine::Options eng = engine::parse_with_auto_preset(args, {}, true, def_preset);
            model::Options m = model::parse(eng, false);
            const std::string err = capture_stderr([&] { engine::resolve_loras(m, roots, true); });
            require(m.loras.size() == 1 && m.auto_preset_lora_count == 0 && m.loras[0].strength == 0.75f &&
                        err.find("warning: duplicate LoRA") == std::string::npos,
                    "auto-preset bare Pika overridden by symlink deduplicates via fs::equivalent silently");
          }

          {
            const std::string preset_arg = "preset=" + custom_preset.string();
            const std::vector<std::string_view> p_args = {preset_arg};
            const engine::Options eng_p = engine::parse_with_auto_preset(p_args, {}, true, def_preset);
            const model::Options m_p = model::parse(eng_p);
            require(!eng_p.preset.empty() && !eng_p.is_auto_preset && engine::preset_label(eng_p) == "custom_preset.txt" &&
                        !m_p.is_auto_preset && engine::preset_label(m_p) == "custom_preset.txt" && m_p.has_explicit_knots,
                    "explicit --preset records filename without (auto) suffix");

            const std::vector<std::string_view> c_args = {"checkpoint=base.safetensors"};
            const engine::Options eng_c = engine::parse_with_auto_preset(c_args, {}, true, def_preset);
            const model::Options m_c = model::parse(eng_c);
            require(eng_c.preset.empty() && !eng_c.is_auto_preset && engine::preset_label(eng_c).empty() &&
                        m_c.preset.empty() && !m_c.is_auto_preset,
                    "explicit --checkpoint skips auto-preset and leaves preset empty");
          }

          {
            const std::string abs_arg = "lora=" + pika_file.string() + ":1.5:branch";
            const std::vector<std::string_view> args = {
                "checkpoint=base.safetensors",
                "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:0.5",
                abs_arg,
            };
            const engine::Options eng = engine::parse_with_auto_preset(args, {}, true, def_preset);
            model::Options m = model::parse(eng, false);
            const std::string err = capture_stderr([&] { engine::resolve_loras(m, roots, true); });
            const std::string want_warn =
                "warning: duplicate LoRA 'pika_h3_flex_ref2va_v1_bf16.safetensors' skipped (already loaded); "
                "to increase strength use --lora pika_h3_flex_ref2va_v1_bf16.safetensors:<strength>, e.g. :2.0";
            require(m.loras.size() == 1 && m.loras[0].strength == 1.5f && m.loras[0].apply == lora::Apply::branch &&
                        count_substr(err, want_warn) == 1,
                    "duplicate explicit LoRA keeps last entry and emits exact warning once, got:\n" + err);
          }

          if (!sym_ec) {
            const std::string abs_arg = "lora=" + pika_file.string() + ":0.8";
            const std::string sym_arg = "lora=" + pika_link.string() + ":2.0";
            const std::vector<std::string_view> args = {
                "checkpoint=base.safetensors",
                "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:0.4",
                abs_arg,
                sym_arg,
            };
            const engine::Options eng = engine::parse_with_auto_preset(args, {}, true, def_preset);
            model::Options m = model::parse(eng, false);
            const std::string err = capture_stderr([&] { engine::resolve_loras(m, roots, true); });
            require(m.loras.size() == 1 && m.loras[0].strength == 2.0f &&
                        count_substr(err, "warning: duplicate LoRA") == 1,
                    "3x duplicate LoRA (bare + abs + symlink) keeps last and emits warning once");
          }

          {
            const std::vector<std::string_view> args = {
                "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:0.6",
                "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1.4",
            };
            const engine::Options eng = engine::parse_with_auto_preset(args, {}, true, def_preset);
            model::Options m = model::parse(eng, false);
            const std::string err = capture_stderr([&] { engine::resolve_loras(m, roots, true); });
            require(m.loras.size() == 1 && m.loras[0].strength == 1.4f && m.auto_preset_lora_count == 0 &&
                        count_substr(err, "warning: duplicate LoRA") == 1,
                    "auto-preset + 2 explicit Pika keeps last explicit and warns once");
          }

          {
            const std::vector<std::string_view> auto_style = {"lora=style.safetensors:0.4"};
            const engine::Options eng1 = engine::parse_with_auto_preset(auto_style, {}, true, def_preset);
            model::Options m1 = model::parse(eng1, false);
            const std::string err1 = capture_stderr([&] { engine::resolve_loras(m1, roots, true); });
            require(m1.loras.size() == 2 && m1.auto_preset_lora_count == 1 &&
                        err1.find("warning: duplicate LoRA") == std::string::npos,
                    "auto-preset + distinct style LoRA preserves both with zero warning");

            const std::vector<std::string_view> two_explicit = {
                "checkpoint=base.safetensors",
                "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1.0",
                "lora=style.safetensors:0.4",
            };
            const engine::Options eng2 = engine::parse_with_auto_preset(two_explicit, {}, true, def_preset);
            model::Options m2 = model::parse(eng2, false);
            const std::string err2 = capture_stderr([&] { engine::resolve_loras(m2, roots, true); });
            require(m2.loras.size() == 2 && m2.auto_preset_lora_count == 0 && m2.loras[0].strength == 1.0f &&
                        m2.loras[1].strength == 0.4f && err2.find("warning: duplicate LoRA") == std::string::npos,
                    "two distinct explicit LoRAs preserved untouched with zero warning");
          }

          test_multi_audio_and_dry_run(scratch, h3_bin, custom_preset);
          test_doctor_diagnostics(scratch, h3_bin, argc, argv);
        }

        const fs::path aud_a = scratch / "voice1.wav", aud_b = scratch / "voice2.wav";
        const fs::path shots_file = scratch / "multi_audio_shots.json";
        std::ofstream(aud_a) << "stub";
        std::ofstream(aud_b) << "stub";
        std::ofstream(shots_file) << R"([{"prompt":"<Audio 1> <Audio 2>","ref":[")"
                                  << aud_a.generic_string() << R"(",")" << aud_b.generic_string() << R"("]}])";
        const std::string out_mp4 = (scratch / "out.mp4").string();
        for (const auto& [args, want] : std::vector<std::pair<std::vector<std::string>, std::vector<std::string>>>{
                 {{"render", "--ref", aud_a.string(), "--ref", "/no/such/voice2.wav", "--prompt", "hi", "-o", out_mp4},
                  {"no such audio", "voice2.wav"}},
                 {{"render", "--ref", aud_a.string(), "--ref", aud_b.string(), "--audio", "forced", "--prompt", "hi", "-o", out_mp4},
                  {"forced audio", "2 audio refs", "--audio generate"}},
                 {{"render", "--ref", aud_a.string(), "--ref", aud_b.string(), "--ref", aud_a.string(), "--audio", "forced", "--prompt", "hi", "-o", out_mp4},
                  {"forced audio", "3 audio refs", "--audio generate"}},
                 {{"render", "--shots", "@" + shots_file.string(), "--audio", "forced", "-o", out_mp4},
                  {"forced audio", "2 audio refs", "--audio generate"}},
             })
          expect_cli(h3_bin, args, want);
        test_render_metadata(scratch, h3_bin);
      }
      cleanup();
    } catch (...) {
      cleanup();
      throw;
    }
  });
}
