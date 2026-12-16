#include "check.h"
#include "cli.h"
#include "core/fetch.h"
#include "core/os.h"
#include "models/h3/options.h"
#include "models/h3/tae.h"
#include "render_spec.h"
#include "synth_safetensors.h"
#include "tela/engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <future>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using check::require;

namespace {

fs::path temp_dir(const char* tag) {
  const fs::path p = fs::temp_directory_path() / ("tela_test_" + std::string(tag));
  fs::remove_all(p);
  fs::create_directories(p);
  return p;
}

void write_minimal_taeh3_header(const fs::path& file) {
  test_synth::StBuilder b;
  b.add_zeros("decoder.1.weight", Dtype::f16, {256, 24, 3, 3});
  b.add_zeros("decoder.13.conv.weight", Dtype::f16, {256, 128, 1, 1});
  b.add_zeros("decoder.22.weight", Dtype::f16, {12, 64, 3, 3});
  b.write(file);
}

void write_minimal_taeh3_int8_header(const fs::path& file, bool omit_scale = false, bool bad_scale_dtype = false,
                                     bool bad_scale_shape = false) {
  test_synth::StBuilder b;
  b.add_zeros("decoder.1.weight", Dtype::i8, {256, 24, 3, 3});
  if (!omit_scale) {
    if (bad_scale_dtype) b.add_zeros("decoder.1.weight_scale", Dtype::f16, {256});
    else if (bad_scale_shape) b.add_zeros("decoder.1.weight_scale", Dtype::f32, {128});
    else b.add_zeros("decoder.1.weight_scale", Dtype::f32, {256});
  }
  b.add_zeros("decoder.13.conv.weight", Dtype::i8, {256, 128, 1, 1});
  b.add_zeros("decoder.13.conv.weight_scale", Dtype::f32, {256});
  b.add_zeros("decoder.22.weight", Dtype::i8, {12, 64, 3, 3});
  b.add_zeros("decoder.22.weight_scale", Dtype::f32, {12});
  b.write(file);
}

void write_non_taeh3(const fs::path& file) {
  test_synth::StBuilder b;
  b.add_zeros("1.weight", Dtype::f32, {96, 24, 3, 3});
  b.add_zeros("23.weight", Dtype::f32, {3, 64, 3, 3});
  b.write(file);
}

void write_full_taeh3_int8(const fs::path& file, bool corrupt_nan_scale = false, bool omit_mid_scale = false) {
  test_synth::StBuilder sb;
  auto add_qconv = [&](const std::string& w_name, const std::string& b_name, int k, int c, int r, int s,
                       bool skip_scale = false, bool nan_scale = false) {
    const std::size_t n = std::size_t(k) * std::size_t(c) * std::size_t(r) * std::size_t(s);
    std::vector<std::int8_t> q(n, std::int8_t(1));
    sb.add_i8(w_name, {k, c, r, s}, q);
    if (!skip_scale) {
      std::vector<float> sc(static_cast<std::size_t>(k), 0.01f);
      if (nan_scale) sc[0] = std::numeric_limits<float>::quiet_NaN();
      sb.add_f32(w_name + "_scale", {k}, sc);
    }
    if (!b_name.empty()) {
      std::vector<float> bias(static_cast<std::size_t>(k), 0.0f);
      sb.add_f16(b_name, {k}, bias);
    }
  };
  add_qconv("decoder.1.weight", "decoder.1.bias", 256, 24, 3, 3, false, corrupt_nan_scale);
  constexpr int k_stage_c[3] = {256, 128, 64};
  constexpr int k_stage_out[3] = {128, 64, 64};
  constexpr int k_block_base[3] = {3, 9, 15};
  constexpr int k_tgrow_idx[3] = {7, 13, 19};
  constexpr int k_tgrow_st[3] = {1, 2, 2};
  constexpr int k_down_idx[3] = {8, 14, 20};
  for (int s = 0; s < 3; ++s) {
    const int c = k_stage_c[s];
    for (int b = 0; b < 3; ++b) {
      const std::string pfx = "decoder." + std::to_string(k_block_base[s] + b) + ".conv.";
      add_qconv(pfx + "0.weight", pfx + "0.bias", c, c * 2, 3, 3, omit_mid_scale && s == 1 && b == 1);
      add_qconv(pfx + "2.weight", pfx + "2.bias", c, c, 3, 3);
      add_qconv(pfx + "4.weight", pfx + "4.bias", c, c, 3, 3);
    }
    add_qconv("decoder." + std::to_string(k_tgrow_idx[s]) + ".conv.weight", "", c * k_tgrow_st[s], c, 1, 1);
    add_qconv("decoder." + std::to_string(k_down_idx[s]) + ".weight", "", k_stage_out[s], c, 3, 3);
  }
  add_qconv("decoder.22.weight", "decoder.22.bias", 12, 64, 3, 3);
  sb.write(file);
}

model::Options parse_opts(std::vector<std::string_view> pairs, model::Options base = {}) {
  return model::parse(pairs, base);
}

}

int main() {
  return check::run("h3_preview_tae", [] {
    using PM = engine::PreviewMode;
    using VM = engine::PreviewVaeMode;

    // 1. Unified --preview parsing across all modes, modifiers, paths, and rejections.
    {
      const model::Options def{};
      require(def.preview == PM::auto_, "default preview HUD must be auto");
      require(def.preview_vae.mode == VM::auto_, "default preview VAE must be auto");
      require(def.preview_vae.path.empty(), "default preview VAE path must be empty");
      require(def.preview_vae.fps == 0.f, "default preview VAE fps must be 0 (full)");

      const model::Options empty_on = parse_opts({"preview="});
      require(empty_on.preview == PM::on && empty_on.preview_vae.mode == VM::auto_ && empty_on.preview_vae.fps == 0.f,
              "preview= empty value forces HUD on with auto VAE");

      const model::Options auto_fps = parse_opts({"preview=auto:fps=12"});
      require(auto_fps.preview == PM::auto_ && auto_fps.preview_vae.mode == VM::auto_ &&
                  auto_fps.preview_vae.fps == 12.f,
              "preview=auto:fps=12");

      const model::Options auto_full = parse_opts({"preview=auto:fps=full"});
      require(auto_full.preview == PM::auto_ && auto_full.preview_vae.mode == VM::auto_ &&
                  auto_full.preview_vae.fps == 0.f,
              "preview=auto:fps=full resets fps to 0");

      const model::Options on_fps = parse_opts({"preview=on:fps=6"});
      require(on_fps.preview == PM::on && on_fps.preview_vae.mode == VM::auto_ && on_fps.preview_vae.fps == 6.f,
              "preview=on:fps=6 forces HUD with auto VAE");

      for (const char* off_val : {"preview=off", "preview=0", "preview=false", "preview=none"}) {
        const model::Options o = parse_opts({off_val});
        require(o.preview == PM::off && o.preview_vae.mode == VM::off && o.preview_vae.path.empty() &&
                    o.preview_vae.fps == 0.f,
                std::string(off_val) + " disables preview completely");
      }

      const model::Options lin = parse_opts({"preview=linear"});
      require(lin.preview == PM::on && lin.preview_vae.mode == VM::off && lin.preview_vae.path.empty() &&
                  lin.preview_vae.fps == 0.f,
              "preview=linear forces HUD on with VAE disabled");

      const model::Options vae_def = parse_opts({"preview=vae"});
      require(vae_def.preview == PM::on && vae_def.preview_vae.mode == VM::required && vae_def.preview_vae.fps == 0.f,
              "preview=vae forces HUD on and requires TAE");

      const model::Options vae_6 = parse_opts({"preview=vae:fps=6"});
      require(vae_6.preview == PM::on && vae_6.preview_vae.mode == VM::required && vae_6.preview_vae.fps == 6.f,
              "preview=vae:fps=6");

      const model::Options vae_24 = parse_opts({"preview=vae:fps=24"});
      require(vae_24.preview == PM::on && vae_24.preview_vae.mode == VM::required && vae_24.preview_vae.fps == 24.f,
              "preview=vae:fps=24");

      const model::Options vae_full = parse_opts({"preview=vae:fps=full"});
      require(vae_full.preview == PM::on && vae_full.preview_vae.mode == VM::required &&
                  vae_full.preview_vae.fps == 0.f,
              "preview=vae:fps=full");

      const model::Options custom = parse_opts({"preview=custom_taeh3.safetensors:fps=12"});
      require(custom.preview == PM::on && custom.preview_vae.mode == VM::explicit_path &&
                  custom.preview_vae.path == "custom_taeh3.safetensors" && custom.preview_vae.fps == 12.f,
              "explicit filename strips :fps");

      const model::Options win_plain = parse_opts({"preview=C:\\models\\taeh3.safetensors"});
      require(win_plain.preview == PM::on && win_plain.preview_vae.mode == VM::explicit_path &&
                  win_plain.preview_vae.path == "C:\\models\\taeh3.safetensors" && win_plain.preview_vae.fps == 0.f,
              "windows drive colon preserved");

      const model::Options win_fps = parse_opts({"preview=C:\\models\\taeh3.safetensors:fps=12"});
      require(win_fps.preview == PM::on && win_fps.preview_vae.mode == VM::explicit_path &&
                  win_fps.preview_vae.path == "C:\\models\\taeh3.safetensors" && win_fps.preview_vae.fps == 12.f,
              "windows drive path with :fps=12");

      const model::Options url_fps = parse_opts(
          {"preview=https://huggingface.co/sfumato-ai/TAEH3/resolve/main/taeh3_decoder_int8.safetensors:fps=12"});
      require(url_fps.preview == PM::on && url_fps.preview_vae.mode == VM::explicit_path &&
                  url_fps.preview_vae.path ==
                      "https://huggingface.co/sfumato-ai/TAEH3/resolve/main/taeh3_decoder_int8.safetensors" &&
                  url_fps.preview_vae.fps == 12.f,
              "huggingface URL with :fps=12");

      const model::Options hf_fps = parse_opts({"preview=hf://sfumato-ai/TAEH3/taeh3_decoder_int8.safetensors:fps=12"});
      require(hf_fps.preview == PM::on && hf_fps.preview_vae.mode == VM::explicit_path &&
                  hf_fps.preview_vae.path == "hf://sfumato-ai/TAEH3/taeh3_decoder_int8.safetensors" &&
                  hf_fps.preview_vae.fps == 12.f,
              "hf:// URL with :fps=12");

      // Overriding clears prior fps/path atomically.
      const model::Options ov = parse_opts({"preview=vae:fps=6", "preview=linear"});
      require(ov.preview == PM::on && ov.preview_vae.mode == VM::off && ov.preview_vae.fps == 0.f,
              "override resets prior preview_vae state");

      // Rejections.
      for (const char* bad : {"preview=auto:fps=0", "preview=auto:fps=-5", "preview=auto:fps=24.1",
                              "preview=auto:fps=30", "preview=auto:fps=NaN", "preview=auto:fps=inf",
                              "preview=vae:fps=25", "preview=auto:fps=", "preview=auto:fps=abc", "preview=auto:bogus",
                              "preview=auto:fps=12:fps=6", "preview=off:fps=12", "preview=none:fps=6",
                              "preview=linear:fps=12", "preview=bogus",
                              "preview=http://huggingface.co/a/b/resolve/main/taeh3.safetensors",
                              "preview-tae=auto", "preview-tae=off", "preview-fps=12"}) {
        require(!check::error_of([&] { (void)parse_opts({bad}); }).empty(), std::string("must reject: ") + bad);
      }

      // CLI helper parity with unified --preview.
      require(cli::requested_preview_mode({"preview=auto:fps=12"}) == TELA_PREVIEW_AUTO,
              "requested_preview_mode keeps AUTO for auto:fps=12");
      require(cli::requested_preview_mode({"preview=none"}) == TELA_PREVIEW_OFF,
              "requested_preview_mode returns OFF for none");
      require(cli::requested_preview_mode({"preview=linear"}) == TELA_PREVIEW_ON,
              "requested_preview_mode returns ON for linear");
      require(cli::requested_preview_mode({"preview=vae:fps=6"}) == TELA_PREVIEW_ON,
              "requested_preview_mode returns ON for vae:fps=6");
      require(cli::requested_preview_mode({"preview=C:\\models\\taeh3.safetensors:fps=12"}) == TELA_PREVIEW_ON,
              "requested_preview_mode returns ON for explicit path");

      // Option defs & HTTP / serve security: preview is HttpPolicy::deny, preview-tae is deleted.
      const auto h3_defs = model::option_defs();
      require(std::none_of(h3_defs.begin(), h3_defs.end(),
                           [](const engine::OptionDef& d) { return std::string_view(d.key) == "preview-tae"; }),
              "preview-tae must be deleted from model::option_defs");
      const engine::OptionDef* pdef = engine::find_option("preview");
      require(pdef != nullptr && pdef->http == engine::HttpPolicy::deny, "preview must be HttpPolicy::deny");

      for (const char* http_val : {"auto", "vae", "/etc/passwd", "C:\\models\\taeh3.safetensors"}) {
        cli::RenderSpec spec;
        const std::string err = check::error_of([&] {
          cli::apply_spec_field(spec, "preview", http_val, cli::SpecPolicy::http_upload);
        });
        require(!err.empty(), std::string("HTTP request must reject preview=") + http_val);
      }
    }

    // 2. C ABI guard.
    {
      const std::uint8_t* rgb = nullptr;
      int n = -1, w = -1, h = -1;
      float fps = -1.f;
      require(tela_get_preview_frames(nullptr, &rgb, &n, &w, &h, &fps) == 1,
              "tela_get_preview_frames rejects null engine");
      require(tela_error(nullptr) && std::string_view(tela_error(nullptr)).find("NULL") != std::string_view::npos,
              "null engine populates tela_error(NULL)");
    }

    // 3. Discovery order, offline fallback vs required error, and INT8 + *_scale validation.
    {
      const fs::path root = temp_dir("h3_preview_tae");
      fs::create_directories(root / "vae_approx");
      fs::create_directories(root / "vae");
      const parse::ModelRoot mr{root, "explicit"};
      const std::span<const parse::ModelRoot> roots(&mr, 1);

      // Empty dir + offline: auto/on/linear/off return empty silently; vae throws actionable error.
      {
        const fetch::ScopedOffline offline(true);
        const engine::PreviewVaeSpec auto_spec{VM::auto_, {}, 0.f};
        const engine::PreviewVaeSpec off_spec{VM::off, {}, 0.f};
        const engine::PreviewVaeSpec req_spec{VM::required, {}, 0.f};
        const engine::PreviewVaeSpec url_spec{VM::explicit_path, parse::path_from_utf8(model::k_taeh3_url), 0.f};

        require(model::resolve_preview_vae(auto_spec, roots, true, false).empty(),
                "missing local auto returns empty (async fetch handled in pipeline)");
        require(model::resolve_preview_vae(off_spec, roots, true, false).empty(), "linear/off returns empty");
        const std::string req_err =
            check::error_of([&] { (void)model::resolve_preview_vae(req_spec, roots, true, false); });
        require(!req_err.empty() && req_err.find("preview=vae") != std::string::npos &&
                    req_err.find("--preview linear") != std::string::npos,
                "offline preview=vae throws actionable error: " + req_err);
        require(!check::error_of([&] { (void)model::resolve_preview_vae(url_spec, roots, true, false); }).empty(),
                "offline uncached URL throws");
      }

      // Header validation: F16, I8 + F32 scale, missing/bad scale rejection, non-TAEH3 rejection.
      const fs::path f16_approx = root / "vae_approx" / "taeh3.safetensors";
      const fs::path i8_approx = root / "vae_approx" / "taeh3_decoder_int8.safetensors";
      const fs::path i8_no_scale = root / "vae_approx" / "bad_no_scale.safetensors";
      const fs::path i8_bad_dtype = root / "vae_approx" / "bad_dtype.safetensors";
      const fs::path i8_bad_shape = root / "vae_approx" / "bad_shape.safetensors";
      const fs::path wrong_file = root / "vae" / "taeh3_2d.safetensors";

      write_minimal_taeh3_header(f16_approx);
      write_minimal_taeh3_int8_header(i8_approx);
      write_minimal_taeh3_int8_header(i8_no_scale, true, false, false);
      write_minimal_taeh3_int8_header(i8_bad_dtype, false, true, false);
      write_minimal_taeh3_int8_header(i8_bad_shape, false, false, true);
      write_non_taeh3(wrong_file);

      require(tae::Decoder::is_taeh3_file(f16_approx), "valid F16 taeh3 header accepted");
      require(tae::Decoder::is_taeh3_file(i8_approx), "valid I8 + F32 scale taeh3 header accepted");
      require(!tae::Decoder::is_taeh3_file(i8_no_scale), "I8 missing *_scale rejected");
      require(!tae::Decoder::is_taeh3_file(i8_bad_dtype), "I8 F16 *_scale rejected");
      require(!tae::Decoder::is_taeh3_file(i8_bad_shape), "I8 wrong shape *_scale rejected");
      require(!tae::Decoder::is_taeh3_file(wrong_file), "non-taeh3 2d header rejected");
      require(!tae::Decoder::is_taeh3_file(root / "missing.safetensors"), "missing file rejected");

      // Search order: vae_approx/taeh3_decoder_int8 > vae_approx/taeh3 > vae/taeh3_decoder_int8 > vae/taeh3.
      require(model::find_default_preview_tae(root) == i8_approx,
              "prefers vae_approx/taeh3_decoder_int8.safetensors over taeh3.safetensors");
      {
        const fetch::ScopedOffline offline(true);
        const engine::PreviewVaeSpec req_spec{VM::required, {}, 0.f};
        require(model::resolve_preview_vae(req_spec, roots, true, false) == i8_approx,
                "offline preview=vae succeeds when cached locally");
        const engine::PreviewVaeSpec url_spec{VM::explicit_path, parse::path_from_utf8(model::k_taeh3_url), 0.f};
        require(model::resolve_preview_vae(url_spec, roots, true, false) == i8_approx,
                "offline canonical URL hits local vae_approx cache");
      }

      fs::remove(i8_approx);
      require(model::find_default_preview_tae(root) == f16_approx,
              "falls back to stock vae_approx/taeh3.safetensors");

      // Header-only file passes is_taeh3_file probe but fails full load (simulating corrupt/truncated auto TAE).
      require(!check::error_of([&] { (void)tae::Decoder::load(f16_approx); }).empty(),
              "truncated taeh3 file throws on load so auto path can catch and fall back");

      fs::remove(f16_approx);
      const fs::path fallback_vae = root / "vae" / "taeh3.safetensors";
      write_minimal_taeh3_header(fallback_vae);
      require(model::find_default_preview_tae(root) == fallback_vae, "falls back to vae/taeh3.safetensors");

      const fs::path fallback_i8_vae = root / "vae" / "taeh3_decoder_int8.safetensors";
      write_minimal_taeh3_int8_header(fallback_i8_vae);
      require(model::find_default_preview_tae(root) == fallback_i8_vae,
              "prefers vae/taeh3_decoder_int8.safetensors over vae/taeh3.safetensors");

      // Full CPU INT8 load succeeds, while corrupt NaN scale or missing mid-layer scale throws cleanly.
      const fs::path full_i8 = root / "full_i8.safetensors";
      const fs::path nan_i8 = root / "nan_i8.safetensors";
      const fs::path miss_i8 = root / "miss_i8.safetensors";
      write_full_taeh3_int8(full_i8, false, false);
      write_full_taeh3_int8(nan_i8, true, false);
      write_full_taeh3_int8(miss_i8, false, true);

      require(tae::Decoder::load(full_i8) != nullptr, "full INT8 + *_scale TAEH3 loads cleanly on CPU");
      require(!check::error_of([&] { (void)tae::Decoder::load(nan_i8); }).empty(),
              "NaN scale in INT8 TAEH3 throws cleanly");
      require(!check::error_of([&] { (void)tae::Decoder::load(miss_i8); }).empty(),
              "missing mid-layer *_scale in INT8 TAEH3 throws cleanly");
      require(!check::error_of([&] { (void)tae::Decoder::load(wrong_file); }).empty(),
              "loading invalid taeh3 file throws");

      fs::remove_all(root);
    }

    // 4. AsyncPreviewFetch RAII concurrency: non-blocking pending fallback, mid-render hot-swap,
    //    error handling, and clean RAII join on early destruction (zero sleep, TSan-clean).
    {
      // 4a. Pending -> falls back non-blockingly -> finishes -> hot-swaps path cleanly.
      {
        std::promise<void> started, release, finished;
        auto started_f = started.get_future();
        auto release_f = release.get_future().share();
        auto finished_f = finished.get_future();

        model::AsyncPreviewFetch af;
        require(!af.is_active() && !af.is_done(), "initial AsyncPreviewFetch is idle");
        af.start([&, release_f](const std::atomic<bool>&) -> fs::path {
          started.set_value();
          release_f.wait();
          finished.set_value();
          return fs::path("/tmp/taeh3_decoder_int8.safetensors");
        });

        started_f.wait();
        fs::path out;
        std::string err;
        require(af.is_active() && !af.is_done(), "in-flight fetch reports active and not done");
        require(!af.try_take(out, &err), "in-flight try_take returns false without blocking");

        release.set_value();
        finished_f.wait();
        while (!af.is_done()) std::this_thread::yield();
        require(af.try_take(out, &err), "completed fetch hot-swaps via try_take");
        require(out == fs::path("/tmp/taeh3_decoder_int8.safetensors") && err.empty(),
                "hot-swapped path matches worker result");
        require(!af.is_active() && !af.is_done(), "consumed fetch returns cleanly to idle");
      }

      // 4b. Worker exception transitions cleanly to failed without throwing on calling thread.
      {
        std::promise<void> done_p;
        auto done_f = done_p.get_future();
        model::AsyncPreviewFetch af;
        af.start([&](const std::atomic<bool>&) -> fs::path {
          done_p.set_value();
          throw std::runtime_error("simulated offline curl error");
        });
        done_f.wait();
        while (!af.is_done()) std::this_thread::yield();
        fs::path out;
        std::string err;
        require(af.try_take(out, &err), "failed fetch reports done");
        require(out.empty() && err.find("simulated offline curl error") != std::string::npos,
                "failed fetch returns empty path and error message");
      }

      // 4c. Early destruction / reset sets stop token and interrupts worker promptly (zero use-after-free).
      {
        std::atomic<bool> saw_stop{false};
        std::promise<void> started;
        auto started_f = started.get_future();
        const auto t0 = std::chrono::steady_clock::now();
        {
          model::AsyncPreviewFetch af;
          af.start([&](const std::atomic<bool>& stop) -> fs::path {
            started.set_value();
            while (!stop.load(std::memory_order_acquire)) std::this_thread::yield();
            saw_stop.store(true, std::memory_order_release);
            return {};
          });
          started_f.wait();
          af.reset();
        }
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        require(saw_stop.load(std::memory_order_acquire), "reset() signaled stop token and joined worker cleanly");
        require(elapsed_ms < 2000, "reset() interrupted worker promptly without stalling");
      }

      // 4d. Interruptible subprocess cancel via AsyncPreviewFetch::reset() kills child promptly.
      {
        std::atomic<bool> pre_cancel{true};
        require(os::run_subprocess_stdin({"nonexistent_cmd_never_spawned"}, nullptr, 0, &pre_cancel) == -1,
                "pre-cancelled run_subprocess_stdin returns -1 without spawning");
#ifndef _WIN32
        std::promise<void> started;
        auto started_f = started.get_future();
        const auto t0 = std::chrono::steady_clock::now();
        int exit_code = 0;
        {
          model::AsyncPreviewFetch af;
          af.start([&](const std::atomic<bool>& stop) -> fs::path {
            os::Process proc({"sleep", "30"}, true, false);
            started.set_value();
            exit_code = proc.finish(0, &stop);
            return {};
          });
          started_f.wait();
          af.reset();
        }
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        require(exit_code == -1, "cancelled subprocess returns -1");
        require(elapsed_ms < 2000, "cancelled subprocess killed & reaped promptly");
#endif
      }
    }
  });
}
