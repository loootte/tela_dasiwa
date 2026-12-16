#include "check.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "models/h3/tae.h"
#include "synth_safetensors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int k_latent_c = 24;
constexpr std::array<int, 3> k_stage_c = {256, 128, 64};
constexpr std::array<int, 3> k_stage_out_c = {128, 64, 64};
constexpr std::array<int, 3> k_tgrow_stride = {1, 2, 2};

float det_weight(std::uint64_t seed, std::size_t idx, float scale) {
  std::uint64_t x = seed + idx * 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  x ^= (x >> 31);
  const double u = double(x & 0xFFFFFFu) / double(0x1000000u);
  return float((u * 2.0 - 1.0) * scale);
}

struct OracleConv {
  int k = 0, c = 0, r = 0, s = 0;
  std::vector<float> w;
  std::vector<float> b;
};

struct OracleNet {
  OracleConv stem;
  std::array<std::array<std::array<OracleConv, 3>, 3>, 3> blocks;
  std::array<OracleConv, 3> tgrow_1x;
  std::array<OracleConv, 3> tgrow_2x;
  std::array<OracleConv, 3> down;
  OracleConv head;
};

std::vector<float> conv2d_ref(const std::vector<float>& x, int h, int w_sp, const OracleConv& conv, int pad) {
  std::vector<float> y(std::size_t(conv.k) * h * w_sp, 0.f);
  for (int oc = 0; oc < conv.k; ++oc) {
    const float bias = conv.b.empty() ? 0.f : conv.b[oc];
    for (int oy = 0; oy < h; ++oy) {
      for (int ox = 0; ox < w_sp; ++ox) {
        double acc = bias;
        for (int ic = 0; ic < conv.c; ++ic) {
          for (int ky = 0; ky < conv.r; ++ky) {
            const int iy = oy + ky - pad;
            if (iy < 0 || iy >= h) continue;
            for (int kx = 0; kx < conv.s; ++kx) {
              const int ix = ox + kx - pad;
              if (ix < 0 || ix >= w_sp) continue;
              const float xv = x[(std::size_t(ic) * h + iy) * w_sp + ix];
              const float wv = conv.w[((std::size_t(oc) * conv.c + ic) * conv.r + ky) * conv.s + kx];
              acc += double(xv) * double(wv);
            }
          }
        }
        y[(std::size_t(oc) * h + oy) * w_sp + ox] = float(acc);
      }
    }
  }
  return y;
}

std::vector<std::uint8_t> oracle_decode_video(const OracleNet& net, const std::vector<float>& denoised, int vt, int h,
                                              int w, int s1_stride, int s2_stride) {
  const int t_up = s1_stride * s2_stride;
  const std::size_t hw = std::size_t(h) * w;
  std::vector<std::vector<float>> frames(static_cast<std::size_t>(vt));
  for (int t = 0; t < vt; ++t) {
    frames[std::size_t(t)].resize(std::size_t(k_latent_c) * hw);
    for (int c = 0; c < k_latent_c; ++c)
      for (std::size_t i = 0; i < hw; ++i)
        frames[std::size_t(t)][std::size_t(c) * hw + i] =
            std::tanh(denoised[(std::size_t(c) * vt + t) * hw + i] / 3.f) * 3.f;
    frames[std::size_t(t)] = conv2d_ref(frames[std::size_t(t)], h, w, net.stem, 1);
    for (float& v : frames[std::size_t(t)]) v = std::max(0.f, v);
  }

  for (int s = 0; s < 3; ++s) {
    const int sh = h << s, sw = w << s, c = k_stage_c[s];
    const std::size_t shw = std::size_t(sh) * sw;
    for (int b = 0; b < 3; ++b) {
      std::vector<std::vector<float>> next_frames(frames.size());
      for (std::size_t t = 0; t < frames.size(); ++t) {
        std::vector<float> cat(std::size_t(c * 2) * shw, 0.f);
        std::copy(frames[t].begin(), frames[t].end(), cat.begin());
        if (t > 0) std::copy(frames[t - 1].begin(), frames[t - 1].end(), cat.begin() + std::ptrdiff_t(c * shw));
        std::vector<float> h0 = conv2d_ref(cat, sh, sw, net.blocks[s][b][0], 1);
        for (float& v : h0) v = std::max(0.f, v);
        std::vector<float> h1 = conv2d_ref(h0, sh, sw, net.blocks[s][b][1], 1);
        for (float& v : h1) v = std::max(0.f, v);
        std::vector<float> h2 = conv2d_ref(h1, sh, sw, net.blocks[s][b][2], 1);
        for (std::size_t i = 0; i < h2.size(); ++i) h2[i] = std::max(0.f, h2[i] + frames[t][i]);
        next_frames[t] = std::move(h2);
      }
      frames = std::move(next_frames);
    }
    const int uh = sh * 2, uw = sw * 2;
    const int ts = (s == 1) ? s1_stride : (s == 2 ? s2_stride : 1);
    const OracleConv& tgw = (ts == 2) ? net.tgrow_2x[s] : net.tgrow_1x[s];
    std::vector<std::vector<float>> next_frames;
    next_frames.reserve(frames.size() * std::size_t(ts));
    for (const auto& f : frames) {
      std::vector<float> up(std::size_t(c) * uh * uw);
      for (int ch = 0; ch < c; ++ch)
        for (int oy = 0; oy < uh; ++oy)
          for (int ox = 0; ox < uw; ++ox)
            up[(std::size_t(ch) * uh + oy) * uw + ox] = f[(std::size_t(ch) * sh + (oy / 2)) * sw + (ox / 2)];
      std::vector<float> tg = conv2d_ref(up, uh, uw, tgw, 0);
      const std::size_t sub_elems = std::size_t(c) * uh * uw;
      for (int sub = 0; sub < ts; ++sub) {
        std::vector<float> slice(tg.begin() + std::ptrdiff_t(sub * sub_elems),
                                 tg.begin() + std::ptrdiff_t((sub + 1) * sub_elems));
        next_frames.push_back(conv2d_ref(slice, uh, uw, net.down[s], 1));
      }
    }
    frames = std::move(next_frames);
  }

  const int chunk_f = 5 * t_up, trim = t_up - 1;
  const int oh = h * 8, ow = w * 8, rh = h * 16, rw = w * 16;
  std::vector<std::uint8_t> out;
  for (int i = 0; i < int(frames.size()); ++i) {
    if (vt > 1 && (i % chunk_f) < trim) continue;
    auto cur = frames[std::size_t(i)];
    for (float& v : cur) v = std::max(0.f, v);
    std::vector<float> head = conv2d_ref(cur, oh, ow, net.head, 1);
    const std::size_t base = out.size();
    out.resize(base + std::size_t(rh) * rw * 3);
    for (int oy = 0; oy < rh; ++oy) {
      for (int ox = 0; ox < rw; ++ox) {
        const int iy = oy / 2, ix = ox / 2, sub = (oy & 1) * 2 + (ox & 1);
        for (int ch = 0; ch < 3; ++ch) {
          const float v = std::clamp(head[(std::size_t(ch * 4 + sub) * oh + iy) * ow + ix], 0.f, 1.f);
          out[base + (std::size_t(oy) * rw + ox) * 3 + ch] = static_cast<std::uint8_t>(v * 255.f + 0.5f);
        }
      }
    }
  }
  return out;
}

OracleNet build_synth_taeh3(const fs::path& file, const fs::path& int8_file = {}) {
  test_synth::StBuilder sb;
  test_synth::StBuilder sb_i8;
  const bool write_i8 = !int8_file.empty();
  OracleNet net;
  std::uint64_t seed = 101;

  auto quantize_per_channel = [&](const std::string& w_name, int k, int c, int r, int s, const std::vector<float>& w) {
    const std::size_t row_elems = std::size_t(c) * std::size_t(r) * std::size_t(s);
    std::vector<std::int8_t> q(w.size());
    std::vector<float> scales(static_cast<std::size_t>(k), 0.f);
    for (int o = 0; o < k; ++o) {
      const std::size_t base = std::size_t(o) * row_elems;
      float amax = 0.f;
      for (std::size_t i = 0; i < row_elems; ++i) amax = std::max(amax, std::fabs(w[base + i]));
      const float sc = amax > 0.f ? (amax / 127.f) : 1.f;
      scales[std::size_t(o)] = sc;
      for (std::size_t i = 0; i < row_elems; ++i)
        q[base + i] = static_cast<std::int8_t>(std::clamp(int(std::lround(w[base + i] / sc)), -127, 127));
    }
    sb_i8.add_i8(w_name, {k, c, r, s}, q);
    sb_i8.add_f32(w_name + "_scale", {k}, scales);
  };

  auto make_conv = [&](const std::string& w_name, const std::string& b_name, int k, int c, int r, int s, float sc,
                       float bias_off = 0.f) {
    OracleConv oc{.k = k, .c = c, .r = r, .s = s};
    oc.w.resize(std::size_t(k) * c * r * s);
    for (std::size_t i = 0; i < oc.w.size(); ++i) oc.w[i] = det_weight(seed, i, sc);
    seed += 17;
    sb.add_f16(w_name, {k, c, r, s}, oc.w);
    if (write_i8) quantize_per_channel(w_name, k, c, r, s, oc.w);
    if (!b_name.empty()) {
      oc.b.resize(k);
      for (int i = 0; i < k; ++i) oc.b[i] = det_weight(seed, i, 0.05f) + bias_off;
      seed += 13;
      sb.add_f16(b_name, {k}, oc.b);
      if (write_i8) sb_i8.add_f16(b_name, {k}, oc.b);
    }
    return oc;
  };

  net.stem = make_conv("decoder.1.weight", "decoder.1.bias", 256, k_latent_c, 3, 3, 0.04f);
  constexpr std::array<int, 3> k_block_base = {3, 9, 15};
  constexpr std::array<int, 3> k_tgrow_idx = {7, 13, 19};
  constexpr std::array<int, 3> k_down_idx = {8, 14, 20};
  for (int s = 0; s < 3; ++s) {
    const int c = k_stage_c[s];
    for (int b = 0; b < 3; ++b) {
      const std::string pfx = "decoder." + std::to_string(k_block_base[s] + b) + ".conv.";
      net.blocks[s][b][0] = make_conv(pfx + "0.weight", pfx + "0.bias", c, c * 2, 3, 3, 0.015f);
      net.blocks[s][b][1] = make_conv(pfx + "2.weight", pfx + "2.bias", c, c, 3, 3, 0.015f);
      net.blocks[s][b][2] = make_conv(pfx + "4.weight", pfx + "4.bias", c, c, 3, 3, 0.015f);
    }
    const int st = k_tgrow_stride[s];
    std::vector<float> full_tg(std::size_t(c * st) * c);
    for (std::size_t i = 0; i < full_tg.size(); ++i) full_tg[i] = det_weight(seed, i, 0.03f);
    seed += 19;
    const std::string tg_name = "decoder." + std::to_string(k_tgrow_idx[s]) + ".conv.weight";
    sb.add_f16(tg_name, {c * st, c, 1, 1}, full_tg);
    if (write_i8) quantize_per_channel(tg_name, c * st, c, 1, 1, full_tg);
    net.tgrow_1x[s] = OracleConv{.k = c, .c = c, .r = 1, .s = 1};
    net.tgrow_1x[s].w.assign(full_tg.begin() + std::ptrdiff_t((st - 1) * c * c), full_tg.end());
    if (st == 2) net.tgrow_2x[s] = OracleConv{.k = c * 2, .c = c, .r = 1, .s = 1, .w = full_tg};
    net.down[s] = make_conv("decoder." + std::to_string(k_down_idx[s]) + ".weight", "", k_stage_out_c[s], c, 3, 3, 0.02f);
  }
  net.head = make_conv("decoder.22.weight", "decoder.22.bias", 12, 64, 3, 3, 0.08f, 0.5f);
  sb.write(file);
  if (write_i8) sb_i8.write(int8_file);
  return net;
}

}

int main() {
  return check::run("h3_tae_gpu", [] {
    const fs::path dir = fs::temp_directory_path() / "tela_test_h3_tae_gpu";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const fs::path ckpt = dir / "taeh3.safetensors";
    const fs::path ckpt_i8 = dir / "taeh3_decoder_int8.safetensors";
    const OracleNet net = build_synth_taeh3(ckpt, ckpt_i8);

    auto dec = tela::tae::Decoder::load(ckpt, 0);
    check::require(dec != nullptr, "tae decoder loaded");
    check::require(tela::tae::Decoder::is_taeh3_file(ckpt_i8), "INT8 taeh3 checkpoint passes is_taeh3_file");
    auto dec_i8 = tela::tae::Decoder::load(ckpt_i8, 0);
    check::require(dec_i8 != nullptr, "INT8 tae decoder loaded");

    const int vt = 7, h = 2, w = 2;
    std::vector<float> latent(std::size_t(k_latent_c) * vt * h * w);
    for (std::size_t i = 0; i < latent.size(); ++i) latent[i] = det_weight(999, i, 1.5f);

    tela::gpu::Stream stream = tela::gpu::Stream::create(true);
    tela::Arena dev_latent;
    dev_latent.resize(latent.size() * sizeof(float));
    auto* d_lat = reinterpret_cast<float*>(dev_latent.at(0));
    CUDA_CHECK(cudaMemcpyAsync(d_lat, latent.data(), latent.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    struct Case { float fps; int s1, s2, want_frames; };
    const std::array<Case, 3> cases = {{{7.5f, 1, 1, 7}, {13.f, 2, 1, 12}, {24.f, 2, 2, 22}}};
    for (const Case& c : cases) {
      const tela::tae::VideoResult vr1 = dec->decode_video(d_lat, true, vt, h, w, c.fps, stream.get());
      check::require(vr1.rgb != nullptr && vr1.frame_count == c.want_frames && vr1.width == w * 16 &&
                         vr1.height == h * 16,
                     "decode_video output shape matches H3 cadence");
      const std::size_t nbytes = std::size_t(vr1.frame_count) * vr1.width * vr1.height * 3;
      const std::vector<std::uint8_t> gpu_rgb(vr1.rgb, vr1.rgb + nbytes);
      const std::vector<std::uint8_t> ref_rgb = oracle_decode_video(net, latent, vt, h, w, c.s1, c.s2);
      check::require(gpu_rgb.size() == ref_rgb.size(), "gpu and oracle byte count match");
      int max_diff = 0;
      for (std::size_t i = 0; i < ref_rgb.size(); ++i)
        max_diff = std::max(max_diff, std::abs(int(gpu_rgb[i]) - int(ref_rgb[i])));
      check::require(max_diff <= 2, "decode_video matches fp32 oracle within <= 2/255");

      const tela::tae::VideoResult vr2 = dec->decode_video(d_lat, true, vt, h, w, c.fps, stream.get());
      check::require(vr2.rgb != nullptr && vr2.frame_count == vr1.frame_count &&
                         std::equal(gpu_rgb.begin(), gpu_rgb.end(), vr2.rgb),
                     "CUDA graph replay is bit-exact with capture run");
    }

    const tela::tae::VideoResult sub6 = dec->decode_video(d_lat, true, vt, h, w, 6.f, stream.get());
    check::require(sub6.rgb != nullptr && sub6.frame_count == 6 && sub6.fps > 5.5f && sub6.fps < 7.f,
                   "custom 6 fps subsampling");
    const tela::tae::VideoResult sub15 = dec->decode_video(d_lat, true, vt, h, w, 15.f, stream.get());
    check::require(sub15.rgb != nullptr && sub15.frame_count == 14 && sub15.fps > 14.f && sub15.fps < 16.5f,
                   "custom 15 fps subsampling");
    const tela::tae::VideoResult still = dec->decode_video(d_lat, true, 1, h, w, 24.f, stream.get());
    check::require(still.rgb != nullptr && still.frame_count == 1 && still.fps == 0.f, "still video_t=1 decode");
    const tela::tae::VideoResult host_vid = dec->decode_video(latent.data(), false, vt, h, w, 7.5f, nullptr);
    check::require(host_vid.rgb != nullptr && host_vid.frame_count == 7, "host latent default-stream decode");

    // Exercise multi-chunk temporal carry (need_carry == true) AND double-buffered async D2H overlap (sub_idx >= 2)
    // across both CUDA Graph capture/replay and --cuda-graph off against the exact FP32 oracle.
    {
      const std::vector<std::uint8_t> ref_24 = oracle_decode_video(net, latent, vt, h, w, 2, 2);
      const tela::tae::DecodeOptions chunked_graph{.allow_cuda_graph = true, .max_batch_t = 2, .max_tail_b = 1};
      const tela::tae::VideoResult cg1 = dec->decode_video(d_lat, true, vt, h, w, 24.f, stream.get(), chunked_graph);
      check::require(cg1.rgb != nullptr && cg1.frame_count == 22, "chunked+double-buffered 24fps shape");
      const std::size_t nbytes = std::size_t(cg1.frame_count) * cg1.width * cg1.height * 3;
      const std::vector<std::uint8_t> cg1_rgb(cg1.rgb, cg1.rgb + nbytes);
      int max_diff = 0;
      for (std::size_t i = 0; i < ref_24.size(); ++i)
        max_diff = std::max(max_diff, std::abs(int(cg1_rgb[i]) - int(ref_24[i])));
      check::require(max_diff <= 2, "chunked+double-buffered graph decode matches fp32 oracle within <= 2/255");

      const tela::tae::VideoResult cg2 = dec->decode_video(d_lat, true, vt, h, w, 24.f, stream.get(), chunked_graph);
      check::require(cg2.rgb != nullptr && std::equal(cg1_rgb.begin(), cg1_rgb.end(), cg2.rgb),
                     "chunked+double-buffered CUDA graph replay is bit-exact");

      const tela::tae::DecodeOptions chunked_nograph{.allow_cuda_graph = false, .max_batch_t = 2, .max_tail_b = 1};
      const tela::tae::VideoResult ng = dec->decode_video(d_lat, true, vt, h, w, 24.f, stream.get(), chunked_nograph);
      check::require(ng.rgb != nullptr && std::equal(cg1_rgb.begin(), cg1_rgb.end(), ng.rgb),
                     "chunked+double-buffered --cuda-graph off matches graph output");
    }

    // VRAM budget guard: 0 and tight budgets must reject cleanly without crashing.
    {
      const tela::tae::DecodeOptions zero_budget{.allow_cuda_graph = false, .max_vram_bytes = 0};
      check::require(!check::error_of([&] {
                       (void)dec->decode_video(d_lat, true, vt, h, w, 24.f, stream.get(), zero_budget);
                     }).empty(),
                     "zero max_vram_bytes budget rejects cleanly");
      const tela::tae::DecodeOptions tight{.allow_cuda_graph = false, .max_vram_bytes = 1024};
      check::require(!check::error_of([&] {
                       (void)dec->decode_video(d_lat, true, vt, h, w, 24.f, stream.get(), tight);
                     }).empty(),
                     "tight max_vram_bytes budget rejects cleanly");
    }

    dec->release_gpu();
    const tela::tae::VideoResult after_rel = dec->decode_video(latent.data(), false, vt, h, w, 7.5f, stream.get());
    const std::vector<std::uint8_t> ref_1x = oracle_decode_video(net, latent, vt, h, w, 1, 1);
    check::require(after_rel.rgb != nullptr && after_rel.frame_count == 7, "decode_video after release_gpu");
    int max_diff = 0;
    for (std::size_t i = 0; i < ref_1x.size(); ++i)
      max_diff = std::max(max_diff, std::abs(int(after_rel.rgb[i]) - int(ref_1x[i])));
    check::require(max_diff <= 2, "decode_video after release_gpu matches oracle");

    // Verify per-channel INT8 + *_scale checkpoint matches FP16 GPU output tightly across full 24 fps decode.
    {
      const tela::tae::VideoResult fp16_24 = dec->decode_video(d_lat, true, vt, h, w, 24.f, stream.get());
      const std::size_t nbytes = std::size_t(fp16_24.frame_count) * fp16_24.width * fp16_24.height * 3;
      const std::vector<std::uint8_t> fp16_rgb(fp16_24.rgb, fp16_24.rgb + nbytes);

      const tela::tae::VideoResult i8_24 = dec_i8->decode_video(d_lat, true, vt, h, w, 24.f, stream.get());
      check::require(i8_24.rgb != nullptr && i8_24.frame_count == fp16_24.frame_count &&
                         i8_24.width == fp16_24.width && i8_24.height == fp16_24.height,
                     "INT8 24fps decode output shape matches FP16");
      int i8_max_diff = 0;
      double i8_mae = 0.0;
      for (std::size_t i = 0; i < nbytes; ++i) {
        const int d = std::abs(int(i8_24.rgb[i]) - int(fp16_rgb[i]));
        i8_max_diff = std::max(i8_max_diff, d);
        i8_mae += double(d);
      }
      i8_mae /= double(nbytes);
      check::require(i8_max_diff <= 4 && i8_mae <= 1.0,
                     "INT8 + *_scale GPU decode matches FP16 tightly (max_diff=" + std::to_string(i8_max_diff) +
                         ", mae=" + std::to_string(i8_mae) + ")");
      dec_i8->release_gpu();
    }

    fs::remove_all(dir);
  });
}
