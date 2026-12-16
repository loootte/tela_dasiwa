#include "models/h3/tae.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/conv/conv.h"
#include "models/common/graph.h"
#include "models/h3/kernels/tae.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::tae {
namespace {

constexpr int k_latent_c = 24;
constexpr int k_stages = 3;
constexpr int k_blocks_per_stage = 3;
constexpr std::array<int, k_stages> k_stage_c = {256, 128, 64};
constexpr std::array<int, k_stages> k_stage_out_c = {128, 64, 64};
constexpr std::array<int, k_stages> k_tgrow_stride = {1, 2, 2};
constexpr int k_head_raw_c = 12;
constexpr int k_head_pad_c = 16;
constexpr std::size_t k_batch_scratch_budget_bytes = std::size_t(256) << 20;
constexpr std::size_t k_tail_subbatch_budget_bytes = std::size_t(64) << 20;
constexpr conv::Path k_conv_path = conv::Path::fast;

struct MemBlockWeights {
  conv::Weight conv0;
  conv::Weight conv2;
  conv::Weight conv4;
};

struct StageWeights {
  std::array<MemBlockWeights, k_blocks_per_stage> blocks;
  conv::Weight tgrow_1x;
  conv::Weight tgrow_2x;
  bool has_tgrow_2x = false;
  conv::Weight down;
};

struct HostConv {
  int k = 0, c = 0, r = 0, s = 0;
  std::vector<__half> weight;
  std::vector<__half> bias;
};

struct TemporalPlan {
  int s1_stride = 1;
  int s2_stride = 1;
  int t_upscale = 1;
  int total_in_t = 0;
  std::vector<int> kept_raw;
  float out_fps = 0.f;
};

struct GraphKey {
  int device = 0, video_t = 0, h_lat = 0, w_lat = 0, total_in_t = 0, chunk_b = 0, tail_b = 0;
  int s1_stride = 1, s2_stride = 1, n_keep = 0;
  std::uint64_t idx_gen = 0;
  std::uintptr_t denoised_ptr = 0, scratch_ptr = 0, weights_ptr = 0, idx_ptr = 0, host_dst_ptr = 0, stream_ptr = 0;
  bool operator==(const GraphKey&) const = default;
};

int h3_full_frames(int video_t) noexcept {
  if (video_t <= 1) return std::max(0, video_t);
  return ((video_t - 1) / 5) * 17 + ((video_t - 1) % 5) * 4 + 1;
}

TemporalPlan plan_temporal(int video_t, float target_fps) {
  TemporalPlan p;
  p.total_in_t = video_t;
  if (video_t <= 1) {
    p.kept_raw = {0};
    p.out_fps = 0.f;
    return p;
  }
  const float want_fps = (target_fps <= 0.f || target_fps >= 24.f) ? 24.f : std::max(1.f, target_fps);
  if (want_fps <= 7.5f) p.s1_stride = 1, p.s2_stride = 1, p.t_upscale = 1;
  else if (want_fps <= 13.5f) p.s1_stride = 2, p.s2_stride = 1, p.t_upscale = 2;
  else p.s1_stride = 2, p.s2_stride = 2, p.t_upscale = 4;

  const int raw_n = video_t * p.t_upscale;
  const int chunk_frames = 5 * p.t_upscale;
  const int trim = p.t_upscale - 1;
  std::vector<int> kept_h3;
  kept_h3.reserve(std::size_t(raw_n));
  for (int i = 0; i < raw_n; ++i)
    if ((i % chunk_frames) >= trim) kept_h3.push_back(i);
  if (kept_h3.empty()) kept_h3.push_back(raw_n - 1);

  const int full_f = h3_full_frames(video_t);
  const float clip_s = float(full_f) / 24.f;
  const float native_fps = clip_s > 0.f ? float(kept_h3.size()) / clip_s : 24.f;
  if (want_fps >= native_fps - 0.5f || kept_h3.size() <= 1) {
    p.kept_raw = std::move(kept_h3);
    p.out_fps = (p.t_upscale == 4) ? 24.f : native_fps;
  } else {
    const int n_out = std::clamp(int(std::lround(clip_s * want_fps)), 1, int(kept_h3.size()));
    p.kept_raw.reserve(std::size_t(n_out));
    for (int k = 0; k < n_out; ++k) {
      const int idx = (n_out == 1) ? 0 : int(std::lround(double(k) * double(kept_h3.size() - 1) / double(n_out - 1)));
      p.kept_raw.push_back(kept_h3[std::size_t(std::clamp(idx, 0, int(kept_h3.size()) - 1))]);
    }
    p.out_fps = (n_out <= 1 || clip_s <= 0.f) ? 0.f : float(n_out) / clip_s;
  }
  return p;
}

std::vector<__half> read_tensor_fp16(const Safetensors& st, const std::string& name,
                                     std::initializer_list<std::int64_t> want_shape) {
  expect_float(st, name, want_shape);
  return read_as<__half>(st, name);
}

std::vector<__half> read_weight_fp16(const Safetensors& st, const std::string& name, int k, int c, int r, int s) {
  const TensorView& v = st.at(name);
  if (v.dtype == Dtype::i8) {
    expect_tensor(st, name, Dtype::i8, {k, c, r, s});
    const std::string scale_name = name + "_scale";
    if (!st.has(scale_name))
      throw std::runtime_error("tae: INT8 weight '" + name + "' is missing scale tensor '" + scale_name + "'");
    const TensorView& sv = expect_tensor(st, scale_name, Dtype::f32, {k});
    const std::size_t row_elems = std::size_t(c) * std::size_t(r) * std::size_t(s);
    const std::size_t total_elems = std::size_t(k) * row_elems;
    if (v.bytes != total_elems)
      throw std::runtime_error("tae: INT8 weight '" + name + "' byte size mismatch");
    if (sv.bytes != std::size_t(k) * sizeof(float))
      throw std::runtime_error("tae: INT8 scale '" + scale_name + "' byte size mismatch");
    std::vector<float> scales(static_cast<std::size_t>(k));
    std::memcpy(scales.data(), sv.data, scales.size() * sizeof(float));
    for (int o = 0; o < k; ++o) {
      if (!std::isfinite(scales[std::size_t(o)]))
        throw std::runtime_error("tae: non-finite scale in '" + scale_name + "'");
    }
    const auto* q = reinterpret_cast<const std::int8_t*>(v.data);
    std::vector<__half> out(total_elems);
    for (int o = 0; o < k; ++o) {
      const float sc = scales[std::size_t(o)];
      const std::size_t base = std::size_t(o) * row_elems;
      for (std::size_t i = 0; i < row_elems; ++i) out[base + i] = __float2half(float(q[base + i]) * sc);
    }
    return out;
  }
  expect_float(st, name, {k, c, r, s});
  return read_as<__half>(st, name);
}

bool is_valid_tae_weight(const Safetensors& st, std::string_view name, std::int64_t k, std::int64_t c) {
  if (!st.has(name)) return false;
  const TensorView& v = st.at(name);
  if (v.shape.size() != 4 || v.shape[0] != k || v.shape[1] != c) return false;
  if (is_float_dtype(v.dtype)) return true;
  if (v.dtype != Dtype::i8) return false;
  const std::string scale_name = std::string(name) + "_scale";
  if (!st.has(scale_name)) return false;
  const TensorView& sv = st.at(scale_name);
  return sv.dtype == Dtype::f32 && sv.shape.size() == 1 && sv.shape[0] == k;
}

HostConv load_conv(const Safetensors& st, const std::string& w_name, const std::string& b_name, int k, int c, int r,
                   int s) {
  HostConv hc{.k = k, .c = c, .r = r, .s = s, .weight = read_weight_fp16(st, w_name, k, c, r, s)};
  if (!b_name.empty()) hc.bias = read_tensor_fp16(st, b_name, {k});
  return hc;
}

HostConv slice_tgrow_last(const HostConv& full, int c, int stride) {
  HostConv hc{.k = c, .c = c, .r = 1, .s = 1};
  const std::size_t slice_elems = std::size_t(c) * c;
  const std::size_t offset = std::size_t(stride - 1) * slice_elems;
  hc.weight.assign(full.weight.begin() + std::ptrdiff_t(offset), full.weight.end());
  return hc;
}

HostConv load_head_padded16(const Safetensors& st, const std::string& w_name, const std::string& b_name, int c) {
  std::vector<__half> raw_w = read_weight_fp16(st, w_name, k_head_raw_c, c, 3, 3);
  std::vector<__half> raw_b = read_tensor_fp16(st, b_name, {k_head_raw_c});
  HostConv hc{.k = k_head_pad_c, .c = c, .r = 3, .s = 3};
  hc.weight.assign(std::size_t(k_head_pad_c) * c * 9, __float2half(0.f));
  std::memcpy(hc.weight.data(), raw_w.data(), raw_w.size() * sizeof(__half));
  hc.bias.assign(k_head_pad_c, __float2half(0.f));
  std::memcpy(hc.bias.data(), raw_b.data(), raw_b.size() * sizeof(__half));
  return hc;
}

struct HostWeights {
  HostConv stem;
  std::array<std::array<std::array<HostConv, 3>, k_blocks_per_stage>, k_stages> blocks;
  std::array<HostConv, k_stages> tgrow_1x;
  std::array<HostConv, k_stages> tgrow_2x;
  std::array<HostConv, k_stages> down;
  HostConv head;
};

HostWeights read_host_weights(const std::filesystem::path& checkpoint) {
  const Safetensors st(checkpoint);
  HostWeights hw;
  hw.stem = load_conv(st, "decoder.1.weight", "decoder.1.bias", k_stage_c[0], k_latent_c, 3, 3);
  constexpr std::array<int, k_stages> k_block_base = {3, 9, 15};
  constexpr std::array<int, k_stages> k_tgrow_idx = {7, 13, 19};
  constexpr std::array<int, k_stages> k_down_idx = {8, 14, 20};
  for (int s = 0; s < k_stages; ++s) {
    const int c = k_stage_c[s];
    for (int b = 0; b < k_blocks_per_stage; ++b) {
      const std::string pfx = "decoder." + std::to_string(k_block_base[s] + b) + ".conv.";
      hw.blocks[s][b][0] = load_conv(st, pfx + "0.weight", pfx + "0.bias", c, c * 2, 3, 3);
      hw.blocks[s][b][1] = load_conv(st, pfx + "2.weight", pfx + "2.bias", c, c, 3, 3);
      hw.blocks[s][b][2] = load_conv(st, pfx + "4.weight", pfx + "4.bias", c, c, 3, 3);
    }
    const int st_t = k_tgrow_stride[s];
    HostConv full_tg = load_conv(st, "decoder." + std::to_string(k_tgrow_idx[s]) + ".conv.weight", "", c * st_t, c, 1, 1);
    if (st_t > 1) {
      hw.tgrow_1x[s] = slice_tgrow_last(full_tg, c, st_t);
      hw.tgrow_2x[s] = std::move(full_tg);
    } else {
      hw.tgrow_1x[s] = std::move(full_tg);
    }
    hw.down[s] = load_conv(st, "decoder." + std::to_string(k_down_idx[s]) + ".weight", "", k_stage_out_c[s], c, 3, 3);
  }
  hw.head = load_head_padded16(st, "decoder.22.weight", "decoder.22.bias", k_stage_out_c[k_stages - 1]);
  return hw;
}

std::size_t conv_weight_slot(const HostConv& hc) {
  return hc.k > 0 ? round_up(conv::weight_bytes(conv::Format::fp16, hc.k, 1, hc.r, hc.s, hc.c), 256) : 0;
}

std::size_t total_weight_bytes(const HostWeights& hw) {
  std::size_t bytes = conv_weight_slot(hw.stem) + conv_weight_slot(hw.head);
  for (int s = 0; s < k_stages; ++s) {
    for (int b = 0; b < k_blocks_per_stage; ++b)
      for (int i = 0; i < 3; ++i) bytes += conv_weight_slot(hw.blocks[s][b][i]);
    bytes += conv_weight_slot(hw.tgrow_1x[s]) + conv_weight_slot(hw.tgrow_2x[s]) + conv_weight_slot(hw.down[s]);
  }
  return bytes;
}

std::size_t max_batched_ping_elems(int h_lat, int w_lat, int batch_t, int s1_stride) noexcept {
  const std::size_t s0 = std::size_t(batch_t) * h_lat * w_lat * k_stage_c[0];
  const std::size_t s1 = std::size_t(batch_t) * (h_lat * 2) * (w_lat * 2) * k_stage_c[1];
  const std::size_t s2 = std::size_t(batch_t * s1_stride) * (h_lat * 4) * (w_lat * 4) * k_stage_c[2];
  return std::max({s0, s1, s2});
}

int pick_tail_b(int h_lat, int w_lat, int max_keep, std::size_t budget_bytes, int max_tail_b) noexcept {
  const int cap = max_tail_b > 0 ? std::min(max_keep, max_tail_b) : max_keep;
  if (cap <= 1) return 1;
  const std::size_t out_h = std::size_t(h_lat) * 8, out_w = std::size_t(w_lat) * 8;
  const std::size_t per_frame =
      round_up((out_h + 2) * (out_w + 2) * 64 * sizeof(__half), 256) + round_up(out_h * out_w * 64 * sizeof(__half), 256);
  const std::size_t tail_budget = std::min(k_tail_subbatch_budget_bytes, budget_bytes);
  const int fit = per_frame > 0 ? int(tail_budget / per_frame) : 1;
  return std::clamp(fit, 1, cap);
}

std::size_t measure_scratch_bytes(int h_lat, int w_lat, int batch_t, int s1_stride, int s2_stride, int tail_b,
                                  bool need_carry, bool need_host_slice) noexcept {
  if (h_lat <= 0 || w_lat <= 0 || batch_t <= 0) return 0;
  Bump arena = Bump::measure();
  if (need_carry) {
    for (int s = 0; s < k_stages; ++s) {
      const std::size_t elems = std::size_t(h_lat << s) * (w_lat << s) * k_stage_c[s];
      for (int b = 0; b < k_blocks_per_stage; ++b) arena.alloc<__half>(elems);
    }
  }
  const std::size_t ping_elems = max_batched_ping_elems(h_lat, w_lat, batch_t, s1_stride);
  arena.alloc<__half>(ping_elems);
  arena.alloc<__half>(ping_elems);
  const std::size_t frame_rgb_bytes = std::size_t(h_lat) * 16 * std::size_t(w_lat) * 16 * 3;
  const std::size_t slot_rgb_bytes = std::size_t(std::max(1, tail_b)) * frame_rgb_bytes;
  arena.alloc<std::uint8_t>(slot_rgb_bytes);
  arena.alloc<std::uint8_t>(slot_rgb_bytes);
  if (need_host_slice) arena.alloc<float>(std::size_t(k_latent_c) * batch_t * h_lat * w_lat);

  std::size_t peak = arena.bytes();
  {
    Bump stem_bump = arena;
    stem_bump.alloc<__half>(std::size_t(batch_t) * (h_lat + 2) * (w_lat + 2) * k_latent_c);
    peak = std::max(peak, stem_bump.bytes());
  }
  int cur_bt = batch_t;
  for (int s = 0; s < k_stages; ++s) {
    const int sh = h_lat << s, sw = w_lat << s, c = k_stage_c[s];
    {
      Bump block_bump = arena;
      block_bump.alloc<__half>(std::size_t(cur_bt) * (sh + 2) * (sw + 2) * (c * 2));
      peak = std::max(peak, block_bump.bytes());
    }
    if (s + 1 < k_stages) {
      Bump trans_bump = arena;
      const int ts = (s == 1) ? s1_stride : 1;
      trans_bump.alloc<__half>(std::size_t(cur_bt) * sh * sw * (c * ts));
      trans_bump.alloc<__half>(std::size_t(cur_bt * ts) * (sh * 2 + 2) * (sw * 2 + 2) * c);
      peak = std::max(peak, trans_bump.bytes());
      cur_bt *= ts;
    }
  }
  {
    Bump tail_bump = arena;
    const int s2 = k_stages - 1;
    const int s2h = h_lat << s2, s2w = w_lat << s2, s2c = k_stage_c[s2];
    const int oh = s2h * 2, ow = s2w * 2, oc = k_stage_out_c[s2];
    const int tb = std::max(1, tail_b);
    tail_bump.alloc<__half>(std::size_t(cur_bt) * s2h * s2w * (s2c * s2_stride));
    tail_bump.alloc<__half>(std::size_t(tb) * (oh + 2) * (ow + 2) * s2c);
    tail_bump.alloc<__half>(std::size_t(tb) * oh * ow * oc);
    peak = std::max(peak, tail_bump.bytes());
  }
  return round_up(peak, 256);
}

int pick_batch_t(int h_lat, int w_lat, const TemporalPlan& plan, std::size_t scratch_budget, bool need_host_slice,
                 int max_batch_t, int max_tail_b) noexcept {
  const int total_t = plan.total_in_t;
  const int cap_t = max_batch_t > 0 ? std::min(total_t, max_batch_t) : total_t;
  if (cap_t <= 1) return 1;
  const int total_keep = int(plan.kept_raw.size());
  const bool full_carry = cap_t < total_t;
  const int full_tb = pick_tail_b(h_lat, w_lat, total_keep, scratch_budget, max_tail_b);
  if (measure_scratch_bytes(h_lat, w_lat, cap_t, plan.s1_stride, plan.s2_stride, full_tb, full_carry,
                            need_host_slice) <= scratch_budget)
    return cap_t;
  int b = cap_t;
  while (b > 1) {
    const int chunk_keep = std::min(total_keep, b * plan.t_upscale);
    const int tb = pick_tail_b(h_lat, w_lat, chunk_keep, scratch_budget, max_tail_b);
    if (measure_scratch_bytes(h_lat, w_lat, b, plan.s1_stride, plan.s2_stride, tb, b < total_t, need_host_slice) <=
        scratch_budget)
      break;
    b = (b + 1) / 2;
  }
  return std::max(1, b);
}

}

struct Decoder::Impl {
  int device = 0;
  HostWeights host_weights;

  bool is_gpu_loaded = false;
  Arena weight_arena;
  Arena scratch_arena;
  Arena idx_arena;
  std::vector<int> cached_local_indices;
  std::vector<int> cached_chunk_keep_counts;
  std::uint64_t idx_gen = 0;
  std::unique_ptr<Pinned> pinned_rgb;
  std::size_t pinned_rgb_bytes = 0;
  std::vector<std::uint8_t> fallback_rgb;
  gpu::Stream copy_stream;
  std::array<gpu::Event, 2> compute_done;
  std::array<gpu::Event, 2> copy_done;
  model::GraphCache<GraphKey> graph_cache;

  conv::Weight stem;
  std::array<StageWeights, k_stages> stages;
  conv::Weight head;

  void ensure_weights(cudaStream_t stream) {
    if (is_gpu_loaded) return;
    const std::size_t w_bytes = total_weight_bytes(host_weights);
    std::size_t max_raw_w = 0, max_raw_b = 0;
    auto track = [&](const HostConv& hc) {
      max_raw_w = std::max(max_raw_w, hc.weight.size() * sizeof(__half));
      max_raw_b = std::max(max_raw_b, hc.bias.size() * sizeof(__half));
    };
    track(host_weights.stem);
    track(host_weights.head);
    for (int s = 0; s < k_stages; ++s) {
      for (int b = 0; b < k_blocks_per_stage; ++b)
        for (int i = 0; i < 3; ++i) track(host_weights.blocks[s][b][i]);
      track(host_weights.tgrow_1x[s]);
      track(host_weights.tgrow_2x[s]);
      track(host_weights.down[s]);
    }
    Arena stage_arena;
    stage_arena.resize(round_up(max_raw_w, 256) + round_up(max_raw_b, 256) + 256);
    Arena dst_arena;
    dst_arena.resize(w_bytes);
    gpu::StreamSyncGuard upload_sync(stream);
    Bump dst = Bump::over(dst_arena.at(0), dst_arena.capacity());

    auto upload = [&](const HostConv& hc) -> conv::Weight {
      Bump tmp = Bump::over(stage_arena.at(0), stage_arena.capacity());
      auto* d_w = tmp.alloc<__half>(hc.weight.size());
      CUDA_CHECK(cudaMemcpyAsync(d_w, hc.weight.data(), hc.weight.size() * sizeof(__half), cudaMemcpyHostToDevice,
                                 stream));
      __half* d_b = nullptr;
      if (!hc.bias.empty()) {
        d_b = tmp.alloc<__half>(hc.bias.size());
        CUDA_CHECK(cudaMemcpyAsync(d_b, hc.bias.data(), hc.bias.size() * sizeof(__half), cudaMemcpyHostToDevice,
                                   stream));
      }
      void* slot = dst.alloc<std::byte>(conv_weight_slot(hc));
      conv::Weight w = conv::weight_at(conv::Format::fp16, slot, hc.k, 1, hc.r, hc.s, hc.c);
      conv::prepare_weight(conv::Format::fp16, d_w, d_b, hc.k, hc.c, 1, hc.r, hc.s, 0, w, stream);
      return w;
    };

    stem = upload(host_weights.stem);
    for (int s = 0; s < k_stages; ++s) {
      for (int b = 0; b < k_blocks_per_stage; ++b) {
        stages[s].blocks[b].conv0 = upload(host_weights.blocks[s][b][0]);
        stages[s].blocks[b].conv2 = upload(host_weights.blocks[s][b][1]);
        stages[s].blocks[b].conv4 = upload(host_weights.blocks[s][b][2]);
      }
      stages[s].tgrow_1x = upload(host_weights.tgrow_1x[s]);
      stages[s].has_tgrow_2x = host_weights.tgrow_2x[s].k > 0;
      if (stages[s].has_tgrow_2x) stages[s].tgrow_2x = upload(host_weights.tgrow_2x[s]);
      stages[s].down = upload(host_weights.down[s]);
    }
    head = upload(host_weights.head);
    gpu::sync_setup(stream);
    upload_sync.dismiss();
    copy_stream = gpu::Stream::create(true, /*drain_on_destroy=*/true);
    compute_done = {gpu::Event::create(), gpu::Event::create()};
    copy_done = {gpu::Event::create(), gpu::Event::create()};
    graph_cache.clear();
    weight_arena = std::move(dst_arena);
    is_gpu_loaded = true;
  }

  void ensure_scratch(std::size_t need) {
    if (scratch_arena.capacity() >= need) return;
    graph_cache.clear();
    scratch_arena.resize(need);
  }

  const int* ensure_indices(const std::vector<int>& local_indices, const std::vector<int>& chunk_keep_counts,
                            cudaStream_t stream) {
    const std::size_t bytes = round_up(std::max<std::size_t>(1, local_indices.size()) * sizeof(int), 256);
    const bool resized = idx_arena.capacity() < bytes;
    if (resized) {
      graph_cache.clear();
      idx_arena.resize(bytes);
    }
    if (resized || cached_local_indices != local_indices || cached_chunk_keep_counts != chunk_keep_counts) {
      cached_local_indices = local_indices;
      cached_chunk_keep_counts = chunk_keep_counts;
      ++idx_gen;
      if (!local_indices.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(idx_arena.at(0), local_indices.data(), local_indices.size() * sizeof(int),
                                   cudaMemcpyHostToDevice, stream));
      }
    }
    return reinterpret_cast<const int*>(idx_arena.at(0));
  }

  std::uint8_t* try_pinned_rgb(std::size_t bytes) {
    if (pinned_rgb && pinned_rgb_bytes >= bytes) return reinterpret_cast<std::uint8_t*>(pinned_rgb->data());
    const std::size_t avail = os::host_mem_info().effective_available_bytes();
    if (avail > 0 && bytes > avail / 16) return nullptr;
    try {
      graph_cache.clear();
      pinned_rgb = std::make_unique<Pinned>(bytes, os::host_pin_headroom_bytes());
      pinned_rgb_bytes = bytes;
      return reinterpret_cast<std::uint8_t*>(pinned_rgb->data());
    } catch (const std::exception&) {
      pinned_rgb.reset();
      pinned_rgb_bytes = 0;
      return nullptr;
    }
  }

  void launch_body(const float* denoised, bool is_device, int video_t, int h_lat, int w_lat, const TemporalPlan& plan,
                   int chunk_b, int tail_b, const int* d_local_indices, const std::vector<int>& chunk_keep_counts,
                   std::uint8_t* host_dst, bool async_d2h, cudaStream_t stream) {
    const int total_t = plan.total_in_t;
    const bool need_carry = chunk_b < total_t;
    Bump arena = Bump::over(scratch_arena.at(0), scratch_arena.capacity());

    std::array<std::array<__half*, k_blocks_per_stage>, k_stages> carry{};
    std::array<std::array<bool, k_blocks_per_stage>, k_stages> has_carry{};
    if (need_carry) {
      for (int s = 0; s < k_stages; ++s) {
        const std::size_t elems = std::size_t(h_lat << s) * (w_lat << s) * k_stage_c[s];
        for (int b = 0; b < k_blocks_per_stage; ++b) carry[s][b] = arena.alloc<__half>(elems);
      }
    }

    const std::size_t ping_elems = max_batched_ping_elems(h_lat, w_lat, chunk_b, plan.s1_stride);
    auto* cur = arena.alloc<__half>(ping_elems);
    auto* next_cur = arena.alloc<__half>(ping_elems);
    const std::size_t frame_rgb_bytes = std::size_t(h_lat) * 16 * std::size_t(w_lat) * 16 * 3;
    const std::size_t slot_rgb_bytes = std::size_t(std::max(1, tail_b)) * frame_rgb_bytes;
    std::array<std::uint8_t*, 2> d_rgb_slots = {arena.alloc<std::uint8_t>(slot_rgb_bytes),
                                                arena.alloc<std::uint8_t>(slot_rgb_bytes)};
    float* d_host_slice = is_device ? nullptr : arena.alloc<float>(std::size_t(k_latent_c) * chunk_b * h_lat * w_lat);

    const std::size_t hw_lat = std::size_t(h_lat) * w_lat;
    int chunk_idx = 0;
    int out_frame_off = 0;
    int sub_idx = 0;
    for (int t0 = 0; t0 < total_t; t0 += chunk_b, ++chunk_idx) {
      const int bt = std::min(chunk_b, total_t - t0);
      const float* z_ptr = denoised;
      int z_begin = t0, z_vt = video_t;
      if (!is_device) {
        const std::size_t stride = std::size_t(video_t) * hw_lat;
        for (int c = 0; c < k_latent_c; ++c) {
          CUDA_CHECK(cudaMemcpyAsync(d_host_slice + std::size_t(c) * bt * hw_lat,
                                     denoised + std::size_t(c) * stride + std::size_t(t0) * hw_lat,
                                     std::size_t(bt) * hw_lat * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        z_ptr = d_host_slice, z_begin = 0, z_vt = bt;
      }

      {
        Bump stem_bump = arena;
        auto* stem_pad = stem_bump.alloc<__half>(std::size_t(bt) * (h_lat + 2) * (w_lat + 2) * k_latent_c);
        kernels::clamp_pad_latent(z_ptr, z_vt, z_begin, bt, h_lat, w_lat, stem_pad, stream);
        conv::convolve(k_conv_path, conv::Format::fp16,
                       conv::Input{.codes = stem_pad, .shape = {bt, 1, h_lat + 2, w_lat + 2, k_latent_c}}, stem, 1, 1,
                       nullptr, cur, stream);
        kernels::relu_inplace(cur, std::size_t(bt) * h_lat * w_lat * k_stage_c[0], stream);
      }

      int cur_bt = bt;
      for (int s = 0; s < k_stages; ++s) {
        const int sh = h_lat << s, sw = w_lat << s, c = k_stage_c[s];
        const std::size_t frame_elems = std::size_t(sh) * sw * c;
        const std::size_t batch_elems = std::size_t(cur_bt) * frame_elems;
        {
          Bump block_bump = arena;
          auto* pad2c = block_bump.alloc<__half>(std::size_t(cur_bt) * (sh + 2) * (sw + 2) * (c * 2));
          for (int b = 0; b < k_blocks_per_stage; ++b) {
            const auto& mb = stages[s].blocks[b];
            kernels::pad_concat_mem(cur, has_carry[s][b] ? carry[s][b] : nullptr, cur_bt, sh, sw, c, pad2c, stream);
            conv::convolve(k_conv_path, conv::Format::fp16,
                           conv::Input{.codes = pad2c, .shape = {cur_bt, 1, sh + 2, sw + 2, c * 2}}, mb.conv0, 1, 1,
                           nullptr, next_cur, stream);
            kernels::pad_nhwc(next_cur, cur_bt, sh, sw, c, true, pad2c, stream);
            conv::convolve(k_conv_path, conv::Format::fp16,
                           conv::Input{.codes = pad2c, .shape = {cur_bt, 1, sh + 2, sw + 2, c}}, mb.conv2, 1, 1, nullptr,
                           next_cur, stream);
            kernels::pad_nhwc(next_cur, cur_bt, sh, sw, c, true, pad2c, stream);
            conv::convolve(k_conv_path, conv::Format::fp16,
                           conv::Input{.codes = pad2c, .shape = {cur_bt, 1, sh + 2, sw + 2, c}}, mb.conv4, 1, 1, cur,
                           next_cur, stream);
            kernels::relu_inplace(next_cur, batch_elems, stream);
            if (need_carry && t0 + bt < total_t) {
              CUDA_CHECK(cudaMemcpyAsync(carry[s][b], cur + std::size_t(cur_bt - 1) * frame_elems,
                                         frame_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
              has_carry[s][b] = true;
            }
            std::swap(cur, next_cur);
          }
        }

        if (s + 1 < k_stages) {
          Bump trans_bump = arena;
          const int ts = (s == 1) ? plan.s1_stride : 1;
          const conv::Weight& tgw = (ts == 2 && stages[s].has_tgrow_2x) ? stages[s].tgrow_2x : stages[s].tgrow_1x;
          auto* tg_out = trans_bump.alloc<__half>(std::size_t(cur_bt) * sh * sw * (c * ts));
          conv::convolve(k_conv_path, conv::Format::fp16,
                         conv::Input{.codes = cur, .shape = {cur_bt, 1, sh, sw, c}}, tgw, 1, 1, nullptr, tg_out,
                         stream);
          auto* up_pad = trans_bump.alloc<__half>(std::size_t(cur_bt * ts) * (sh * 2 + 2) * (sw * 2 + 2) * c);
          kernels::upsample2x_pad_tgrow(tg_out, cur_bt, sh, sw, c, ts, up_pad, stream);
          cur_bt *= ts;
          conv::convolve(k_conv_path, conv::Format::fp16,
                         conv::Input{.codes = up_pad, .shape = {cur_bt, 1, sh * 2 + 2, sw * 2 + 2, c}}, stages[s].down,
                         1, 1, nullptr, next_cur, stream);
          std::swap(cur, next_cur);
        }
      }

      const int n_keep = chunk_keep_counts[std::size_t(chunk_idx)];
      if (n_keep > 0) {
        Bump tail_bump = arena;
        const int s2 = k_stages - 1;
        const int s2h = h_lat << s2, s2w = w_lat << s2, s2c = k_stage_c[s2];
        const int oh = s2h * 2, ow = s2w * 2, oc = k_stage_out_c[s2];
        const int ts2 = plan.s2_stride;
        const conv::Weight& tgw2 = (ts2 == 2 && stages[s2].has_tgrow_2x) ? stages[s2].tgrow_2x : stages[s2].tgrow_1x;
        auto* tg = tail_bump.alloc<__half>(std::size_t(cur_bt) * s2h * s2w * (s2c * ts2));
        conv::convolve(k_conv_path, conv::Format::fp16,
                       conv::Input{.codes = cur, .shape = {cur_bt, 1, s2h, s2w, s2c}}, tgw2, 1, 1, nullptr, tg, stream);
        const int alloc_tb = std::min(tail_b, n_keep);
        auto* up_pad = tail_bump.alloc<__half>(std::size_t(alloc_tb) * (oh + 2) * (ow + 2) * s2c);
        auto* down_out = tail_bump.alloc<__half>(std::size_t(alloc_tb) * oh * ow * oc);
        for (int f0 = 0; f0 < n_keep; f0 += alloc_tb, ++sub_idx) {
          const int sub_n = std::min(alloc_tb, n_keep - f0);
          const int g_off = out_frame_off + f0;
          const int slot = async_d2h ? (sub_idx & 1) : 0;
          if (async_d2h && sub_idx >= 2) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, copy_done[std::size_t(slot)].get(), 0));
          }
          kernels::upsample2x_pad_gather(tg, d_local_indices + g_off, sub_n, s2h, s2w, s2c, ts2, up_pad, stream);
          conv::convolve(k_conv_path, conv::Format::fp16,
                         conv::Input{.codes = up_pad, .shape = {sub_n, 1, oh + 2, ow + 2, s2c}}, stages[s2].down, 1, 1,
                         nullptr, down_out, stream);
          kernels::pad_nhwc(down_out, sub_n, oh, ow, oc, true, up_pad, stream);
          conv::convolve(k_conv_path, conv::Format::fp16,
                         conv::Input{.codes = up_pad, .shape = {sub_n, 1, oh + 2, ow + 2, oc}}, head, 1, 1, nullptr,
                         down_out, stream);
          kernels::pixel_shuffle2x_rgb24(down_out, sub_n, oh, ow, d_rgb_slots[std::size_t(slot)], stream);
          const std::size_t copy_bytes = std::size_t(sub_n) * frame_rgb_bytes;
          std::uint8_t* dst_slice = host_dst + std::size_t(g_off) * frame_rgb_bytes;
          if (async_d2h) {
            compute_done[std::size_t(slot)].record(stream);
            CUDA_CHECK(cudaStreamWaitEvent(copy_stream.get(), compute_done[std::size_t(slot)].get(), 0));
            CUDA_CHECK(cudaMemcpyAsync(dst_slice, d_rgb_slots[std::size_t(slot)], copy_bytes, cudaMemcpyDeviceToHost,
                                       copy_stream.get()));
            copy_done[std::size_t(slot)].record(copy_stream.get());
          } else {
            CUDA_CHECK(cudaMemcpyAsync(dst_slice, d_rgb_slots[0], copy_bytes, cudaMemcpyDeviceToHost, stream));
          }
        }
        out_frame_off += n_keep;
      }
    }
    if (async_d2h && sub_idx > 0) {
      const int last_slot = (sub_idx - 1) & 1;
      CUDA_CHECK(cudaStreamWaitEvent(stream, copy_done[std::size_t(last_slot)].get(), 0));
      if (sub_idx >= 2) CUDA_CHECK(cudaStreamWaitEvent(stream, copy_done[std::size_t(last_slot ^ 1)].get(), 0));
    }
  }

  const std::uint8_t* run_plan(const float* denoised, bool is_device, int video_t, int h_lat, int w_lat,
                               const TemporalPlan& plan, const DecodeOptions& opts, cudaStream_t stream) {
    const std::size_t w_bytes = total_weight_bytes(host_weights);
    const bool has_budget = opts.max_vram_bytes != std::numeric_limits<std::size_t>::max();
    const std::size_t scratch_budget =
        has_budget ? std::min(k_batch_scratch_budget_bytes,
                              opts.max_vram_bytes > w_bytes ? (opts.max_vram_bytes - w_bytes) : std::size_t(0))
                   : k_batch_scratch_budget_bytes;
    const bool need_host_slice = !is_device;
    const int chunk_b = pick_batch_t(h_lat, w_lat, plan, scratch_budget, need_host_slice, opts.max_batch_t, opts.max_tail_b);

    std::vector<int> local_indices;
    local_indices.reserve(plan.kept_raw.size());
    std::vector<int> chunk_keep_counts;
    int max_chunk_keep = 0;
    std::size_t cursor = 0;
    for (int t0 = 0; t0 < plan.total_in_t; t0 += chunk_b) {
      const int bt = std::min(chunk_b, plan.total_in_t - t0);
      const int raw_lo = t0 * plan.t_upscale;
      const int raw_hi = (t0 + bt) * plan.t_upscale;
      int cnt = 0;
      while (cursor < plan.kept_raw.size() && plan.kept_raw[cursor] < raw_hi) {
        if (plan.kept_raw[cursor] >= raw_lo) {
          local_indices.push_back(plan.kept_raw[cursor] - raw_lo);
          ++cnt;
        }
        ++cursor;
      }
      chunk_keep_counts.push_back(cnt);
      max_chunk_keep = std::max(max_chunk_keep, cnt);
    }

    const int tail_b = pick_tail_b(h_lat, w_lat, max_chunk_keep, scratch_budget, opts.max_tail_b);
    const std::size_t need = measure_scratch_bytes(h_lat, w_lat, chunk_b, plan.s1_stride, plan.s2_stride, tail_b,
                                                   chunk_b < plan.total_in_t, need_host_slice);
    if (has_budget && w_bytes + need > opts.max_vram_bytes) {
      throw std::runtime_error("tae: required VRAM exceeds budget");
    }

    ensure_weights(stream);
    ensure_scratch(need);
    gpu::StreamSyncGuard stream_sync(stream);
    gpu::StreamSyncGuard copy_sync(copy_stream.get());
    const int* d_idx = ensure_indices(local_indices, chunk_keep_counts, stream);

    const std::size_t rgb_bytes = std::size_t(plan.kept_raw.size()) * h_lat * 16 * w_lat * 16 * 3;
    std::uint8_t* pinned = try_pinned_rgb(rgb_bytes);
    std::uint8_t* host_dst = pinned;
    if (!host_dst) {
      fallback_rgb.resize(rgb_bytes);
      host_dst = fallback_rgb.data();
    }

    const bool async_d2h = pinned != nullptr && stream != nullptr && copy_stream.get() != nullptr;
    auto run_body = [&] {
      launch_body(denoised, is_device, video_t, h_lat, w_lat, plan, chunk_b, tail_b, d_idx, chunk_keep_counts, host_dst,
                  async_d2h, stream);
    };
    if (opts.allow_cuda_graph && is_device && stream != nullptr && pinned != nullptr) {
      const GraphKey key{
          .device = device,
          .video_t = video_t,
          .h_lat = h_lat,
          .w_lat = w_lat,
          .total_in_t = plan.total_in_t,
          .chunk_b = chunk_b,
          .tail_b = tail_b,
          .s1_stride = plan.s1_stride,
          .s2_stride = plan.s2_stride,
          .n_keep = int(plan.kept_raw.size()),
          .idx_gen = idx_gen,
          .denoised_ptr = reinterpret_cast<std::uintptr_t>(denoised),
          .scratch_ptr = reinterpret_cast<std::uintptr_t>(scratch_arena.at(0)),
          .weights_ptr = reinterpret_cast<std::uintptr_t>(weight_arena.at(0)),
          .idx_ptr = reinterpret_cast<std::uintptr_t>(d_idx),
          .host_dst_ptr = reinterpret_cast<std::uintptr_t>(host_dst),
          .stream_ptr = reinterpret_cast<std::uintptr_t>(stream),
      };
      const auto res = model::capture_or_replay(graph_cache, key, stream, run_body, /*record_cuda_graph=*/false);
      if (res.status == model::GraphReplay::fallback) run_body();
    } else {
      run_body();
    }

    gpu::sync_download(stream);
    stream_sync.dismiss();
    copy_sync.dismiss();
    return host_dst;
  }
};

Decoder::Decoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Decoder::~Decoder() { release_gpu(); }

bool Decoder::is_taeh3_file(const std::filesystem::path& path) {
  std::error_code ec;
  if (path.empty() || !std::filesystem::is_regular_file(path, ec) || ec) return false;
  try {
    const Safetensors st(path);
    return is_valid_tae_weight(st, "decoder.1.weight", 256, k_latent_c) &&
           is_valid_tae_weight(st, "decoder.22.weight", k_head_raw_c, 64) &&
           is_valid_tae_weight(st, "decoder.13.conv.weight", 256, 128);
  } catch (const std::exception&) {
    return false;
  }
}

std::unique_ptr<Decoder> Decoder::load(const std::filesystem::path& checkpoint, int device) {
  auto impl = std::make_unique<Impl>();
  impl->device = device;
  impl->host_weights = read_host_weights(checkpoint);
  return std::unique_ptr<Decoder>(new Decoder(std::move(impl)));
}

void Decoder::release_gpu() noexcept {
  if (!impl_) return;
  const gpu::NothrowDeviceGuard guard(impl_->device);
  impl_->copy_stream.reset();
  impl_->graph_cache.clear();
  impl_->compute_done = {};
  impl_->copy_done = {};
  impl_->scratch_arena.release();
  impl_->idx_arena.release();
  impl_->cached_local_indices.clear();
  impl_->cached_chunk_keep_counts.clear();
  impl_->weight_arena.release();
  impl_->pinned_rgb.reset();
  impl_->pinned_rgb_bytes = 0;
  impl_->fallback_rgb.clear();
  impl_->is_gpu_loaded = false;
}

VideoResult Decoder::decode_video(const float* denoised, bool is_device, int video_t, int h_lat, int w_lat,
                                  float target_fps, cudaStream_t stream, DecodeOptions opts) {
  TELA_CHECK(denoised && video_t > 0 && h_lat > 0 && w_lat > 0, "tae::Decoder::decode_video: invalid arguments");
  const gpu::DeviceGuard guard(impl_->device);
  const TemporalPlan plan = plan_temporal(video_t, target_fps);
  const int dw = w_lat * 16, dh = h_lat * 16, nf = int(plan.kept_raw.size());
  const std::uint8_t* rgb = impl_->run_plan(denoised, is_device, video_t, h_lat, w_lat, plan, opts, stream);
  return {.rgb = rgb, .frame_count = nf, .width = dw, .height = dh, .fps = plan.out_fps};
}

}
