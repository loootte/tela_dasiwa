#include "models/h3/dit_graph.h"
#include "models/h3/controlnet.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/perf.h"
#include "models/common/vram.h"
#include "nn/linear.h"

#include <algorithm>
#include <bit>
#include <format>
#include <memory>

namespace tela::model {

Model::Model() = default;
Model::~Model() = default;

namespace {

std::uint64_t hash_weights(const Model& model) {
  std::uint64_t h = 14695981039346656037ull;
  auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
  auto mix_ptr = [&](const void* p) { mix(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p))); };

  mix(static_cast<std::uint64_t>(model.heap.base_address()));
  mix(static_cast<std::uint64_t>(model.heap.mapped()));
  mix(static_cast<std::uint64_t>(model.branch_heap.base_address()));
  mix(static_cast<std::uint64_t>(model.branch_heap.mapped()));
  mix(model.weights.branch_generation);
  mix_ptr(model.weights.io.video_patch);
  mix_ptr(model.weights.io.audio_patch);
  mix_ptr(model.weights.io.head_adaln);
  mix_ptr(model.weights.io.video_patch_bias);
  mix_ptr(model.weights.io.audio_patch_bias);
  mix_ptr(model.weights.io.head_adaln_bias);
  mix_ptr(model.weights.head.video_w);
  mix_ptr(model.weights.head.audio_w);
  mix_ptr(model.weights.head.video_b);
  mix_ptr(model.weights.head.audio_b);

  for (const Block& blk : model.weights.blocks) {
    mix(static_cast<std::uint64_t>(blk.format));
    mix_ptr(blk.qkv.codes);
    mix_ptr(blk.qkv.scale);
    mix_ptr(blk.qkv.block_scale);
    mix_ptr(blk.qkv.codebook_lut);
    mix_ptr(blk.qkv.lora_down);
    mix_ptr(blk.qkv.lora_up);
    mix((std::uint64_t(blk.qkv.group_size) << 16) | std::uint64_t(blk.qkv.rank));
    mix_ptr(blk.out.codes);
    mix_ptr(blk.out.block_scale);
    mix_ptr(blk.out.codebook_lut);
    mix_ptr(blk.fc1.codes);
    mix_ptr(blk.fc1.block_scale);
    mix_ptr(blk.fc1.codebook_lut);
    mix_ptr(blk.fc2.codes);
    mix_ptr(blk.fc2.block_scale);
    mix_ptr(blk.fc2.codebook_lut);
    mix_ptr(blk.norm1);
    mix_ptr(blk.norm2);
    mix_ptr(blk.q_norm);
    mix_ptr(blk.k_norm);
    mix_ptr(blk.adaln);
    mix_ptr(blk.adaln_bias);
    for (int j = 0; j < 4; ++j) {
      mix_ptr(blk.branch[j].data());
      mix(static_cast<std::uint64_t>(blk.branch[j].size()));
      for (const lora::Factors& f : blk.branch[j]) mix(lora::hash(f));
    }
  }
  return h;
}

int current_graph_device(const Model& model) {
  if (model.heap.device() >= 0) return model.heap.device();
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  return dev;
}

WarmShapeKey make_warm_shape_key(const Model& model, int rows) {
  const Buffers& b = model.buffers;
  const gpu::Precision& p = model.profile.precision;
  return {current_graph_device(model), rows, b.qkv_chunk, b.head_groups, b.swiglu_chunk,
          b.swiglu_quant, p.weights, p.linear, p.dense, p.sparse, p.asym};
}

GraphKey make_graph_key(const Model& model, const layout::Layout& layout, bool has_lagged, cudaStream_t stream) {
  const Buffers& b = model.buffers;
  const gpu::Precision& p = model.profile.precision;
  return {
      .device = current_graph_device(model),
      .rows = layout.rows,
      .qkv_chunk = b.qkv_chunk,
      .head_groups = b.head_groups,
      .swiglu_chunk = b.swiglu_chunk,
      .swiglu_quant = b.swiglu_quant,
      .timesteps = b.timesteps,
      .range_count = b.range_count,
      .cfg_branch = b.qkv_cfg_branch,
      .has_lagged = has_lagged,
      .weights = p.weights,
      .linear = p.linear,
      .dense = p.dense,
      .sparse = p.sparse,
      .stream = reinterpret_cast<std::uintptr_t>(stream),
      .h_ptr = reinterpret_cast<std::uintptr_t>(b.h),
      .attn_ptr = reinterpret_cast<std::uintptr_t>(b.attn),
      .y_ptr = reinterpret_cast<std::uintptr_t>(b.y),
      .adaln_ptr = reinterpret_cast<std::uintptr_t>(b.adaln),
      .attn_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.attn_scratch),
      .out_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.out_scratch),
      .mlp_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.mlp_scratch),
      .attn_scratch_bytes = b.attn_scratch_bytes,
      .out_scratch_bytes = b.out_scratch_bytes,
      .mlp_scratch_bytes = b.mlp_scratch_bytes,
      .attn_ws_bytes = b.attn_ws_bytes,
      .rope_ptr = reinterpret_cast<std::uintptr_t>(b.rope),
      .plan_state_ptr = reinterpret_cast<std::uintptr_t>(b.plan_state),
      .plan_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.plan_scratch),
      .ref_branch_scratch_ptr = reinterpret_cast<std::uintptr_t>(b.ref_branch_scratch),
      .step_curve_ptr = reinterpret_cast<std::uintptr_t>(b.step_curve),
      .step_ranges_ptr = reinterpret_cast<std::uintptr_t>(b.step_ranges),
      .step_row_mod_ptr = reinterpret_cast<std::uintptr_t>(b.row_mod ? b.step_row_mod : nullptr),
      .qkv_stats_ptr = reinterpret_cast<std::uintptr_t>(b.qkv_stats),
      .qkv_v_peak_next_ptr = reinterpret_cast<std::uintptr_t>(b.qkv_v_peak_next),
      .weights_hash = hash_weights(model),
      .asym = p.asym,
  };
}

void stage_step_tables(const Buffers& b, int step, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(b.step_curve, b.curve + std::size_t(step) * b.timesteps * curve_dim,
                             std::size_t(b.timesteps) * curve_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(b.step_ranges, b.ranges + std::size_t(step) * b.range_count,
                             std::size_t(b.range_count) * sizeof(norm::Range), cudaMemcpyDeviceToDevice, stream));
  if (b.row_mod && b.step_row_mod && b.row_mod_stride > 0) {
    CUDA_CHECK(cudaMemcpyAsync(b.step_row_mod, b.row_mod + std::size_t(step) * b.row_mod_stride,
                               std::size_t(b.row_mod_stride) * sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream));
  }
}

struct StagingGuard {
  bool& flag;
  explicit StagingGuard(bool& f) noexcept : flag(f) { flag = true; }
  ~StagingGuard() noexcept { flag = false; }
  StagingGuard(const StagingGuard&) = delete;
  StagingGuard& operator=(const StagingGuard&) = delete;
};

bool all_qkv_stats_valid(const Buffers& b) {
  for (int blk = 0; blk < block_count; ++blk)
    if (!b.qkv_stats_valid[blk * k_qkv_branches + b.qkv_cfg_branch]) return false;
  return true;
}

}

void DitGraphCache::evict_branch(int cfg_branch) noexcept {
  evict_if([&](const GraphEntry& e) { return e.key.cfg_branch == cfg_branch; });
}

GraphGate check_graph_gate(const Model& model, const Request& request, int step, int steps, float sigma,
                           const plan::Settings& attention, cudaStream_t stream, std::uint64_t skip_block_mask) {
  if (attention.cuda_graph == plan::CudaGraph::off) return {false, perf::k_off_user};
  if (skip_block_mask != 0) return {false, k_off_slg};
  if (gpu::is_paced()) return {false, perf::k_off_gpu_limit};
  if (model.hessian_capture != nullptr) return {false, nn::k_off_hessian_capture};
  if (stream == nullptr) return {false, perf::k_off_default_stream};
  if (model.resident_blocks < block_count) return {false, perf::k_off_streamed_blocks};
  if (model.buffers.branch_streamed) return {false, k_off_streamed_branch};
  if (request.layout_no_kf.rows > 0) return {false, perf::k_off_dynamic_layout};
  if (request.spectral.active()) return {false, k_off_spectral_trace};
  if (controlnet::is_on(request, sigma)) return {false, k_off_controlnet};

  const layout::Layout& layout = request.layout;
  if (((plan::reuse_max_blocks(attention, block_count) > 0 && step >= attention.reuse_anchor) ||
       plan::ref_cache_active(attention, layout.plan)) &&
      plan::reusable_begin(layout.plan) < layout.rows) {
    return {false, k_off_reuse_cache};
  }

  const plan::Position at0{.step = step, .steps = steps, .block = 0, .blocks = block_count, .layout = &layout.plan};
  if (!plan::is_dense_step(attention, at0)) return {false, k_off_spark_reblock};

  const int ref_begin = layout.ref_video_begin;
  const int ref_end = std::min(layout.ref_video_end, layout.rows);
  if (model.ref_lora != nullptr && ref_end > ref_begin) return {false, k_off_ref_lora};

  const Buffers& b = model.buffers;
  if (b.step_curve == nullptr || b.step_ranges == nullptr || b.timesteps <= 0 || b.range_count <= 0 ||
      b.range_count > b.step_ranges_cap || (b.row_mod != nullptr && b.step_row_mod == nullptr)) {
    return {false, perf::k_off_no_staging};
  }

  if (attention.cuda_graph == plan::CudaGraph::auto_) {
    constexpr int k_auto_large_tokens = 16384;
    constexpr int k_auto_min_amortize_steps = 8;
    if (model.profile.facts.cc < 90 && layout.rows > k_auto_large_tokens && steps < k_auto_min_amortize_steps)
      return {false, perf::k_off_short_run};
    const std::size_t graph_headroom =
        std::max<std::size_t>(std::size_t(block_count) * (2ull << 20), std::size_t(64) << 20);
    const int dev = current_graph_device(model);
    gpu::NothrowDeviceGuard dev_guard(dev);
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      const std::size_t owned = vram::sat_add(
          vram::sat_add(model.heap.mapped(), model.branch_heap.mapped()),
          vram::sat_add(model.arena.capacity(), vram::k_ctx_overhead_bytes));
      const std::size_t avail =
          model.vram_budget > 0 ? std::min(free_b, vram::sat_sub(model.vram_budget, owned)) : free_b;
      if (avail < graph_headroom) return {false, perf::k_off_low_vram};
    } else {
      (void)cudaGetLastError();
    }
  }

  return {true, perf::k_off_none};
}

void dispatch_dit_blocks(Model& model, const Request& request, int step, int steps, float sigma,
                         const plan::Settings& attention, cudaStream_t stream, EagerBlocksFn run_eager, void* ctx,
                         std::uint64_t skip_block_mask) {
  const layout::Layout& layout = request.active_layout(sigma);
  const GraphGate gate = check_graph_gate(model, request, step, steps, sigma, attention, stream, skip_block_mask);
  if (!gate.eligible) {
    perf::state().record_graph_off(gate.reason);
    run_eager(ctx, true);
    return;
  }

  if (!model.graph_cache) model.graph_cache = std::make_unique<DitGraphCache>();
  DitGraphCache& cache = *model.graph_cache;
  Buffers& b = model.buffers;
  const WarmShapeKey shape = make_warm_shape_key(model, layout.rows);
  const bool chunked_qkv = b.qkv_chunk > 0 && linear::is_quantized(model.profile.precision.weights);
  const bool has_lagged = chunked_qkv && all_qkv_stats_valid(b);

  if (chunked_qkv && !has_lagged) {
    run_eager(ctx, true);
    cache.mark_warmed(shape);
    if (steps < 2) perf::state().record_graph_off(perf::k_off_single_step);
    return;
  }

  const GraphKey key = make_graph_key(model, layout, has_lagged, stream);
  const bool cached = cache.contains(key);
  if (!cached) {
    if (!cache.is_warmed(shape)) {
      run_eager(ctx, true);
      cache.mark_warmed(shape);
      if (steps < 2) perf::state().record_graph_off(perf::k_off_single_step);
      return;
    }
    if (attention.cuda_graph == plan::CudaGraph::auto_ && steps < 2) {
      perf::state().record_graph_off(perf::k_off_single_step);
      run_eager(ctx, true);
      return;
    }
  }

  stage_step_tables(b, step, stream);
  perf::FusionList saved_fusions;
  if (!cached) {
    saved_fusions = perf::state().snapshot().fusions;
    perf::state().set_fusions({});
  }
  ScopeGuard restore_fusions([&] {
    if (!cached) perf::state().set_fusions(saved_fusions);
  });

  GraphEntry* entry = nullptr;
  const GraphCaptureResult res = capture_or_replay(
      cache, key, stream,
      [&] {
        StagingGuard stage_guard(b.use_step_staging);
        run_eager(ctx, false);
      },
      [&] {
        perf::FusionList snap = perf::state().snapshot().fusions;
        perf::state().set_fusions(saved_fusions);
        return snap;
      },
      &entry);

  if (res.status == GraphReplay::fallback) {
    (void)cudaGetLastError();
    if (!cached) perf::state().set_fusions(saved_fusions);
    restore_fusions.dismiss();
    if (attention.cuda_graph == plan::CudaGraph::on && res.error) perf::state().note("cuda_graph_error", res.error);
    run_eager(ctx, true);
    return;
  }

  restore_fusions.dismiss();
  perf::state().merge_fusions(entry->payload);
  if (res.status == GraphReplay::captured) {
    log("cuda_graph", std::format("captured nodes={} rows={}", entry->node_count, layout.rows));
  }
}

}
