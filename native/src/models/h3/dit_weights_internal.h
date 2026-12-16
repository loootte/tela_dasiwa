#pragma once

#include "core/math.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/common/hessian.h"
#include "models/common/quantize.h"
#include "models/common/vram.h"
#include "models/h3/adaln_prune.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace tela::quant {
struct AsymCatalog;
}

namespace tela::model::detail {

inline constexpr std::string_view root = k_h3_default_root;

struct Load {
  const std::filesystem::path& path;
  const Safetensors& file;
  const lora::Stack& stack;
  Heap& heap;
  cudaStream_t stream;
  ::tela::PinnedUploader* uploader = nullptr;
  std::shared_ptr<const Safetensors> checkpoint_owner{};
  std::shared_ptr<const UnprunedAdaln> unpruned_adaln{};
  std::string_view root = detail::root;
  const std::filesystem::path* overlay_path = nullptr;
  const Safetensors* overlay = nullptr;
  std::string_view overlay_root = "";
  mutable std::size_t overlay_hits = 0;
  float* values = nullptr;
  void* stage = nullptr;
  linear::AsymMode asym = linear::AsymMode::int8;
  int cc = 0;
  void* factors = nullptr;
  void* fold_scratch = nullptr;
  std::size_t fold_scratch_bytes = 0;

  std::byte* block_stage = nullptr;
  bool block_host_direct = false;
  std::vector<HostCopy>* block_host_copies = nullptr;
  std::vector<DevCopy>* block_dev_copies = nullptr;
  std::vector<std::pair<std::size_t, std::size_t>>* block_d2h_ranges = nullptr;
  std::filesystem::path spill_dir;
  std::size_t block_base_offset = 0;
  std::size_t block_stage_bytes = 0;
  bool block_borrow = false;
  bool block_spill = false;
  mutable std::unordered_map<const Safetensors*, std::shared_ptr<const quant::AsymCatalog>> asym_catalogs;

  void* alloc(std::size_t bytes, std::size_t align = 256, std::shared_ptr<const os::MappedFile> mapping = {},
              std::size_t file_offset = 0) const {
    if (!block_stage && !block_host_direct) return heap.alloc(bytes, align);
    void* va = heap.alloc_unmapped(bytes, align, std::move(mapping), file_offset, block_spill && !block_host_direct);
    const std::size_t intra = reinterpret_cast<std::uintptr_t>(va) - (heap.base_address() + block_base_offset);
    if (intra + bytes > block_stage_bytes)
      throw std::runtime_error("model::load: unmapped block exceeds single-block staging buffer");
    return (block_host_direct ? heap.host_mut_at(block_base_offset) : block_stage) + intra;
  }
};

struct ResolvedTensor {
  const Safetensors* file = nullptr;
  const std::filesystem::path* path = nullptr;
  std::string name;
  bool swap_row_halves = false;
};

struct OverlayMatch {
  std::string name;
  bool swap_row_halves = false;
};

template <class T>
void swap_row_halves(T* data, int rows, std::size_t row_elems) {
  if (rows < 0 || (rows & 1) != 0) throw std::runtime_error("swap_row_halves: row count must be even");
  const std::size_t half = std::size_t(rows / 2) * row_elems;
  std::rotate(data, data + half, data + 2 * half);
}

inline std::string_view detect_root(const Safetensors& file) noexcept { return detect_h3_root(file); }
inline void validate_unpruned_adaln(const Load& l, std::string_view rel, int rows) {
  validate_unpruned_adaln_layer(l.file, l.path, std::string(l.root) + std::string(rel), rows);
}
void load_adaln_linear(const Load& l, std::string_view rel_prefix, int rows, const __nv_bfloat16*& dst_w,
                       const float*& dst_b);
std::string_view detect_overlay_root(const Safetensors& file);
std::optional<OverlayMatch> resolve_overlay_name(const Safetensors& overlay, std::string_view overlay_root,
                                                 std::string_view rel_name);
std::string strip_diffusion_prefix(std::string_view key);
Load make_load(const std::filesystem::path& checkpoint, const Safetensors& file, const lora::Stack& stack,
               Heap& heap, cudaStream_t stream, const std::filesystem::path& adapter_overlay,
               std::optional<Safetensors>& overlay_owner, ::tela::PinnedUploader* uploader = nullptr);
ResolvedTensor resolve_tensor(const Load& l, std::string_view rel_name, bool count_hit = true);
bool has_tensor(const Load& l, std::string_view rel_name);

void upload(const Load& l, void* to, const ByteSource& src);
void upload(const Load& l, void* to, const void* from, std::size_t bytes);
void upload_batch(const Load& l, std::span<const DevCopy> copies);
void read_host_batch(const Load& l, std::span<const HostCopy> copies);
void drain_uploader(const Load& l);

template <class T>
const T* upload(const Load& l, const std::string& name, const std::vector<std::int64_t>& shape) {
  constexpr Dtype target_dtype = std::is_same_v<T, float> ? Dtype::f32 : Dtype::bf16;
  const ResolvedTensor res = resolve_tensor(l, name);
  const TensorView& view = ::tela::expect_float(*res.file, res.name, shape);
  std::size_t count = 1;
  for (std::int64_t d : shape) count *= static_cast<std::size_t>(d);
  const std::size_t bytes = count * sizeof(T);
  void* to = l.alloc(bytes);
  if (view.dtype == target_dtype) {
    upload(l, to, res.file->slice(view));
  } else {
    std::vector<T> converted(count);
    read_into(*res.file, res.name, converted.data(), count);
    upload(l, to, converted.data(), bytes);
  }
  return static_cast<const T*>(to);
}

const float* upload_adaln_bias(const Load& l, const std::string& name, std::int64_t count, std::string_view lora_key = {});
linear::Weight wrap_weight(void* memory, linear::Format format, int rows, int cols);
linear::Format check_linear(const Load& l, const lora::Linear& linear);
linear::Weight load_linear(const Load& l, const lora::Linear& linear, linear::Format target);
const __nv_bfloat16* load_bf16_weight(const Load& l, const lora::Linear& linear);
const float* upload_bias_with_fold(const Load& l, const std::string& rel_name, std::int64_t count,
                                   std::string_view lora_key, bool round_bf16 = false, bool allow_missing = false);
void check_counts(const Load& l);
void load_folded_fp32(const Load& l, const lora::Linear& linear);

enum class Bf16Source : std::uint8_t { raw_host, host_buf, dev_stage };
struct Bf16Materialized {
  Bf16Source kind = Bf16Source::raw_host;
  ByteSource raw{};
  const void* dev_codes = nullptr;
  std::size_t bytes = 0;
};
Bf16Materialized materialize_bf16_linear(const Load& l, const lora::Linear& lin, void* d_out,
                                         __nv_bfloat16* host_dst, std::vector<__nv_bfloat16>& host_tmp);
std::size_t block_header_bytes();
void load_block_header(const Load& l, int i, Block& block);
void download_stage_range(const Load& l, std::byte* host_dst, const std::byte* stage_src, std::size_t bytes);
void save_stage_range(Model& model, const Load& l, std::size_t heap_off, const std::byte* stage_src,
                      std::size_t bytes);
void finish_block(Model& model, Load& l, int i, std::byte* stage_buf);
std::size_t load_arena_floor_bytes(const Model& model);

template <class LinearBytesFn, class OnPlanFn, class LoadLinearFn, class OnBlockFn>
int load_dit_blocks(Model& model, Load& l, Heap& scratch, std::size_t effective_budget_bytes, std::size_t scratch_full,
                    LinearBytesFn&& linear_bytes_fn, OnPlanFn&& on_plan_fn, LoadLinearFn&& load_linear_fn,
                    OnBlockFn&& on_block_fn, bool host_direct_non_resident = false,
                    bool single_linear_stage = false, std::size_t expected_branch_bytes = 0,
                    std::size_t branch_non_block_bytes = 0) {
  Weights& w = model.weights;
  const std::size_t gran = model.heap.ensure_granularity();
  if (gran == 0) throw std::runtime_error("model::load: heap granularity is zero");
  const std::size_t hdr_bytes = block_header_bytes();
  std::array<std::size_t, block_count> aligned_bytes{};
  std::size_t max_block_raw = 0, max_linear_out = 0, total_blocks = 0, total_logical = w.non_block_bytes;
  for (int i = 0; i < block_count; ++i) {
    std::size_t raw = hdr_bytes;
    for (int j = 0; j < 4; ++j) {
      const std::size_t lb = linear_bytes_fn(i, j);
      max_linear_out = std::max(max_linear_out, lb);
      raw = round_up(raw, std::size_t(256)) + lb;
    }
    max_block_raw = std::max(max_block_raw, raw);
    aligned_bytes[i] = round_up(raw, gran);
    total_blocks += aligned_bytes[i];
    total_logical += aligned_bytes[i];
  }
  const std::size_t stage_bytes = single_linear_stage ? std::max(hdr_bytes, max_linear_out) : max_block_raw;
  const std::size_t stream_scratch = host_direct_non_resident ? scratch_full : (scratch_full + round_up(stage_bytes, gran));
  const std::size_t arena_floor = load_arena_floor_bytes(model);
  const std::size_t reserve =
      std::max(arena_floor + 2 * round_up(max_linear_out, std::size_t(256)), stream_scratch) + branch_non_block_bytes;
  const int resident =
      (w.non_block_bytes + total_blocks + expected_branch_bytes + std::max(arena_floor, scratch_full) <= effective_budget_bytes)
          ? block_count
          : vram::fit_resident(vram::sat_sub(effective_budget_bytes, w.non_block_bytes + reserve), aligned_bytes);
  std::size_t non_res_bytes = 0;
  for (int i = resident; i < block_count; ++i) non_res_bytes += aligned_bytes[i];
  const bool borrow_non_resident =
      (resident < block_count) && os::MappedFile::prefers_file_backed_tail(non_res_bytes);
  const bool spill_non_resident = (non_res_bytes > 0 && os::prefers_nvme_spill(non_res_bytes));
  if (spill_non_resident) {
    if (!l.spill_dir.empty()) model.heap.set_spill_dir(l.spill_dir);
    if (!host_direct_non_resident) (void)model.heap.ensure_spill_session(non_res_bytes);
  }
  on_plan_fn(resident);
  std::byte* stage_buf = nullptr;
  std::vector<HostCopy> host_copies;
  std::vector<DevCopy> dev_copies;
  if (resident < block_count && !host_direct_non_resident) {
    stage_buf = static_cast<std::byte*>(scratch.alloc(stage_bytes, 256));
  }
  struct BlockStateGuard {
    Load& load;
    ~BlockStateGuard() noexcept {
      load.block_stage = nullptr;
      load.block_host_direct = false;
      load.block_host_copies = nullptr;
      load.block_dev_copies = nullptr;
      load.block_d2h_ranges = nullptr;
      load.block_borrow = false;
      load.block_spill = false;
    }
  };
  for (int i = 0; i < block_count; ++i) {
    BlockStateGuard block_guard{l};
    model.heap.align_granularity();
    w.block_offset[i] = model.heap.used();
    w.block_span[i] = {};
    if (i == resident) model.heap.reserve_host(total_logical);
    const bool streamed_single_lin = (i >= resident && !host_direct_non_resident && single_linear_stage);
    if (i >= resident) {
      l.block_base_offset = w.block_offset[i];
      l.block_stage_bytes = stage_bytes;
      l.block_borrow = borrow_non_resident;
      l.block_spill = spill_non_resident;
      if (host_direct_non_resident) {
        host_copies.clear();
        l.block_host_direct = true;
        l.block_host_copies = &host_copies;
        l.block_stage = nullptr;
      } else {
        l.block_stage = stage_buf;
        l.block_host_direct = false;
        l.block_host_copies = nullptr;
      }
    }
    Block& block = w.blocks[i];
    if (!l.block_host_direct) {
      dev_copies.clear();
      l.block_dev_copies = &dev_copies;
      load_block_header(l, i, block);
      if (!(host_direct_non_resident && i < resident)) {
        if (!dev_copies.empty()) {
          upload_batch(l, dev_copies);
          dev_copies.clear();
        }
        l.block_dev_copies = nullptr;
      }
    } else {
      load_block_header(l, i, block);
    }
    w.block_span[i].header_bytes = model.heap.used() - w.block_offset[i];
    if (streamed_single_lin) {
      save_stage_range(model, l, w.block_offset[i], stage_buf, w.block_span[i].header_bytes);
      block = rebase_block_header(block, reinterpret_cast<std::uintptr_t>(stage_buf),
                                  model.heap.base_address() + w.block_offset[i]);
    }
    linear::Weight* slots[4] = {&block.qkv, &block.out, &block.fc1, &block.fc2};
    for (int j = 0; j < 4; ++j) {
      const std::size_t lin_off = round_up(model.heap.used(), std::size_t(256));
      if (streamed_single_lin) l.block_base_offset = lin_off;
      *slots[j] = load_linear_fn(i, j, std::size_t(i) * 4 + j);
      const std::size_t lin_bytes = model.heap.used() - lin_off;
      w.block_span[i].linear_offset[j] = lin_off - w.block_offset[i];
      w.block_span[i].linear_bytes[j] = lin_bytes;
      if (streamed_single_lin) {
        save_stage_range(model, l, lin_off, stage_buf, lin_bytes);
        *slots[j] = rebase_linear(*slots[j], reinterpret_cast<std::uintptr_t>(stage_buf),
                                  model.heap.base_address() + lin_off);
      }
    }
    if (streamed_single_lin) {
      w.block_bytes[i] = model.heap.used() - w.block_offset[i];
      l.block_stage = nullptr;
    } else {
      finish_block(model, l, i, stage_buf);
    }
    on_block_fn(i);
  }
  model.heap.align_granularity();
  return resident;
}

inline bool has_non_block_tensors(const Safetensors& file) {
  const std::string r(detect_root(file));
  const bool has_time = file.has(r + "adaln_t_table") || file.has(r + "time_embedder.proj_in.weight");
  return has_time && file.has(r + "token_refiner.final_norm.weight") && file.has(r + "condition_proj.weight");
}

struct ExportBiasSpec {
  ResolvedTensor src;
  std::string lora_key;
  Dtype out_dtype = Dtype::f32;
};

struct ExportProjectedAdaln {
  std::string rel_prefix;
  int rows = 0;
};

struct ExportPrefix {
  std::vector<ResolvedTensor> verbatim;
  std::vector<ExportBiasSpec> folded_biases;
  std::vector<lora::Linear> bf16_linears;
  std::vector<ExportProjectedAdaln> projected_adalns;
  std::vector<TensorSpec> specs;
  std::size_t max_value_bytes = 0;
  std::size_t max_stage_bytes = 0;
  std::size_t max_factor_bytes = 0;
  std::size_t max_ref_bf16_bytes = 0;
};

ExportPrefix prepare_export_prefix(const Load& l, const H3Linears& linears, bool inspect_blocks);
void write_export_prefix(Load& l, const ExportPrefix& prefix, void* d_ref_out, SafetensorsStreamWriter& writer);

struct ActSamples {
  std::vector<__nv_bfloat16> rows;
  int m_vid = 0;
  int m_aud = 0;
};

struct HessianSource {
  std::filesystem::path root_dir;
  std::filesystem::path video_dir;
  std::filesystem::path audio_dir;
  std::unordered_map<std::string, hessian::LoadedEntry> video_entries;
  std::unordered_map<std::string, hessian::LoadedEntry> audio_entries;
  std::optional<Safetensors> video_samples;
  std::optional<Safetensors> audio_samples;
  std::optional<Safetensors> combined_samples;

  static HessianSource open(const std::filesystem::path& dir);
  std::vector<float> load_tri(std::string_view layer_prefix, int expected_dim, float av_lambda = 0.25f) const;
  std::vector<__nv_bfloat16> load_av_act_scales(
      std::string_view layer_prefix, int expected_dim, float av_lambda = 0.35f, float ratio_cap = 6.0f,
      hessian::AvScaleMode mode = hessian::AvScaleMode::rms_blend) const;
  std::pair<std::vector<float>, std::vector<__nv_bfloat16>> load_layer(
      std::string_view layer_prefix, int expected_dim, float av_lambda, float ratio_cap = 6.0f,
      hessian::AvScaleMode mode = hessian::AvScaleMode::rms_blend) const;
  ActSamples load_act_samples(std::string_view layer_prefix, int expected_dim) const;
};

inline PddConfig detect_pdd_config(const Safetensors& file, const Load& l) {
  const auto cfg_it = file.metadata().find("config");
  const std::string_view cfg_json =
      cfg_it != file.metadata().end() ? std::string_view(cfg_it->second) : std::string_view{};
  auto head_rows = [&](std::string_view name) -> std::int64_t {
    if (!has_tensor(l, name)) return 0;
    const ResolvedTensor res = resolve_tensor(l, name, false);
    const TensorView& v = res.file->at(res.name);
    return v.shape.size() == 2 ? v.shape[0] : 0;
  };
  return parse_pdd_config(cfg_json, head_rows("final_layer.video_out.weight"),
                          head_rows("final_layer.audio_out.weight"));
}

inline bool is_image_checkpoint(const Safetensors& file, const Load& l) {
  return !has_tensor(l, "audio_patch_proj.weight") && detect_pdd_config(file, l).steps > 1;
}

int load_quantized_blocks(quant::Format format, Model& model, Load& l, Heap& scratch,
                          const std::filesystem::path& checkpoint, bool self_contained, const W4A4LoadOptions& opts,
                          const H3Linears& linears, std::size_t effective_budget_bytes,
                          std::size_t blk_value_bytes, std::size_t blk_stage_bytes, std::size_t blk_factor_bytes,
                          std::size_t adaln_value_bytes, std::size_t adaln_stage_bytes, std::size_t adaln_factor_bytes,
                          std::chrono::steady_clock::time_point t_load_start,
                          std::size_t expected_branch_bytes = 0, std::size_t branch_non_block_bytes = 0);

}
