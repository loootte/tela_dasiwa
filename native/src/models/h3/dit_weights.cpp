#include "models/h3/dit_graph.h"
#include "models/h3/dit_weights_internal.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/lora_policy.h"
#include "models/common/quantize.h"

#include "core/bump.h"
#include "kernels/linear/asym_w4a8.h"
#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/math.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::model {
namespace detail {
namespace {

using linear::Format;

constexpr std::int64_t k_adaln_rows = 6 * modalities * hidden;

linear::Weight load_asym_w4a8(const Load& l, const lora::Linear& linear, Format target);

void upload_linear_stored(const Load& l, const lora::Linear& linear, Format stored, linear::Weight& dst) {
  const std::string rel = strip_diffusion_prefix(linear.key);
  const ResolvedTensor res = resolve_tensor(l, rel + ".weight");
  const TensorView& codes = res.file->at(res.name);
  auto upload_raw = [&](void* to, const TensorView& view) {
    if (!res.swap_row_halves) {
      upload(l, to, res.file->slice(view));
      return;
    }
    if (linear.rows <= 0 || view.bytes % std::size_t(linear.rows) != 0)
      throw std::runtime_error("swap_row_halves: byte size not divisible by rows for " + res.name);
    std::vector<std::byte> swapped(view.bytes);
    std::memcpy(swapped.data(), view.data, view.bytes);
    swap_row_halves(swapped.data(), linear.rows, view.bytes / std::size_t(linear.rows));
    upload(l, to, swapped.data(), swapped.size());
  };
  if (stored == Format::bf16 && codes.dtype != Dtype::bf16) {
    const std::size_t count = std::size_t(linear.rows) * linear.cols;
    std::vector<__nv_bfloat16> converted(count);
    read_into(*res.file, res.name, converted.data(), count);
    if (res.swap_row_halves) swap_row_halves(converted.data(), linear.rows, std::size_t(linear.cols));
    upload(l, dst.codes, converted.data(), count * sizeof(__nv_bfloat16));
  } else if (!res.swap_row_halves && dst.scale && !l.block_host_direct && !l.block_dev_copies && l.uploader) {
    const TensorView& sc = res.file->at(res.name + "_scale");
    const DevCopy pair[2] = {{dst.codes, res.file->slice(codes)}, {dst.scale, res.file->slice(sc)}};
    l.uploader->upload_batch(pair, l.stream);
    return;
  } else {
    upload_raw(dst.codes, codes);
  }
  if (dst.scale) upload_raw(dst.scale, res.file->at(res.name + "_scale"));
}

}

linear::Weight load_linear(const Load& l, const lora::Linear& linear, Format target) {
  const Format stored = check_linear(l, linear);
  if (stored == Format::int8_cb4) return load_asym_w4a8(l, linear, target);
  const bool is_patched = lora::factor_bytes(l.stack, lora::Apply::fold, linear.key) > 0;
  const bool is_copy = !is_patched && stored == target;
  if (l.block_host_direct && l.block_borrow && is_copy && (target == Format::bf16 || target == Format::int8) &&
      l.checkpoint_owner) {
    const ResolvedTensor res = resolve_tensor(l, strip_diffusion_prefix(linear.key) + ".weight", false);
    const TensorView& codes = res.file->at(res.name);
    if (res.file == l.checkpoint_owner.get() && !res.swap_row_halves) {
      if (target == Format::bf16 && codes.dtype == Dtype::bf16) {
        const ByteSource src = res.file->slice(codes);
        if (src.file) {
          void* va = l.alloc(codes.bytes, 256, {l.checkpoint_owner, src.file}, src.offset_bytes);
          return wrap_weight(va, target, linear.rows, linear.cols);
        }
      } else if (target == Format::int8 && codes.dtype == Dtype::i8) {
        const TensorView& sc = res.file->at(res.name + "_scale");
        const ByteSource c_src = res.file->slice(codes);
        const ByteSource s_src = res.file->slice(sc);
        if (c_src.file && s_src.file && sc.dtype == Dtype::f32) {
          void* c_va = l.alloc(codes.bytes, 256, {l.checkpoint_owner, c_src.file}, c_src.offset_bytes);
          void* s_va = l.alloc(sc.bytes, 256, {l.checkpoint_owner, s_src.file}, s_src.offset_bytes);
          return {.codes = c_va, .scale = static_cast<float*>(s_va), .rows = linear.rows, .cols = linear.cols};
        }
      }
    }
  }
  linear::Weight in = wrap_weight(is_copy ? l.alloc(linear::weight_bytes(stored, linear.rows, linear.cols)) : l.stage,
                                  stored, linear.rows, linear.cols);
  upload_linear_stored(l, linear, stored, in);
  if (is_copy) return in;
  linear::dequantize_weight(stored, in, l.values, l.stream);
  const std::vector<lora::Factors> factors =
      lora::read_factors(l.stack, lora::Apply::fold, linear.key, l.factors, l.stream, l.uploader);
  lora::fold(l.values, linear.rows, linear.cols, factors, l.stream, l.fold_scratch, l.fold_scratch_bytes);
  const linear::Weight out = wrap_weight(l.alloc(linear::weight_bytes(target, linear.rows, linear.cols)), target, linear.rows, linear.cols);
  linear::quantize_weight(target, l.values, is_patched ? std::optional<std::uint64_t>(lora::seed_of(linear.key)) : std::nullopt,
                          out, l.stream);
  return out;
}

const __nv_bfloat16* load_bf16_weight(const Load& l, const lora::Linear& linear) {
  if (lora::has_entries(l.stack, lora::Apply::fold, linear.key)) {
    Load fold_l = l;
    fold_l.block_dev_copies = nullptr;
    return static_cast<const __nv_bfloat16*>(load_linear(fold_l, linear, Format::bf16).codes);
  }
  return upload<__nv_bfloat16>(l, strip_diffusion_prefix(linear.key) + ".weight", {linear.rows, linear.cols});
}

const float* upload_bias_with_fold(const Load& l, const std::string& rel_name, std::int64_t count,
                                   std::string_view lora_key, bool round_bf16, bool allow_missing) {
  std::vector<float> values(static_cast<std::size_t>(count), 0.f);
  if (!allow_missing || has_tensor(l, rel_name)) {
    const ResolvedTensor res = resolve_tensor(l, rel_name);
    ::tela::expect_float(*res.file, res.name, {count});
    read_into(*res.file, res.name, values.data(), static_cast<std::size_t>(count));
  }
  if (!lora_key.empty() && lora::has_bias_entries(l.stack, lora::Apply::fold, lora_key))
    lora::fold_bias(l.stack, lora::Apply::fold, lora_key, values);
  if (round_bf16) {
    for (float& v : values) v = __bfloat162float(__float2bfloat16_rn(v));
  }
  void* to = l.alloc(values.size() * sizeof(float));
  upload(l, to, values.data(), values.size() * sizeof(float));
  return static_cast<const float*>(to);
}

namespace {

void load_refiner_pinned(Model& model, const Load& l, const H3Linears& h3_lin, void* out_stage,
                         bool force_host) {
  using bf16 = __nv_bfloat16;
  const auto ref_lins = h3_lin.refiner_gemms();
  const lora::Linear& cond_lin = h3_lin.condition();
  Bump measure = Bump::measure();
  std::size_t idx = 0;
  for (int i = 0; i < refiner_block_count; ++i) {
    measure.alloc<bf16>(hidden);
    measure.alloc<bf16>(hidden);
    measure.alloc<bf16>(head_dim);
    measure.alloc<bf16>(head_dim);
    for (int j = 0; j < 4; ++j, ++idx)
      measure.alloc<std::byte>(linear::weight_bytes(Format::bf16, ref_lins[idx].rows, ref_lins[idx].cols));
  }
  measure.alloc<std::byte>(linear::weight_bytes(Format::bf16, cond_lin.rows, cond_lin.cols));
  if (force_host && os::plan_host_tier(measure.bytes(), 0, vram::probe_host_budget(model.heap.device())) == os::HostTier::disk)
    throw std::runtime_error("refiner-residency=host requires more available RAM. Use refiner-residency=auto.");
  model.refiner_pinned = Pinned::unpinned(measure.bytes());
  Bump host = Bump::over(model.refiner_pinned->data(), model.refiner_pinned->size());
  auto alloc_host = [&](std::size_t b) { return host.alloc<std::byte>(b); };
  std::vector<HostCopy> host_batch;
  auto copy_tensor_to_host = [&](const std::string& name, std::initializer_list<std::int64_t> shape) -> const bf16* {
    const ResolvedTensor res = resolve_tensor(l, name);
    std::size_t count = 1;
    for (std::int64_t d : shape) count *= static_cast<std::size_t>(d);
    auto* dst = reinterpret_cast<bf16*>(alloc_host(count * sizeof(bf16)));
    queue_or_convert(*res.file, res.name, shape, dst, host_batch);
    return dst;
  };

  std::vector<bf16> host_tmp;
  auto load_host_linear = [&](const lora::Linear& lin, linear::Weight& dst_w) {
    std::byte* dst = alloc_host(linear::weight_bytes(Format::bf16, lin.rows, lin.cols));
    const Bf16Materialized m = materialize_bf16_linear(l, lin, out_stage, reinterpret_cast<bf16*>(dst), host_tmp);
    if (m.kind == Bf16Source::raw_host) {
      host_batch.push_back({dst, m.raw});
    } else if (m.kind == Bf16Source::dev_stage) {
      if (l.uploader) {
        l.uploader->download(dst, m.dev_codes, m.bytes, l.stream);
      } else {
        CUDA_CHECK(cudaMemcpyAsync(dst, m.dev_codes, m.bytes, cudaMemcpyDeviceToHost, l.stream));
        gpu::sync_download(l.stream);
      }
    }
    dst_w = wrap_weight(dst, Format::bf16, lin.rows, lin.cols);
  };
  std::size_t ridx = 0;
  for (int i = 0; i < refiner_block_count; ++i) {
    const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
    RefinerBlock& block = model.weights.refiner[i];
    block.norm1 = copy_tensor_to_host(at + "norm1.weight", {hidden});
    block.norm2 = copy_tensor_to_host(at + "norm2.weight", {hidden});
    block.q_norm = copy_tensor_to_host(at + "attn.q_norm.weight", {head_dim});
    block.k_norm = copy_tensor_to_host(at + "attn.k_norm.weight", {head_dim});
    for (linear::Weight* weight : {&block.qkv, &block.out, &block.fc1, &block.fc2})
      load_host_linear(ref_lins[ridx++], *weight);
  }
  load_host_linear(cond_lin, model.weights.condition);
  if (!host_batch.empty()) read_host_batch(l, host_batch);
}

}

std::string_view detect_overlay_root(const Safetensors& file) {
  for (const std::string& name : file.names()) {
    if (name.starts_with(detail::root)) return detail::root;
    if (name.starts_with("diffusion_model.")) return "diffusion_model.";
    if (name.starts_with("transformer.")) return "transformer.";
  }
  return "";
}

std::optional<OverlayMatch> resolve_overlay_name(const Safetensors& overlay, std::string_view overlay_root,
                                                 std::string_view rel_name) {
  auto hit = resolve_h3_overlay_name(overlay, overlay_root, rel_name);
  if (!hit) return std::nullopt;
  return OverlayMatch{std::move(hit->name), hit->swap_row_halves};
}

std::string strip_diffusion_prefix(std::string_view key) {
  constexpr std::string_view pfx = "diffusion_model.";
  return std::string(key.starts_with(pfx) ? key.substr(pfx.size()) : key);
}

Load make_load(const std::filesystem::path& checkpoint, const Safetensors& file, const lora::Stack& stack,
               Heap& heap, cudaStream_t stream, const std::filesystem::path& adapter_overlay,
               std::optional<Safetensors>& overlay_owner, ::tela::PinnedUploader* uploader) {
  if (!adapter_overlay.empty()) overlay_owner.emplace(adapter_overlay);
  Load l{
      .path = checkpoint,
      .file = file,
      .stack = stack,
      .heap = heap,
      .stream = stream,
      .uploader = uploader,
      .root = detect_root(file),
      .overlay_path = overlay_owner ? &adapter_overlay : nullptr,
      .overlay = overlay_owner ? &*overlay_owner : nullptr,
      .overlay_root = overlay_owner ? detect_overlay_root(*overlay_owner) : std::string_view(""),
  };
  check_counts(l);
  if (!has_tensor(l, "adaln_t_table")) {
    l.unpruned_adaln = build_unpruned_adaln(l.file, l.root, l.path);
    if (l.unpruned_adaln) {
      reject_adaln_loras(l.stack, l.path);
      if (l.overlay) {
        auto check_overlay_adaln = [&](std::string_view prefix) {
          for (std::string_view sfx : {".weight", ".bias"}) {
            const std::string rel = std::string(prefix) + std::string(sfx);
            if (resolve_overlay_name(*l.overlay, l.overlay_root, rel)) {
              throw std::runtime_error(
                  l.path.string() + ": adapter overlay " + l.overlay_path->filename().string() + " overrides " + rel +
                  " without providing adaln_t_table (use a pruned H3 checkpoint or convert via `tela quantize`)");
            }
          }
        };
        for (int i = 0; i < block_count; ++i)
          check_overlay_adaln("blocks." + std::to_string(i) + ".adaln_proj.linear");
        check_overlay_adaln("final_layer.adaln_proj.linear");
      }
      log("dit_load",
          std::format("unpruned H3 checkpoint: synthesized rank-{} AdaLN curve table from time_embedder", curve_dim));
    }
  }
  return l;
}

ResolvedTensor resolve_tensor(const Load& l, std::string_view rel_name, bool count_hit) {
  if (l.overlay != nullptr) {
    if (auto match = resolve_overlay_name(*l.overlay, l.overlay_root, rel_name)) {
      if (count_hit) ++l.overlay_hits;
      return {l.overlay, l.overlay_path, std::move(match->name), match->swap_row_halves};
    }
  }
  return {&l.file, &l.path, std::string(l.root) + std::string(rel_name), false};
}

bool has_tensor(const Load& l, std::string_view rel_name) {
  if (l.overlay != nullptr && resolve_overlay_name(*l.overlay, l.overlay_root, rel_name).has_value()) return true;
  return l.file.has(std::string(l.root) + std::string(rel_name));
}

void upload(const Load& l, void* to, const ByteSource& src) {
  if (src.bytes == 0) return;
  if (l.block_host_direct) {
    if (src.file && l.block_host_copies) l.block_host_copies->push_back({to, src});
    else os::copy_stream(to, src.ptr(), src.bytes);
    return;
  }
  if (l.block_dev_copies && src.file) {
    l.block_dev_copies->push_back({to, src});
    return;
  }
  if (l.uploader) l.uploader->upload(to, src, l.stream);
  else CUDA_CHECK(cudaMemcpyAsync(to, src.ptr(), src.bytes, cudaMemcpyHostToDevice, l.stream));
}

void read_host_batch(const Load& l, std::span<const HostCopy> copies) {
  if (copies.empty()) return;
  if (l.uploader) {
    l.uploader->read_host_batch(copies);
    return;
  }
  for (const HostCopy& c : copies) {
    if (c.src.bytes > 0) os::copy_stream(c.dst_host, c.src.ptr(), c.src.bytes);
  }
}

void upload(const Load& l, void* to, const void* from, std::size_t bytes) {
  upload(l, to, ByteSource{static_cast<const std::byte*>(from), bytes, nullptr, 0});
}

void upload_batch(const Load& l, std::span<const DevCopy> copies) {
  if (copies.empty()) return;
  if (l.uploader) {
    l.uploader->upload_batch(copies, l.stream);
    return;
  }
  for (const DevCopy& c : copies) {
    if (c.src.bytes > 0) CUDA_CHECK(cudaMemcpyAsync(c.dst_dev, c.src.ptr(), c.src.bytes, cudaMemcpyHostToDevice, l.stream));
  }
}

void drain_uploader(const Load& l) {
  if (l.uploader) l.uploader->drain();
}

void sync_ephemeral_upload(const Load& l) {
  if (!l.uploader && !l.block_host_direct) gpu::sync_setup(l.stream);
}

void upload_original_domain(const Load& l, const Safetensors& file, std::string_view stem, const quant::AsymLayer& layer,
                            const lora::Linear& linear) {
  std::vector<float> host(std::size_t(linear.rows) * std::size_t(linear.cols));
  quant::expand_asym_original(file, stem, layer, linear.rows, linear.cols, host.data());
  upload(l, l.values, host.data(), host.size() * sizeof(float));
  sync_ephemeral_upload(l);
}

const float* upload_adaln_bias(const Load& l, const std::string& name, std::int64_t count, std::string_view lora_key) {
  return upload_bias_with_fold(l, name, count, lora_key, true, false);
}

linear::Weight wrap_weight(void* memory, Format format, int rows, int cols) {
  const std::size_t scales = linear::weight_bytes(format, rows, 0);
  const std::size_t codes = linear::weight_bytes(format, rows, cols) - scales;
  auto* bytes = static_cast<std::byte*>(memory);
  return {.codes = bytes, .scale = scales ? reinterpret_cast<float*>(bytes + codes) : nullptr, .rows = rows, .cols = cols};
}

const quant::AsymCatalog& asym_catalog_for(const Load& l, const Safetensors& file) {
  std::shared_ptr<const quant::AsymCatalog>& slot = l.asym_catalogs[&file];
  if (!slot) slot = std::make_shared<const quant::AsymCatalog>(quant::read_asym_catalog(file));
  return *slot;
}

std::string linear_stem(const Load& l, const lora::Linear& linear, ResolvedTensor* out) {
  const ResolvedTensor res = resolve_tensor(l, strip_diffusion_prefix(linear.key) + ".weight", false);
  if (out) *out = res;
  return res.name.substr(0, res.name.size() - std::string_view(".weight").size());
}

Format check_linear(const Load& l, const lora::Linear& linear) {
  const std::string rel = strip_diffusion_prefix(linear.key);
  const ResolvedTensor res = resolve_tensor(l, rel + ".weight", false);
  const std::string stem = res.name.substr(0, res.name.size() - std::string_view(".weight").size());
  const std::int64_t shape[2] = {linear.rows, linear.cols};
  const Dtype dtype = res.file->at(res.name).dtype;
  if (dtype == Dtype::bf16 || dtype == Dtype::f16 || dtype == Dtype::f32) {
    ::tela::expect_float(*res.file, res.name, shape);
    return Format::bf16;
  }
  if (auto layer = quant::find_asym_layer(asym_catalog_for(l, *res.file), *res.file, stem)) {
    quant::expect_asym_tensors(*res.file, stem, *layer, linear.rows, linear.cols);
    return Format::int8_cb4;
  }
  const TensorView& weight = res.file->at(res.name);
  if (weight.dtype == Dtype::i8 && linear.cols % 2 == 0 && weight.shape.size() == 2 &&
      weight.shape[0] == linear.rows && weight.shape[1] == linear.cols / 2) {
    throw std::runtime_error(l.path.string() + ": " + res.name + " has packed shape [" + std::to_string(linear.rows) +
                             ", " + std::to_string(linear.cols / 2) +
                             "] but no asym_w4a8_int8 entry in __metadata__._quantization_metadata");
  }
  ::tela::expect_tensor(*res.file, res.name, Dtype::i8, shape);
  ::tela::expect_tensor(*res.file, stem + ".weight_scale", Dtype::f32, {linear.rows, 1});
  quant::verify_convrot_256(*res.file, stem, linear.cols);
  return Format::int8;
}

Format hold_asym(const Load& l, const lora::Linear& linear, Format stored, Format target) {
  if (stored != Format::int8_cb4) return target;
  if (target != Format::int8)
    throw std::runtime_error(l.path.string() + ": " + linear.key +
                             " is asym_w4a8_int8. Use --quant dit=int8, dit=asym_w4a8:int8, "
                             "dit=asym_w4a8:chunk, dit=asym_w4a8:fused, dit=cb4, or dit=cb4-chunk. "
                             "dit=w4a8 is tela's own INT4 path.");
  const char* why = nullptr;
  Format hold = Format::int8_cb4;
  if (lora::factor_bytes(l.stack, lora::Apply::fold, linear.key) > 0) {
    hold = Format::int8;
    why = "fold LoRA expands to grouped INT8";
  } else if (l.asym == linear::AsymMode::int8) {
    hold = Format::int8;
    why = "grouped INT8";
  } else if (l.cc < 80) {
    hold = Format::int8;
    why = "compute capability below 8.0";
  } else if ((linear.cols % 128) != 0) {
    hold = Format::int8;
    why = "K is not a multiple of 128";
  } else {
    ResolvedTensor res;
    const std::string stem = linear_stem(l, linear, &res);
    auto layer = quant::find_asym_layer(asym_catalog_for(l, *res.file), *res.file, stem);
    if (!layer) {
      hold = Format::int8;
      why = "missing quant metadata";
    } else {
      const TensorView& rel = res.file->at(stem + ".weight_s_rel");
      if (rel.dtype != Dtype::f8_e4m3 || layer->group_size != 16) {
        hold = Format::int8;
        why = "packed runtime needs FP8 s_rel and group_size 16";
      }
    }
  }
  static std::once_flag logged;
  std::call_once(logged, [&] {
    log("dit_load", std::format("asym_w4a8_int8 mode={} hold={}{}", linear::asym_mode_name(l.asym),
                                hold == Format::int8_cb4 ? "packed" : "int8",
                                why ? std::string(" (") + why + ")" : std::string()));
  });
  return hold;
}

void fill_block_runtime(const Load& l, std::span<const lora::Linear> gemms, Format target, bool self_contained,
                        std::array<Format, block_count * 4>& runtime_fmt) {
  if (gemms.size() != runtime_fmt.size())
    throw std::runtime_error("H3 block GEMM table is not 4 linears per block");
  runtime_fmt.fill(target);
  if (self_contained) return;
  for (int i = 0; i < block_count; ++i) {
    bool packed = true;
    for (int j = 0; j < 4; ++j) {
      const std::size_t idx = std::size_t(i) * 4 + j;
      const Format stored = check_linear(l, gemms[idx]);
      runtime_fmt[idx] = hold_asym(l, gemms[idx], stored, target);
      if (runtime_fmt[idx] != Format::int8_cb4) packed = false;
    }
    if (!packed) {
      for (int j = 0; j < 4; ++j) {
        const std::size_t idx = std::size_t(i) * 4 + j;
        if (runtime_fmt[idx] == Format::int8_cb4) runtime_fmt[idx] = Format::int8;
      }
    }
  }
}

namespace {

linear::Weight load_asym_w4a8(const Load& l, const lora::Linear& linear, Format target) {
  if (target != Format::int8 && target != Format::int8_cb4)
    throw std::runtime_error(l.path.string() + ": " + linear.key +
                             " is asym_w4a8_int8 and can be held as INT8 or packed int8_cb4");
  const bool patched = lora::factor_bytes(l.stack, lora::Apply::fold, linear.key) > 0;
  if (patched && target == Format::int8_cb4)
    throw std::runtime_error(linear.key + ": :fold cannot keep packed 4-bit codes; hold this layer as INT8");
  ResolvedTensor res;
  const std::string stem = linear_stem(l, linear, &res);
  auto layer = quant::find_asym_layer(asym_catalog_for(l, *res.file), *res.file, stem);
  if (!layer)
    throw std::runtime_error(res.path->string() + ": " + stem + " lost its asym_w4a8_int8 metadata");
  if (res.swap_row_halves)
    throw std::runtime_error(stem + ": asym_w4a8_int8 does not support row-half swaps");
  const TensorView& rel = res.file->at(stem + ".weight_s_rel");
  if (rel.dtype == Dtype::f8_e4m3) layer->s_rel_fp8 = true;
  else if (rel.dtype == Dtype::f32) layer->s_rel_fp8 = false;
  else
    throw std::runtime_error(stem + ".weight_s_rel must be F8_E4M3 or F32");
  if (patched || target == Format::int8) {
    if (patched) {
      if (!l.values)
        throw std::runtime_error(linear.key + ": fold of asym_w4a8_int8 needs the FP32 value scratch");
      upload_original_domain(l, *res.file, stem, *layer, linear);
      const std::vector<lora::Factors> factors =
          lora::read_factors(l.stack, lora::Apply::fold, linear.key, l.factors, l.stream, l.uploader);
      if (!factors.empty())
        lora::fold(l.values, linear.rows, linear.cols, factors, l.stream, l.fold_scratch, l.fold_scratch_bytes);
      const linear::Weight out =
          wrap_weight(l.alloc(linear::weight_bytes(Format::int8, linear.rows, linear.cols)), Format::int8, linear.rows,
                      linear.cols);
      linear::quantize_weight(Format::int8, l.values, std::optional<std::uint64_t>(lora::seed_of(linear.key)), out,
                              l.stream);
      return out;
    }
    std::vector<std::int8_t> codes(static_cast<std::size_t>(linear.rows) * static_cast<std::size_t>(linear.cols));
    std::vector<float> scale(static_cast<std::size_t>(linear.rows));
    quant::expand_asym_int8(*res.file, stem, *layer, linear.rows, linear.cols, codes.data(), scale.data());
    const linear::Weight out =
        wrap_weight(l.alloc(linear::weight_bytes(Format::int8, linear.rows, linear.cols)), Format::int8, linear.rows,
                    linear.cols);
    upload(l, out.codes, codes.data(), codes.size());
    upload(l, out.scale, scale.data(), scale.size() * sizeof(float));
    sync_ephemeral_upload(l);
    return out;
  }
  quant::AsymPacked packed;
  quant::read_asym_packed(*res.file, stem, *layer, linear.rows, linear.cols, packed);
  void* mem = l.alloc(linear::weight_bytes(Format::int8_cb4, linear.rows, linear.cols));
  linear::Weight out = linear::int8_cb4::place(mem, linear.rows, linear.cols);
  out.asym = l.asym;
  upload(l, out.codes, packed.codes.data(), packed.codes.size());
  upload(l, const_cast<std::uint8_t*>(out.block_scale), packed.s_rel.data(), packed.s_rel.size());
  upload(l, out.scale, packed.s_channel.data(), packed.s_channel.size() * sizeof(float));
  upload(l, const_cast<std::int8_t*>(out.codebook_lut), packed.lut.data(), packed.lut.size());
  sync_ephemeral_upload(l);
  return out;
}

}

void check_counts(const Load& l) {
  const std::pair<std::string_view, int> counts[] = {{"blocks.", block_count}, {"token_refiner.blocks.", refiner_block_count}};
  for (const auto& [name, count] : counts) {
    const std::string extra = std::string(l.root) + std::string(name) + std::to_string(count) + ".";
    for (const std::string& tensor : l.file.names())
      if (tensor.starts_with(extra))
        throw std::runtime_error(l.path.string() + ": " + tensor + ": the model has " + std::to_string(count) + " of '" +
                                 std::string(name) + "'");
  }
}

void load_folded_fp32(const Load& l, const lora::Linear& linear) {
  const Format stored = check_linear(l, linear);
  if (stored == Format::int8_cb4) {
    if (!l.values) throw std::runtime_error(linear.key + ": fold of asym_w4a8_int8 needs the FP32 value scratch");
    ResolvedTensor res;
    const std::string stem = linear_stem(l, linear, &res);
    auto layer = quant::find_asym_layer(asym_catalog_for(l, *res.file), *res.file, stem);
    if (!layer) throw std::runtime_error(linear.key + ": missing asym_w4a8_int8 metadata");
    const TensorView& rel = res.file->at(stem + ".weight_s_rel");
    if (rel.dtype == Dtype::f8_e4m3) layer->s_rel_fp8 = true;
    else if (rel.dtype == Dtype::f32) layer->s_rel_fp8 = false;
    else throw std::runtime_error(stem + ".weight_s_rel must be F8_E4M3 or F32");
    upload_original_domain(l, *res.file, stem, *layer, linear);
    const std::vector<lora::Factors> factors =
        lora::read_factors(l.stack, lora::Apply::fold, linear.key, l.factors, l.stream, l.uploader);
    if (!factors.empty())
      lora::fold(l.values, linear.rows, linear.cols, factors, l.stream, l.fold_scratch, l.fold_scratch_bytes);
    return;
  }
  linear::Weight in = wrap_weight(l.stage, stored, linear.rows, linear.cols);
  upload_linear_stored(l, linear, stored, in);
  linear::dequantize_weight(stored, in, l.values, l.stream);
  const std::vector<lora::Factors> factors =
      lora::read_factors(l.stack, lora::Apply::fold, linear.key, l.factors, l.stream, l.uploader);
  if (!factors.empty())
    lora::fold(l.values, linear.rows, linear.cols, factors, l.stream, l.fold_scratch, l.fold_scratch_bytes);
}

Bf16Materialized materialize_bf16_linear(const Load& l, const lora::Linear& lin, void* d_out,
                                         __nv_bfloat16* host_dst, std::vector<__nv_bfloat16>& host_tmp) {
  const Format stored = check_linear(l, lin);
  const std::string rel = strip_diffusion_prefix(lin.key);
  const bool is_patched = lora::factor_bytes(l.stack, lora::Apply::fold, lin.key) > 0;
  const std::size_t count = std::size_t(lin.rows) * lin.cols;
  const std::size_t bytes = count * sizeof(__nv_bfloat16);
  if (!is_patched && stored == Format::bf16) {
    const ResolvedTensor res = resolve_tensor(l, rel + ".weight");
    const TensorView& v = res.file->at(res.name);
    if (v.dtype == Dtype::bf16 && !res.swap_row_halves)
      return {Bf16Source::raw_host, res.file->slice(v), nullptr, bytes};
    __nv_bfloat16* dst = host_dst;
    if (!dst) {
      host_tmp.resize(count);
      dst = host_tmp.data();
    }
    read_into(*res.file, res.name, dst, count);
    if (res.swap_row_halves) swap_row_halves(dst, lin.rows, std::size_t(lin.cols));
    return {Bf16Source::host_buf, {}, nullptr, bytes};
  }
  load_folded_fp32(l, lin);
  const linear::Weight dev_out = wrap_weight(d_out, Format::bf16, lin.rows, lin.cols);
  linear::quantize_weight(Format::bf16, l.values,
                          is_patched ? std::optional<std::uint64_t>(lora::seed_of(lin.key)) : std::nullopt,
                          dev_out, l.stream);
  return {Bf16Source::dev_stage, {}, dev_out.codes, bytes};
}

std::size_t block_header_bytes() {
  std::size_t off = 0;
  auto add = [&](std::size_t b) { off = round_up(off, std::size_t(256)) + b; };
  add(std::size_t(hidden) * sizeof(__nv_bfloat16));
  add(std::size_t(hidden) * sizeof(__nv_bfloat16));
  add(std::size_t(head_dim) * sizeof(__nv_bfloat16));
  add(std::size_t(head_dim) * sizeof(__nv_bfloat16));
  add(std::size_t(k_adaln_rows) * curve_dim * sizeof(__nv_bfloat16));
  add(std::size_t(k_adaln_rows) * sizeof(float));
  return off;
}

void load_adaln_linear(const Load& l, std::string_view rel_prefix, int rows,
                       const __nv_bfloat16*& dst_w, const float*& dst_b) {
  if (l.unpruned_adaln) {
    const ProjectedAdaln proj =
        project_unpruned_adaln(*l.unpruned_adaln, l.file, l.path, std::string(l.root) + std::string(rel_prefix), rows);
    const std::size_t w_bytes = proj.weight.size() * sizeof(__nv_bfloat16);
    const std::size_t b_bytes = proj.bias.size() * sizeof(float);
    void* dev_w = l.alloc(w_bytes);
    void* dev_b = l.alloc(b_bytes);
    upload(l, dev_w, proj.weight.data(), w_bytes);
    upload(l, dev_b, proj.bias.data(), b_bytes);
    dst_w = static_cast<const __nv_bfloat16*>(dev_w);
    dst_b = static_cast<const float*>(dev_b);
    return;
  }
  const std::string key = "diffusion_model." + std::string(rel_prefix);
  const lora::Linear lin{key, rows, curve_dim, 0, lora::BranchKind::shadow_fold, true};
  dst_w = load_bf16_weight(l, lin);
  dst_b = upload_adaln_bias(l, std::string(rel_prefix) + ".bias", rows, key);
}

void load_block_header(const Load& l, int i, Block& block) {
  using bf16 = __nv_bfloat16;
  const std::string at = "blocks." + std::to_string(i) + ".";
  block.norm1 = upload<bf16>(l, at + "norm1.weight", {hidden});
  block.norm2 = upload<bf16>(l, at + "norm2.weight", {hidden});
  block.q_norm = upload<bf16>(l, at + "attn.q_norm.weight", {head_dim});
  block.k_norm = upload<bf16>(l, at + "attn.k_norm.weight", {head_dim});
  load_adaln_linear(l, at + "adaln_proj.linear", int(k_adaln_rows), block.adaln, block.adaln_bias);
}

void finish_block(Model& model, Load& l, int i, std::byte* stage_buf) {
  Weights& w = model.weights;
  w.block_bytes[i] = model.heap.used() - w.block_offset[i];
  if (l.block_dev_copies && !l.block_dev_copies->empty()) {
    upload_batch(l, *l.block_dev_copies);
    l.block_dev_copies->clear();
    l.block_dev_copies = nullptr;
  }
  if (l.block_host_direct) {
    if (l.block_host_copies && !l.block_host_copies->empty()) {
      read_host_batch(l, *l.block_host_copies);
      l.block_host_copies->clear();
    }
    std::byte* host_blk = model.heap.host_mut_at(w.block_offset[i]);
    w.blocks[i] = rebase_block(w.blocks[i], reinterpret_cast<std::uintptr_t>(host_blk),
                               model.heap.base_address() + w.block_offset[i]);
    l.block_host_direct = false;
    l.block_host_copies = nullptr;
  } else if (l.block_stage) {
    if (l.block_spill && (!l.block_host_copies || l.block_host_copies->empty())) {
      if (l.block_d2h_ranges) {
        for (const auto& [off, len] : *l.block_d2h_ranges) {
          if (len > 0)
            model.heap.spill_device_range(w.block_offset[i] + off, len, stage_buf + off, l.stream);
        }
        l.block_d2h_ranges->clear();
      } else {
        model.heap.spill_device_range(w.block_offset[i], w.block_bytes[i], stage_buf, l.stream);
      }
    } else {
      std::byte* host_blk = model.heap.host_mut_at(w.block_offset[i]);
      if (l.block_d2h_ranges) {
        for (const auto& [off, len] : *l.block_d2h_ranges) {
          if (len == 0) continue;
          if (l.uploader && len >= (std::size_t(4) << 20)) l.uploader->download(host_blk + off, stage_buf + off, len, l.stream);
          else CUDA_CHECK(cudaMemcpyAsync(host_blk + off, stage_buf + off, len, cudaMemcpyDeviceToHost, l.stream));
        }
        l.block_d2h_ranges->clear();
        if (l.block_host_copies && !l.block_host_copies->empty()) {
          try {
            read_host_batch(l, *l.block_host_copies);
          } catch (...) {
            gpu::drain_teardown(l.stream);
            throw;
          }
          l.block_host_copies->clear();
        }
      } else if (l.uploader && w.block_bytes[i] >= (std::size_t(4) << 20)) {
        l.uploader->download(host_blk, stage_buf, w.block_bytes[i], l.stream);
      } else {
        CUDA_CHECK(cudaMemcpyAsync(host_blk, stage_buf, w.block_bytes[i], cudaMemcpyDeviceToHost, l.stream));
      }
      gpu::sync_download(l.stream);
    }
    w.blocks[i] = rebase_block(w.blocks[i], reinterpret_cast<std::uintptr_t>(stage_buf),
                               model.heap.base_address() + w.block_offset[i]);
    l.block_stage = nullptr;
    l.block_d2h_ranges = nullptr;
    l.block_host_copies = nullptr;
  }
}

void download_stage_range(const Load& l, std::byte* host_dst, const std::byte* stage_src, std::size_t bytes) {
  if (bytes == 0) return;
  if (l.uploader && bytes >= (std::size_t(4) << 20)) l.uploader->download(host_dst, stage_src, bytes, l.stream);
  else CUDA_CHECK(cudaMemcpyAsync(host_dst, stage_src, bytes, cudaMemcpyDeviceToHost, l.stream));
  gpu::sync_download(l.stream);
}

void save_stage_range(Model& model, const Load& l, std::size_t heap_off, const std::byte* stage_src,
                      std::size_t bytes) {
  if (bytes == 0) return;
  if (l.block_spill) {
    model.heap.spill_device_range(heap_off, bytes, stage_src, l.stream);
    return;
  }
  download_stage_range(l, model.heap.host_mut_at(heap_off), stage_src, bytes);
}

std::size_t load_arena_floor_bytes(const Model& model) {
  const H3Mode floor_mode{.qkv_chunk = linear::is_quantized(model.profile.precision.weights) ? 2048 : 0,
                          .skip_reuse = true, .ring_mode = RingMode::linear_2slot};
  const DitScratchBytes sc = measure_dit_scratch(model, 8192, 256, 0, {}, 8192, floor_mode);
  return std::size_t(8192) * (std::size_t(hidden) + heads * head_dim) * sizeof(__nv_bfloat16) +
         std::max({sc.attn_scratch, sc.out_scratch, sc.mlp_scratch});
}

}

namespace {

struct ResidencyPlan {
  std::size_t effective_budget_bytes = 0;
  std::size_t expected_branch_bytes = 0;
  std::size_t branch_non_block_bytes = 0;
  bool offload_refiner = false;
  std::size_t ref_value_bytes = 0, ref_stage_bytes = 0, ref_factor_bytes = 0, ref_out_bytes = 0;
  std::size_t blk_value_bytes = 0, blk_stage_bytes = 0, blk_factor_bytes = 0;
  std::size_t adaln_value_bytes = 0, adaln_stage_bytes = 0, adaln_factor_bytes = 0;
  bool blk_needs_fold_or_convert = false;
};

void validate_quantized_checkpoint(const std::filesystem::path& checkpoint, const Safetensors& file, const Model& model,
                                   const lora::Stack& stack, const W4A4LoadOptions& w4a4, bool self_contained_w4a4,
                                   bool self_contained_nvfp4) {
  if (has_w4a4_blocks(file) && !self_contained_w4a4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": this file is a W4A4 block sidecar (missing non-block tensors such as model.diffusion_model.adaln_t_table); "
        "export a self-contained INT4 checkpoint via `tela quantize --format int4`");
  }
  if (has_nvfp4_blocks(file) && !self_contained_nvfp4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": this file is an NVFP4 block sidecar (missing non-block tensors such as model.diffusion_model.adaln_t_table); "
        "export a self-contained NVFP4 checkpoint via `tela quantize --format nvfp4`");
  }
  if (!self_contained_w4a4 && !self_contained_nvfp4) return;
  if (self_contained_w4a4 && model.profile.precision.weights != linear::Format::int4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": checkpoint is a pre-quantized self-contained INT4 model; pass --quant dit=w4a8 or --quant dit=w4a4");
  }
  if (self_contained_nvfp4 && model.profile.precision.weights != linear::Format::nvfp4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": checkpoint is a pre-quantized self-contained NVFP4 model; pass --quant dit=nvfp4 or --quant dit=nvfp4a8");
  }
  std::string fold_name;
  for (const lora::File& lf : stack.files)
    if (lf.apply == lora::Apply::fold) { fold_name = lf.path.filename().string(); break; }
  const char* kind_name = self_contained_nvfp4 ? "NVFP4" : "W4A4";
  if (!fold_name.empty()) {
    throw std::runtime_error(
        checkpoint.string() +
        ": :fold LoRAs cannot be applied to a pre-quantized self-contained " + kind_name + " checkpoint; "
        "use :branch instead (e.g. --lora " + fold_name +
        ":1.0:branch) or pass an unquantized INT8/BF16 base checkpoint for :fold");
  }
  if (!w4a4.adapter_overlay.empty()) {
    throw std::runtime_error(
        checkpoint.string() +
        ": adapter overlays (e.g. pi-H3 DWD) cannot be applied to a pre-quantized self-contained " + kind_name +
        " checkpoint; pass the unquantized INT8/BF16 base checkpoint");
  }
}

void load_output_head(const detail::Load& l, std::string_view prefix, int out_dim, int pdd_steps,
                      const __nv_bfloat16*& weight, const float*& bias, bool allow_missing_bias = false) {
  using bf16 = __nv_bfloat16;
  const std::string key = "diffusion_model." + std::string(prefix);
  const std::string w_name = std::string(prefix) + ".weight", b_name = std::string(prefix) + ".bias";
  const lora::Linear lin{key, std::max(1, pdd_steps) * out_dim, hidden, out_dim, lora::BranchKind::shadow_fold, true};
  if (pdd_steps <= 1) {
    weight = detail::load_bf16_weight(l, lin);
    bias = detail::upload_bias_with_fold(l, b_name, out_dim, key, false, allow_missing_bias);
    return;
  }
  const std::size_t one_w = std::size_t(out_dim) * hidden, one_b = std::size_t(out_dim);
  const std::size_t total_w = std::size_t(pdd_steps) * one_w, total_b = std::size_t(pdd_steps) * one_b;
  std::vector<float> raw_w(total_w), raw_b(total_b, 0.f);
  if (lora::has_entries(l.stack, lora::Apply::fold, key)) {
    detail::load_folded_fp32(l, lin);
    CUDA_CHECK(cudaMemcpyAsync(raw_w.data(), l.values, total_w * sizeof(float), cudaMemcpyDeviceToHost, l.stream));
    gpu::sync_download(l.stream);
  } else {
    const detail::ResolvedTensor rw = detail::resolve_tensor(l, w_name);
    expect_float(*rw.file, rw.name, {std::int64_t(pdd_steps) * out_dim, hidden});
    read_into(*rw.file, rw.name, raw_w.data(), total_w);
  }
  if (!allow_missing_bias || detail::has_tensor(l, b_name)) {
    const detail::ResolvedTensor rb = detail::resolve_tensor(l, b_name);
    expect_float(*rb.file, rb.name, {std::int64_t(pdd_steps) * out_dim});
    read_into(*rb.file, rb.name, raw_b.data(), total_b);
  }
  if (lora::has_bias_entries(l.stack, lora::Apply::fold, key))
    lora::fold_bias(l.stack, lora::Apply::fold, key, raw_b);
  std::vector<bf16> bank_w(total_w);
  for (int k = 0; k < pdd_steps; ++k) {
    for (std::size_t i = 0; i < one_w; ++i)
      bank_w[std::size_t(k) * one_w + i] =
          __float2bfloat16_rn(k == 0 ? raw_w[i] : raw_w[i] + raw_w[std::size_t(k) * one_w + i]);
    if (k > 0)
      for (std::size_t i = 0; i < one_b; ++i) raw_b[std::size_t(k) * one_b + i] += raw_b[i];
  }
  void *dev_w = l.alloc(total_w * sizeof(bf16)), *dev_b = l.alloc(total_b * sizeof(float));
  detail::upload(l, dev_w, bank_w.data(), total_w * sizeof(bf16));
  detail::upload(l, dev_b, raw_b.data(), total_b * sizeof(float));
  weight = static_cast<const bf16*>(dev_w);
  bias = static_cast<const float*>(dev_b);
}

void load_non_block_weights(const Safetensors& file, const detail::Load& l, Weights& w) {
  using bf16 = __nv_bfloat16;
  w.adaln_unpruned = bool(l.unpruned_adaln);
  if (l.unpruned_adaln) {
    const std::size_t bytes = l.unpruned_adaln->table.size() * sizeof(float);
    void* to = l.alloc(bytes);
    detail::upload(l, to, l.unpruned_adaln->table.data(), bytes);
    w.curve_table = static_cast<const float*>(to);
  } else {
    w.curve_table = detail::upload<float>(l, "adaln_t_table", {curve_rows, curve_dim});
  }
  w.inv_freq = detail::upload<float>(l, "rope.inv_freq", {rope_freqs});
  w.has_audio = detail::has_tensor(l, "audio_patch_proj.weight");
  const PddConfig pdd = detail::detect_pdd_config(file, l);
  w.head.pdd_steps = pdd.steps;
  w.head.pdd_audio_steps = w.has_audio ? pdd.audio_steps : 1;
  w.head.pdd_sigmas = pdd.sigmas;

  const lora::Linear vp{"diffusion_model.video_patch_proj", hidden, video_in, 0, lora::BranchKind::shadow_fold, true};
  w.io.video_patch = detail::load_bf16_weight(l, vp);
  w.io.video_patch_bias = detail::upload_bias_with_fold(l, "video_patch_proj.bias", hidden, vp.key);
  if (w.has_audio) {
    const lora::Linear ap{"diffusion_model.audio_patch_proj", hidden, audio_in, 0, lora::BranchKind::shadow_fold, true};
    w.io.audio_patch = detail::load_bf16_weight(l, ap);
    w.io.audio_patch_bias = detail::upload_bias_with_fold(l, "audio_patch_proj.bias", hidden, ap.key);
  }
  w.head_norm = detail::upload<bf16>(l, "final_layer.norm.weight", {hidden});
  detail::load_adaln_linear(l, "final_layer.adaln_proj.linear", 2 * hidden, w.io.head_adaln, w.io.head_adaln_bias);
  w.base_io = w.io;

  load_output_head(l, "final_layer.video_out", video_in, w.head.pdd_steps, w.head.video_w, w.head.video_b);
  if (w.has_audio)
    load_output_head(l, "final_layer.audio_out", audio_in, w.head.pdd_audio_steps, w.head.audio_w, w.head.audio_b, true);
  w.head.base_video_w = w.head.video_w;
  w.head.base_video_b = w.head.video_b;
  w.head.base_audio_w = w.head.audio_w;
  w.head.base_audio_b = w.head.audio_b;
  if (w.head.pdd_steps > 1) {
    w.head.kind = HeadKind::pdd;
    log("pdd", std::format("loaded PDD head bank: video_steps={} audio_steps={} sigmas={} has_audio={}",
                           w.head.pdd_steps, w.has_audio ? w.head.pdd_audio_steps : 0, w.head.pdd_sigmas.size(),
                           w.has_audio ? "yes" : "no"));
  }
  if (w.head.has_output_head()) {
    if (const auto src = resolve_folded_basis(file, l.path, l.stack, w.head.pdd_steps, w.has_audio))
      load_basis_head(*src, l.heap, w.has_audio, w.head, true, l.stream, l.uploader);
  }
  w.refiner_norm = detail::upload<bf16>(l, "token_refiner.final_norm.weight", {hidden});
}

std::size_t shadow_fold_branch_bytes(const lora::Stack& stack, const lora::Linear& lin) {
  std::size_t bytes = 0;
  if (lora::has_entries(stack, lora::Apply::branch, lin.key))
    bytes += round_up(std::size_t(lin.rows) * std::size_t(lin.cols) * sizeof(__nv_bfloat16), std::size_t(256));
  if (lin.has_bias && lora::has_bias_entries(stack, lora::Apply::branch, lin.key))
    bytes += round_up(std::size_t(lin.rows) * sizeof(float), std::size_t(256));
  return bytes;
}

ResidencyPlan plan_dit_residency(const Model& model, const detail::Load& l, const H3Linears& h3_lin,
                                 const lora::Stack& stack, const W4A4LoadOptions& w4a4, bool self_contained) {
  using linear::Format;
  ResidencyPlan plan;
  const std::size_t owned = model.heap.mapped() + model.arena.capacity() + model.branch_heap.mapped();
  plan.effective_budget_bytes = vram::usable_bytes(model.heap.device(), owned, w4a4.vram_budget);

  std::size_t total_blocks_est = std::size_t(block_count) * detail::block_header_bytes();
  std::size_t refiner_cond_bytes = 0;
  const Format target = model.profile.precision.weights;

  const auto gemms = h3_lin.block_gemms();
  std::array<Format, block_count * 4> runtime_fmt{};
  detail::fill_block_runtime(l, gemms, target, self_contained, runtime_fmt);
  for (std::size_t idx = 0; idx < gemms.size(); ++idx) {
    const lora::Linear& lin = gemms[idx];
    const std::size_t br_bytes = round_up(lora::factor_bytes(stack, lora::Apply::branch, lin.key), std::size_t(256));
    plan.expected_branch_bytes += br_bytes;
    total_blocks_est += linear::weight_bytes(runtime_fmt[idx], lin.rows, lin.cols);
    if (self_contained) continue;
    const Format stored = detail::check_linear(l, lin);
    const std::size_t fbytes = lora::factor_bytes(stack, lora::Apply::fold, lin.key);
    if (stored == Format::int8_cb4) {
      if (fbytes > 0) {
        plan.blk_value_bytes = std::max(plan.blk_value_bytes, std::size_t(lin.rows) * lin.cols * sizeof(float));
        plan.blk_factor_bytes = std::max(plan.blk_factor_bytes, fbytes);
        plan.blk_needs_fold_or_convert = true;
      }
      continue;
    }
    const std::size_t vbytes = std::size_t(lin.rows) * lin.cols * sizeof(float);
    const std::size_t sbytes = linear::weight_bytes(stored, lin.rows, lin.cols);
    plan.blk_value_bytes = std::max(plan.blk_value_bytes, vbytes);
    plan.blk_stage_bytes = std::max(plan.blk_stage_bytes, sbytes);
    plan.blk_factor_bytes = std::max(plan.blk_factor_bytes, fbytes);
    if (fbytes > 0 || stored != target) plan.blk_needs_fold_or_convert = true;
  }

  for (const lora::Linear& lin : h3_lin.block_adalns()) {
    if (l.unpruned_adaln) {
      detail::validate_unpruned_adaln(l, detail::strip_diffusion_prefix(lin.key), lin.rows);
      continue;
    }
    const std::size_t br_bytes = shadow_fold_branch_bytes(stack, lin);
    plan.expected_branch_bytes += br_bytes;
    plan.branch_non_block_bytes += br_bytes;
    const std::size_t fbytes = lora::factor_bytes(stack, lora::Apply::fold, lin.key);
    if (fbytes > 0) {
      const Format stored = detail::check_linear(l, lin);
      const std::size_t vbytes = std::size_t(lin.rows) * lin.cols * sizeof(float);
      const std::size_t sbytes = linear::weight_bytes(stored, lin.rows, lin.cols);
      plan.blk_value_bytes = std::max(plan.blk_value_bytes, vbytes);
      plan.blk_stage_bytes = std::max(plan.blk_stage_bytes, sbytes);
      plan.blk_factor_bytes = std::max(plan.blk_factor_bytes, fbytes);
      plan.adaln_value_bytes = std::max(plan.adaln_value_bytes, vbytes);
      plan.adaln_stage_bytes = std::max(plan.adaln_stage_bytes, sbytes);
      plan.adaln_factor_bytes = std::max(plan.adaln_factor_bytes, fbytes);
      plan.blk_needs_fold_or_convert = true;
    }
  }

  auto scan_non_block = [&](const lora::Linear& lin, bool is_refiner_or_cond) {
    if (l.unpruned_adaln && is_adaln_key(lin.key)) {
      detail::validate_unpruned_adaln(l, detail::strip_diffusion_prefix(lin.key), lin.rows);
      return;
    }
    const std::size_t br_bytes = lin.branch == lora::BranchKind::shadow_fold
                                     ? shadow_fold_branch_bytes(stack, lin)
                                     : round_up(lora::factor_bytes(stack, lora::Apply::branch, lin.key), std::size_t(256));
    plan.expected_branch_bytes += br_bytes;
    plan.branch_non_block_bytes += br_bytes;
    if (is_refiner_or_cond) refiner_cond_bytes += linear::weight_bytes(Format::bf16, lin.rows, lin.cols);
    const std::size_t fbytes = lora::factor_bytes(stack, lora::Apply::fold, lin.key);
    const Format stored = (is_refiner_or_cond || fbytes > 0) ? detail::check_linear(l, lin) : Format::bf16;
    if (fbytes > 0 || stored != Format::bf16) {
      plan.ref_value_bytes = std::max(plan.ref_value_bytes, std::size_t(lin.rows) * lin.cols * sizeof(float));
      plan.ref_stage_bytes = std::max(plan.ref_stage_bytes, linear::weight_bytes(stored, lin.rows, lin.cols));
      plan.ref_factor_bytes = std::max(plan.ref_factor_bytes, fbytes);
      plan.ref_out_bytes = std::max(plan.ref_out_bytes, linear::weight_bytes(Format::bf16, lin.rows, lin.cols));
    }
  };
  for (const lora::Linear& lin : h3_lin.refiner_gemms()) scan_non_block(lin, true);
  scan_non_block(h3_lin.condition(), true);
  for (const lora::Linear& lin : h3_lin.head_io()) scan_non_block(lin, false);

  const std::size_t arena_floor = detail::load_arena_floor_bytes(model);
  plan.offload_refiner = w4a4.force_host_refiner ||
      (total_blocks_est + refiner_cond_bytes + plan.expected_branch_bytes + arena_floor) > plan.effective_budget_bytes;
  return plan;
}

void stream_dit_blocks(Model& model, detail::Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                       bool self_contained_w4a4, bool self_contained_nvfp4, const W4A4LoadOptions& w4a4,
                       const H3Linears& h3_lin, const ResidencyPlan& plan,
                       std::chrono::steady_clock::time_point t_load_start) {
  using linear::Format;
  Weights& w = model.weights;
  const auto blk_gemms = h3_lin.block_gemms();
  int resident = block_count;
  if (model.profile.precision.weights == Format::int4 || model.profile.precision.weights == Format::nvfp4) {
    const bool is_nvfp4 = model.profile.precision.weights == Format::nvfp4;
    resident = detail::load_quantized_blocks(
        is_nvfp4 ? quant::Format::nvfp4 : quant::Format::w4a4, model, l, scratch, checkpoint,
        is_nvfp4 ? self_contained_nvfp4 : self_contained_w4a4, w4a4, h3_lin, plan.effective_budget_bytes,
        plan.blk_value_bytes, plan.blk_stage_bytes, plan.blk_factor_bytes, plan.adaln_value_bytes,
        plan.adaln_stage_bytes, plan.adaln_factor_bytes, t_load_start, plan.expected_branch_bytes,
        plan.branch_non_block_bytes);
  } else {
    const Format target = model.profile.precision.weights;
    std::array<Format, block_count * 4> runtime_fmt{};
    std::array<Format, block_count> block_fmt;
    block_fmt.fill(target);
    detail::fill_block_runtime(l, blk_gemms, target, self_contained_w4a4 || self_contained_nvfp4, runtime_fmt);
    for (int i = 0; i < block_count; ++i) block_fmt[std::size_t(i)] = runtime_fmt[std::size_t(i) * 4];
    constexpr std::size_t k_fold_gemm_scratch = std::size_t(64) << 20;
    const std::size_t fold_gemm_bytes = plan.blk_factor_bytes > 0 ? k_fold_gemm_scratch : 0;
    const std::size_t fold_scratch =
        plan.blk_needs_fold_or_convert
            ? (plan.blk_value_bytes + plan.blk_stage_bytes + plan.blk_factor_bytes + fold_gemm_bytes)
            : 0;
    const std::string load_label = "load:" + checkpoint.filename().string();
    resident = detail::load_dit_blocks(
        model, l, scratch, plan.effective_budget_bytes, fold_scratch,
        [&](int i, int j) {
          const lora::Linear& lin = blk_gemms[std::size_t(i) * 4 + j];
          return linear::weight_bytes(runtime_fmt[std::size_t(i) * 4 + j], lin.rows, lin.cols);
        },
        [&](int) {
          if (plan.blk_needs_fold_or_convert) {
            l.values = static_cast<float*>(scratch.alloc(plan.blk_value_bytes));
            l.stage = scratch.alloc(plan.blk_stage_bytes);
            if (plan.blk_factor_bytes > 0) l.factors = scratch.alloc(plan.blk_factor_bytes);
            if (fold_gemm_bytes > 0) {
              l.fold_scratch = scratch.alloc(fold_gemm_bytes);
              l.fold_scratch_bytes = fold_gemm_bytes;
            }
          }
        },
        [&](int, int, std::size_t idx) { return detail::load_linear(l, blk_gemms[idx], runtime_fmt[idx]); },
        [&](int i) {
          w.blocks[i].format = block_fmt[std::size_t(i)];
          if (w4a4.on_calibrate) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load_start).count();
            w4a4.on_calibrate(i + 1, block_count, ms, load_label);
          }
        },
        !plan.blk_needs_fold_or_convert, plan.blk_needs_fold_or_convert, plan.expected_branch_bytes, plan.branch_non_block_bytes);
  }

  model.resident_blocks = resident;
  model.stream_pieces = {};
  if (resident < block_count) {
    std::size_t max_blk = 0;
    for (int i = 0; i < block_count; ++i) max_blk = std::max(max_blk, w.block_bytes[i]);
    model.stream_pieces.slot_bytes = round_up(max_blk, std::size_t(256));
    model.stream_pieces.copies.reserve(block_count - resident);
    for (int i = resident; i < block_count; ++i)
      model.stream_pieces.copies.push_back(model.heap.host_copies(w.block_offset[i], w.block_bytes[i]));
  }
  if (plan.offload_refiner || resident < block_count) {
    log("dit_load",
        std::format("budget_mib={:.0f} refiner={} resident={}/{} heap_mapped_mib={:.1f} heap_used_mib={:.1f} checkpoint_tail_bytes={}",
                    double(plan.effective_budget_bytes) / (1024.0 * 1024.0), plan.offload_refiner ? "host" : "gpu",
                    resident, block_count, double(model.heap.mapped()) / (1024.0 * 1024.0),
                    double(model.heap.used()) / (1024.0 * 1024.0), model.heap.borrowed_bytes()));
  }
}

}

void load(Model& model, const std::filesystem::path& checkpoint, const lora::Stack& stack, cudaStream_t stream,
          const W4A4LoadOptions& w4a4) {
  using bf16 = __nv_bfloat16;
  using linear::Format;

  const auto t_load_start = std::chrono::steady_clock::now();
  auto owner = std::make_shared<Safetensors>(checkpoint);
  const Safetensors& file = *owner;
  const bool self_contained_w4a4 = is_self_contained_w4a4(file);
  const bool self_contained_nvfp4 = is_self_contained_nvfp4(file);
  validate_quantized_checkpoint(checkpoint, file, model, stack, w4a4, self_contained_w4a4, self_contained_nvfp4);

  std::optional<Safetensors> overlay_owner;
  os::AsyncPrefaulter lora_prefaulter;
  if (!stack.maps.empty()) {
    std::vector<os::PrefaultRange> ranges;
    for (const Safetensors& st : stack.maps) {
      for (std::size_t s = 0; s < st.shard_count(); ++s) {
        const os::MappedFile& shard = st.shard(s);
        if (!shard.empty() && !shard.is_cached(0, shard.size())) ranges.push_back({shard.data(), shard.size()});
      }
    }
    if (!ranges.empty()) lora_prefaulter.start(std::move(ranges));
  }
  PinnedUploader uploader("dit_uploader_unpinned");
  detail::Load l =
      detail::make_load(checkpoint, file, stack, model.heap, stream, w4a4.adapter_overlay, overlay_owner, &uploader);
  l.asym = model.profile.precision.asym;
  l.cc = model.profile.facts.cc;
  if (model.graph_cache) model.graph_cache->clear();
  l.checkpoint_owner = std::move(owner);
  l.spill_dir = w4a4.spill_dir;
  model.stream_pieces = {};
  model.heap.reset();
  model.refiner_pinned.reset();
  model.vram_budget = w4a4.vram_budget;
  model.weights.reset();
  Weights& w = model.weights;

  const bool has_audio = detail::has_tensor(l, "audio_patch_proj.weight");
  const PddConfig pdd = detail::detect_pdd_config(file, l);
  const H3Linears h3_lin = linears_for(has_audio, pdd.steps, has_audio ? pdd.audio_steps : 1);
  const ResidencyPlan plan =
      plan_dit_residency(model, l, h3_lin, stack, w4a4, self_contained_w4a4 || self_contained_nvfp4);

  Heap scratch;
  void* ref_out_stage = nullptr;
  if (plan.ref_value_bytes > 0) {
    l.values = static_cast<float*>(scratch.alloc(plan.ref_value_bytes));
    l.stage = scratch.alloc(plan.ref_stage_bytes);
    if (plan.ref_factor_bytes > 0) {
      l.factors = scratch.alloc(plan.ref_factor_bytes);
      l.fold_scratch_bytes = std::size_t(64) << 20;
      l.fold_scratch = scratch.alloc(l.fold_scratch_bytes);
    }
    if (plan.offload_refiner && plan.ref_out_bytes > 0) ref_out_stage = scratch.alloc(plan.ref_out_bytes);
  }

  load_non_block_weights(file, l, w);

  const auto ref_lins = h3_lin.refiner_gemms();
  if (plan.offload_refiner) {
    detail::load_refiner_pinned(model, l, h3_lin, ref_out_stage, w4a4.force_host_refiner);
  } else {
    std::size_t ridx = 0;
    for (int i = 0; i < refiner_block_count; ++i) {
      const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
      RefinerBlock& block = w.refiner[i];
      block.norm1 = detail::upload<bf16>(l, at + "norm1.weight", {hidden});
      block.norm2 = detail::upload<bf16>(l, at + "norm2.weight", {hidden});
      block.q_norm = detail::upload<bf16>(l, at + "attn.q_norm.weight", {head_dim});
      block.k_norm = detail::upload<bf16>(l, at + "attn.k_norm.weight", {head_dim});
      for (linear::Weight* weight : {&block.qkv, &block.out, &block.fc1, &block.fc2})
        *weight = detail::load_linear(l, ref_lins[ridx++], Format::bf16);
    }
    w.condition = detail::load_linear(l, h3_lin.condition(), Format::bf16);
  }
  if (!w4a4.dial_condition_bias.empty() && w4a4.dial_condition_bias.size() != std::size_t(hidden))
    throw std::runtime_error("dial_condition_bias has " + std::to_string(w4a4.dial_condition_bias.size()) +
                             " values, expected " + std::to_string(hidden));
  const bool has_lora_bias = lora::has_bias_entries(l.stack, lora::Apply::fold, h3_lin.condition().key);
  const bool has_dial_bias = std::any_of(w4a4.dial_condition_bias.begin(), w4a4.dial_condition_bias.end(),
                                         [](float v) { return v != 0.f; });
  if (has_lora_bias || has_dial_bias) {
    const detail::ResolvedTensor rb = detail::resolve_tensor(l, "condition_proj.bias");
    expect_float(*rb.file, rb.name, {hidden});
    std::vector<float> f32(hidden);
    read_into(*rb.file, rb.name, f32.data(), hidden);
    if (has_lora_bias) lora::fold_bias(l.stack, lora::Apply::fold, h3_lin.condition().key, f32);
    if (has_dial_bias)
      for (int i = 0; i < hidden; ++i) f32[i] += w4a4.dial_condition_bias[std::size_t(i)];
    std::vector<bf16> folded(hidden);
    for (int i = 0; i < hidden; ++i) folded[i] = __float2bfloat16_rn(f32[i]);
    void* to = l.alloc(std::size_t(hidden) * sizeof(bf16));
    detail::upload(l, to, folded.data(), std::size_t(hidden) * sizeof(bf16));
    w.condition.bias = static_cast<const bf16*>(to);
  } else {
    w.condition.bias = detail::upload<bf16>(l, "condition_proj.bias", {hidden});
  }

  if (scratch.used() > 0) {
    gpu::sync_setup(stream);
    scratch.reset();
    l.values = nullptr, l.stage = nullptr, l.factors = nullptr;
    l.fold_scratch = nullptr, l.fold_scratch_bytes = 0;
  }

  model.heap.align_granularity();
  w.non_block_bytes = model.heap.used();

  stream_dit_blocks(model, l, scratch, checkpoint, self_contained_w4a4, self_contained_nvfp4, w4a4, h3_lin, plan,
                    t_load_start);
  for (int i = 0; i < block_count; ++i) {
    w.blocks[i].base_adaln = w.blocks[i].adaln;
    w.blocks[i].base_adaln_bias = w.blocks[i].adaln_bias;
  }
  if (overlay_owner && l.overlay_hits > 0) {
    log("adapter_overlay", std::format("applied {} weight overrides from {}", l.overlay_hits,
                                       w4a4.adapter_overlay.filename().string()));
  }
  uploader.drain();
  gpu::sync_setup(stream);
  if (os::plan_host_tier(file.total_bytes(), 0, vram::probe_host_budget(model.heap.device())) == os::HostTier::disk) {
    file.advise_dontneed();
    os::trim_working_set(std::size_t(256) << 20);
  }
}

}
