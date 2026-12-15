#pragma once

#include "core/arena.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tela::quant {

enum class Format : std::uint8_t { w4a4, nvfp4 };

struct LinearSpec {
  std::string key;
  std::string full_key;
  int rows = 0;
  int cols = 0;
  int block_idx = 0;
  int rank = 0;
};

struct LayerBounds {
  int max_rows = 0;
  int max_cols = 0;
  int max_rank = 0;
};

LayerBounds layer_bounds(std::span<const LinearSpec> specs);

std::optional<std::string_view> detect_block_prefix(const Safetensors& file, Format format,
                                                    std::string_view probe_layer,
                                                    std::span<const std::string_view> candidate_roots);

bool has_quant_blocks(const Safetensors& file, Format format, std::string_view probe_layer,
                      std::span<const std::string_view> candidate_roots);

struct ActScalesSpec {
  std::string_view primary_filename;
  std::string_view fallback_filename;
  std::string_view model_label;
};

std::filesystem::path resolve_act_scales(const std::filesystem::path& explicit_path,
                                         const std::filesystem::path& checkpoint, const ActScalesSpec& spec,
                                         bool* used_fallback = nullptr,
                                         std::span<const parse::ModelRoot> model_roots = {});

std::string build_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                            const std::filesystem::path& act_scales_path,
                            const std::filesystem::path& adapter_overlay, std::string_view tag_override = {},
                            const linear::int4::CalibrateOptions* opts_override = nullptr);

std::string nvfp4_cache_tag(int hadamard, int svd_rank, int schema_version, std::string_view calibration);

std::string build_nvfp4_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                  const std::filesystem::path& act_scales_path,
                                  const std::filesystem::path& adapter_overlay, int hadamard, int svd_rank,
                                  int schema_version, std::string_view calibration);

std::optional<Safetensors> try_open_nvfp4_cache(const std::filesystem::path& cache_path, int expected_hadamard,
                                                std::string_view expected_cache_tag, std::size_t expected_tensors,
                                                std::string_view probe_layer,
                                                std::span<const std::string_view> candidate_roots);

std::size_t sweep_stale_temps(const std::filesystem::path& cache_dir, std::string_view log_tag = "nvfp4") noexcept;

int read_int8_convrot_groupsize(const Safetensors& st, std::string_view prefix, int cols);
void verify_convrot_256(const Safetensors& st, std::string_view prefix, int cols);
void convrot_inplace(float* x, int cols, int group_size);
void convrot_256_inplace(float* x, int cols);
void read_int8_row_scales(const Safetensors& st, std::string_view prefix, int rows, float* dst);

struct F16Range {
  std::size_t offset = 0;
  std::size_t elems = 0;
};

void cast_f16_ranges(std::span<const F16Range> ranges, std::byte* dev_base, cudaStream_t stream);
void read_tensor_bytes(const Safetensors& st, const std::string& key, void* dst, std::size_t expected_bytes,
                       std::string_view tag);

inline std::size_t advance_offset(std::size_t& cur, std::size_t bytes, std::size_t align = 256) noexcept {
  cur = round_up(cur, align);
  const std::size_t off = cur;
  cur += bytes;
  return off;
}

inline std::uint64_t hash_weights_fnv1a(std::initializer_list<std::uint64_t> values) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  for (std::uint64_t v : values) {
    h ^= v;
    h *= 1099511628211ull;
  }
  return h;
}

template <class BlockT>
void build_block_ring_pieces(const Heap& heap, std::span<const BlockT> blocks, int resident_blocks,
                             Pieces& out_pieces) {
  out_pieces.copies.clear();
  out_pieces.slot_bytes = 0;
  for (int i = resident_blocks; i < int(blocks.size()); ++i) {
    out_pieces.slot_bytes = std::max(out_pieces.slot_bytes, blocks[static_cast<std::size_t>(i)].bytes);
  }
  if (out_pieces.slot_bytes == 0) return;
  out_pieces.copies.reserve(static_cast<std::size_t>(blocks.size() - resident_blocks));
  for (int i = resident_blocks; i < int(blocks.size()); ++i) {
    const BlockT& blk = blocks[static_cast<std::size_t>(i)];
    out_pieces.copies.push_back(heap.host_copies(blk.heap_offset, blk.bytes));
  }
}

struct StagedSmall {
  std::vector<std::byte> buf;
  struct Patch {
    std::size_t host_off;
    std::byte* dst_dev;
    std::size_t bytes;
  };
  std::vector<Patch> patches;

  std::byte* alloc_patch(std::byte* dst_dev, std::size_t bytes) {
    const std::size_t off = round_up(buf.size(), std::size_t(16));
    buf.resize(off + bytes);
    patches.push_back({off, dst_dev, bytes});
    return buf.data() + off;
  }

  void append_copies(std::vector<DevCopy>& out) const {
    for (const Patch& p : patches) {
      out.push_back({p.dst_dev, ByteSource{buf.data() + p.host_off, p.bytes, nullptr, 0}});
    }
  }
};

class OnTheFlyInt8Stage {
 public:
  explicit OnTheFlyInt8Stage(const char* note_tag = "int8_otf_upload");
  ~OnTheFlyInt8Stage() noexcept;
  OnTheFlyInt8Stage(const OnTheFlyInt8Stage&) = delete;
  OnTheFlyInt8Stage& operator=(const OnTheFlyInt8Stage&) = delete;

  void init(std::size_t max_raw_bytes, std::size_t blk_bytes);
  void upload_batch(std::span<const DevCopy> copies, cudaStream_t stream);
  void quantize_matrix(const Safetensors& st, const std::string& w_key, int rows, int cols, std::byte* dst_codes,
                       float* dst_scale, cudaStream_t compute_stream);
  void finish(cudaStream_t compute_stream);

  std::byte* blk_dev() const noexcept { return blk_dev_; }

 private:
  Arena arena_;
  std::byte* raw_dev_[2] = {nullptr, nullptr};
  std::byte* blk_dev_ = nullptr;
  gpu::Stream copy_stream_;
  gpu::Event h2d_done_[2];
  gpu::Event compute_done_[2];
  bool slot_busy_[2] = {false, false};
  int next_slot_ = 0;
  PinnedUploader uploader_;
};

void queue_matrix_resident(const Safetensors& st, const std::string& stem, int rows, int cols, linear::Format fmt,
                           std::byte* dst_dev, std::size_t w_off, std::size_t sc_off, StagedSmall& small,
                           std::vector<DevCopy>& copies, std::vector<F16Range>& f16_ranges, std::string_view tag);

void populate_matrix_unmapped(const std::shared_ptr<const Safetensors>& st_owner, const std::string& stem, int rows,
                              int cols, linear::Format fmt, Heap& heap, std::size_t blk_heap_off, std::size_t w_off,
                              std::size_t sc_off, std::vector<F16Range>& f16_ranges, std::string_view tag);

const TensorView& require_tensor(const Safetensors& st, const std::string& name, std::string_view param = "upscaler");
std::optional<linear::Format> parse_dit_quant(std::string_view value);
linear::Format resolve_dit_weight_format(linear::Format ckpt_format, std::optional<linear::Format> requested, int dim,
                                         int hidden_dim, std::string_view tag, std::string_view hidden_label);
std::filesystem::path find_matching_safetensors(std::span<const parse::ModelRoot> roots,
                                                std::span<const std::string_view> folders,
                                                std::span<const std::string_view> preferred, std::string_view substr_a,
                                                std::string_view substr_b, std::string_view exclude_a = {},
                                                std::string_view exclude_b = {});
std::vector<parse::ModelRoot> vae_search_roots(std::span<const parse::ModelRoot> roots,
                                               const std::filesystem::path& checkpoint);
std::filesystem::path resolve_vae_asset(const std::filesystem::path& explicit_vae,
                                        const std::filesystem::path& checkpoint,
                                        std::span<const parse::ModelRoot> roots, std::string_view log_tag,
                                        std::span<const std::string_view> preferred, std::string_view primary_a,
                                        std::string_view primary_b, std::string_view fallback_a, bool emit_log);

struct AsymLayer {
  int group_size = 16;
  bool convrot = true;
  int convrot_groupsize = 256;
  bool s_rel_fp8 = true;
};

struct AsymCatalog {
  std::unordered_map<std::string, AsymLayer> layers;
};

AsymCatalog read_asym_catalog(const Safetensors& st);
std::optional<AsymLayer> find_asym_layer(const AsymCatalog& catalog, const Safetensors& st, std::string_view stem);

void expect_asym_tensors(const Safetensors& st, std::string_view stem, AsymLayer& layer, int rows, int cols);

void expand_asym_int8(const Safetensors& st, std::string_view stem, const AsymLayer& layer, int rows, int cols,
                      std::int8_t* codes, float* scale);
void expand_asym_original(const Safetensors& st, std::string_view stem, const AsymLayer& layer, int rows, int cols,
                          float* out);

struct AsymPacked {
  std::vector<std::uint8_t> codes;
  std::vector<std::uint8_t> s_rel;
  std::vector<float> s_channel;
  std::vector<std::int8_t> lut;
};

void read_asym_packed(const Safetensors& st, std::string_view stem, const AsymLayer& layer, int rows, int cols,
                      AsymPacked& out);

namespace detail {

void unlink_corrupt_cache(std::string_view tag, const std::filesystem::path& cache_path,
                          std::string_view reason) noexcept;
int parse_nvfp4_hadamard(const Safetensors& file, const std::filesystem::path& path);
std::string hash_hessian_manifests(const std::filesystem::path& dir);

}

}
