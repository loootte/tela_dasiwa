#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/perf.h"
#include "core/ring.h"
#include "engine/options.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/h3/layout.h"
#include "lora/lora.h"
#include "models/h3/ref_lora.h"
#include "models/common/guidance.h"
#include "models/common/sampler.h"
#include "models/h3/config.h"
#include "models/common/spectral.h"
#include "models/h3/step_head.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::model {

inline constexpr perf::OffReason k_off_rows_le_32k{"rows<=32k", false}, k_off_ref_lora{"ref_lora", false},
    k_off_slg{"slg", false}, k_off_spectral_trace{"spectral_trace", false}, k_off_controlnet{"controlnet", false}, k_off_reuse_cache{"reuse_cache", false};
inline constexpr perf::OffReason k_off_spark_reblock{"spark_reblock", true},
    k_off_streamed_branch{"streamed_branch", true};

inline constexpr plan::ModelDims k_plan_dims{block_count, heads, head_dim, hidden};

struct DitGraphCache;
struct ControlNet;
namespace hessian { class Capture; struct LayerSpec; }

struct Request {
  layout::Layout layout;
  std::vector<__nv_bfloat16> text;
  std::vector<float> cond_video;
  std::vector<float> cond_audio;
  float visual_aug = 0, audio_aug = 0;
  std::vector<float> video;
  int video_t = 0, video_h = 0, video_w = 0;
  std::vector<float> audio;
  int audio_t = 0;
  float audio_scale = 1;
  std::vector<float> noise_video, noise_audio;
  std::vector<float> clean_video, clean_audio;
  std::vector<float> mask_video, mask_audio;
  std::vector<std::vector<float>> step_noise_video, step_noise_audio;
  std::vector<float> sigmas;
  Sampler sampler = Sampler::lcm;
  float shift_video = 0, shift_audio = 0;
  std::vector<__nv_bfloat16> text_uncond;
  layout::Layout layout_uncond;
  float cfg_scale = 0.f;
  GuidanceConfig guidance;
  std::filesystem::path dwd_adapter;
  float keyframe_until = 0.f;
  layout::Layout layout_no_kf;
  layout::Layout layout_uncond_no_kf;
  int cond_video_no_kf_rows = 0;
  int cond_audio_no_kf_rows = 0;
  bool diff_diffusion = false;
  int min_timesteps = 0, min_ranges = 0;
  bool force_row_mod = false, force_video_head_t = false, force_audio_head_t = false;
  int stop_after_step = 0;
  std::vector<layout::Layout> extra_layouts;
  tela::spectral::Config spectral;
  std::vector<float> control_latent;
  std::vector<float> dial_shift;
  engine::ControlSchedule control;

  bool has_cfg() const noexcept { return cfg_scale > 1.0f && !text_uncond.empty() && layout_uncond.rows > 0; }
  bool use_no_kf_layout(float sigma) const noexcept {
    return layout_no_kf.rows > 0 && keyframe_until > 0.f && sigma < keyframe_until;
  }
  const layout::Layout& active_layout(float sigma) const noexcept {
    return use_no_kf_layout(sigma) ? layout_no_kf : layout;
  }
};

struct StepSigmas {
  float video = 0.f;
  float audio = 0.f;
  float next_video = 0.f;
  float next_audio = 0.f;
};

struct StepView {
  const layout::Layout* layout = nullptr;
  int video_h = 0, video_w = 0;
  StepSigmas sigmas;
};

StepView step_view(const Request& request, const EvalPoint& eval);

struct Result {
  std::vector<float> video, audio, audio_state;
  double refiner_ms = 0;
  std::vector<double> step_ms;
  std::vector<std::uint8_t> dwd_frames;
  int dwd_frame_count = 0, dwd_width = 0, dwd_height = 0;
};

enum class RingMode : std::uint8_t { none, block, linear_2slot };

struct H3Mode {
  int qkv_chunk = 0;
  int head_groups = 1;
  bool stream_branch = false;
  bool skip_reuse = false;
  RingMode ring_mode = RingMode::block;
};

struct BlockSpan {
  std::size_t header_bytes = 0;
  std::array<std::size_t, 4> linear_offset{};
  std::array<std::size_t, 4> linear_bytes{};
  std::array<std::size_t, 4> branch_offset{};
  std::array<std::size_t, 4> branch_bytes{};
};

struct Block {
  linear::Weight qkv, out, fc1, fc2;
  linear::Format format = linear::Format::int8;
  std::array<std::span<const lora::Factors>, 4> branch;
  const __nv_bfloat16 *norm1 = nullptr, *norm2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
  const __nv_bfloat16 *adaln = nullptr, *base_adaln = nullptr;
  const float *adaln_bias = nullptr, *base_adaln_bias = nullptr;
};

struct HeadIoWeights {
  const __nv_bfloat16 *video_patch = nullptr, *audio_patch = nullptr, *head_adaln = nullptr;
  const float *video_patch_bias = nullptr, *audio_patch_bias = nullptr, *head_adaln_bias = nullptr;
};

struct RefinerBlock {
  linear::Weight qkv, out, fc1, fc2;
  std::array<std::span<const lora::Factors>, 4> branch;
  const __nv_bfloat16 *norm1 = nullptr, *norm2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct Weights {
  std::array<Block, block_count> blocks;
  std::array<RefinerBlock, refiner_block_count> refiner;
  linear::Weight condition;
  std::span<const lora::Factors> condition_branch;
  const __nv_bfloat16* refiner_norm = nullptr;
  HeadIoWeights io{}, base_io{};
  const float* curve_table = nullptr;
  const float* inv_freq = nullptr;
  const __nv_bfloat16* head_norm = nullptr;
  bool has_audio = true;
  bool adaln_unpruned = false;
  StepHead head;
  std::vector<lora::Factors> branch_factors;
  std::uint64_t branch_generation = 0;
  std::array<std::size_t, block_count> block_offset{};
  std::array<std::size_t, block_count> block_bytes{};
  std::array<BlockSpan, block_count> block_span{};
  std::array<std::size_t, block_count> branch_block_offset{};
  std::array<std::size_t, block_count> branch_block_bytes{};
  std::size_t non_block_bytes = 0;
  std::size_t branch_non_block_bytes = 0;

  void reset() noexcept {
    blocks.fill({});
    refiner.fill({});
    condition = {};
    condition_branch = {};
    refiner_norm = nullptr;
    io = {};
    base_io = {};
    curve_table = nullptr;
    inv_freq = nullptr;
    head_norm = nullptr;
    has_audio = true;
    adaln_unpruned = false;
    head = {};
    branch_factors.clear();
    branch_generation = 0;
    block_offset.fill(0);
    block_bytes.fill(0);
    block_span.fill({});
    branch_block_offset.fill(0);
    branch_block_bytes.fill(0);
    non_block_bytes = 0;
    branch_non_block_bytes = 0;
  }
};

inline constexpr int k_qkv_branches = 3;

struct Latents {
  float* noise = nullptr;
  float* clean = nullptr;
  float* mask = nullptr;
  float* step_noise = nullptr;
  std::size_t video_floats = 0, floats = 0;
};

struct Buffers {
  Latents latents;
  __nv_bfloat16* text_states = nullptr;
  float *cond_video = nullptr, *cond_audio = nullptr;
  double* positions = nullptr;
  float* curve_t = nullptr;

  float *x = nullptr, *x_in = nullptr, *denoised = nullptr, *res_prev = nullptr, *res_prev2 = nullptr;
  __nv_bfloat16* text = nullptr;
  __nv_bfloat16* rope = nullptr;
  float* curve = nullptr;
  norm::Range* ranges = nullptr;
  int timesteps = 0, range_count = 0;
  void* plan_state = nullptr;

  __nv_bfloat16* text_rope = nullptr;
  std::int32_t* text_order = nullptr;
  norm::Range* text_range = nullptr;
  float *zeros = nullptr, *ones = nullptr, *dial_shift = nullptr;

  __nv_bfloat16* h = nullptr;
  float *video_rows = nullptr, *audio_rows = nullptr;
  __nv_bfloat16 *attn = nullptr, *y = nullptr;
  float *adaln = nullptr, *head_adaln = nullptr, *head_rows = nullptr;
  HeadScratch head_scratch;
  void *attn_scratch = nullptr, *out_scratch = nullptr, *mlp_scratch = nullptr;
  void *plan_scratch = nullptr, *ref_branch_scratch = nullptr, *stream_ring = nullptr;
  void *refiner_stage = nullptr, *block_hdr_stage = nullptr;
  std::size_t refiner_stage_bytes = 0;
  std::size_t attn_scratch_bytes = 0;
  std::size_t out_scratch_bytes = 0;
  std::size_t mlp_scratch_bytes = 0;
  std::size_t attn_ws_bytes = 0;
  int swiglu_chunk = mlp_rows;
  bool swiglu_quant = true;
  int qkv_chunk = 0;
  int head_groups = 1;
  RingMode ring_mode = RingMode::none;
  bool branch_streamed = false;
  bool skip_reuse = false;
  int qkv_cfg_branch = 0;
  float* qkv_stats = nullptr;
  float* qkv_v_peak_next = nullptr;
  std::array<bool, (block_count + max_control_blocks) * k_qkv_branches> qkv_stats_valid{};
  float* step_curve = nullptr;
  norm::Range* step_ranges = nullptr;
  int step_ranges_cap = 0;
  std::int32_t* row_mod = nullptr;
  std::int32_t* step_row_mod = nullptr;
  int row_mod_stride = 0;
  std::int32_t* video_head_t = nullptr;
  int video_head_stride = 0;
  std::int32_t* audio_head_t = nullptr;
  int audio_head_stride = 0;
  bool use_step_staging = false;
  bool video_locked = false;
  float* spectral_eps = nullptr;
  void* spectral_scratch = nullptr;
  double *ring_cross = nullptr, *ring_power = nullptr;
  int* ring_counts = nullptr;
  int ring_capacity = 0;
  float* control_latent = nullptr;
  __nv_bfloat16* control_c = nullptr;
};

struct Progress {
  void* ctx = nullptr;
  void (*on_block)(void* ctx, int step, int steps, int block, int blocks, cudaStream_t stream) = nullptr;
  void (*on_step_x0)(void* ctx, int step, int steps, const float* denoised, bool is_device,
                     int video_t, int video_h, int video_w, double step_ms, cudaStream_t stream) = nullptr;
};

struct Model {
  gpu::Profile profile;
  Heap heap;
  Heap branch_heap;
  Arena arena;
  Buffers buffers;
  plan::Resources plan;
  Weights weights;
  std::size_t vram_budget = 0;
  bool is_oneshot = false;
  int resident_blocks = block_count;
  int branch_resident_blocks = block_count;
  std::vector<lora::Factors> branch_rebase_buf;
  Progress* progress = nullptr;
  hessian::Capture* hessian_capture = nullptr;
  Pieces stream_pieces;
  std::unique_ptr<Pinned> refiner_pinned;
  std::unique_ptr<RefLora> ref_lora;
  std::unique_ptr<DitGraphCache> graph_cache;
  std::atomic<std::uint64_t> heap_parks{0};
  std::unique_ptr<ControlNet> controlnet;

  Model();
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
};

struct H3Linears {
  std::vector<lora::Linear> all;
  std::size_t block_gemms_begin = 0, block_gemms_count = 0;
  std::size_t block_adalns_begin = 0, block_adalns_count = 0;
  std::size_t refiner_gemms_begin = 0, refiner_gemms_count = 0;
  std::size_t condition_idx = 0;
  std::size_t head_io_begin = 0, head_io_count = 0;

  std::span<const lora::Linear> block_gemms() const noexcept { return {all.data() + block_gemms_begin, block_gemms_count}; }
  std::span<const lora::Linear> block_adalns() const noexcept { return {all.data() + block_adalns_begin, block_adalns_count}; }
  std::span<const lora::Linear> refiner_gemms() const noexcept { return {all.data() + refiner_gemms_begin, refiner_gemms_count}; }
  const lora::Linear& condition() const noexcept { return all[condition_idx]; }
  std::span<const lora::Linear> head_io() const noexcept { return {all.data() + head_io_begin, head_io_count}; }
};

H3Linears linears_for(bool has_audio = true, int pdd_steps = 1, int pdd_audio_steps = 1);
H3Linears linears_for(const Safetensors& ckpt);
H3Linears linears_for(const Weights& w);
std::vector<lora::Linear> linears();
std::vector<hessian::LayerSpec> default_dit_layers(int blocks = block_count);

using CalibrateProgress = std::function<void(int done, int total, double elapsed_ms, std::string_view key)>;

struct W4A4LoadOptions {
  std::filesystem::path act_scales;
  std::filesystem::path hessians_dir;
  std::filesystem::path adapter_overlay;
  std::filesystem::path explicit_models_dir;
  std::filesystem::path spill_dir;
  std::size_t vram_budget = 0;
  bool force_host_refiner = false;
  bool nvfp4_hadamard = false;
  float av_lambda = -1.f;
  std::uint64_t keep_int8_blocks_mask = 0;
  CalibrateProgress on_calibrate;
  std::vector<float> dial_condition_bias;
};

std::uint64_t parse_keep_int8_blocks(std::string_view value, int max_blocks = block_count);
std::string format_keep_int8_blocks(std::uint64_t mask, int max_blocks = block_count);

bool has_w4a4_blocks(const Safetensors& file);
bool is_self_contained_w4a4(const Safetensors& file);
bool has_nvfp4_blocks(const Safetensors& file);
bool is_self_contained_nvfp4(const Safetensors& file);

void load(Model& model, const std::filesystem::path& checkpoint, const lora::Stack& stack, cudaStream_t stream,
          const W4A4LoadOptions& w4a4 = {});

void export_self_contained_w4a4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                const std::filesystem::path& out_path, cudaStream_t stream,
                                const W4A4LoadOptions& w4a4 = {});

void export_self_contained_nvfp4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                 const std::filesystem::path& out_path, cudaStream_t stream,
                                 const W4A4LoadOptions& opts = {});

void clear_branches(Model& model, bool release_va = false) noexcept;
void attach_branches(Model& model, const lora::Stack& stack, cudaStream_t stream);

struct FitEstimate {
  bool fits = true;
  std::size_t peak_bytes = 0;
};

FitEstimate estimate_fit(const Model& model, int rows, int text, int ref_rows, int max_sparse_rows,
                         std::size_t floats, int steps, const plan::Settings& attention,
                         bool has_cfg = false, bool has_dwd = false, bool has_control = false,
                         std::size_t guidance_bytes = 0);

void prepare(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
             cudaStream_t stream = nullptr);

struct Modulation {
  std::vector<float> timesteps;
  std::vector<norm::Range> ranges;
  std::vector<std::int32_t> row_mod;
  std::vector<std::int32_t> video_head_t;
  std::vector<std::int32_t> audio_head_t;
  int video_t = 0, audio_t = 0;
  bool use_row_mod = false;
};
float diff_threshold_for_step(const Request& request, int step, bool for_output = false) noexcept;
Modulation assign_modulation(const Request& request, float sigma, float diff_threshold = -1.f);
Modulation assign_modulation(const Request& request, const StepView& view, float diff_threshold = -1.f);

void run_refiner(Model& model, const __nv_bfloat16* states, int rows, __nv_bfloat16* text, cudaStream_t stream,
                 bool apply_dial = true);

linear::Weight rebase_linear(linear::Weight w, std::uintptr_t old_base, std::uintptr_t new_base);
Block rebase_block_header(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base);
Block rebase_block(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base);

void run_block(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
               const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream,
               const layout::Layout* h3_layout = nullptr);
void run_block(Model& model, const plan::Position& at, const Modulation& mod, const plan::Settings& attention,
               __nv_bfloat16* h, cudaStream_t stream, const layout::Layout* h3_layout = nullptr);

void evaluate(Model& model, const Request& request, int step, const plan::Settings& attention, const float* x_in,
              float* denoised, cudaStream_t stream, const StepView* view = nullptr);

void mask_input(const Request& request, const Latents& latents, int step, const float* x, float* x_in, cudaStream_t stream);
void mask_output(const Latents& latents, float* denoised, cudaStream_t stream);
void mask_output(const Request& request, const Latents& latents, int step, float* denoised, cudaStream_t stream);

void step_sampler(const Request& request, const Latents& latents, int step, const float* denoised, const float* prev,
                  const float* prev2, float* x, cudaStream_t stream);

Result render(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream);

}
