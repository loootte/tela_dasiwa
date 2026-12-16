// The Tela engine's C API: raw inputs in, frames and sound out. The CLI (apps/tela) and any server call these functions.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#  ifdef TELA_BUILDING_SHARED
#    define TELA_API __declspec(dllexport)
#  elif defined(TELA_STATIC)
#    define TELA_API
#  else
#    define TELA_API __declspec(dllimport)
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define TELA_API __attribute__((visibility("default")))
#  else
#    define TELA_API
#  endif
#endif

#define TELA_VERSION "0.5.22"
#define TELA_ABI_VERSION 5u

typedef struct tela_engine tela_engine;

// One reference picture (<Picture 1..N>), RGB24 [height, width].
typedef struct tela_picture {
  const uint8_t* rgb;
  int width, height;
  double megapixels;
  uint64_t window_mask;
} tela_picture;

typedef struct tela_video {
  const uint8_t* rgb;
  int frames, width, height;
  float fps;
  double megapixels;
  const float* audio;
  int audio_samples, audio_rate, audio_channels;
  uint64_t window_mask;
} tela_video;

typedef struct tela_audio_ref {
  const float* pcm;
  int samples, rate, channels;
} tela_audio_ref;

// One render's raw inputs, decoded by the caller (the CLI decodes mp4/png/wav). Preparing them (drawing the guide,
// building the sheet) is the caller's job, not the engine's.
typedef struct {
  const uint8_t* guide;  // RGB24 [guide_frames, guide_height, guide_width]
  int guide_frames, guide_width, guide_height;
  float guide_fps;
  const uint8_t* sheet;  // RGB24 [sheet_height, sheet_width]: the character sheet (1-sheet fallback when sheet_count == 0)
  int sheet_width, sheet_height;
  const char* prompt;    // UTF-8
  const float* audio;    // PCM [audio_samples, audio_channels], the clip's sound (forced audio); NULL = no forced audio
  int audio_samples, audio_rate, audio_channels;
  int width, height, frames;  // output size; 0 = from the guide at the `megapixels` option, all guide frames
  uint64_t seed;
  const char* request;   // a captured DiT request (request.safetensors) replacing encode + pack; NULL = from the raw inputs
  const struct tela_picture* sheets;  // optional multi-picture list (<Picture 1..N>); sheet_count == 0 uses sheet/sheet_width/sheet_height
  int sheet_count;
  const char* prompt_neg;  // optional negative prompt for CFG (NULL = none)
  float cfg_scale;         // <= 1.0 disables CFG (default 0)
  const struct tela_video* guides;
  int guide_count;
  const struct tela_audio_ref* audio_refs;
  int audio_ref_count;
} tela_inputs;

// Engine-owned until the next tela_render or tela_close.
typedef struct {
  const uint8_t* frames;  // RGB24 [frame_count, height, width]
  int frame_count, width, height;
  const float* audio;     // PCM [audio_samples, 2]
  int audio_samples, audio_rate;
  const float* latent;    // the final video latent [24, t, h/16, w/16], host
  size_t latent_floats;
  int is_cache_hit;       // encode was skipped: the same encoder inputs, size and encoders as an earlier render
  double encode_ms, pack_ms, sample_ms, decode_ms, restore_ms;
  const double* step_ms;  // [steps]
  int steps;
  size_t peak_bytes;
} tela_outputs;

typedef struct tela_output_spec {
  float fps;
  int latent_c;
  int latent_t;
  int latent_h;
  int latent_w;
  const char* family;
} tela_output_spec;

// Live render stage events delivered to tela_set_progress() when registered.
typedef enum tela_stage {
  TELA_STAGE_ENCODE_START = 0,
  TELA_STAGE_ENCODE_DONE = 1,
  TELA_STAGE_SAMPLE_START = 2,
  TELA_STAGE_BLOCK = 3,
  TELA_STAGE_STEP_X0 = 4,
  TELA_STAGE_DECODE_START = 5,
  TELA_STAGE_DECODE_DONE = 6,
  TELA_STAGE_DONE = 7,
  TELA_STAGE_CALIBRATE = 8
} tela_stage;

// Snapshot passed to the optional progress callback (valid only for the duration of the call).
typedef struct tela_progress_event {
  tela_stage stage;
  int step, steps;                 // 0-based step index and total steps
  int block, blocks;               // 1-based completed blocks (TELA_STAGE_BLOCK) and total blocks
  int frames, width, height;       // output frames and pixels
  int video_t, video_h, video_w;   // latent grid dimensions
  int packed_rows;                 // active DiT sequence rows M (for live TOPS)
  int resident_blocks, total_blocks;
  int is_spark;
  float spark_topk;
  int cc;                          // GPU compute capability (e.g. 89, 86)
  const char* gpu_name;
  const char* quant;               // "W4A4", "W4A8", "W8A8", or "BF16"
  size_t vram_budget;              // active VRAM ceiling in bytes (0 = auto / full card)
  size_t stream_bytes;             // streamed weight bytes per step when resident_blocks < total_blocks
  double stage_ms;                 // elapsed ms for the completed stage / step
  double encode_ms, dit_ms, decode_ms;  // < 0 until the stage completes
  const float* denoised;           // TELA_STAGE_STEP_X0: planar [24, video_t, video_h, video_w] normalized float32
  int is_device;                   // TELA_STAGE_STEP_X0: 1 if denoised is on GPU, 0 if host
  void* cuda_stream;               // active cudaStream_t
  const char* label;               // optional sub-stage / calibration cache key label
  const uint8_t* decoded_rgb;
  int decoded_w, decoded_h;
  int latent_channels;
  double step_tflops;
} tela_progress_event;

typedef void (*tela_progress_fn)(void* ctx, const tela_progress_event* event);

// Reads "key=value" options (the CLI's --key value) and loads the weights. NULL on failure: see tela_error(NULL).
TELA_API tela_engine* tela_open(const char* const* options, int count);
// Replaces options; the engine reloads what a change needs (checkpoint, fold LoRAs, weight format) and only updates the rest.
TELA_API int tela_set(tela_engine* engine, const char* const* options, int count);
TELA_API int tela_render(tela_engine* engine, const tela_inputs* inputs, tela_outputs* outputs);
TELA_API void tela_close(tela_engine* engine);
// The last error of `engine`, or of this thread's last tela_open when NULL; "" when none.
TELA_API const char* tela_error(const tela_engine* engine);
// sizeof(tela_inputs): a binding written in another language checks itself against it.
TELA_API size_t tela_inputs_bytes(void);
// Registers or clears (fn == NULL) an optional live progress/preview callback; zero overhead when NULL.
TELA_API void tela_set_progress(tela_engine* engine, tela_progress_fn fn, void* ctx);
typedef enum tela_preview {
  TELA_PREVIEW_AUTO = 0,
  TELA_PREVIEW_ON = 1,
  TELA_PREVIEW_OFF = 2
} tela_preview;

// Returns the parsed preview option (TELA_PREVIEW_AUTO, TELA_PREVIEW_ON, or TELA_PREVIEW_OFF).
TELA_API int tela_preview_mode(const tela_engine* engine);

// ABI v2 additive exports (self-contained W4A4 quantization, calibration progress, VRAM eviction).
TELA_API uint32_t tela_abi_version(void);
TELA_API size_t tela_outputs_bytes(void);
TELA_API size_t tela_picture_bytes(void);
TELA_API size_t tela_video_bytes(void);
TELA_API tela_engine* tela_open_ex(const char* const* options, int count, tela_progress_fn fn, void* ctx);
TELA_API int tela_free_vram(tela_engine* engine);
TELA_API int tela_quantize_checkpoint(const char* const* options, int count, const char* out_path,
                                  tela_progress_fn fn, void* ctx);
TELA_API int tela_get_output_spec(const tela_engine* engine, tela_output_spec* spec);
TELA_API size_t tela_output_spec_bytes(void);
TELA_API size_t tela_progress_event_bytes(void);
TELA_API size_t tela_audio_ref_bytes(void);
TELA_API void tela_cancel(tela_engine* engine);
// Returns 0 on success (1 if engine or data is NULL, populating tela_error(NULL)).
// Sets *data = NULL, *floats = 0, *ndim = 0 if the last render produced no audio latent.
// Optional floats/shape/ndim pointers may be NULL. Audio latent is in canonical VAE-normalized
// space (F32, engine-owned until next tela_render / tela_free_vram / tela_close).
TELA_API int tela_get_audio_latent(const tela_engine* engine, const float** data, size_t* floats, int shape[4], int* ndim);
// Returns 0 on success (1 if engine or rgb is NULL, populating tela_error(NULL)).
// Sets *rgb = NULL, *frame_count = 0 when no multi-frame neural preview is available for the current step.
// Buffer is engine-owned RGB24 [frame_count, height, width, 3], valid during TELA_STAGE_STEP_X0 and until
// the next step or end of sampling.
TELA_API int tela_get_preview_frames(const tela_engine* engine, const uint8_t** rgb, int* frame_count,
                                     int* width, int* height, float* fps);

#ifdef __cplusplus
}
#endif
