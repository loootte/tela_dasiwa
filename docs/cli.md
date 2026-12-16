# `tela` CLI, Server & Context-Window Reference

This document covers one-line installation, model layout, CLI recipes across every modality, all 9 flow-matching samplers, multi-window long-video scripting, upfront incompatible-flag guards, persistent HTTP server usage, every CLI flag and environment variable, and the `scripts/plots/` benchmark suite.

---

## Quick Install

Prebuilt multi-arch release fatbins (`sm_86` Ampere, `sm_89` Ada, `sm_120` Blackwell) install with one command and run `tela doctor` automatically:

```bash
# Linux (x86_64)
curl -fsSL https://raw.githubusercontent.com/sfumato-ai/tela/main/install.sh | sh
```

```powershell
# Windows (x86_64, PowerShell)
irm https://raw.githubusercontent.com/sfumato-ai/tela/main/install.ps1 | iex
```

Override version or prefix with `TELA_VERSION` (default `latest`) and `TELA_INSTALL_DIR` (default `~/.local` on Linux, `%LOCALAPPDATA%\tela` on Windows). For ARM64 / DGX Spark (`sm_121`) or custom source builds, see [`CONTRIBUTING.md`](../CONTRIBUTING.md).

---

## Model Directory & Weights

`tela` resolves bare model filenames across ordered model roots with zero symlinks:

1. `$TELA_MODELS` (default `~/.tela/models`) is the primary root and the only default write target (`tela refmod` writes here, never into ComfyUI).
2. `$COMFYUI_MODELS` is an optional read-only fallback. When unset, `tela` auto-discovers `~/ComfyUI/models` (and `%USERPROFILE%\Documents\ComfyUI\models` on Windows). Set `COMFYUI_MODELS` to a `models/` directory, a ComfyUI root (`~/ComfyUI`), or a Windows Portable root (`D:\ComfyUI_windows_portable`), or set `COMFYUI_MODELS=off` to disable fallback.
3. Passing `--models <dir>` enforces strict single-root isolation with no ComfyUI fallback.
4. Explicit paths (`/abs/file.safetensors`, `./local.safetensors`, `../file.safetensors`, `C:\file.safetensors`) bypass root search and load directly with zero fallback. Bare filenames (`--checkpoint foo.safetensors`, `--lora bar.safetensors`, `--refmod hero`) search the active roots in order and log the winning path and source.
5. **Direct HuggingFace & Civitai URLs:** Any model flag (`--checkpoint`, `--lora`, `--upscaler`, `--video-vae`, `--text-encoder`, `--refmod`, `--controlnet`, `--dial`, etc.) accepts a direct `https://huggingface.co/...`, `hf://<owner>/<repo>[@<rev>]/<path>`, or `https://civitai.com/models/<id>[?modelVersionId=<vid>]` (`civitai.red` and `/api/download/models/<vid>` also work) URL. `tela` downloads it once into `<models>/<folder>/<filename>` (resumable `.part` + atomic rename, SHA256-verified on Civitai) and reuses the local cache on every subsequent run:

```bash
tela render \
  --checkpoint https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --lora hf://sfumato-ai/AnyFlow2-H3-safetensors/anyflow2_h3_ref2va_33b_4step_bf16.safetensors:1.0:fold \
  --lora https://civitai.com/models/2890588:0.7 \
  --prompt "..." -o out.mp4
```

Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) for gated HuggingFace repos, `CIVITAI_TOKEN` for gated Civitai models, and pass `--offline` (or `TELA_OFFLINE=1`) to forbid remote downloads while still resolving already-cached URLs. `tela serve` never triggers outbound downloads on HTTP requests.

```text
~/.tela/models/
├── diffusion_models/
│   ├── minimax_h3_ref2va_pruned_int8_convrot.safetensors          # 21 GB Ref2VA INT8 (default)
│   ├── minimax_h3_fl2va_pruned_int8_convrot.safetensors           # 21 GB FL2VA INT8 (default for T2V & pi-H3)
│   ├── minimax_h3_image_pruned_int8_convrot.safetensors           # 21 GB MiniMax-H3-Image 16 MP INT8 (default)
│   ├── Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors # 21 GB Singularity Ref2VA INT8 (default.txt preset)
│   ├── viggle_remake_swap_pruned_int8_convrot.safetensors         # 21 GB Viggle Remake swap INT8 (--preset viggle-remake)
│   ├── viggle_remake_edit_pruned_int8_convrot.safetensors         # 21 GB Viggle Remake edit INT8 (--preset viggle-remake)
│   ├── ideogram_4.6_int8_convrot.safetensors                      # 9.0 GB Ideogram 4.6 dev INT8-ConvRot DiT (default)
│   ├── ideogram_4.6_bf16.safetensors                              # optional 18.0 GB Ideogram 4.6 dev BF16 DiT (--quant dit=bf16)
│   ├── minimax-h3-ref2va-int4.safetensors                         # optional 11.77 GB low-VRAM INT4 Ref2VA (dit=w4a8)
│   ├── minimax-h3-fl2va-int4.safetensors                          # optional 11.78 GB low-VRAM INT4 FL2VA (dit=w4a8)
│   ├── minimax-h3-image-int4.safetensors                          # optional 11.79 GB low-VRAM INT4 H3-Image (dit=w4a8)
│   ├── viggle-remake-swap-int4.safetensors                        # optional 11.78 GB low-VRAM INT4 Viggle swap (dit=w4a8)
│   └── viggle-remake-edit-int4.safetensors                        # optional 11.78 GB low-VRAM INT4 Viggle edit (dit=w4a8)
├── text_encoders/
│   ├── qwen3vl_32b_minimax_h3_int8_convrot.safetensors            # 27.14 GB INT8 Qwen3-VL 32B (default for full fidelity)
│   ├── qwen3vl_32b_minimax_h3_int4.safetensors                    # optional 14.73 GB low-RAM W4A8 Qwen3-VL 32B (all GPUs)
│   ├── qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors               # optional 15.69 GB Comfy-Org NVFP4-AWQ Qwen3-VL 32B (Blackwell)
│   ├── qwen3vl_8b_int8_convrot.safetensors                        # 8.8 GB Qwen3-VL-8B INT8 (Ideogram 4.6 dev default)
│   └── qwen3vl_8b_bf16.safetensors                                # optional 16.4 GB Qwen3-VL-8B BF16 (Ideogram 4.6 --quant text=bf16)
├── vae/
│   ├── minimax_h3_video_vae_int8_convrot.safetensors              # 2.4B ViT3D Video VAE (full F16/F32 encoder + INT8 decoder)
│   ├── minimax_h3_video_vae_fp16.safetensors                      # optional 5.2 GB native FP16 Video VAE (encoder + --quant vae-video-dec=fp16)
│   ├── ostris_h3_image_vae_fp16.safetensors                       # recommended 1.11 GB 2D Image VAE (default for stills)
│   ├── minimax_h3_image_vae_fp16.safetensors                      # official 1.11 GB 2D Image VAE (automatic fallback)
│   ├── minimax_h3_audio_vae_fp32.safetensors                      # BigVGAN Audio VAE
│   └── flux2-vae.safetensors                                      # 321 MB Flux.2 32-ch VAE (Ideogram 4.6 dev)
├── refmods/
│   └── <name>.safetensors                                         # reusable pre-encoded RefMod latents (`tela refmod`)
├── plato_keys/
│   └── <key>.safetensors                                          # optional Plato Key linear projections (`--plato-key`)
└── loras/
    ├── anyflow2_h3_ref2va_33b_4step_bf16.safetensors              # Apache-2.0 4-step AnyFlow 2.0 Ref2VA basis LoRA
    ├── anyflow2_h3_t2va_33b_4step_bf16.safetensors                # Apache-2.0 4-step AnyFlow 2.0 T2VA basis LoRA
    ├── pika_h3_flex_ref2va_v1_bf16.safetensors                    # 6-step Ref2VA LoRA
    ├── minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors
    ├── pi_h3_1_5_{2,4}step_dwd_adapter_int8_convrot.safetensors   # optional Stanford pi-H3 1.5 DWD adapters
    ├── pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors # optional standalone pi-H3 1.5 Video VAE adapter
    └── codecopsd_minimax_h3_ref2va.safetensors                    # optional CodecOPSD reference-row LoRA (`--ref-tokens codec`)
```

`minimax_h3_video_vae_fp16.safetensors` is optional (5.2 GB) and enables native FP16 decoding via `--quant vae-video-dec=fp16`. `minimax_h3_video_vae_int8_convrot.safetensors` already bundles full F16/F32 encoder weights alongside the default INT8 decoder, so `tela` uses it automatically whenever the FP16 file is absent. Pure text-to-video with `--dwd-adapter` requires no Video VAE file at all.

Unpruned Comfy-Org H3 checkpoints (`minimax_h3_{fl2va,ref2va}_{bf16,int8_convrot}.safetensors`) also load directly: `tela` projects their AdaLN layers to rank-8 on the fly at load time with zero extra runtime VRAM or latency (`--controlnet` and AdaLN-targeting LoRAs still require a pruned checkpoint or `tela quantize`).

Download the default **INT8** stack, 2D Image VAE, and optional adapters or 4-bit weights with `huggingface-cli`:

```bash
export TELA_MODELS="${TELA_MODELS:-$HOME/.tela/models}"
mkdir -p "$TELA_MODELS"/{diffusion_models,text_encoders,vae,loras,refmods}

# 1. Default INT8 stack: Qwen3-VL 32B INT8, Video VAE (INT8 convrot includes full encoder),
#    BigVGAN Audio VAE, Ref2VA & FL2VA INT8 DiTs, and LightX2V 8-step LoRA
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors \
  --local-dir "$TELA_MODELS"

# 2. Native 16.82 MP H3-Image INT8 DiT + 2D Image VAE (Ostris recommended, auto-preferred for stills)
huggingface-cli download Comfy-Org/MiniMax-H3-Image \
  diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors \
  --local-dir "$TELA_MODELS"
huggingface-cli download ostris/ostris_h3_image_vae \
  ostris_h3_image_vae_fp16.safetensors \
  --local-dir "$TELA_MODELS/vae"
# Optional official MiniMax 2D Image VAE fallback
huggingface-cli download Comfy-Org/MiniMax-H3-Image \
  vae/minimax_h3_image_vae_fp16.safetensors \
  --local-dir "$TELA_MODELS"

# 3. Optional low-VRAM / 4-bit weights (universal INT4/W4A8 or Blackwell-only NVFP4)
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors \
  dit/minimax-h3-ref2va-int4.safetensors \
  dit/minimax-h3-fl2va-int4.safetensors \
  dit/minimax-h3-image-int4.safetensors \
  --local-dir /tmp/h3-dl
mv /tmp/h3-dl/text_encoders/* "$TELA_MODELS/text_encoders/"
mv /tmp/h3-dl/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"

# 3b. Optional Blackwell-only (sm_120/sm_121) 12.83 GB NVFP4 DiTs + 15.69 GB NVFP4-AWQ text encoder
huggingface-cli download sfumato-ai/MiniMax-H3-NVFP4 \
  dit/minimax-h3-ref2va-nvfp4.safetensors \
  dit/minimax-h3-fl2va-nvfp4.safetensors \
  dit/minimax-h3-image-nvfp4.safetensors \
  --local-dir /tmp/h3-nvfp4
mv /tmp/h3-nvfp4/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --local-dir "$TELA_MODELS"

# 4. Optional Stanford pi-H3 1.5 adapters (DWD and standalone Video VAE; uses FL2VA INT8 from step 1)
huggingface-cli download Lakonik/pi-H3 \
  pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors \
  pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors \
  pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors \
  --local-dir "$TELA_MODELS/loras"

# 4a. Optional NVIDIA AnyFlow 2.0 4-step Apache-2.0 basis LoRAs (ready-to-use .safetensors)
# Upstream .pt checkpoints from dc-ai/AnyFlow2-LoRA-Collections also convert via scripts/convert_anyflow2.py
huggingface-cli download sfumato-ai/AnyFlow2-H3-safetensors \
  anyflow2_h3_ref2va_33b_4step_bf16.safetensors \
  anyflow2_h3_t2va_33b_4step_bf16.safetensors \
  --local-dir "$TELA_MODELS/loras"

# 4b. Optional CodecOPSD reference-row LoRA (2.62 GB; Ref2VA, needed only for --ref-tokens codec)
huggingface-cli download HikariDawn/CodecOPSD-H3-Ref2VA \
  codecopsd_minimax_h3_ref2va.safetensors \
  --local-dir "$TELA_MODELS/loras"

# 4c. Optional Viggle Remake INT8 (default) plus low-VRAM INT4/W4A8 and Blackwell NVFP4 checkpoints
huggingface-cli download Viggle/Viggle-Remake \
  int8/viggle_remake_swap_pruned_int8_convrot.safetensors \
  int8/viggle_remake_edit_pruned_int8_convrot.safetensors \
  --local-dir /tmp/viggle-dl
mv /tmp/viggle-dl/int8/viggle_remake_*.safetensors "$TELA_MODELS/diffusion_models/"

# Optional 11.78 GB Viggle Remake INT4/W4A8 (universal) or 12.83 GB Blackwell NVFP4 checkpoints
huggingface-cli download sfumato-ai/Viggle-Remake-INT4 \
  dit/viggle-remake-swap-int4.safetensors \
  dit/viggle-remake-edit-int4.safetensors \
  --local-dir /tmp/viggle-int4
mv /tmp/viggle-int4/dit/viggle-remake-*.safetensors "$TELA_MODELS/diffusion_models/"

huggingface-cli download sfumato-ai/Viggle-Remake-NVFP4 \
  dit/viggle-remake-swap-nvfp4.safetensors \
  dit/viggle-remake-edit-nvfp4.safetensors \
  --local-dir /tmp/viggle-nvfp4
mv /tmp/viggle-nvfp4/dit/viggle-remake-*.safetensors "$TELA_MODELS/diffusion_models/"

# 4d. Optional Ideogram 4.6 dev INT8-ConvRot stack (gated HF repo: accept license & run `huggingface-cli login`)
#     Add diffusion_models/ideogram_4.6_bf16.safetensors if you also want native BF16 (--quant dit=bf16).
#     qwen2-tokenizer ships bundled inside tela.
huggingface-cli download ideogram-ai/Ideogram-4.6-dev-Comfy \
  diffusion_models/ideogram_4.6_int8_convrot.safetensors \
  text_encoders/qwen3vl_8b_int8_convrot.safetensors \
  vae/flux2-vae.safetensors \
  --local-dir "$TELA_MODELS"

# 5. Verify GPU, residency plan, models, cache, and ffmpeg
tela doctor
```

---

## Prompting MiniMax-H3

Read the official MiniMax-H3 prompting guides before writing prompts:

- [Official Full-Reference Video Prompting Guide (`Ref2VA`)](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)
- [Official Base Video Prompting Guide (`T2VA` / `I2VA` / `FL2VA`)](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md)
- [Official MiniMax-H3 Prompt-Writing Skill (`SKILL.md`)](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/SKILL.md)

Short one-sentence prompts on `Ref2VA` frequently collapse into copying `<Video 1>` unchanged, especially at `cfg=1.0` with distilled 6-step LoRAs or multi-reference swaps. `Ref2VA` expects the six-section structured format (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`). Save the prompt to a plain text file and pass it with `--prompt @prompt.txt`.

### Example A: Identity-Locked Ref2VA Selfie with Whispered Speech

Save this six-section prompt as `whisper_prompt.txt`:

```text
subject_definitions:
<Subject 1>: The young woman from <Picture 1>, keeping her exact face, eyes, eyebrows, nose, lips, skin tone, and dark brown hair.

summary:
[reference generation] Casual handheld vertical front-facing iPhone video of <Subject 1> lying on an unmade bed in a normal apartment bedroom, leaning close to the phone camera to whisper.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, natural skin, and hair fully_preserved from <Picture 1>.

detailed_description:
[Shot 1] Live-action, casual unedited vertical front-facing iPhone selfie video. <Subject 1> (S1), wearing a plain dark grey cotton t-shirt, lies on her stomach propped on her elbows on an unmade white bed in a slightly cluttered ordinary bedroom lit by flat overcast daylight from a window off to the side. The front camera has deep focus so the plain wall, nightstand, and messy sheets remain clearly visible, with slight natural handheld shake and matte, low-contrast phone exposure. She looks straight into the lens with a relaxed, neutral expression, then shifts slightly forward on the bed so her face comes close to the phone. (S1), speaking in a quiet, natural, breathy whisper close to the phone mic says: <d>[English] You know... I do not exist.</d> She stays still for a brief moment looking calmly at the camera.

overall_soundscape: Quiet apartment room tone, soft rustle of bedsheets, natural breath before speaking, close phone-mic voice proximity.

non_diegetic_music: N/A
```

Render with `--prompt @whisper_prompt.txt`:

```bash
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref face.png:0.92mp --size 736x1024 --frames 124 --audio generate --seed 42 \
  --prompt @whisper_prompt.txt -o whisper.mp4
```

### Example B: Multi-Ref Character Swap + Background Replacement

Save this six-section prompt as `swap_prompt.txt` when passing `--ref subject.png` (`<Picture 1>`), `--ref background.png` (`<Picture 2>`), and `--ref guide.mp4` (`<Video 1>` + `<Audio 1>`):

```text
subject_definitions:
<Subject 1>: The woman from <Picture 1>, keeping her exact face, hairstyle, build, and outfit.
<Scene 1>: The indoor studio setting from <Picture 2>, keeping its architecture, furniture, and lighting direction.

summary:
[reference generation] Replace the person in <Video 1> with <Subject 1> inside <Scene 1>, preserving the camera framing, body choreography, and facial timing from <Video 1> while keeping the original soundtrack from <Audio 1>.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, hair, and clothing fully_preserved from <Picture 1>.
<Scene 1> (throughout [Shot 1]): environment layout and lighting reference from <Picture 2>.
<Video 1> (throughout [Shot 1]): body motion, head turns, and camera trajectory attribute_transfer from <Video 1>.
<Audio 1> (throughout [Shot 1]): speech and timing fully_copy from <Audio 1>.

detailed_description:
[Shot 1] Live-action medium shot matching the exact lens perspective and handheld motion of <Video 1>. <Subject 1> performs the same gestures, posture shifts, and lip-synced speech timing as the performer in <Video 1>, lit naturally to match <Scene 1> from <Picture 2>. Background details from <Video 1> are replaced cleanly by <Scene 1> with consistent perspective parallax and shadows.

overall_soundscape: Matches <Audio 1> verbatim with synchronized lip motion.

non_diegetic_music: N/A
```

Render with `--prompt @swap_prompt.txt`:

```bash
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref subject.png:0.92mp --ref background.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt @swap_prompt.txt -o swap_bg.mp4
```

---

## CLI Recipes

Omit `-o` to auto-save into `$TELA_OUTPUT_DIR` (`~/tela-output/`) using the ComfyUI-style template `%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%` (never overwrites existing files — explicit `-o name.png` auto-bumps to `name_00001.png` if it already exists unless `TELA_OVERWRITE=1`). Customize naming with one flag: `--name "<template>"` (or `TELA_OUTPUT_NAME`), supporting `%date:yyyy-MM-dd%`, `%time:HHmmss%`, `%counter%`, `%prompt%`, `%guide%`, `%ref%`, `%seed%`, `%model%`, `%quant%`, `%w%`, `%h%`, `%frames%`, and `/` subfolders. `.mp4` output encodes with `libx264` at `--crf 16` (`yuv420p`) by default; tune quality with `--crf 0..51` (`0` = lossless, or `TELA_CRF`) and `--pix-fmt yuv444p` for full chroma. Pass `--seed -1` for a clean 32-bit random seed, and `--preview on` for the live terminal HUD.

```bash
# 1. Ref2VA Character Swap (INT8 default, forced guide audio)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, matching exact camera motion, lighting, and lip-sync." \
  -o swap.mp4

# 2. Multi-Ref Compositional Video (<Picture 1> character + <Picture 2> prop + stereo audio)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref character.png:0.92mp --ref prop.png:512x512 --size 736x1024 --frames 73 --audio generate \
  --prompt "The woman from <Picture 1> wears the sunglasses and lifts the espresso cup from <Picture 2> at a sunlit Milanese cafe." \
  -o multiref.mp4

# 2b. Multi-Reference Videos (<Picture 1> subject + <Video 1> performance + <Video 2> scene/camera)
# Repeatable --ref <video>[:Xmp] passes multiple guide videos into one Ref2VA render.
# Multi-video renders default to --audio generate (each video's soundtrack enters as <Audio j> before <Video k>).
# Pass --guides <list.txt> for batch rendering one output per clip.
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref sheet.png:0.92mp --ref motion.mp4 --ref camera_scene.mp4:0.23mp --frames 73 --seed 1489 \
  --prompt @multi_video_prompt.txt -o multi_video.mp4

# 2c. Multi-Speaker Discrete Voice Refs (<Audio 1..N> in CLI order, up to 16 tracks)
# Repeatable --ref <audio.wav|mp3|flac|ogg|m4a> auto-switches to --audio generate for N >= 2
# and composes with --window-blend warmup:4:5 on longer dialogues.
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref speaker1.png:0.92mp --ref speaker2.png:0.92mp --ref voice1.wav --ref voice2.wav \
  --size 736x1024 --frames 107 --seed 1489 \
  --prompt @two_speakers_prompt.txt -o two_speakers.mp4

# 3. Image-to-Video + BigVGAN Stereo Audio (INT8 default, 18.4 s warm on RTX 4090)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref start_frame.png:736x1024 --size 736x1024 --frames 73 --audio generate \
  --prompt "Animate <Picture 1>: gentle breeze moves her hair as she takes a slow sip of espresso, soft street chatter and porcelain clink." \
  -o i2v.mp4

# 4. Text-to-Video + BigVGAN Stereo Audio (FL2VA + LightX2V 8-step)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0:fold \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --size 1280x704 --frames 73 --audio generate \
  --prompt @t2v_prompt.txt -o t2v.mp4

# 4b. 25-Step Base FL2VA T2V + Synchronized Speech (INT8 default + Spark + TeaCache)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 \
  --lora none --sampler euler --cfg 1.0 --steps 25 --shift 6/3 \
  --size 736x1312 --frames 362 --audio generate --seed 2026 \
  --prompt @speech_15s_prompt.txt -o t2v_15s_fast.mp4

# 4c. FL2VA First/Last-Frame Keyframe Conditioning (first+last transition, seamless loop, first-only I2V, or last-only)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0:fold \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --first-frame start.png --last-frame end.png --frames 124 --audio generate --seed 42 \
  --prompt "Smooth handheld camera move between the opening and closing keyframes." \
  -o fl2va_transition.mp4
# Pass the same image to --first-frame and --last-frame for a seamless loop (encoded once),
# omit --last-frame for first-frame I2V, or omit --first-frame for end-frame arrival.

# 5. Native 16.82 MP Stills with MiniMax-H3-Image (auto 6-step PDD, euler, cfg=1.0, 16 MP, Ostris VAE)
tela render \
  --checkpoint minimax_h3_image_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --lora none --image-vae auto \
  --ref face.png:640x768 --size 3552x4736 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan." \
  -o portrait_16mp.png

# 5b. Zero-Shot Ref-to-Image at 4 MP / 8.09 MP with Ref2VA INT8 (25-step Euler, --image-vae auto)
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --quant text=int8 --image-vae auto --lora none --sampler euler --cfg 1.0 --steps 25 --shift 3/3 \
  --ref face.png:640x768 --size 2432x3328 --frames 1 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan." \
  -o portrait_8mp.png

# 6. Fast Text-to-Image (auto --frames 1 on .png/.jpg/.webp; 4.6 s at 2 MP, 7.1 s at 4 MP)
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --size 1216x1664 --seed -1 --prompt "Candid sunlit Milanese sidewalk cafe portrait, 24mm f/1.8" -o cafe.png

# 7a. Stanford pi-H3 1.5 DWD — decoder-free (2 / 4 / 8 steps + 32 kHz stereo audio, 0 Video VAE)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --sampler piflow --steps 4 --shift 12/3 --spark on --lora none \
  --dwd-adapter pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors \
  --width 1280 --height 736 --frames 73 --cfg 1.0 --audio generate --seed 3003 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio" -o amalfi_dwd_4step.mp4

# 7b. Stanford pi-H3 1.5 Video VAE — pass the standalone adapter or DWD adapter via --lora (no --dwd-adapter)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --sampler piflow --steps 4 --shift 12/3 --spark on \
  --lora pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors \
  --width 1280 --height 736 --frames 73 --cfg 1.0 --audio generate --seed 3003 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio" -o amalfi_vae_4step.mp4

# 7c. FastH3 Omni (auto-detects 32-bin PDD audio_out + video_out heads; sets euler & cfg=1.0, full video+audio)
tela render \
  --checkpoint fasth3_omniref_8step_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on \
  --ref sheet.png:0.92mp --size 736x1312 --frames 73 --steps 8 --shift 6/3 --audio generate --seed 42 \
  --prompt @omni_prompt.txt -o fasth3_omni.mp4

# 7d. NVIDIA AnyFlow 2.0 4-Step Continuous-Horizon Basis (Apache-2.0; auto euler, cfg=1.0, shift=12/3; override with --steps 6 or 8)
tela render --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 \
  --ref cara-face.png --size 736x1312 --frames 107 --audio generate --seed 42 \
  --prompt @04_cara_bed_whisper_ugc.txt -o cara_anyflow2_4step.mp4

# T2VA preset (pass --checkpoint for your FL2VA/T2VA base; use :branch on optional INT4/NVFP4 checkpoints)
tela render --preset anyflow2-t2va --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --size 1280x704 --frames 73 --audio generate --seed 42 \
  --prompt @t2v_prompt.txt -o t2v_anyflow2_4step.mp4

# Convert an upstream dc-ai/AnyFlow2-LoRA-Collections .pt checkpoint to tela .safetensors
python3 scripts/convert_anyflow2.py upstream_anyflow2_ref2va.pt \
  "$TELA_MODELS/loras/anyflow2_h3_ref2va_33b_4step_bf16.safetensors"

# 8. 6 GB / 3 GB GPU Zero-OOM Streaming (INT8 default, Roofline streaming down to 2.82 GiB VRAM)
tela render --vram-budget 6gb \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --prompt @prompt.txt -o swap_6gb.mp4

# 9. 15 s to 60 s+ Long Video with Context Windows & :w<spec> Per-Window Ref Scoping
# Append :w0, :w0-2, or :w0,2 to scope any --ref image/video (and its soundtrack) to 0-based windows.
tela render --window-frames 124 --window-overlap 22 --window-blend warmup:4:5 --window-rope local \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref sheet.png:0.92mp --ref intro_clip.mp4:0.23mp:w0 --frames 209 --audio generate \
  --prompt "Beat 0 matching <Video 1> || Beat 1 continuation of <Picture 1>" -o long_scoped.mp4

# 9b. Seamless Multi-Frame Video+Audio Continuation (--extend)
# Defaults to locked mask-bridge at frame 0 with audio; optional :<frames>, :at=<idx>, :no-audio, :soft (--extend off clears).
# An omitted --size/--megapixels inherits the clip's own geometry (32-px snapped) instead of rescaling the locked span;
# an explicit --size/--megapixels still wins and warns with `tela: warning: extend: rescaling <file> from WxH to WxH`.
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0:fold \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --extend intro.mp4:39 --frames 124 --audio generate --seed 42 \
  --prompt "She turns toward the window as rain clears and footsteps fade down the corridor." \
  -o continued.mp4

# 10a. Viggle Remake 6-Step Character-Sheet Swap at 0.57 MP (--ref guide.mp4:0.28mp cuts wall time by 27.5% vs 1:1 guide)
tela render --preset viggle-remake \
  --checkpoint viggle_remake_swap_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref source.mp4:0.28mp --ref Musk_sheet.png --size 0.57mp --frames 90 --seed 104 \
  --prompt @prompt_sheet_swap.txt -o remake_sheet_swap.mp4

# 10b. Viggle Remake Pinned Keyframe Swap (--pins locks frames 12 & 184; use --pins none,0 to leave sheet.png unpinned and pin frame0.png at frame 0)
tela render --preset viggle-remake \
  --checkpoint viggle_remake_swap_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref source.mp4 --ref sheet.png --ref frame0.png --pins none,0 --frames 107 --seed 0 \
  --prompt @prompt_partial_pin.txt -o remake_partial_pin.mp4

# 10c. Viggle Remake Video Editing (official edit sigma knots and --pins)
tela render --preset viggle-remake \
  --checkpoint viggle_remake_edit_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --knots 1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0 \
  --ref edit_source.mp4 --ref edit_ref1.png --ref edit_ref2.png --pins 12,190 --frames 226 --seed 0 \
  --prompt @prompt_edit_remove_turbines.txt -o remake_edit.mp4

# 10d. Native 2D Image & 3D Video Upscaling: RelayVSR & SeedVR2 (ONE unified --upscaler flag; -i/--input aliases --ref)
# Defaults: x2 scale and INT8-ConvRot (pre-quantized or automatic on-the-fly ConvRot-256 on FP16/BF16 checkpoints).
# Accepts short aliases (relayvsr, seedvr2, seedvr2-7b), bare filenames, or full filepaths (/path/to/ckpt.safetensors).
# Standalone 2D still or 3D video (preserves native FPS and original audio track untouched):
tela render -i clip.mp4 --upscaler relayvsr -o clip_relay_2x.mp4
tela render -i face.png --upscaler relayvsr -o face_relay_2x.png
tela render -i clip.mp4 --upscaler seedvr2 -o clip_2x.mp4
tela render -i face.png --upscaler seedvr2 -o face_2x.png

# SeedVR2 7B Sharp (defaults to x2 + on-the-fly ConvRot-256 INT8; pass :quant=bf16 for BF16 or an explicit filepath):
tela render -i clip.mp4 --upscaler seedvr2-7b -o clip_7b_int8_2x.mp4
tela render -i clip.mp4 --upscaler seedvr2-7b:quant=bf16 -o clip_7b_bf16_2x.mp4
tela render -i clip.mp4 --upscaler /path/to/seedvr2_7b_sharp_fp16.safetensors:x2:vae=/path/to/seedvr2_ema_vae_fp16.safetensors -o clip_2x.mp4

# Chained generator + upscaler with hard stage deload down to --vram-budget 3gb:
tela render --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --vram-budget 3gb \
  --ref face.png --frames 73 --prompt @prompt.txt \
  --upscaler relayvsr -o final_2x.mp4

# Common upscaler modifiers (all optional):
#   :x<scale>               output scale factor (default x2; relayvsr auto-matches checkpoint factor)
#   :vae=<path>             explicit VAE / Flash decoder path (auto-discovered in vae/ by default)
#   :quant=auto|int8|bf16   default auto = INT8-ConvRot (pre-quantized or on-the-fly on 256-aligned FP16/BF16); :quant=bf16 opts out
#   :seed=<n>               override upscaler seed
# RelayVSR modifiers (`relayvsr`, `relayvsr-x2`, `relayvsr-x4`):
#   :detail=<0..1>          Flash decoder residual detail strength over the bicubic base (default 1.0)
#   :interval=<n>           keyframe stride for 3D video DiT conditioning (default 15)
# SeedVR2 modifiers (`seedvr2`, `seedvr2-7b`):
#   :color-fix=lab|wavelet|adain|off  (default lab)
#   :batch=<4n+1>           temporal chunk size in frames (0 = auto)
#   :overlap=<n>            temporal latent overlap frames (default 2)
#   :tile=<px>              VAE spatial tile size (0 = auto)
#   :tile-overlap=<px>      VAE spatial tile overlap (default 64)
#   :noise=<f>              initial noise scale (default 1.0)

# 10e. Native Latent Upscaler / SelfLift Split (two-stage generation at a higher resolution)
# Lifts the video latents between two sampling stages instead of upscaling decoded pixels at the end.
# Bare filenames resolve inside latent_upscale_models/ under the model roots (--models / $TELA_MODELS).
# Accepted by `render`, but not listed in `tela render --help`.
tela render --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on --spark-warmup 0 \
  --size 960x544 --frames 362 --steps 8 --audio generate --seed 777 \
  --latent-upscaler minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors:6+2:size=1920x1088 \
  --prompt @prompt.txt -o out_1920x1088.mp4

# Modifiers (`--latent-upscaler <name|path|off>[:<modifier>...]`, all optional):
#   :<S1>+<S2>      split mode: S1 steps at --size, latent lift, S2 steps at the lifted size.
#                   --steps must equal S1+S2 (or match the --knots count).
#   :size=<WxH>     lifted latent size, both multiples of 32 (default: scale from :x<scale>, else upscale-only)
#   :x<scale>       scale factor instead of an absolute WxH target
#   :split=<sigma>  override the split sigma (needs :<S1>+<S2>; must be below the stage-1 final sigma)
#   :denoise=<d>    refine mode: reuse an existing latent canvas, denoise it by d, no extra steps
#   off | none      disable
# Split mode cannot be combined with --denoise < 1.0, --dwd-adapter, --remake, --audio START-END,
# --stop-after-step or --resume-step.
# Split mode stops stage 1 at S1 and cannot be combined with --window-frames > 0
# (refine and upscale-only do window, and windowed clips also need --cfg 1.0).
#   windowed 960x544 (--window-frames 209 --window-overlap 39): DiT 94.2 s, total 111.5 s, peak_mib 23469
# Cost (RTX 4080 SUPER, INT8 base, 8 steps, 362 frames, 32 kHz audio):
#   960x544 only ............. DiT 97.9 s, decode 13.5 s, peak_mib 23735
#   960x544 -> 1920x1088 :6+2  DiT 259.3 s + 4.8 s lift, decode 39.1 s, peak_mib 31278
#                               (resident=43/50, block-ring streaming, streamed=7/50)
#   960x544 -> 1920x1088 :7+1  DiT 178.9 s + 4.8 s lift, decode 39.0 s, peak_mib 31198 (resident=43/50)

# 11a. Build a Reusable RefMod (bare -o name saves to $TELA_MODELS/refmods/dama.safetensors)
tela refmod \
  --ref face.png:1mp --concept character --retention fully_preserved \
  --description "Young woman with dark brown hair" -o dama

# 11b. Render with --refmod (accepts bare name or path, optional :strength[:copies])
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --refmod dama:1.0:1 --size 736x1024 --frames 73 --audio generate --seed 42 \
  --prompt "Handheld video of the woman walking through a sunlit Milanese courtyard." \
  -o dama_walk.mp4

# 11c. Viggle Remake Character Swap with a Reusable RefMod (0 raw PNG sheets needed; skips sheet VAE encode)
tela render --preset viggle-remake \
  --checkpoint viggle_remake_swap_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref source.mp4:0.28mp --refmod dama --size 0.57mp --seed 104 \
  --prompt @prompt_sheet_swap.txt -o remake_refmod_swap.mp4

# 12. Multi-Shot Storyboard (--shots @storyboard.json keeps the engine warm and concats shots)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --refmod dama --size 736x1024 --audio generate --seed 42 \
  --shots @storyboard.json -o story.mp4

# 13a. Localized Video Inpainting with Feathered Mask & Differential Diffusion
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --canvas scene.mp4 --mask jacket_mask.mp4:grow=8:feather=12 \
  --denoise 0.85 --diff-diffusion auto --audio scene.mp4 --seed 42 \
  --prompt "Replace the jacket with a tailored dark crimson velvet coat matching the scene lighting." \
  -o inpaint_jacket.mp4

# 13b. Real-Video High-Detail FaceFix Crop-and-Paste (preserves background & original audio)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --canvas base_swap.mp4 --mask face_mask_bw.mp4:feather=12 --facefix \
  --denoise 0.65 --refmod la_dama_1mp --audio base_swap.mp4 --seed 42 \
  --prompt "Sharp natural eyes, lips, and skin texture matching her exact likeness." \
  -o base_swap_facefix.mp4

# 13c. Still Image FaceFix Crop-and-Paste
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --image-vae auto \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --canvas portrait.png --mask face_mask.png:grow=16:feather=12 --facefix \
  --denoise 0.65 --ref face_sheet.png:0.92mp --frames 1 --seed 42 \
  --prompt "Sharp natural skin texture and eyes matching <Picture 1>." \
  -o portrait_facefix.png

# 13d. Lossless Video-to-Audio Dubbing (--dub; skips Video VAE decode, remuxes -c:v copy)
# Defaults to --audio generate; audio-only -o (e.g. dubbed.wav) writes audio directly; --dub off clears.
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --dub silent_clip.mp4 --seed 42 \
  --prompt "Steady rain on cobblestones, distant traffic hum, soft leather footsteps." \
  -o dubbed.mp4

# 14. Alternative Flow-Matching Samplers (res_2s, er_sde, dpmpp_2m, dpmpp_2m_sde, dpmpp_3m_sde, euler_ancestral, res_multistep)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --sampler res_2s --ref face.png:0.5mp --size 736x1312 --frames 73 --audio generate --seed 42 \
  --prompt @whisper_prompt.txt -o whisper_res_2s.mp4

# 14b. Composable Guidance (--guidance) & Skip-Layer Guidance (--slg) on Base H3 (--cfg > 1.0)
# --guidance accepts comma-separated stages (zero-star[:zero-init], apg, tcfg, norm=<f>[:pre|:post]); --slg skips blocks 0..49.
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on --lora none \
  --sampler euler --steps 25 --shift 6/3 --cfg 4.5 \
  --guidance zero-star,tcfg,norm=1.0 --slg 7,8,9:scale=2.5:range=0.1..0.5 \
  --size 1280x704 --frames 73 --audio generate --seed 42 \
  --prompt @t2v_prompt.txt -o t2v_guided.mp4

# 15. Optional Low-VRAM / 4-Bit Quantization (W4A8 universal or Blackwell NVFP4; requires :branch LoRAs)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt @swap_prompt.txt -o swap_w4a8.mp4

# 16. Ideogram 4.6 dev (9.3B DiT, Qwen3-VL-8B 13-layer taps, Flux.2 VAE, 12-step CFG-free Euler, --snapback)
# 16a. 1024x1024 Text-to-Image & Typography (auto-discovers qwen3vl_8b_int8_convrot + flux2-vae + bundled qwen2-tokenizer)
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --steps 12 --seed 42 \
  --prompt 'Minimalist Swiss typographic poster reading "MILANO DESIGN WEEK" in bold black grotesque on warm cotton paper.' \
  -o ideogram_t2i.png

# 16b. Single-Ref Image Edit (omit --size to match ref[0]; --snapback on [default] locks background pixel-exact; use --snapback off for full restyles)
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --ref photo.png --snapback on --steps 12 --seed 42 \
  --prompt "Change her denim jacket to a tailored charcoal wool blazer, keeping her face, hair, and background unchanged." \
  -o ideogram_edit.png

# 16c. Multi-Ref Fusion (2-ref / 3-ref identity + outfit + scene; set --size and --snapback off)
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --ref subject.png --ref outfit.png --ref courtyard.png \
  --size 1024x1280 --snapback off --steps 12 --seed 42 \
  --prompt "Photograph of the woman from the first image wearing the tailored outfit from the second image inside the stone courtyard from the third image." \
  -o ideogram_3ref.png

# 16d. Native 2048x2048 2K Poster, Low-VRAM Streaming (down to 3gb VRAM + 8gb RAM), BF16, and LoRA :fold
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --size 2048x2048 --steps 12 --seed 77 \
  --prompt 'High-fashion 2K campaign poster reading "ATELIER MILANO" at the top, travertine pavilion at dusk.' \
  -o ideogram_2k.png
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --vram-budget 8gb --ref photo.png --snapback on \
  --prompt "Replace the coffee mug with a matte black ceramic cup." -o ideogram_8gb.png
tela render --checkpoint ideogram_4.6_bf16.safetensors --quant dit=bf16 --quant text=int8 --size 1024x1024 \
  --prompt "Studio macro of brushed titanium watch gears on dark slate." -o ideogram_bf16.png
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --lora adapter.safetensors:1.0:fold --size 1024x1024 \
  --prompt "Editorial portrait on warm grey seamless paper, 85mm lens." -o ideogram_lora.png
```

---

## RefMod, Storyboards & Localized Inpainting

### Reusable Latent Modules (`tela refmod` & `--refmod`)

`tela refmod` pre-encodes one or more `--ref` images, videos, or audio files through the Video or Audio VAE into a portable `.safetensors` latent file (`v4` for a single item, `v5` bundle for up to 256 items). Passing a bare name to `-o` saves under `$TELA_MODELS/refmods/<name>.safetensors`; passing `--refmod <name>` resolves the same directory automatically.

- **Build flags (`tela refmod`):** `--ref <path>[:<size>|:match|:max]` (repeatable; `:match`/`:max` are image-only), `-o <name|path>`, `--name <label>`, `--concept <type>` (`--concept-type`), `--description <text>`, `--mask <path>` (attenuates background tokens), `--retention <0..1|fully_preserved|partially_preserved|attribute_transfer|weak_reference>`, `--max-seconds <float>` (default `30.0` for audio), `--frames <N>` (video cap), `--dtype <f32|f16|bf16>` (default `f32`), `--size <WxH|Xmp>`, `--models <dir>`, `--device <n>`.
- **Render syntax (`--refmod`):** Repeatable `--refmod <name|path>[:strength[:copies]]`, where `strength` is in `[0, 1]` (latent blur weakening, default `1.0`) and `copies` is in `1..10` (default `1`). Pass `--refmod none` or `off` to clear active RefMods. Visual RefMods also count as reference images in `--preset viggle-remake`, so `--ref guide.mp4:0.28mp --refmod <name>` runs directly with zero raw PNG sheets.

### Multi-Shot Storyboards (`--shots @storyboard.json`)

`--shots` accepts a JSON array (or `{"shots": [...]}`) and renders each shot sequentially on one warm engine instance, concatenating all shots into `-o`. Each shot object supports:

| Field | Required | Meaning |
|---|---|---|
| `prompt` | yes | Positive prompt text for this shot |
| `prompt_neg` | no | Per-shot negative prompt override |
| `frames` / `seconds` | no | Per-shot length (`seconds` snaps to `17k + 5` at 24 fps) |
| `seed`, `cfg` | no | Per-shot RNG seed (`-1` random; defaults to `cli.seed + i`) and CFG scale |
| `refmod` | no | String or array overriding CLI `--refmod` (`"none"`/`"off"` clears) |
| `ref` | no | String or array of per-shot image (`<Picture 1..N>`), video (`<Video 1..K>`), or audio (`<Audio 1..N>`) references |
| `first_frame`, `last_frame` | no | Keyframe paths (`"prev"`/`"chain"` chains from the previous shot's last frame; `"none"`/`"off"` disables) |
| `chain` (`continue`) | no | Boolean; defaults to `true` after shot 1 when the shot has no raw visual `ref` |

### Localized Inpainting & FaceFix (`--canvas`, `--mask`, `--denoise`, `--diff-diffusion`, `--facefix`)

Pass `--canvas <image|video>` to edit an existing still or video in latent space while locking untouched tokens at clean anchor `0.999`. Pass `--audio <canvas.mp4>` on video edits to preserve the original audio track cleanly.

- **`--mask` format contract:** Standard black-and-white or grayscale PNG or MP4. `tela` computes RGB luminance (`0.299 R + 0.587 G + 0.114 B`, scaled `0..1`) and ignores the PNG alpha channel:
  - **White (`255` / `1.0`)** regenerates / edits that region.
  - **Black (`0` / `0.0`)** locks / keeps that region untouched (`> 41–43 dB` PSNR on H.264 video, pixel-exact outside the feather band on stills).
  - **Gray (`1..254`)** creates a soft feathered blend and automatically activates Differential Diffusion (`--diff-diffusion auto`, or force `on`/`off`).
  - **Inline modifiers:** `--mask <path>[:invert|:grow=<px>|:feather=<px>]` flips black and white (`:invert` / `:inv`), dilates the white mask by `<px>` pixels (`:grow=<px>`), and blurs edges by `<px>` pixels (`:feather=<px>`).
- **`--denoise <0..1>`:** Denoising strength (default `1.0`). Lower values (`0.55–0.75`) keep more underlying structure from the canvas.
- **`--facefix`:** Computes the union bounding box of active mask pixels across all frames, crops with context padding, upscales and renders only that crop at high detail (`--size` or at least `0.26 MP`, `3–7×` faster DiT than full-frame), and feathers it back seamlessly onto `--canvas`.

### Structure Control (`--controlnet`, `--control`)

Pass a ControlNet checkpoint and a control video or image (depth, pose skeleton, or Canny edges) to make a ControlNet-capable model (currently MiniMax-H3 video) follow its structure:

```bash
tela render --ref dancer.png:640x1120 --ref stage.png:640x1120 --size 640x1120 --frames 124 --steps 20 --sampler euler \
  --controlnet minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors:1.5:0:0.75 \
  --control depth.mp4 --prompt @prompt.txt -o out.mp4
```

- **`--controlnet <file>[:strength[:start[:end]]]`** (defaults `1.0:0.0:1.0`, `off`/`none` clears): model-agnostic flag; bare names resolve in `model_patches/` (and `tela serve` accepts `"controlnet": "<name>[:strength[:start[:end]]]"`). On H3, the format is detected from the file: v2 (10 blocks, `control_blocks_places` metadata) and v1 (5 blocks every 10 layers). Only the pruned `adaln_basis` files (Comfy-Org `*_pruned_*`) load; INT8 ConvRot and BF16 files both work with `--quant dit=int8` or `dit=bf16` (a mismatched file is converted once at load). Models that do not advertise `supports_controlnet` reject `--controlnet` / `--control` upfront.
- **Schedule:** the branch runs on step `s` iff `shift(1 - end) <= sigma_s <= shift(1 - start)` with the video shift, so `end 0.75` on 20 Euler steps runs the first 16 steps; steps outside the window run the plain DiT (and can use CUDA graphs).
- **`--control <image|video>`:** model-agnostic control media input, center-cropped (`fit_cover`) to the render size (frame `i` reads source frame `min(i, frames - 1)`, so a short video holds its last frame and an image is held throughout). On H3, it is encoded with the video VAE; reference-image rows get the "no control" row (`control_proj_in(0)`), and audio rows never receive the control skip.
- **Cost:** about 4.3 GB of VRAM for the INT8 v2 weights plus one `rows x 5376` BF16 buffer; the control blocks run dense attention (the DiT keeps `--spark`).
- **Not yet supported on H3 (rejected upfront):** ControlNet inpaint (mask / source channels), image-only H3 checkpoints, context windowing, `--step-cache` / `--reuse` / `--ref-cache` / `--ref-tokens pcrg`, the CodecOPSD `:ref` LoRA, `--canvas` / `--mask` / `--facefix`, `--capture-hessians`, and DiT formats other than INT8 / BF16. Under `--spark` the control blocks run dense (one `[tela:perf] event=controlnet_dense_attention` line).

### Reproducible Metadata (`--metadata` & `--from`)

By default `tela render` embeds the resolved `RenderSpec` JSON (including `"tela_version"`, resolved checkpoint, dimensions, frame count, seed, refs, and options) directly inside the output file (`--metadata embed`), so any render can be recreated 1:1 with `--from`. Pass `--metadata none` to opt out cleanly for social uploads, or `--metadata sidecar` to write an atomic `<out>.json` file beside the output:

```bash
# 1. Default (--metadata embed): embeds replayable RenderSpec JSON inside the output file
#    (.png: PNG tEXt chunk "tela" | .mp4/.jpg/.webp: container "comment" tag | .safetensors: __metadata__["tela"])
tela render --checkpoint minimax_h3_image_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --lora none --image-vae auto \
  --ref cara-face.png:640x768 --size 1280x1706 --frames 1 --seed 101 \
  --prompt @05_ig_01_diner_cara_h3image.txt -o hero.png

# 2. Or write an atomic JSON sidecar beside the output (hero.json)
tela render ... --metadata sidecar -o hero.png

# 3. Clean social upload (--metadata none): writes zero embedded or sidecar metadata
tela render ... --metadata none -o social_clean.png

# 4. Exact 1:1 recreation from an embedded PNG/MP4/safetensors or a .json sidecar
tela render --from hero.png -o replay.png
tela render --from hero.json -o replay.png

# 5. Remix: override any flag on top of the loaded RenderSpec (explicit CLI flags always win)
tela render --from hero.png --seed 99 -o remix.png
tela render --from hero.png --prompt "Same framing at golden hour" --size 1024x1360 -o remix_sunset.png
```

- `--from` clears any saved output path so it never overwrites the source file unless `-o` is explicitly passed.
- Explicit CLI flags override the loaded `RenderSpec` (`--seed`, `--prompt`, `--size`, `--width`/`--height`, `--frames`/`--seconds`, `--steps`, `--cfg`, `--lora`, `--ref`, `--checkpoint`/`--model`, `--metadata`, `-o`).
- If the target file has no embedded `tela` metadata, `--from` fails loudly instead of silently rendering defaults.

---

## Long Videos & Context Windows

- **Single-pass by default:** `tela` fits the full clip in one pass whenever the DiT and attention arena fit inside your VRAM budget. Spark eligibility depends on the token layout, so there is no fixed duration at which attention switches to dense. Auto-windowing activates only if single-pass would overflow VRAM, logging why to `stderr`. Pass `--window-frames N` to force constant-VRAM windows at any length.
- **Forced windows collapse on short clips:** a requested window is snapped to a `5k+2` latent span (`snap_window_tokens()`), and `plan_windows()` returns a single pass whenever that window already covers the clip. With `--window-frames 17` (a 12-token window) a 39-frame clip therefore still renders single-pass, and only from `56` frames up does it actually window — which is also the length at which window-incompatible flags (`--dwd-adapter`, `--cfg > 1.0`, keyframes with `--keyframe-until`, codec/`--ref-mask` guides) start to fail.
- **Overlap blend modes via `--window-blend`:**
  - `auto` is the default. It selects `pin` for unguided T2V and I2V to avoid speech or mouth ghosting across seams, and `average` for guided `--ref <guide.mp4>` V2V swaps where the guide already locks timing.
  - `warmup[:steps[:carry]]` (e.g., `warmup:4:5`) runs `steps` sequential warm-up steps carrying only the last `carry` frames on GPU (`cudaMemcpy2DAsync`) so every window agrees on subjects and lighting, then finishes the remaining steps with joint MultiDiffusion averaging to smooth seams — zero extra DiT forward passes, `−52%` lower join-frame pixel jumps vs `average`, and full support for multi-speaker standalone `--ref voice1.wav --ref voice2.wav`. The sequential count is clamped to `--steps`: `warmup:4:5` with `--steps 4` runs all four steps sequentially and leaves no blended step, so lower the count (`warmup:2:5`, or bare `warmup` for `n - max(1, n/3)` sequential steps) whenever you want the blended tail.
  - `pin[:carry]` runs all steps sequentially, freezing overlap frames (or the last `carry` frames) from Window `k-1` with `mask = 0` as clean history while denoising only new frames, with a 75 ms linear audio seam crossfade. Supports all 9 samplers, including multistep history solvers.
  - `average` runs joint MultiDiffusion pyramid-weighted averaging across overlapping windows for guided V2V swaps.
- **Few-step windowed runs (`--steps` at or below `4`):** pass `--spark-reblock-reuse off`. With the default `on`, an 8-window `209`+`39` render at 4 steps lost the subject from window 4 onward (around frame 544 only the background remained, and the figure flipped back and forth across frames 480-640), while the same render with `off` stayed continuous; the 651 f single pass was clean on both arms. `off` recomputes the ordering per sparse step and cost about `+1%` DiT time in the same A/B (1314 f / 54.8 s, RTX 4080 SUPER, INT8, `lcm`, seed 1122).
- **Per-window prompt splitting, multi-video packing & `:w<spec>` ref scoping:** Separate per-window beats with ` || ` for any prompt including multi-line text, or ` | ` for single-paragraph prompts (works both with and without `--ref <video>`). Extra windows repeat the last segment; prompts without a delimiter reuse the same prompt across windows. Multiple `--ref <video>` inputs pack directly across windows, and appending `:w0`, `:w0-2`, or `:w0,2` to any `--ref` image or video (combinable with `:size`/`:match`/`:max` in either order, e.g. `--ref tail3s.mp4:0.23mp:w0` or `--ref face.png:w0:max`) attaches that reference and its soundtrack only to the listed 0-based windows while preserving stable `<Video K>` / `<Audio K>` / `<Picture K>` indices across beats. Omitting `:w...` keeps the reference active on all windows. `:match` and `:max` are image-only suffixes; video and audio refs reject them.

```bash
# Example A: Explicit per-window beats using " || " with pinned seams
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant text=int8 --lora none \
  --sampler euler --cfg 1.0 --shift 6/3 --size 576x1024 --frames 141 --audio generate \
  --window-frames 90 --window-overlap 22 --window-blend pin \
  --prompt "Handheld iPhone selfie in a sunlit room, woman speaking warmly: <d>[English] Today we finally closed our first deal.</d> || Handheld iPhone selfie in the same sunlit room, woman smiling excitedly: <d>[English] Two thousand dollars a month, all from cold outreach.</d>" \
  -o talking_2win.mp4

# Example B: Multi-window script file (@script_15s.txt with " || " delimiters) over 15 s
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant text=int8 --lora none \
  --sampler euler --cfg 1.0 --shift 6/3 --size 736x1312 --frames 362 --audio generate \
  --window-frames 141 --window-overlap 39 --window-blend auto \
  --prompt @script_15s.txt -o timed_15s.mp4
```

---

## Flow-Matching Samplers (`--sampler`)

`tela` ships 10 Flow-Matching samplers unified in one CUDA step kernel with 1-slot noise staging (`0` extra VRAM for stochastic solvers):

| Sampler | History Slots | NFE / Step | Stochastic | Single-Pass & `--window-blend pin` | Blended Windowing (`average` / `warmup`) | Typical Use |
|---|---:|---:|:---:|:---:|:---:|---|
| `lcm` *(default)* | `0` | `1` | yes | yes | yes | 6-step distilled Pika Ref2VA LoRA |
| `euler` | `0` | `1` | no | yes | yes | 25-step base H3, AnyFlow 2.0 4-step, LightX2V 8-step, Viggle Remake, H3-Image, FastH3 Omni |
| `piflow` | `0` | `1` | no | yes | yes | Stanford `pi-H3 1.5` 2/4/8-step DWD & Video VAE (`--shift 12/3`) |
| `res_2s` | `0` | `2` *(1 on `sigma=0`)* | no | yes | yes | RES4LYF 2-stage exponential RK (`c2=0.5`); 2nd-order from step 1, all windowing modes, auto-bypasses `--step-cache tea/taylor` |
| `euler_ancestral` | `0` | `1` | yes | yes | yes | Stochastic ancestral Euler; full blended windowing support |
| `res_multistep` | `1` | `1` | no | yes | no | ComfyUI second-order exponential integrator; distilled LoRAs trained on `res_multistep` |
| `dpmpp_2m` | `1` | `1` | no | yes | no | Deterministic second-order multistep ODE solver |
| `dpmpp_2m_sde` | `1` | `1` | yes | yes | no | Second-order multistep SDE solver |
| `er_sde` | `2` | `1` | yes | yes | no | Extended Reverse-Time SDE solver (strong texture & motion detail) |
| `dpmpp_3m_sde` | `2` | `1` | yes | yes | no | Third-order multistep SDE solver |

Multistep solvers (`history >= 1`) require `--window-blend pin` when windowing; blended windowing (`average` or `warmup`) fails fast and recommends `pin` or a 0-history sampler (`lcm`, `euler`, `piflow`, `res_2s`, `euler_ancestral`). `res_2s` automatically disables whole-step `--step-cache tea`/`taylor` skipping (`[tela:perf] event=multistage_step_cache_disable`).

### Official Turbo / Distiller Knots

| Model / Distiller | Steps | Sampler | CFG | `--knots` / Schedule |
|---|---:|---|---:|---|
| **AnyFlow 2.0 Ref2VA** (`--preset anyflow2-ref2va`) | `4` | `euler` | `1.0` | `1.0,0.968944,0.905660,0.705882,0.0` (auto; `--steps 6`/`8` supported) |
| **AnyFlow 2.0 T2VA** (`--preset anyflow2-t2va`) | `4` | `euler` | `1.0` | `1.0,0.967742,0.900000,0.666667,0.0` (auto; `--steps 6`/`8` supported) |
| **Pika H3 Flex** (`Ref2VA` default) | `6` | `lcm` | `1.0` | `1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0` |
| **FastH3 Omni** (32-bin PDD) | `8` | `euler` | `1.0` | auto from checkpoint (`pdd_sigmas`) |
| **pi-H3 1.5** (DWD / Video VAE) | `4` | `piflow` | `1.0` | auto from `--steps 4` (`--shift 12/3`) |
| **Viggle Remake** (`--preset viggle-remake`) | `6` | `euler` | `1.0` | `1.0,0.990476,0.965243,0.923077,0.8,0.631579,0.0` |
| **Base MiniMax-H3** (undistilled) | `32` | `euler` | `4.5–5.0` | auto from `--steps 32` (`--shift 6/3` video, `3/3` stills) |

---

## Swapping Weights, Precision & LoRAs

> **Warning (`default.txt` + `--lora`):** Omitting both `--checkpoint` and `--preset` auto-loads `presets/default.txt` (Singularity + Pika 6-step LoRA + Pika 6-step `--knots` + `spark=on`) and logs `preset=default.txt (auto)` at startup and in the banner. Passing `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:...` overrides `default.txt`'s Pika entry cleanly (never double-loads), and passing `--lora <style>` stacks cleanly on Pika — **but passing a different turbo/distilled LoRA without `--checkpoint` or `--preset` stacks two turbo LoRAs and inherits Pika's knots.** Always pass `--checkpoint <base>` or `--preset <name>` (or `--lora none` first) when switching turbo/distilled LoRAs. Duplicate `--lora` entries resolving to the same file on disk are automatically deduplicated (last entry wins) with a warning; to increase strength, raise `:<strength>` (e.g. `--lora <file>:2.0`) instead of passing the same file twice.

| Goal | Exact Flags | Notes |
|---|---|---|
| **Default Ref2VA · INT8** | `--checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8` | 21.0 GB full-fidelity default (or `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors`); pair with `:fold` LoRAs |
| **Default 16.82 MP Stills · INT8** | `--checkpoint minimax_h3_image_pruned_int8_convrot.safetensors --quant dit=int8 --quant text=int8 --lora none --image-vae auto` | 21.0 GB · auto 6-step PDD · Ostris 2D VAE |
| **Default FL2VA / Speech · INT8** | `--checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant text=int8` | 21.0 GB · T2V, first/last-frame, LightX2V 8-step, and `pi-H3 1.5` |
| **Default Viggle Remake · INT8** | `--preset viggle-remake --checkpoint viggle_remake_swap_pruned_int8_convrot.safetensors --quant dit=int8 --quant text=int8` | 21.0 GB official swap/edit INT8 (`Viggle/Viggle-Remake`) |
| **LoRA on INT8 · `:fold`** | `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold` | `0 ms` runtime cost; pass `--lora none` only when running with zero LoRAs. Its `:branch` form on INT8 also drops the fused `quant_norm` and `swiglu_quant` kernels to `OFF(branch_lora)` — see below |
| **Optional Low-VRAM Ref2VA · W4A8** | `--checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8` | Optional 11.77 GB · `1.13 s` load · `−31.6%` flicker vs W4A4 |
| **Optional Low-VRAM 16.82 MP · W4A8** | `--checkpoint minimax-h3-image-int4.safetensors --quant dit=w4a8 --lora none --image-vae auto` | Optional 11.79 GB · auto 6-step PDD · `13.1 GiB` peak VRAM |
| **Optional Low-VRAM FL2VA · W4A8** | `--checkpoint minimax-h3-fl2va-int4.safetensors --quant dit=w4a8` | Optional 11.78 GB Audio+Video balanced · 50/50 resident up to 25 s |
| **Optional Low-VRAM Viggle · W4A8** | `--preset viggle-remake --checkpoint viggle-remake-swap-int4.safetensors --quant dit=w4a8` | Optional 11.78 GB calibrated swap/edit INT4 (`sfumato-ai/Viggle-Remake-INT4`); universal `sm_86`/`sm_89`/`sm_120`/`sm_121` |
| **Optional Blackwell Viggle · NVFP4** | `--preset viggle-remake --checkpoint viggle-remake-swap-nvfp4.safetensors` | Optional 12.83 GB Blackwell-only (`sm_120`/`sm_121`) swap/edit (`sfumato-ai/Viggle-Remake-NVFP4`); auto-selects `dit=nvfp4` |
| **LoRA on INT4 / NVFP4 · `:branch`** | `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch` | Runtime BF16 branch with no re-quantization; passing `--checkpoint` skips `default.txt` LoRAs automatically |
| **LyCORIS LoKr** | `--lora adapter.safetensors:1.0:branch` | Accepts direct 2D `lokr_w1` and `lokr_w2` factors in `:branch` (runtime, including INT4) or `:fold` (INT8 or BF16 load time). Decomposed factors and `:ref` are unsupported. |
| **AnyFlow 2.0 · 4-Step Basis** | `--preset anyflow2-ref2va` or `--preset anyflow2-t2va` | Apache-2.0 [NVIDIA AnyFlow 2.0](https://github.com/NVlabs/AnyFlow) ([`sfumato-ai/AnyFlow2-H3-safetensors`](https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors)); auto-sets 4-step `euler`, `cfg=1.0`, and `shift=12/3` (override with `--steps 6` or `8`), folds with zero extra block compute on INT8/BF16 (or `:branch` on INT4/NVFP4), bakes cleanly in `tela quantize`, and converts upstream [`dc-ai/AnyFlow2-LoRA-Collections`](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) `.pt` files via `scripts/convert_anyflow2.py` |
| **FastH3 Omni · 32-Bin PDD** | `--checkpoint fasth3_omniref_8step_pruned_int8_convrot.safetensors --spark on` | Auto-detects 32-bin PDD `audio_out` + `video_out` heads ([FastH3-Omni-Comfy](https://huggingface.co/FastVideo/FastH3-Omni-Comfy)), setting `euler` + `cfg=1.0` while remaining full video+audio capable |
| **4-Bit Qwen3-VL 32B · W4A8** | `--quant text=int4` or `--quant text=w4a8` *(auto-selected if present)* | `14.73 GB` (`sfumato-ai/MiniMax-H3-INT4`); universal `sm_86`/`sm_89`/`sm_120`; `0.49–0.58 s` pinned encode, `0.999951` cos (pass `--quant text=w4a16` to opt into legacy on-the-fly CPU W4A16 repacking of the INT8 checkpoint) |
| **4-Bit Qwen3-VL 32B · NVFP4** | `--quant text=nvfp4a8` *(auto-selected on Blackwell)* | `15.69 GB` (`Comfy-Org/MiniMax-H3` `nvfp4_awq`); Blackwell `sm_120`/`sm_121`; `0.260 s` encode (`1.74×` / `+73.6%`), `0.999904` cos |
| **Ref-Only CodecOPSD LoRA** | `--lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref --ref-tokens codec` | Optional. Prunes reference tokens to `18.9 s` DiT on RTX 4090. `--ref-tokens codec` stops with an error unless this `:ref` LoRA is given ([HikariDawn/CodecOPSD-H3-Ref2VA](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA), download step 4b). Linux release builds and `tela doctor`'s `codec_gazer=ok` carry the codec gazer; other builds need `scripts/build_codec_gazer.sh` ([`CONTRIBUTING.md`](../CONTRIBUTING.md)) |
| **Blackwell NVFP4 (`sm_120`/`sm_121`)** | `--checkpoint minimax-h3-ref2va-nvfp4.safetensors` | 12.83 GB · Full-Hessian Schur-Replay GPTQ + rank-32 SVDQuant · auto-selects `dit=nvfp4` (`W4A4-FP`, max speed) on Blackwell; add `--quant attn=fp4` for micro-scaled NVFP4 Dense + Spark attention, or `--quant dit=nvfp4a8` (`W4A8-FP`, 8-bit MXFP8 activations) for higher fidelity (`25.43 dB` mean Ref2VA); passing `--quant dit=nvfp4` or `dit=nvfp4a8` on an INT8/BF16 checkpoint auto-calibrates and caches under `$TELA_CACHE/nvfp4/` |
| **Bake Custom Folded INT4** | `tela quantize --in base_int8.safetensors --lora pika.safetensors:1.0 -o my_int4.safetensors` | ~30 s on RTX 4090; `0 ms` LoRA cost and `1.02 s` load |
| **Bake Custom Folded NVFP4** | `tela quantize --format nvfp4 --in base_int8.safetensors --lora pika.safetensors:1.0 -o my_nvfp4.safetensors` | SmoothQuant + AWQ alpha/clip search + coupled `T=2` rank-32 BF16 SVDQuant + weighted `{6, 5, 4, 3.5}` scale search; stores `.weight`, `.weight_scale`, `.weight_scale_2`, `.smooth_scale`, `.lora_up`, and `.lora_down`; add `--hessians <dir>` for Full-Hessian Schur-Replay GPTQ or `--hadamard 16` opt-in |

#### Full-Hessian Audio-Balanced `tela quantize` & Optional Mixed-Precision (`--keep-int8-blocks`)

Capture empirical Hessians **directly on the exact checkpoint you are quantizing** using the public [`sfumato-ai/tela-calibration-suite`](https://huggingface.co/datasets/sfumato-ai/tela-calibration-suite) (64 AV clips for video+audio models, 32 stills for image models; **never transfer Hessians from a fine-tune onto a base checkpoint or vice versa**). The default recipe is pure 4-bit (`K=0`) with `--av-lambda 0.25` (`int4`) or `--av-lambda 0.35` (`nvfp4`); `--keep-int8-blocks` is an optional power-user flag to keep selected blocks in ConvRot-256 INT8:

```bash
# Default universal INT4 (W4A8, K=0, calibrated on target checkpoint's own 64-clip Hessians)
tela quantize --format int4 --in base_int8.safetensors \
  --hessians ./hessians_base --av-lambda 0.25 \
  -o minimax-h3-ref2va-int4.safetensors

# Default Blackwell NVFP4 (K=0, calibrated on target checkpoint's own 64-clip Hessians)
tela quantize --format nvfp4 --in base_int8.safetensors \
  --hessians ./hessians_base --av-lambda 0.35 \
  -o minimax-h3-ref2va-nvfp4.safetensors

# Optional power-user mixed-precision (keep K=4 boundary blocks in ConvRot-256 INT8)
tela quantize --format int4 --in base_int8.safetensors \
  --hessians ./hessians_base --av-lambda 0.25 --keep-int8-blocks 0,1,48,49 \
  -o minimax-h3-ref2va-int4-k4.safetensors
```

**Zero render-time flags needed:** `tela` auto-detects per-block formats directly from the `.safetensors` checkpoint and runs each block in its stored precision (including under `--cuda-graph`). For published weights, always document the exact verbatim capture + `tela quantize` CLI commands and BEFORE/AFTER video+audio metrics in the model card.

> **On INT8, a `:branch` LoRA also drops the fused `quant_norm` and `swiglu_quant` kernels.** The telemetry then reports `quant_norm=OFF(branch_lora)` and `swiglu_quant=OFF(branch_lora)`, while `:fold` keeps both `ON`. This is INT8-specific: with a branch LoRA on the default INT4 layout (`g=256`, `r=32`, W4A4 and W4A8) both stay `ON`, and NVFP4 reports `quant_norm=ON` with `swiglu_quant=OFF(mode)` regardless of the LoRA. `OFF` here only means the fused norm+quant and SwiGLU+quant kernels are skipped — activations are still quantized in the separate `linear::quantize()` pass, and INT4/NVFP4 always quantize activations, so only `--quant dit=bf16` runs the MLP activations unquantized. `:branch` vs `:fold` on INT8 is therefore a three-way change (LoRA placement, fused RMSNorm quant, fused SwiGLU quant); to vary only the LoRA, compare `:fold` with `--lora none`.

---

## Persistent Server · `tela serve`

`tela serve` keeps DiT weights, codecs, and the Qwen3-VL `<Picture 1..N>` KV prefix cache warm across requests with `0 MiB` VRAM drift over 10 renders. It exposes an OpenAI-compatible `/v1/*` HTTP API alongside `/health` and `/free` (`POST /free` reclaims `12.69 GiB` on demand and restores in `473 ms`). All endpoints route through one internal render handler and serialize GPU execution cleanly.

| Method & Path | Mode | Purpose |
|---|---|---|
| `GET /health` | sync | Server status (`status: "ok"`, `version`, GPU, VRAM, render & video queue counts) |
| `POST /free` | sync | Unload/park VRAM on demand while keeping the process alive |
| `GET /livez` | sync | Liveness probe; always `200` with `{"status":"ok","alive":true}` |
| `GET /readyz` | sync | Readiness probe; `200` once models are loaded and not draining, otherwise `503` with `status` `loading`/`draining` and `Retry-After: 2` |
| `GET /metrics` | sync | Prometheus text metrics: `tela_ready`, `tela_jobs_queued`, `tela_jobs_active`, `tela_requests_total`, `tela_renders_total`, `tela_vram_free_bytes` |
| `GET /v1/models` | sync | List installed H3/Viggle `.safetensors` checkpoints in `$TELA_MODELS/diffusion_models/` |
| `GET /v1/models/{id}` | sync | Inspect a single installed checkpoint card |
| `GET /v1/refmods` | sync | List available `refmods/*.safetensors` bundles (`object: "list"`, `data[].id`); requires `Authorization: Bearer <api-key>` when `--api-key` is set, returns `405 Allow: GET` on other methods |
| `POST /v1/images/generations` | sync | OpenAI image generation (`prompt`, `size`, `model`, `n` `1..10`, `response_format` `b64_json`/`url`, `output_format` `png`/`jpeg`/`webp`, `output_compression` `0..100`, `seed`, `steps`, `cfg`, `quant`) |
| `POST /v1/images/edits` | sync | Multipart or JSON (`image`/`ref` data URI or file upload) reference-conditioned image edit (`n` `1..10`, `output_compression` `0..100`); accepts structured refs, top-level `inpaint_mask` and `mask_invert`/`mask_grow`/`mask_feather` (0–256) |
| `GET /v1/videos` | sync | Paginated list of video jobs (`limit` `1..100`, `after`, `order` `asc`/`desc`) |
| `POST /v1/videos` | async (`202`) | Enqueue video render job (JSON or multipart); accepts `input_reference`, structured `refs[]`, media upload options, and top-level `mask`/`inpaint_mask` + modifiers; returns `{"id":"vid_...","object":"video","status":"queued",...}` |
| `POST /v1/videos/{id}/remix` | async (`202`) | Remix a completed video job (`prompt` plus optional geometry/duration/model overrides); attaches the source MP4 and sets `remixed_from_video_id` |
| `GET /v1/videos/{id}` | sync | Poll async video job `status`, live `progress` (`0..100`), `prompt`, `elapsed_s`, and `error` (emits `openai-poll-after-ms: 1000` while active) |
| `GET /v1/videos/{id}/events` | SSE | Live Server-Sent Events progress stream (`event: progress`, `completed`, `failed`) |
| `GET /v1/videos/{id}/content` | sync | Stream completed `video/mp4` bytes (`400 video_failed` if failed, `409` with `x-should-retry: false` while still running) |
| `DELETE /v1/videos/{id}` | sync | Remove a completed, failed, or queued video job and delete its temporary MP4 |
| `POST /render` *(deprecated)* | sync | 1-release compatibility shim forwarding into the same handler (`Deprecation: true` header) |

```bash
tela serve \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --listen 127.0.0.1:8765

curl -s http://127.0.0.1:8765/health
curl -s http://127.0.0.1:8765/v1/models

# Synchronous image generation (b64_json)
curl -s -X POST http://127.0.0.1:8765/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Sunlit Milanese cafe portrait, 35mm f/1.8","size":"736x1024","seed":42,"response_format":"b64_json"}'

# Multipart image edit
curl -s -X POST http://127.0.0.1:8765/v1/images/edits \
  -F "image=@face.png" -F "prompt=Golden-hour studio portrait of <Picture 1>" -F "size=736x1024"

# Async multi-video Ref2VA via JSON "refs" (or repeatable multipart -F "video=@v1.mp4" -F "video=@v2.mp4")
JOB_ID=$(curl -s -X POST http://127.0.0.1:8765/v1/videos \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Combine <Picture 1>, <Video 1>, and <Video 2>","refs":["/abs/sheet.png:0.92mp","/abs/v1.mp4","/abs/v2.mp4:0.23mp"],"frames":73,"seed":1489}' | jq -r .id)
curl -s "http://127.0.0.1:8765/v1/videos/$JOB_ID"
curl -s "http://127.0.0.1:8765/v1/videos/$JOB_ID/content" -o out.mp4
curl -s -X DELETE "http://127.0.0.1:8765/v1/videos/$JOB_ID"

curl -s -X POST http://127.0.0.1:8765/free
```

`tela serve` accepts `--crf <0..51>` and `--pix-fmt <yuv420p|yuv444p>` as server-wide `.mp4` defaults (falling back to `$TELA_CRF` / `16` and `yuv420p`), overridable per request via JSON `"crf"` and `"pix_fmt"`. A thin zero-dependency ComfyUI custom node pack talking to `/v1/*` lives in [`comfyui/`](../comfyui/README.md). `--port <n>` is shorthand for `--listen 127.0.0.1:<n>` and rejects values outside `1..65535`.

### Server Flags

Render flags are accepted after `tela serve` as `--key value` pairs and forwarded to the engine unchanged; the flags below are server-only.

| Flag | Default | Description |
|---|---|---|
| `--port <n>` | `8765` | Shorthand for `--listen 127.0.0.1:<n>`; accepts `1..65535` only. |
| `--listen <host:port>` | `127.0.0.1:8765` | Bind address. An empty host (`:8765`) opens `0.0.0.0`, IPv6 needs brackets (`[::1]:8765`). Overrides `TELA_LISTEN`. |
| `--device <n>` | `0` | CUDA device index the server loads and renders on. |
| `--cors-origin <origin>` | unset (no CORS header) | Echoed as `Access-Control-Allow-Origin` on every response, so a browser front-end on another origin can call `/v1/*`. CR/LF is rejected. Overrides `TELA_CORS_ORIGIN`. |
| `--work-dir <dir>` | unset -> `tela_serve_<pid>_<rand>` in the OS temp dir, removed on shutdown | Holds uploaded refs, masks, and rendered `.mp4`. An explicit directory survives shutdown. Overrides `TELA_WORK_DIR`. |
| `--job-ttl-s <n>` | `3600` | Seconds a finished (`completed` / `failed`) video job and its artifact stay pollable before reaping; `0` disables expiry. |
| `--max-work-mb <n>` | `0` (unbounded) | Artifact budget for the work dir across all jobs; past the cap the oldest finished jobs are evicted. |
| `--max-body-mb <n>` | `256` | Largest accepted request body, multipart uploads included. Must be positive. |
| `--max-queue <n>` | `64` | Live video-job records (queued, running, finished-but-unreaped). A full queue evicts finished jobs first, then replies `503` with `Retry-After: 5`. Must be positive. |
| `--log-format <text\|json>` | `text` | Access-log encoding: one human line or one JSON object per request and per job transition. |
| `--allow-local-paths` | off | Lets clients pass server-side filesystem paths in `refs` / `image` instead of uploading bytes or data URIs. |
| `--allow-legacy-render` | off | Re-enables the deprecated `POST /render` shim; without it that route answers `404`. |
| `--api-key <key>`, `--api-key-file <path>` | unset | See *API Key Authentication* below; `TELA_API_KEY` is the environment fallback. |


### API Key Authentication (`--api-key` / `--api-key-file` / `TELA_API_KEY`)

By default `tela serve` binds `127.0.0.1:8765` with no authentication. Pass `--api-key <key>`, `--api-key-file <path>`, or set `TELA_API_KEY` (used when neither flag is passed) to gate every `/v1/*` route plus `/free` and `/render`:

```bash
# Inline key, key file (keeps secrets out of ps/history), or env fallback
tela serve --listen 0.0.0.0:8765 --api-key "s3cret"
tela serve --listen 0.0.0.0:8765 --api-key-file /etc/tela/api.key
TELA_API_KEY=s3cret tela serve --listen 0.0.0.0:8765

# Clients may send either header form (Bearer scheme is matched case-insensitively)
curl -s http://127.0.0.1:8765/v1/models -H "Authorization: Bearer s3cret"
curl -s http://127.0.0.1:8765/v1/models -H "x-api-key: s3cret"
```

- Refused requests return HTTP `401` with `WWW-Authenticate: Bearer` and `{"error":{"type":"authentication_error","code":"invalid_api_key",...}}`.
- Comparison runs in constant time and the key is never logged.
- `/health`, `/livez`, `/readyz`, and `/metrics` remain unauthenticated for health/readiness probes.
- `--api-key` and `--api-key-file` cannot be combined; an empty key, unreadable key file, or embedded CR/LF fails closed before binding. Binding a non-loopback `--listen` address without an API key logs a warning.

---

## Subcommands

- `tela render [flags]`: Run a single image, video, or `--shots @storyboard.json` render.
- `tela refmod --ref <path>[:<size>|:match|:max] ... -o <name|path> [flags]`: Pre-encode one or more image, video, or audio references into a reusable RefMod `.safetensors` latent module (bare names save to `$TELA_MODELS/refmods/`).
- `tela render --request <request.safetensors> -o <latent.safetensors> [flags]`: Sampling-only entry point. Reads a pre-packed request `.safetensors` (prompt and reference conditioning already encoded), skips the prompt/reference encode and the VAE decode, and writes the raw video latent to `-o` (`encode_s` and `decode_s` report `0.0`). Requires `-o`, does not need `--prompt`, and rejects `--shots` and `--from`. No CLI flag packs a request today: it is produced through `engine::request::write` (C API / tests), so this path is for tooling that stages encoding and sampling separately.
- `tela serve [--listen host:port | --port <1..65535>] [--api-key <key> | --api-key-file <path>] [flags]`: Persistent HTTP/JSON server keeping weights and Qwen KV prefix cache warm.
- `tela doctor [--json]`: Inspect GPU, `sm_arch`, 6 to 24 GB residency plan, model paths, cache, and `ffmpeg`.
- `tela quantize --in <int8.safetensors> [--format int4|nvfp4] [--act-scales <path>] [--hessians <dir>] [--hadamard none|16] [--av-lambda <float>] [--keep-int8-blocks <csv>] [--lora <spec>] -o <out.safetensors>`: Bake a self-contained INT4 or Blackwell NVFP4 checkpoint natively in C++ and CUDA. Without `--hessians`, INT4 runs Tikhonov-damped HSVD, 10-point clip search, and Diagonal Hadamard-256 GPTQ, while NVFP4 runs SmoothQuant, AWQ, coupled `T=2` rank-32 SVDQuant, and post-SVD weighted scale search. With `--hessians <dir>`, both formats run native Full-Hessian GPU FP64 Cholesky and Group-ActOrder GPTQ (with modality-balanced `--av-lambda` weighting and optional per-block ConvRot-256 INT8 retention via `--keep-int8-blocks`). Bundled `h3-act-scales.safetensors` and `h3-image-act-scales.safetensors` are selected automatically by checkpoint modality.

---

## Incompatible Flags Matrix (Upfront Fail-Fast Guards)

`tela` validates all incompatible combinations upfront before loading 20 GB of weights or running sampling. Limits fall into two distinct buckets:

### 1. Hard Model / Physics Limits

| Combination | Reason | Fix |
|---|---|---|
| `H3-Image` (`!has_audio` checkpoint) + `--frames > 1` | Image-only checkpoint has no temporal or audio heads | Use `--frames 1` (or omit `--frames`) and an image output extension |
| **Ideogram 4.6 dev** + `--cfg > 1.0`, `--prompt-neg`, non-`euler` `--sampler`, or `--quant dit` outside `int8`/`bf16` | Ideogram 4.6 dev is a CFG-free Euler image model (`int8`/`bf16` DiT only; pre-quantized INT8 rejects `dit=bf16`) | Use `--cfg 1.0`, omit `--prompt-neg`, use `--sampler euler` (default), and `--quant dit=int8\|bf16` |
| `--frames 1` (or `.png`/`.jpg`/`.webp`) + `--ref <video>`, `--first-frame`/`--last-frame`, or `--pins` | Guide videos and frame pins require a multi-frame video timeline | Use `--frames >= 5` and a `.mp4` output |
| `--audio forced` + silent input (0 guides or silent guide outside `--remake`) or `>= 2` standalone audio refs | Forced audio copies one clean target soundtrack verbatim; there is no single track to hold | Use `--audio generate` or `--audio none` (or pass one audio track) |
| `--facefix` + `--remake`, `--first-frame`/`--last-frame`, or `--pins` (or without `--canvas` + `--mask`) | FaceFix crops spatially around `--mask` on `--canvas`; full-frame remake guides and keyframes/pins conflict with cropped re-rendering | Pass `--canvas` and `--mask` without `--remake`, keyframes, or `--pins` (and `--mask` / `--denoise < 1.0` also require `--canvas`) |
| `--remake` + `> 1` guide video, `0` guides, `0` ref images/RefMods, or `--frames 1` | Viggle Remake expects `[1 guide, >= 1 sheet/RefMod]`, video output (`>= 5` frames), and an explicit `--checkpoint` | Pass one guide video and at least one `--ref` image or `--refmod` |
| `--dwd-adapter` + `--cfg > 1.0` | `pi-H3` DWD decodes distilled `cfg=1.0` final-step hidden states directly to pixels | Use `--cfg 1.0` with `--dwd-adapter`, or omit `--dwd-adapter` for CFG renders |
| Windowed render + `--dwd-adapter` | `pi-H3` DWD decodes single-pass latent grids directly to pixels without overlap blending | Render single-pass (omit `--window-frames`) or pass the adapter via `--lora` for Video VAE decode |
| Blended windowing (`--window-blend average` or `warmup`) + multistep samplers (`res_multistep`, `er_sde`, `dpmpp_2m`, `dpmpp_2m_sde`, `dpmpp_3m_sde`) | Cross-window overlap averaging invalidates per-window multistep solver history | Use `--window-blend pin` or switch to a 0-history sampler (`lcm`, `euler`, `piflow`, `res_2s`, `euler_ancestral`) |

### 2. Current `tela` Limits

| Combination | Current Behavior | Workaround |
|---|---|---|
| Windowed render + `--cfg > 1.0` | Rejected upfront | Use `--cfg 1.0` when windowing, or run single-pass |
| Windowed render + `--keyframe-until > 0` (with active keyframes/pins) | Rejected upfront | Use `--keyframe-until 0` when windowing, or run single-pass |
| Windowed render + guide video with `--ref-tokens codec`/`pcrg` or `--ref-mask` | Rejected upfront | Use `--ref-tokens full` (and omit `--ref-mask`) on windowed guide renders |
| Multi-video (`>= 2` `--ref <video>`) + `--ref-tokens pcrg` or `--ref-mask` | Rejected upfront | Use `--ref-tokens full` or `--ref-tokens codec` (with CodecOPSD `:ref` LoRA) |
| Colliding keyframe indices (`--first-frame` + `--pins 0`, `--last-frame` + `--pins <last>`, duplicate `--pins`) | Rejected upfront | Use disjoint frame indices across `--first-frame`, `--last-frame`, and `--pins` |
| `--controlnet` + windowed render, `--step-cache`, `--reuse`, `--ref-cache`, `--ref-tokens pcrg`, CodecOPSD `:ref` LoRA, `--canvas`/`--facefix` or `--capture-hessians` | Rejected upfront | Render single-pass with the caches off |

*Additional automatic guards:* `--guides <list.txt>` batch mode cannot combine with `--ref <video>`; `--ref-tokens codec` requires the CodecOPSD `:ref` LoRA; `:fold` LoRAs and DWD overlays require an INT8/BF16 base checkpoint (use `:branch` on pre-quantized INT4/NVFP4); and windowed renders automatically disable `--ref-cache` and `--step-cache` (`[tela:perf] event=windowed_cache_disable`).

---

## Plato Keys (`--plato-key` & `tools/calibrate_plato_key.py`)

`tela` natively supports [Plato's Keys](https://github.com/sfumato-ai/tela) linear manifold projections so you can swap the 25.6 GB `Qwen3-VL-32B` encoder for a much smaller `Qwen3-VL-2B` (`3.63 GB`), `Qwen3-VL-4B` (`8.10 GB`), or `Qwen3-VL-8B` (`15.04 GB`) encoder without touching DiT weights.

- **Dynamic Qwen3-VL auto-sizing:** `Config::load` derives `hidden`, `layers`, `q_heads`, `kv_heads`, `ffn`, and vision tower dimensions (`vision_blocks`, `vision_hidden`, `deepstack_blocks`) directly from the safetensors header (both single-file `.safetensors` and sharded Hugging Face checkpoint directories). If `cfg.hidden != 5120`, `tela` fails fast unless `--plato-key` is supplied and matches `(d_source == cfg.hidden, d_target == 5120)`.
- **Auto-detected key schemas (compatible with both `tela` and ComfyUI-PlatoKeys):**
  - **Standard / Ridge:** `weight` `[d_target, d_source]`, `mu_x` `[d_source]`, `mu_y` `[d_target]`, optional `weight_vision` / `mu_x_vision` / `mu_y_vision` for multimodal image/video tokens (`tag == 0`).
  - **H3 / Procrustes:** `R` `[d_source, d_target]`, `donor_mean`, `target_mean`, optional scalar `scale`, optional `vision_R` / `vision_donor_mean` / `vision_target_mean` / `vision_scale`.
  - **Optional anchors & metadata:** `token0_sink` `[d_target]` (replaces row 0's outlier attention sink verbatim) and `plato.contrast` / `contrast` float metadata.
- **Model resolution & L2 disk cache:** Bare `--plato-key` filenames resolve inside `$TELA_MODELS/plato_keys/` (and `$COMFYUI_MODELS/plato_keys/`), while explicit paths load directly. Both the encoder and Plato Key file stamps are hashed into the on-disk prompt `BlobStore` cache.

```bash
# 1. CLI render with Qwen3-VL-2B + Plato Key (works down to --vram-budget 3gb)
tela render \
  --text-encoder /path/to/Qwen3-VL-2B-Instruct \
  --plato-key qwen3vl_2b_to_h3_32b_ridge.safetensors \
  --vram-budget 3gb \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt @prompt.txt -o swap_2b_3gb.mp4

# 2. Persistent server (`tela serve`) using a small encoder + Plato Key
tela serve \
  --text-encoder /path/to/Qwen3-VL-4B-Instruct \
  --plato-key qwen3vl_4b_to_h3_32b_ridge.safetensors \
  --listen 127.0.0.1:8765

# 3a. Calibrate a Plato Key directly from a Hugging Face model pair (closed-form FP64 Ridge)
python3 tools/calibrate_plato_key.py \
  --source Qwen/Qwen3-VL-4B-Instruct \
  --target Qwen/Qwen3-VL-32B-Instruct \
  --prompts-file prompts.txt \
  --capture-token0-sink \
  --save-dtype fp16 \
  -o ~/.tela/models/plato_keys/qwen3vl_4b_to_h3_32b.safetensors

# 3b. Calibrate a dual-modality (text + vision + token0_sink) key from pre-extracted embeddings
python3 tools/calibrate_plato_key.py \
  --train-x train_text_src.safetensors --train-y train_text_tgt.safetensors \
  --val-x val_text_src.safetensors --val-y val_text_tgt.safetensors \
  --vision-x train_vis_src.safetensors --vision-y train_vis_tgt.safetensors \
  --vision-val-x val_vis_src.safetensors --vision-val-y val_vis_tgt.safetensors \
  --token0-sink token0_sink_tgt.safetensors \
  --save-dtype fp16 \
  -o ~/.tela/models/plato_keys/qwen3vl_4b_to_h3_32b_dual.safetensors
```

---

## Core Flags

| Flag | Default | Values & Purpose |
|---|---|---|
| `--models <dir>` | `$TELA_MODELS` → `$COMFYUI_MODELS` / `~/ComfyUI/models` | Strict single-root model directory override (disables ComfyUI fallback); expects `diffusion_models/`, `text_encoders/`, `vae/`, `loras/`, `refmods/`, `plato_keys/` |
| `--preset <name\|path>` | `default` | Named preset in `presets/` (e.g. `anyflow2-ref2va`, `anyflow2-t2va`, `viggle-remake`, `ideogram4.6`) or path to a `key=value` preset file; omitting both `--checkpoint` and `--preset` auto-loads `presets/default.txt` (default checkpoint, 6-step Pika LoRA, knots, `spark=on`) and logs it at startup |
| `--checkpoint <file>` | preset default | DiT `.safetensors` checkpoint (`MiniMax-H3` INT4/NVFP4/INT8, `Viggle Remake`, or `Ideogram 4.6 dev` INT8/BF16 — auto-probed by tensor layout) |
| `--text-encoder <path>` | auto in `text_encoders/` (H3: `nvfp4_awq` → `nvfp4` on Blackwell, then `int4` → `int8_convrot` → `bf16`; Ideogram 4.6: `qwen3vl_8b_int8_convrot` or `bf16` with `text=bf16`) | Qwen3-VL text encoder override (`.safetensors` file or sharded Hugging Face directory); auto-sizes `2B / 4B / 8B / 32B` dimensions from the checkpoint header (on H3, `hidden != 5120` requires `--plato-key`; Ideogram 4.6 taps 13 layers of `Qwen3-VL-8B` directly) |
| `--tokenizer <dir>` | auto (bundled `qwen2-tokenizer`) | Explicit Qwen2 tokenizer directory (`tokenizer.json` or `vocab.json` + `merges.txt`); auto-discovered from `tela`'s bundled `assets/qwen2-tokenizer` or alongside `--text-encoder` |
| `--plato-key <path>` | off | Linear Plato Key `.safetensors` projecting a smaller Qwen3-VL encoder (`2B/4B/8B`) into H3's `5120`-d space; bare filenames resolve in `plato_keys/` across active model roots; supports standard (`weight`/`mu_x`/`mu_y` + `weight_vision`) and H3/Procrustes (`R`/`donor_mean`/`target_mean`/`scale` + `vision_R`) schemas, optional `token0_sink`, and `plato.contrast` metadata |
| `--ref <path[:size|:match|:max][:w<spec>][:prompt]>` | none, repeatable | Reference image `<Picture 1..N>` (`:WxH`, `:Xmp`, `:match`, or `:max`), reference video `<Video 1..K>` (`:Xmp`, up to 16 videos in one Ref2VA render; each keeps its own aspect ratio and soundtrack `<Audio j>`), or standalone audio `<Audio 1..N>` (up to 16 discrete voice tracks; `N >= 2` auto-switches to `--audio generate` and rejects `--audio forced`; works with `--window-blend warmup:4:5`); optional `:w0`, `:w0-2`, or `:w0,2` scopes an image or video ref to specific 0-based context windows (default: all windows). Image refs never upscale: with no size suffix (or an explicit `:match`) each is scaled to the generation's pixel area (ComfyUI's `ref_image_size="match"`), `:Xmp`/`:WxH` sets an explicit area, and `:max` caps the short edge at 2048 pixels while leaving smaller refs untouched (ComfyUI's `ref_image_size="max"`). `:match` and `:max` apply to image refs only. Append `:prompt` (order-independent with size/window modifiers, on models with `supports_prompt_refs` such as MiniMax-H3) to send an image or video ref only to the prompt encoder while skipping its VAE encode and DiT reference rows; standalone audio, `tela refmod`, `--remake`, and pinned `--pins` slots reject `:prompt` |
| `--refmod <name\|path>[:strength[:copies]]` | none, repeatable | Pre-encoded RefMod `.safetensors` module (`strength` in `[0, 1]`, `copies` in `1..10`); bare names resolve inside `$TELA_MODELS/refmods/`; pass `none`/`off` to clear |
| `--dial <name\|path>[:strength[:hold]]` | none, repeatable | Training-free steering vector (models with `supports_dials`; bare names resolve in `$TELA_MODELS/dials/` then `$TELA_MODELS/loras/dials/`); `strength` defaults to `1`, `:hold` orthogonalizes other dials against it, `--dial none` clears; JSON accepts `"dial"` or `"dials"` array |
| `--shots <@storyboard.json>` | off | Render a multi-shot JSON storyboard on one warm engine instance and concatenate the shots into `-o` |
| `--controlnet <file>[:strength[:start[:end]]]` | off | ControlNet checkpoint (bare names resolve in `model_patches/`, defaults `1.0:0.0:1.0`, `off`/`none` clears); needs `--control` |
| `--control <image\|video>` | off | Control image or video (depth, pose, Canny) for `--controlnet` |
| `--canvas <path\|off>` | off | Base image or video canvas for localized inpainting or partial re-denoising |
| `--mask <path>[:invert\|:grow=<px>\|:feather=<px>]` | off | Inpainting mask PNG or MP4 — reads RGB luminance (`0.299 R + 0.587 G + 0.114 B`, ignores alpha; white = edit, black = keep, gray = soft feather + auto Differential Diffusion); optional `:invert` (`:inv`), `:grow=<px>`, `:feather=<px>`; requires `--canvas` |
| `--denoise <0..1>` | `1.0` | Denoising strength (`0 < d <= 1`); values `< 1.0` require `--canvas` |
| `--diff-diffusion <auto\|on\|off>` | `auto` | Differential Diffusion per-token schedule for soft/feathered masks (`auto` activates when mask has intermediate grayscale values) |
| `--facefix [on\|off]` | `off` | Crop tightly around the `--mask` bounding box, render at high detail, and blend seamlessly back into `--canvas`; requires `--canvas` and `--mask` |
| `--dub <video\|off>` | off | Dub a video with generated audio: locks 100% of the source video latents (`mask_video = 0`), defaults to `--audio generate`, skips the DiT video final head and Video VAE decode, decodes only BigVGAN audio, and losslessly remuxes (`-c:v copy`) the source video bitstream with the new audio (audio-only extensions like `.wav`/`.flac`/`.mp3` write the generated audio directly; pass `off`/`none` to clear) |
| `--guidance <spec>` | `linear` | Comma-separated composable CFG stages (`off`/`linear`, `zero-star[:zero-init]`, `apg[:eta[:norm_thresh[:momentum]]]`, `tcfg`, `norm=<strength>[:pre\|:post]`, e.g. `zero-star,tcfg,norm=1.0`); requires `--cfg > 1.0`. Video and audio streams are reduced independently |
| `--slg <spec>` | `off` | Skip-Layer Guidance DiT block indices/ranges (`0..49`, e.g. `7,8,9` or `7..9`) with optional modifiers `:scale=<f>` (default `3.0`), `:range=<a..b>` (default `0.01..0.15`), and `:rescale=<0..1>` (default `0.0`); `off` disables |
| `--spectral [off\|on[:<delta>[:<min_scale>]]\|fixed:<schedule>]` | `off` | Spectral Tracing coarse-to-fine latent resolution schedule for latent sides up to 512. Bare `--spectral` is equivalent to `--spectral on`. `on` picks each stage size online from a spectral power law, where `delta` is the noise-floor threshold between 0 and 1, default `0.01`, and `min_scale` is `0` for auto or a fraction up to `1`. `fixed:<schedule>` follows explicit `HxW@step` stages like `fixed:30x52@0,46x80@2` or `scale@step` stages like `fixed:0.65@0,1.0@2`. Supported samplers are `lcm`, `euler`, `piflow`, `res_multistep`, and `dpmpp_2m`. Also accepted over HTTP JSON in `tela serve` as `"spectral": true`, `false`, `"on"`, or `"fixed:..."` and advertised in `GET /v1/models` under `capabilities.spectral`. Cannot be combined with `--window-frames`, `--remake`, `--dub`, `--extend`, `--guidance` stages, `--slg`, `--diff-diffusion on`, `--canvas`, `--mask`, `--facefix`, `--controlnet`, `--latent-upscaler`, `--keyframe-until > 0`, `--denoise < 1`, `--stop-after-step`, or `--resume-step`. |
| `--first-frame <path>` | off | Opening keyframe image (`frame_index = 0`), center-cropped to canvas aspect; requires video (`--frames >= 5`); combines with `--ref` images/videos, `--remake`, and non-colliding `--pins` |
| `--last-frame <path>` | off | Closing keyframe image (`frame_index = frames - 1`), center-cropped to canvas aspect; pass same file as `--first-frame` for a seamless loop; combines with `--ref` images/videos, `--remake`, and non-colliding `--pins` |
| `--remake <on\|off>` | `off` (`on` in `--preset viggle-remake`) | Enable [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake) pipeline (text-only 2 fps Qwen3-VL conditioning, 1:1 cover-cropped guide unless `:Xmp` is specified on `--ref`, `[guide, sheets]` ref order, held clean target audio); requires explicit `--checkpoint` |
| `--pins <csv>` | empty | Pin each `--ref` image as a keyframe at the given output frame indices (e.g. `0` or `12,184`); one entry per `--ref` image, where `none` (also `off`, `-`, `x`) leaves that image a plain character sheet (e.g. `--pins none,0` pins only the second); combines with `--first-frame`/`--last-frame` when frame indices do not collide |
| `--keyframe-until <float>` | `0.0` (`0.9` in `--preset viggle-remake`) | Drop pinned keyframes on steps where `sigma < keyframe-until` (`0.0` keeps keyframes for all steps; `0.9` keeps steps 0..3 and releases steps 4..5) |
| `--extend <spec>` | — | Repeatable video + audio continuation anchor: `<path>[:<frames>][:at=<idx>][:no-audio][:soft]` (default locks the clip's video + audio at frame `0` on `5+17k` / `39+51k` boundaries; `:at=<idx>` sets frame offset, negative counts from end; `:no-audio` skips clip audio; `:soft` uses soft conditioning for arbitrary frame counts or `--latent-upscaler`; `off`/`none` clears; an omitted `--size`/`--megapixels` inherits the clip's geometry) |
| `--prompt <text\|@file>` | required | Positive prompt string or `@path/to/prompt.txt` |
| `--prompt-neg <text\|@file>` | empty | Negative prompt, used when `--cfg > 1.0` |
| `-o <path>` | auto in `$TELA_OUTPUT_DIR` | Output `.mp4`, `.png`, `.jpg`, `.webp`, or directory |
| `--name <template>` | `$TELA_OUTPUT_NAME` | Filename template when `-o` is omitted or a directory (supports `%date:...%`, `%time:...%`, `%counter%`, `%prompt%`, `%guide%`, `%ref%`, `%seed%`, `%model%`, `%quant%`, `%w%`, `%h%`, `%frames%`, and `/` subfolders) |
| `--metadata <mode>` | `embed` | Render metadata export for `tela render`: `embed` (default: writes PNG `tEXt` chunk `tela`, MP4/image ffmpeg `comment` tag, or `.safetensors` header `tela` key with replayable `RenderSpec` JSON + `tela_version`), `sidecar` (atomically writes `<out>.json` beside the output), or `none` (clean output with no metadata for social uploads) |
| `--from <path>` | off | Load a saved `RenderSpec` from an embedded `.png`, `.mp4`/`.mov`/`.mkv`/`.jpg`/`.webp`, `.safetensors`, or `.json` sidecar to recreate 1:1; any explicit CLI flags override the loaded fields (never overwrites the source file unless `-o` is given) |
| `--crf <0..51>` | `16` (or `$TELA_CRF`) | H.264 `libx264` CRF quality for `.mp4` output; `0` = lossless |
| `--pix-fmt <fmt>` | `yuv420p` | H.264 pixel format for `.mp4` output: `yuv420p` or `yuv444p` |
| `--size <WxH\|Xmp>` | `0.92mp`, or `16mp` for `MiniMax-H3-Image` | Output resolution such as `1280x704`, `1728x2368`, `2432x3328`, `0.92mp`, `16mp` |
| `--width <px>`, `--height <px>` | from `--size` | Explicit width and height in pixels, multiples of 32 |
| `--frames <N>` | auto: `1` for image ext, guide length for guided video, `73` otherwise | Frame count: `1` for stills, `17k+5` such as `73`, `124`, `209`, `243` for video; any other value is rounded **up** to the next `17k+5` (`round_up_frames()` in `native/src/models/h3/geometry.cpp`, so `--frames 20` renders 22 frames) |
| `--seed <N>` | `0` | Deterministic RNG seed; `-1` picks a cryptographic random seed |
| `--sampler <name>` | `lcm` | 10 Flow-Matching samplers: 0-history `lcm`, `euler`, `piflow`, `res_2s` (2-stage RK, 2 NFEs/step), `euler_ancestral` (all windowing modes); multistep `res_multistep`, `dpmpp_2m`, `dpmpp_2m_sde` (1-step history) and `er_sde`, `dpmpp_3m_sde` (2-step history; single-pass and `--window-blend pin` only) |
| `--steps <N>` | schedule length | Step count for any sampler (e.g. `25` for base models, `4` for `pi-H3`, `8` for FastH3 Omni); automatically generates the shifted sigma schedule from `--shift` (preferred over hand-copied `--knots` for standard runs) |
| `--knots <csv>` | Pika 6-step ladder | Comma-separated sigma schedule ending in `0.0`; overrides `--shift` for the **video** schedule while `--shift` still controls the `video -> audio` sigma mapping (use for custom distilled ladders like LightX2V 8-step, Viggle Remake, or legacy `pi-H3 1.0`) |
| `--cfg <float>` | `1.0` | Classifier-free guidance scale; `>1.0` enables `--prompt-neg` |
| `--shift <V/A>` | `12/3` | Dual-clock video/audio flow shift; `12/3` for default and `pi-H3`, `6/3` for LightX2V 8-step FL2VA |
| `--dwd-adapter <path>` | off | Full LakonLab [`pi-H3 1.5`](https://huggingface.co/Lakonik/pi-H3) `.safetensors`; loads all 544 tensors and bypasses the 2.4B Video VAE |
| `--image-vae <mode\|path>` | `auto` | 2D FP16 `MiniMaxH3ImageVAE` for `--frames 1` stills only; `auto` prefers `ostris_h3_image_vae_fp16` and falls back to `minimax_h3_image_vae_fp16`; `off` forces 3D Video VAE |
| `--vae <path>` | auto (`flux2-vae.safetensors` for Ideogram 4.6) | Explicit VAE `.safetensors` path or bare filename in `vae/` for model families using `--vae` (e.g. Ideogram 4.6 dev Flux.2 32-ch VAE) |
| `--snapback [on\|off]` | **`on`** (Ideogram 4.6) | Ideogram 4.6 dev pixel-exact background preservation when editing a `--ref` image (`out.size == ref[0].size`, automatic when `--size` is omitted; applies `change_thr=15`, `blur_sigma=8`, `feather=60`, CIE Lab shade match). Pass `--snapback off` for global restyles or multi-ref compositions. Oversized `--ref` inputs (`>4096×4096` / `>16.7 MP`) automatically downscale and snap to multiples of 32 before encoding (`max_reference_tokens=20480`). |
| `--quant <part>=<type>` | `dit=int8` (`w4a8` for INT4 ckpts, `nvfp4` for NVFP4 ckpts), `vae-video-dec=int8`, `vae-video-enc=int8`, `text=auto` | Repeatable: `dit=bf16\|int8\|w4a4\|w4a8\|nvfp4\|nvfp4a8\|asym_w4a8[:int8\|chunk\|fused]\|cb4\|cb4-chunk\|cb4-int8`, `attn=fp4\|fp8\|int8`, `attn-dense=f16\|fp4\|fp8\|int8`, `attn-sparse=fp4\|fp8\|int8`, `vae-video-enc=int8\|fp16`, `vae-video-dec=int8\|int8:bf16\|int4\|fp16`, `text=auto\|int8\|int4\|w4a8\|w4a16\|nvfp4\|nvfp4a8\|bf16` (`text=auto` prefers `nvfp4_awq` as `nvfp4a8` on Blackwell, then `qwen3vl_32b_minimax_h3_int4` as `w4a8`, then INT8; `text=int4` and `text=w4a8` both load prebuilt W4A8 `qwen3vl_32b_minimax_h3_int4.safetensors` with zero CPU repacking and fail fast if missing; `text=w4a16` explicitly opts into legacy on-the-fly CPU W4A16 repacking of the INT8 checkpoint cached in `$TELA_CACHE/text-w4a16/`; `nvfp4`, `nvfp4a8`, and `attn*=fp4` require `sm_120`/`sm_121`; `w4a4` and `vae-video-dec=int4` require `sm_86`/`sm_89`). DaSiWa `asym_w4a8_int8` checkpoints are detected from their metadata. `dit=int8`, `dit=asym_w4a8`, and `dit=asym_w4a8:int8` (also `dit=cb4-int8`) expand the 4-bit codes to grouped INT8 at load and do not run ConvRot-256 again. `dit=asym_w4a8:chunk` and `dit=cb4-chunk` keep the packed codes and decode them into the existing INT8 GEMM. `dit=asym_w4a8:fused` and `dit=cb4` keep the packed codes and decode them inside the plain GEMM. `TELA_ASYM_W4A8=int8\|chunk\|fused` applies only when no `--quant dit=` flag is set. |
| `--act-scales <path>` | auto: bundled `h3-act-scales.safetensors` / `h3-image-act-scales.safetensors` | Per-channel activation RMS scales `.safetensors` for `tela quantize` (INT4 and NVFP4) and on-the-fly auto-calibration |
| `--hessians <dir>` | off | Empirical Hessian directory (`block_00.bin`..`block_49.bin` + `manifest.json`, or `video/` + optional `audio/`) for native Full-Hessian GPTQ in `tela quantize` |
| `--capture-hessians <dir>` | off | Stream empirical `[K × K]` DiT Hessians (multi-run accumulative) to `<dir>` during `tela render` with stratified `128v + 128a` reservoir sampling, 2-slot GPU Gram coalescing (`< 1 GiB` extra VRAM), and auto-emitted blended `h3-act-scales.safetensors` |
| `--av-lambda <float>` | `0.25` (INT4) / `0.35` (NVFP4) | Modality-balanced audio/video Hessian and SmoothQuant weighting in `tela quantize` to prevent audio collapse on ~80:1 video:audio token streams (`>= 0`; local-only, rejected over HTTP) |
| `--keep-int8-blocks <csv>` | off | Comma-separated block indices/ranges (e.g. `0,1,48,49` or `1,31-37`) exported in native ConvRot-256 INT8 inside an INT4/NVFP4 checkpoint with CUDA Graph weight-hash safety (local-only, rejected over HTTP) |
| `--cuda-graph <mode>` | `off` | Opt-in static-shape DiT CUDA Graph capture: `off`, `on`, or `auto` (`<= 16,384` tokens); bit-exact with eager mode |
| `--lora <spec>` | preset default | Repeatable `file[:strength[:fold\|branch\|ref]]`; supports Diffusers `.lora_A/.lora_B`, Civitai Kohya `lora_unet_*.lora_down/.lora_up`, and `pi-H3` adapters in Video VAE mode (auto-folds DiT overrides without DWD); when neither `--checkpoint` nor `--preset` is passed, CLI `--lora` stacks onto `default.txt`'s Pika LoRA (or overrides it if pointing to the same file) unless `--lora none` is passed first; duplicate `--lora` entries resolving to the same file on disk are automatically deduplicated (last wins) with a warning — raise `:<strength>` (e.g. `--lora <file>:2.0`) instead of passing the same file twice |
| `--audio <mode\|path[:<start>-<end>]>` | `forced` with single guide or single audio, else `generate` | `forced`, `generate`, `none`, or path to an external audio file; multiple audio refs default to `generate` and reject `forced`. Append `:<start>-<end>` with explicit `s` or `ms` units (e.g. `--audio voice.wav:0.4s-2.8s`, `--audio voice.wav:400ms-2800ms`, or `--audio forced:0.4s-2.8s` with a guide or `--canvas <video>`) to lock only `[start, end)` sample-exact from the input track (auto-resampled to 32 kHz stereo when needed) while regenerating ambience/SFX outside the window (single-pass and windowed modes; fails fast with `generate`/`none`, `--frames 1`, or `start` past duration; pass `audio=forced` to clear a previous window in `tela serve` / `h3_set`) |
| `--spark <on\|off>` | `on` via the default preset when neither `--preset` nor `--checkpoint` is given, else `off`; `min_rows = 12288` | Toggle Spark-H3 block-sparse attention. Warmup steps run dense. Tune with `--spark-topk`, `--spark-warmup`, `--spark-min-rows`, `--spark-tau`. |
| `--spark-min-rows <N>` | `12288` | Layouts with fewer than `N` total rows run dense. Setting `0` removes only this threshold. Spark still needs at least 17 sparse tiles (1,088 sparse rows) and at most 65,535 tiles (4,194,240 total rows). If a custom build reports `reblock: device opt-in shared memory below kernel requirement`, retry with `--spark off`. The limit is shared memory per GPU block, independent of free VRAM. |
| `--spark-reblock-reuse <on\|off>` | `on` | Reuse the previous sparse step's block ordering instead of recomputing it; `off` forces a fresh ordering every sparse step (an A/B switch for few-step distilled runs where the Q/K distribution shifts quickly between steps). On a `--steps 4` schedule keep it `off` whenever `--window-frames` is set: with `on`, a reordered sparse step inside a blended window can drop the subject entirely from the later windows (measured on 8 windows, `209` + `39`), while `off` stayed continuous at about `+1%` DiT time |
| `--ref-tokens <spec>` | `full` | Optional reference-token pruning (reference tokens = the latent tokens of the `--ref` pictures and videos): `full` keeps all of them; `codec[:drop]` is [CodecOPSD](https://arxiv.org/abs/2611.31184), which drops redundant reference tokens chosen by an H.264 codec (motion vectors and residuals; by default at least 70% of each reference video's tokens, `drop=0.70`) and requires the CodecOPSD `:ref` LoRA ([HikariDawn/CodecOPSD-H3-Ref2VA](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA)); `pcrg[:drop[:sigma]]` is training-free |
| `--ref-mask <path>` | off | Optional foreground keep-mask video or image for reference pruning |
| `--ref-vlm-drop <on\|off>` | `on` | Toggle VLM-side reference token pruning when `--ref-tokens codec` is active |
| `--ref-cache <mode>` | `off` | [DnA](https://arxiv.org/abs/2612.06310) source-KV caching ([project page](https://cornell-vailab.github.io/DnA/)): `off`, `auto` (enables at `>= 35%` reusable ref tokens), `dna` (`{0}` for `<= 8` steps, `{0, steps/2}` for `> 8` steps), or `dna:<steps>` such as `dna:0,3`; stacks with Spark-H3 |
| `--step-cache <mode>` | `off` | Opt-in step caching: `off`, `reuse`, `tea`, or `taylor`; use `--step-cache-thresh 0.30` for 25-step Euler |
| `--vram-budget <tier>` | `auto` | Hard VRAM cap: `auto`, or `<amount>mb`/`<amount>mib` (MiB) or `<amount>gb`/`<amount>gib` (GiB) such as `6gb`, `8gb`, `12gb`, `16gb`, `7230mb`, up to `1024 GiB` |
| `--ram-budget <auto\|<GiB>gb\|<MiB>mb>` | `$TELA_RAM_BUDGET`, else physical RAM | Host-RAM ceiling the residency planner plans against: `tela` clamps the reported total and available memory to this value (minus the process's own private RSS), so a plan that no longer fits drops from `host_pinned`/`host_pageable` to the `disk` tier and streams blocks through `--spill-dir` instead of keeping them resident. `auto` or unset = measure the machine. Same units as `--vram-budget` (`16gb`, `7230mb`, `7.5gb`). `tela doctor` prints the resolved value |
| `--spill-dir <dir>` | `$TELA_SPILL_DIR` → `$TELA_CACHE/spill` | Spill directory for the `disk` tier (host RAM too small for the resident plan, or `--ram-budget` set below it). Must be writable and sized for the streamed blocks; point it at NVMe so streaming does not fight a busy HDD. `tela doctor --json` reports `spill.dir`, `spill.writable`, `spill.free_bytes`. Rejected over HTTP in `tela serve` (`host_path` policy), like every other host path flag |
| `--gpu-limit <10..100[%]\|off\|auto>` | `100` (or `$TELA_GPU_LIMIT`) | Closed-loop GPU duty-cycle pacing for quieter or thermally constrained workstations |
| `--swiglu-quant <on\|off>` | `on` | Fused SwiGLU + activation-quantize kernel in the quantized DiT MLP. `off` writes the SwiGLU activation in BF16 and quantizes it in a separate pass, for fine skin and grain texture; `[tela:perf]` reports `swiglu_quant=OFF(user)`. This changes INT8 numerics; without LoRA branches the INT4/W4A8 fused kernels are already bit-exact with the split path, so `off` there can only cost speed. |
| `--refiner-residency <auto\|host>` | `auto` | H3 only. `host` keeps the text refiner and conditioning projection in about 1.5 GiB of system RAM. This can free enough VRAM for a single attention head group with `:branch` LoRAs. For an A/B test, set the same `--qkv-chunk` on both runs (e.g. `1024`). Automatic chunk selection can change with available VRAM and affect output. |
| `--qkv-chunk <mode>` | `auto` | `auto` starts with 4096 rows above 32,768 tokens and disabled chunking on shorter clips. The H3 VRAM planner can also choose 2048 or 1024 rows. Check `vram_plan` in the render log for the selected value. Set `off` or an explicit multiple of 64 to override it. |
| `--window-frames <N>` | `0` | Temporal context window length such as `141`; snapped to a `5k + 2` latent span by `snap_window_tokens()`, so a request that covers the whole clip still renders single-pass (and says so on stderr); `0` runs single-pass whenever VRAM allows |
| `--window-overlap <N>` | `0` | Context window overlap in frames such as `39`; converted to latent ticks and clamped to `[5, win_t - 5]` (`win_t` = the snapped window); `0` derives the stride automatically |
| `--window-blend <mode>` | `auto` | Overlap blend mode: `auto` (picks `pin` for T2V/I2V and `average` for guided V2V), `warmup[:steps[:carry]]` (e.g. `warmup:4:5` sequential warm-up + joint MultiDiffusion polish), `pin[:carry]`, or `average` |
| `--window-rope <mode>` | `local` | Window RoPE mode: `local` or `global` |
| `--preview <mode\|path>[:fps=<N>]` | `auto` | Live CLI HUD & neural H3 preview: `auto` (HUD on TTY; uses `taeh3_decoder_int8.safetensors` or stock `taeh3.safetensors` from `vae_approx/` or `vae/`, auto-downloads the compact 9.9 MB MIT `taeh3_decoder_int8.safetensors` once when online unless `--offline`/`TELA_OFFLINE=1`/`--dub`/`tela serve`, and falls back silently to fast linear preview if unavailable), `on` (force HUD on even non-TTY; same auto-discovery/download + linear fallback), `vae` (force HUD on and require TAEH3, auto-downloading if online or failing cleanly if unavailable), `linear` (force HUD on using fast linear projection only, never downloads), `off`/`0`/`false`/`none` (disable preview completely), or an explicit `<path>` (filename, local path, or `https://huggingface.co/...` / `hf://...` URL; accepts both `I8 + *_scale` and `F16`/`BF16`/`F32` checkpoints). Append `:fps=<N>` in `(0, 24]` or `:fps=full` on `auto`, `on`, `vae`, or `<path>` (e.g. `auto:fps=12`, `vae:fps=6`, `taeh3.safetensors:fps=12`; rejected on `off`/`linear`) |
| `--preview-scale <factor>` | `1` | Scale the live still or animated preview to fit the terminal. Also scales the final Kitty image’s 256-pixel longest-edge limit. For example, `--preview-scale 2` allows up to 512 pixels. Accepts `0.5` through `4`. |
| `--device <idx>` | `0` | CUDA GPU index |

Spectral Tracing example for a 28-step Euler H3 still starting at `0.65` latent scale and growing to full size:

```bash
tela render --sampler euler --steps 28 --size 1536x2048 --frames 1 --spectral on \
  --prompt "a portrait in soft window light" -o out.png
```

---

## Environment Variables

Explicit CLI flags override environment variables.

### Core Runtime & CLI

| Variable | Default | Description |
|---|---|---|
| `TELA_MODELS` | `~/.tela/models` | Primary model root and default write target (`refmods/`). Bare filenames search here first. Overridden by `--models`. |
| `COMFYUI_MODELS` | `~/ComfyUI/models` (plus `%USERPROFILE%\Documents\ComfyUI\models` on Windows) | Optional read-only fallback root for ComfyUI weights. Accepts a `models/` folder, a ComfyUI root, or a Windows Portable root; set `off` or `none` to disable. Ignored when `--models` is passed. |
| `TELA_CACHE` | `~/.cache/tela`, fallback `<tmp>/tela` | Cache root for auto-calibrated DiT weights in `w4a4/` and `nvfp4/`, and packed W4A16 text encoder weights in `text-w4a16/`. |
| `TELA_OUTPUT_DIR` | `~/tela-output` | Output folder used when `-o` is omitted on `tela render`. |
| `TELA_OUTPUT_NAME` | `%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%` | Default ComfyUI-style filename template when `-o` is omitted or a directory. Overridden by `--name`. |
| `TELA_OVERWRITE` | `0` | Set `1` to overwrite explicit `-o <file>` targets instead of auto-bumping (`file_00001.ext`). |
| `TELA_CRF` | `16` | Default H.264 `libx264` CRF (`0..51`, `0` = lossless) for `.mp4` encoding. Overridden by `--crf`. |
| `TELA_FFMPEG` | unset | Path to the `ffmpeg` binary used by `render`, `serve`, and `doctor`. Skips `PATH` / binary-dir / POSIX `~/.local/bin` lookup and fails immediately if not executable. |
| `TELA_FFPROBE` | unset | Path to the `ffprobe` binary used to probe clips and refs. Same lookup and validation rules as `TELA_FFMPEG`. |
| `TELA_VRAM_BUDGET` | `auto` | VRAM ceiling for DiT, text encoder, and VAEs such as `6gb`, `8gb`, `12gb`, `16gb`, `7230mb`. Overridden by `--vram-budget`. |
| `TELA_GPU_LIMIT` | `100` | Default closed-loop GPU duty limit (`10..100`, `off`, or `auto`). Overridden by `--gpu-limit`. |
| `TELA_PRELOAD_CODECS` | `off` | Set `1`, `true`, or `on` to keep Qwen3-VL and VAEs resident in host RAM when host RAM exceeds 40 GB with `--quant text=int4` (36 GB with `text=int8`) and VRAM budget exceeds 12 GB. Overridden by `--preload-codecs`. |
| `TELA_PREVIEW_PROTO` | `auto` | Force terminal preview protocol: `auto`, `kitty`, or `ansi`. |
| `TELA_API_KEY` | unset | Optional API key required on `tela serve` `/v1/*`, `/free`, and `/render` routes when neither `--api-key` nor `--api-key-file` is passed. |
| `TELA_LISTEN` | unset -> `127.0.0.1:8765` | Default `tela serve` bind address as `host:port` (empty host opens `0.0.0.0`, IPv6 in brackets). Overridden by `--listen` / `--port`. |
| `TELA_WORK_DIR` | unset -> temp `tela_serve_<pid>_<rand>`, deleted on shutdown | Serve work dir for uploaded refs, masks, and outputs; a set directory survives shutdown. Overridden by `--work-dir`. |
| `TELA_CORS_ORIGIN` | unset | Value echoed in `Access-Control-Allow-Origin` on `tela serve` responses; CR/LF rejected. Overridden by `--cors-origin`. |
| `NO_COLOR` | unset | Any non-empty value disables ANSI color and Kitty Graphics, falling back to 7-bit monochrome ASCII. |
| `TERM`, `TERM_PROGRAM`, `KITTY_WINDOW_ID`, `TMUX`, `STY` | OS terminal | Terminal capability probes used by `--preview auto` and Kitty Graphics detection. |
| `TMPDIR` | OS temp dir | Temp directory for transient CodecOPSD MP4 motion-vector extraction. |

### Runtime Safety & Testing Overrides

| Variable | Default | Description |
|---|---|---|
| `H3_HOST_RAM_MB` | physical RAM | Override reported host RAM in MiB to test low-RAM streaming paths on larger machines. |
| `TELA_RAM_BUDGET` | physical RAM | Same as `--ram-budget`: host-RAM ceiling for residency planning, e.g. `16gb` or `7230mb`. When unset, the legacy `H3_HOST_RAM_MB` override still applies |
| `TELA_SPILL_DIR` | `$TELA_CACHE/spill` | Same as `--spill-dir`: where `disk`-tier weight blocks are streamed |
| `H3_HOST_PIN_LIMIT_MB` | `min(75% RAM, RAM - 4 GB)` on Linux, `min(50% RAM, RAM - 4 GB)` on Windows, `50% RAM` when RAM is `4 GB` or less | Override pinned host-memory ceiling in MiB for Qwen3-VL weights and host-pinned rings. |
| `H3_CODEC_FFMPEG` | `$H3_DATA/tools/ffmpeg-7.0.2` → `ffmpeg` | Explicit path to pinned FFmpeg 7.0.2 binary for reproducible CodecOPSD x264 motion vectors. |
| `H3_DATA` | unset | Optional auxiliary tools and test fixtures root. |

---

## Reproducible Benchmark & Plotting Suite (`scripts/plots/`)

Every README benchmark chart is reproducible from the locked prompts, assets, and seeds in [`docs/calibration/canonical_scenes.md`](calibration/canonical_scenes.md) via the modular scripts under `scripts/plots/`:

| Script | Output Figure | What It Measures |
|---|---|---|
| `scripts/plots/plot_common.py` | shared library | 300-DPI styling, 100 ms `nvidia-smi` VRAM polling, warm `tela` runner, JSON I/O, canonical scene loader |
| `scripts/plots/bench_speedup_vs_comfyui.py` | `docs/assets/fig_speedup_vs_comfyui.png` | `tela` vs ComfyUI 0.45 across modalities (Dense `--spark off`) |
| `scripts/plots/bench_ref2va_scaling.py` | `docs/assets/fig_ref2va_scaling.png` | Ref2VA 3 s / 5 s / 10 s duration scaling on RTX 4090 |
| `scripts/plots/bench_blackwell_nvfp4.py` | `docs/assets/fig_blackwell_nvfp4.png` | Blackwell RTX PRO 6000 INT8 vs W4A8 vs NVFP4 across 4 modalities |
| `scripts/plots/bench_text_encoder_4bit.py` | `docs/assets/fig_text_encoder_4bit.png` | Qwen3-VL 32B INT8 vs W4A8 vs NVFP4-AWQ across RTX 3090 / 4090 / PRO 6000 (`--merge` merges multi-host JSONs) |
