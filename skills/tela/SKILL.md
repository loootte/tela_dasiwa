---
name: tela
version: 0.5.22
description: Run bare-metal multi-model video, audio, high-resolution image generation, multi-ref image editing, and 2D/3D upscaling with sfumato-ai/tela. Pick a model under models/ and tasks/<model>/, or an engine-wide playbook in tasks/ (image-edit, upscale, low-vram-ram, serve, quantize).
---

# `tela` — Bare-Metal Multi-Model Inference Engine

Zero-Python C++20/CUDA inference engine ([`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)) for MiniMax-H3 video/audio/16 MP stills, Ideogram 4.6 text-to-image & multi-ref image editing, and RelayVSR/SeedVR2 2D/3D upscaling.
Runs on NVIDIA RTX 30 / 40 / 50 series GPUs — Ampere (`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120`, `sm_121` DGX Spark) on Linux and Windows (`3–96 GB` VRAM, CUDA 12.8+, `ffmpeg` + `ffprobe`).

Always read **both** your model's prompting guide (`models/<model>.md`) and its task playbook (`tasks/<model>/<task>.md`) before composing a command or prompt.

## Supported models

| Model family | Prompting & model guide | Tasks folder |
|---|---|---|
| **MiniMax-H3** | [`models/minimax-h3.md`](models/minimax-h3.md) | [`tasks/minimax-h3/`](tasks/minimax-h3/) (`t2i`, `i2i`, `t2v`, `i2v`, `ref2v`, `v2v-edit` incl. `--dub`, `long-video` incl. `--extend`, `refmod`) |
| **Ideogram 4.6 dev** (T2I & Multi-Ref Image Edit) | [`models/ideogram-4.6.md`](models/ideogram-4.6.md) | [`tasks/image-edit.md`](tasks/image-edit.md) (single-ref `--snapback`, multi-ref outfit/sheet swap, chained edits, relights, native 1K–2K) |
| **RelayVSR** (2D/3D Upscaler) | Unified `--upscaler relayvsr[:x2][:detail=<0..1>][:interval=<n>]` | [`tasks/upscale.md`](tasks/upscale.md) (standalone `-i` or chained) |
| **SeedVR2** (2D/3D Upscaler) | Unified `--upscaler seedvr2[:x2]` / `seedvr2-7b[:x2][:quant=int8]` | [`tasks/upscale.md`](tasks/upscale.md) (standalone `-i` or chained) |

## Engine-wide tasks

| Task | When to use | Playbook |
|---|---|---|
| `image-edit` | Prompt-driven zero-mask edits, `--snapback on`/`off`, 2–3 ref outfit & character-sheet transfers, chained turns, `--from` remixes (Ideogram 4.6 vs MiniMax-H3 `i2i`) | [`tasks/image-edit.md`](tasks/image-edit.md) |
| `upscale` | Standalone (`-i clip.mp4\|img.png`) or chained 2D/3D upscaling with **RelayVSR** (`2.8–3.1 s`) & **SeedVR2** (`3B`/`7B INT8`/`BF16`) down to `3 GB` VRAM | [`tasks/upscale.md`](tasks/upscale.md) |
| `low-vram-ram` | Fit inside 3–16 GB VRAM or 8–16 GiB RAM (`--vram-budget`, `--ram-budget`, `--spill-dir`), sparse attention & step caching | [`tasks/low-vram-ram.md`](tasks/low-vram-ram.md) |
| `serve` | Persistent OpenAI-compatible HTTP server (`tela serve` `/v1/*`) & ComfyUI thin nodes | [`tasks/serve.md`](tasks/serve.md) |
| `quantize` | Export INT4/W4A8 or Blackwell NVFP4 checkpoints (`tela quantize`), capture & apply Full-Hessian calibration | [`tasks/quantize.md`](tasks/quantize.md) |

## Quick CLI overview

Five subcommands:

- `tela render [flags]` — generate a still, video, batch (`--guides list.txt`), or storyboard (`--shots @board.json`).
- `tela refmod --ref <path>[:size] ... -o <name|path>` — pre-encode references into reusable `.safetensors` latents.
- `tela serve [--listen 127.0.0.1:8765] [--api-key <key> | --api-key-file <path>] [render-defaults]` — persistent HTTP/JSON server keeping weights and caches warm (when auth is enabled via flag or `TELA_API_KEY`, pass `-H "Authorization: Bearer <key>"` or `-H "x-api-key: <key>"` on `/v1/*` and `/free` requests).
- `tela doctor [--json] [--device N] [--models dir]` — verify GPU arch, VRAM, host RAM, model roots, cache, and `ffmpeg`/`ffprobe`.
- `tela quantize --in <ckpt> -o <out.safetensors> [--format int4|nvfp4] [flags]` — export quantized checkpoints.

Universal `tela render` flags:

| Flag | What it does |
|---|---|
| `--checkpoint <file>` / `--preset <name>` | Select a diffusion checkpoint or named preset; omitting both auto-loads `presets/default.txt` (default checkpoint, 6-step Pika LoRA, knots, `spark=on`) and logs `default.txt (auto)` at startup |
| `--lora <file[:strength[:fold\|branch\|ref]]\|none>` | Load LoRA (repeatable); `:fold` on INT8/BF16, `:branch` on INT4/NVFP4, `:ref` for reference-row adapters; duplicate `--lora` files are automatically deduplicated (last wins) with a warning — raise `:<strength>` (e.g. `--lora <file>:2.0`) instead of passing the same file twice |
| `-i` / `--input` / `--ref <path[:size][:w<spec>]>` | Repeatable image, video, or audio input/reference (`-i`/`--input` aliases `--ref`) |
| `--controlnet <file[:strength[:start[:end]]]\|off\|none>` / `--control <image\|video\|off\|none>` | Model-agnostic ControlNet weights (`model_patches/`, defaults `1.0:0.0:1.0`) and guide media (video or still; supported models only, currently MiniMax-H3 video INT8/BF16) |
| `--upscaler <name\|path\|off>[:x<f>][:quant=int8\|bf16][:vae=<p>][:<k>=<v>]` | Standalone or chained 2D/3D upscaler (`relayvsr`, `relayvsr-x2`, `seedvr2`, `seedvr2-7b`); standalone omits `--checkpoint`/`--prompt` and preserves native FPS + audio |
| `--prompt <text\|@file>` | Prompt text or `@/abs/prompt.txt` (CLI only; HTTP endpoints take literal strings) |
| `--size <WxH\|Xmp>` / `--frames <N>` | Output resolution (multiples of 32) and frame count (`1` for stills) |
| `--audio <forced\|generate\|none\|path>[:<start>-<end>]` | Reuse guide audio (`forced`), synthesize audio (`generate`), mute (`none`), or attach an audio file; append `:<start>-<end>` with `s`/`ms` units for partial dialogue locks (`MiniMaxH3DialogueAudioLock` parity) keeping `[start, end)` sample-exact while regenerating ambience/SFX around it (e.g. `--audio voice.wav:0.4s-2.8s`, `--audio voice.wav:400ms-2800ms`, or `--audio forced:0.4s-2.8s` with a guide/`--canvas` video) |
| `--dub <video\|off>` | Lossless `-c:v copy` video-to-audio dubbing (skips Video VAE decode, defaults to `--audio generate`; see [`tasks/minimax-h3/v2v-edit.md`](tasks/minimax-h3/v2v-edit.md)) |
| `--extend <clip>[:<frames>][:at=<idx>][:no-audio][:soft]` | Seamless multi-frame video+audio clip continuation (defaults to locked mask-bridge at frame `0` with audio; see [`tasks/minimax-h3/long-video.md`](tasks/minimax-h3/long-video.md)) |
| `--sampler <name>` / `--steps <N>` / `--knots <csv>` / `--shift <V/A>` | Flow-matching solver, step count or explicit sigma ladder (mutually exclusive), and shift |
| `--quant <part>=<type>` | Repeatable precision override (default full-fidelity INT8: `--quant dit=int8 --quant text=int8`; optional low-VRAM 4-bit: `dit=w4a8\|nvfp4\|nvfp4a8`, `text=w4a8\|nvfp4a8`, `attn=fp8\|int8\|fp4`, `vae-video-dec=int8`). DaSiWa `asym_w4a8_int8` checkpoints load as grouped INT8 with `dit=int8` or `dit=asym_w4a8:int8`. `dit=asym_w4a8:chunk` / `dit=cb4-chunk` and `dit=asym_w4a8:fused` / `dit=cb4` keep the packed 4-bit codes. `TELA_ASYM_W4A8` applies only when `--quant dit` is omitted. |
| `--text-encoder <path>` / `--plato-key <path>` | Override Qwen3-VL encoder (auto-sizes `2B/4B/8B/32B` `.safetensors` or HF directory); pair smaller encoders (`hidden != 5120`) with a calibrated Plato Key `.safetensors` (standard `weight`/`mu_x`/`mu_y` + `weight_vision` or Procrustes `R` schema, optional `token0_sink`; mint custom keys with `tools/calibrate_plato_key.py`) |
| `--snapback <on\|off>` / `--vae <path>` | Ideogram 4.6 dev pixel-exact background preservation on `--ref` edits (default `on` when output size matches `ref[0]`; pass `off` for global restyles or multi-ref fusion) and optional explicit Flux.2 VAE path (auto-discovered in `vae/`) |
| `--spark <on\|off>` | Block-sparse top-k attention for long videos and high-res stills |
| `-o <path>` / `--name <tmpl>` / `--seed <N\|-1>` | Output file or folder (auto-created; omit `-o` for `~/tela-output/`); `--seed` defaults to `0` (`-1` or `random` picks a random 32-bit seed) |
| `--metadata <embed\|sidecar\|none>` / `--from <file>` | Control replayable `RenderSpec` metadata (`embed` default inside PNG/MP4/safetensors, `sidecar` `<out>.json`, or `none` for clean uploads); `--from <file>` recreates a render 1:1 with any explicit CLI flags overriding loaded fields |

## Model roots & direct URL downloads

Pass bare filenames, explicit paths, or direct HuggingFace (`https://huggingface.co/...`, `hf://<owner>/<repo>[@<rev>]/<path>`) and Civitai (`https://civitai.com/models/<id>[?modelVersionId=<vid>]`, `/api/download/models/<vid>`, `civitai.red`) URLs to any model flag (`--checkpoint`, `--lora`, `--upscaler`, `--video-vae`, `--text-encoder`, `--refmod`, `--controlnet`). URLs download once into `<models>/<folder>/<filename>` and hit the local cache thereafter; pass `--offline` or `TELA_OFFLINE=1` to forbid remote downloads (and `tela serve` never downloads on HTTP requests).

Bare filenames resolve in order:

1. `--models <dir>` — strict single-root override (disables fallback).
2. `$TELA_MODELS` (default `~/.tela/models`) — primary root and the only write target (`tela refmod` writes to `refmods/`).
3. `$COMFYUI_MODELS` (auto-discovers `~/ComfyUI/models`, or `%USERPROFILE%\Documents\ComfyUI\models` on Windows) — read-only fallback (`COMFYUI_MODELS=off` disables).
4. Explicit paths (`/abs/...`, `./...`) load directly with zero search.

Expected subfolders under a root: `diffusion_models/`, `text_encoders/`, `vae/`, `loras/`, `model_patches/`, `refmods/`, `plato_keys/`.

## Universal golden rules

1. **Read both the model guide and the task playbook.** `models/` holds prompting syntax, checkpoints, presets, and schedules; `tasks/` holds CLI workflows and engine guards.
2. **Keep the live terminal HUD on.** Never pass `--preview off`; leave `--preview auto` (default) or `--preview on`.
3. **Run `tela doctor` first on an unfamiliar machine.** Verify GPU architecture, VRAM/RAM, installed models, and `ffmpeg`/`ffprobe` before rendering.
4. **Default to INT8 (`--quant dit=int8 --quant text=int8`) and match LoRA mode to checkpoint precision.** Use INT8 + `:fold` LoRAs (`0 ms` overhead) by default unless the user asks for optional low-VRAM 4-bit quantization (`dit=w4a8` / `dit=nvfp4`, which require `:branch`). Passing `--quant text=int8` explicitly keeps INT8 even when 4-bit text encoders are installed on disk. `:ref` runs a runtime reference-row branch (works on INT8, INT4, and NVFP4). Default `--cfg` is `1.0` and default `--seed` is `0` (`--seed -1` for random).
5. **Respect geometry and non-overwrite behavior.** Explicit `WxH` must be positive multiples of 32. Image extensions (`.png`, `.jpg`, `.jpeg`, `.webp`) auto-set `--frames 1` and disable audio. Existing `-o` files auto-bump (`name_00001.ext`) unless `TELA_OVERWRITE=1`.
6. **Never pass `--steps` and `--knots` together.** They are mutually exclusive and last flag wins.

## Quick install, `tela doctor` & environment variables

```bash
# Linux x86_64 (Windows PowerShell: irm https://raw.githubusercontent.com/sfumato-ai/tela/main/install.ps1 | iex)
curl -fsSL https://raw.githubusercontent.com/sfumato-ai/tela/main/install.sh | sh
tela --version && tela doctor --json
```

Environment variables (CLI flags always override env):

- `TELA_MODELS` (`~/.tela/models`), `COMFYUI_MODELS` (`~/ComfyUI/models`, `off` disables), `TELA_CACHE` (`~/.cache/tela`)
- `TELA_OUTPUT_DIR` (`~/tela-output`), `TELA_OUTPUT_NAME` (`%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%`), `TELA_OVERWRITE` (`0`)
- `TELA_CRF` (`16`, `libx264` `0..51`), `TELA_VRAM_BUDGET` (`auto`), `TELA_RAM_BUDGET` (`auto`), `TELA_SPILL_DIR`, `TELA_GPU_LIMIT` (`100`), `TELA_PRELOAD_CODECS` (`off`), `TELA_PREVIEW_PROTO` (`auto`), `TELA_API_KEY` (optional `tela serve` auth key), `TELA_OFFLINE` (`0`, disable URL downloads), `HF_TOKEN` / `CIVITAI_TOKEN` (optional gated URL auth), `NO_COLOR`
