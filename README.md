<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tela-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/tela-banner-light.png">
    <img alt="sfumato tela: bare-metal C++20 and CUDA inference engine for MiniMax-H3 and Ideogram 4.6" src="docs/assets/tela-banner-dark.png" width="100%">
  </picture>
</p>

<h3 align="center">
Bare-metal C++20 and CUDA inference for MiniMax-H3 video &amp; audio, Ideogram 4.6 image editing, and 2D/3D upscaling
</h3>

<p align="center">
| <a href="#about"><b>Why tela</b></a> | <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="#spectral-tracing---spectral"><b>Spectral Tracing</b></a> | <a href="#ideogram-46-dev-t2i--multi-ref-image-editing"><b>Ideogram 4.6</b></a> | <a href="#native-2d3d-upscaling---upscaler--relayvsr--seedvr2"><b>Upscalers</b></a> | <a href="#plato-keys---plato-key--small-qwen3-vl-2b--4b--8b-encoders"><b>Plato Keys</b></a> | <a href="#controlnet---controlnet--control"><b>ControlNet</b></a> | <a href="#visual-showcase"><b>Showcase</b></a> | <a href="#getting-started"><b>Quickstart</b></a> | <a href="docs/cli.md"><b>CLI &amp; Server Docs</b></a> | <a href="https://huggingface.co/sfumato-ai/MiniMax-H3-INT4"><b>INT4 Weights</b></a> | <a href="https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4"><b>NVFP4 Weights</b></a> | <a href="skills/tela/SKILL.md"><b>Agent Skill</b></a> | <a href="#license"><b>Enterprise &amp; License</b></a> |
</p>

> **Supported GPUs:** **NVIDIA RTX 20 / 30 / 40 / 50 series** (`sm_75` Turing / Tesla T4, `sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` / `sm_121` Blackwell, RTX PRO 6000, and DGX Spark). Release installers ship `sm_86`/`sm_89`/`sm_120` fatbins — build from source with `-DCMAKE_CUDA_ARCHITECTURES=75` (or `native`) for Turing / T4. `sm_80` (A100) is not supported.

*We are shipping like crazy, we will introduce bugs, regression and fix them on the clock - we are in beta, till we hit v1.0.0 do not consider it stable but workable - love you guys 💝*

### Quick Install

```bash
# Linux (x86_64)
curl -fsSL https://raw.githubusercontent.com/sfumato-ai/tela/main/install.sh | sh
```

```powershell
# Windows (x86_64, PowerShell)
irm https://raw.githubusercontent.com/sfumato-ai/tela/main/install.ps1 | iex
```

Installs the portable `sm_86`/`sm_89`/`sm_120` release fatbin and runs `tela doctor`. Override with `TELA_VERSION` or `TELA_INSTALL_DIR`. See [Getting Started](#getting-started) for manual archives and ARM64 / DGX Spark source builds.

> [!IMPORTANT]
> **Commercial & Enterprise Licensing (`BUSL-1.1`):** Free for personal, academic, evaluation, and commercial use under **$1M** in revenue/funding. Using `tela` in production at **>= $1M**, offering a **hosted inference API**, or need **custom CUDA / Blackwell kernels**?
> **[Book a 15-min licensing call](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license)** · **[enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com)** · [Enterprise Licensing](ENTERPRISE.md) · [BUSL-1.1](LICENSE)

---

## About

**Agents do not connect nodes with wires. They run code.**

Most open-source video and image generation still lives inside Python node graphs built for dragging wires by hand. `tela` is a zero-Python, single-binary C++20 and CUDA engine for [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) (`Ref2VA`, `FL2VA`, [MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image), [FastH3 Omni](https://huggingface.co/FastVideo/FastH3-Omni-Comfy), [pi-H3](https://arxiv.org/abs/2611.22287), [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake)), [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) (text-to-image, typography, and multi-reference image editing), and native 2D/3D upscaling (`RelayVSR`, `SeedVR2`). It ships with predictable CLI flags, an OpenAI-compatible HTTP server, thin ComfyUI nodes, and a task-based [agent skill](skills/tela/SKILL.md).

| Live RTX 4090 CLI HUD · Still | Live RTX 4090 CLI HUD · Video |
|:---:|:---:|
| <img src="docs/assets/cli-hud-live.gif" width="400" alt="RTX 4090 still Kitty HUD"> | <img src="docs/assets/cli-hud-crush-video.gif" width="400" alt="RTX 4090 video mini-GIF Kitty HUD"> |
| 25-step Euler · 6.7 s DiT · 0.8 s decode · inline Kitty preview | 94-frame live mini-GIF across steps 1/6 to 6/6 · 1.4 s decode |

<p align="center">
  <img src="docs/assets/fig_speedup_vs_comfyui.png" alt="ComfyUI 0.45 vs tela Speed and Peak VRAM Across Modalities on RTX 4090" width="100%">
</p>

What ships in the binary:

- **Faster than ComfyUI 0.45 across every modality:** 2.7×–4.0× faster cold boot and 1.38×–1.60× faster dense **INT8** inference on RTX 4090 with default `--quant dit=int8 --quant text=int8`. Built-in speedups include [Spark](https://arxiv.org/abs/2611.24256) sparse attention, [TeaCache](https://arxiv.org/abs/2411.19108), and [Spectral Tracing](https://arxiv.org/abs/2612.12113) coarse-to-fine DCT diffusion via `--spectral on`.
- **Zero-spill CUDA and PTX kernels:** [SageAttention](https://arxiv.org/abs/2410.02367) FP8/INT8, [FlashAttention-2](https://arxiv.org/abs/2307.08691), [SpargeAttn](https://arxiv.org/abs/2502.18137) PV-Skip, `W4A8` Tensor Core GEMMs, and native Blackwell `NVFP4`/`NVFP4A8` GEMMs + [SageAttention3](https://arxiv.org/abs/2505.11594)-style micro-scaled NVFP4 attention.
- **Native Ideogram 4.6 dev (T2I & multi-ref image editing):** Text-to-image, crisp typography, and zero-mask photo editing with `--snapback` (locks untouched background pixels exact to your input photo). Runs on RTX 4090 in **`2.20 s`** DiT (`2.33 s` warm `tela serve`, `3.84 s` CLI) at 1K, **`4.05 s`** per edit, and **`11.98 s`** at native 2K — streaming down to **`3 GB` VRAM**.
- **Native 2D/3D upscaling (`--upscaler`):** Built-in **RelayVSR** (`2.81–3.07 s` for 73f `1472×2624`, **`2.87×` faster than ComfyUI**, `0.88 s` 2D) and **SeedVR2** (`3B INT8-ConvRot` + `7B Sharp` with default on-the-fly ConvRot-256 `INT8` or `:quant=bf16`, **`1.75×–2.02×` faster than ComfyUI**). Defaults to **`×2` and `INT8-ConvRot`**; run standalone (`-i clip.mp4`, preserving audio & FPS) or chained down to `3 GB` VRAM.
- **Native Plato Keys (`--plato-key`) & dynamic encoder sizing:** Swap the `25.6 GB` `Qwen3-VL-32B` text encoder for any `Qwen3-VL` `8B`, `4B`, or `2B` checkpoint (`3.63 GB`, **−85.8% disk**) using a `41–81 MB` affine key (`tools/calibrate_plato_key.py`), cutting cold prompt encode **3.8–4.5×** (`8.1–9.7 s → 2.0–2.3 s`) while fitting Ref2VA and 16.82 MP stills inside **`2.51–2.83 GiB` VRAM**.
- **3 GB VRAM and 8 GiB Host RAM scaling:** Roofline VRAM streaming and sharded NVMe `O_DIRECT` spillover run the full 54B stack under `2.82 GiB` VRAM and `3.57 GiB` host RAM with zero swap. Includes flat-VRAM [MultiDiffusion](https://arxiv.org/abs/2302.08113) up to 60 s+, localized inpainting, `--facefix`, lossless `--dub` video-to-audio dubbing, `--extend` video+audio continuation, composable `--guidance`/`--slg`, direct loading of unpruned Comfy-Org H3 checkpoints, reusable `--refmod` latents, `--shots` storyboards, decoder-free [pi-H3 1.5](https://huggingface.co/Lakonik/pi-H3) DWD, and native 16.82 MP stills via [Ostris 2D Image VAE](https://huggingface.co/ostris/ostris_h3_image_vae).
- **Optional 4-bit low-VRAM quantization:** Universal `11.8 GB` [`MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) / [`Viggle-Remake-INT4`](https://huggingface.co/sfumato-ai/Viggle-Remake-INT4) (`W4A8`, `34%–43%` less VRAM, Full-Hessian [HSVDQuant](https://arxiv.org/abs/2610.11315) + Hadamard-[GPTQ](https://arxiv.org/abs/2210.17323)), Blackwell `12.8 GB` [`MiniMax-H3-NVFP4`](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4) / [`Viggle-Remake-NVFP4`](https://huggingface.co/sfumato-ai/Viggle-Remake-NVFP4) ([SmoothQuant](https://arxiv.org/abs/2211.10438), [AWQ](https://arxiv.org/abs/2306.00978), rank-32 [SVDQuant](https://arxiv.org/abs/2411.05007), [Four Over Six](https://arxiv.org/abs/2512.02010)), and optional 4-bit [Qwen3-VL](https://huggingface.co/Qwen) 32B text encoders.
- **Zero-symlink model lookup and serving:** One binary handles `tela render`, `tela refmod`, `tela serve`, `tela doctor`, and `tela quantize`. Searches `$TELA_MODELS` first, falls back read-only to `$COMFYUI_MODELS`, serves OpenAI-compatible `/v1/*` endpoints with a warm Qwen3-VL KV prefix cache, drives thin ComfyUI nodes in [`comfyui/`](comfyui/README.md), and renders inline [Kitty Graphics](https://sw.kovidgoyal.net/kitty/graphics-protocol/) previews.

---

## Benchmarks

The hero chart above compares `tela` against ComfyUI 0.45 in identical dense mode with `--spark off` on an idle RTX 4090 at 400 W. Below are apples-to-apples benchmarks for **Ideogram 4.6 dev**, Native 2D/3D Upscaling (`RelayVSR` & `SeedVR2`), Blackwell `NVFP4`, 4-bit Qwen3-VL, Plato Keys, Sub-3 GB VRAM and 8 GiB Host RAM scaling, and RTX 4090 duration scaling.

### Ideogram 4.6 dev (T2I & Multi-Ref Image Editing)

`tela` runs [**Ideogram 4.6 dev**](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) natively in C++20/CUDA: 12-step text-to-image, zero-mask editing, multi-ref wardrobe transfers, LoRA `:fold`/`:branch`, and streaming down to `3 GB` VRAM. By default (`--snapback on`), untouched background pixels are locked directly to your input `--ref` photo so repeated edits stay sharp with zero VAE drift; pass `--snapback off` when you want to relight or replace the whole background.

All examples below were rendered on an **RTX 4090 (`dit=int8 text=int8`)** — click any preview for the full lossless PNG ([HF dataset](https://huggingface.co/datasets/sfumato-ai/tela-showcase/tree/main/ideogram4-launch)):

| Original (`1024×1408`) | Aperol Spritz (`4.05 s`) | Baby Dragon (`4.04 s`) | Candid Laugh (`4.05 s`) | 2-Ref Outfit Swap (`4.44 s`) |
|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/dama_00_original.jpg" width="165" alt="La Dama Original">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_00_original.png)<br>**Original**<br>[PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_00_original.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/dama_01_aperol_spritz.jpg" width="165" alt="Aperol Spritz edit">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_01_aperol_spritz.png)<br>`--snapback on` · **`4.05 s`**<br>[PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_01_aperol_spritz.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/dama_02_baby_dragon.jpg" width="165" alt="Baby Dragon edit">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_02_baby_dragon.png)<br>`--snapback on` · **`4.04 s`**<br>[PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_02_baby_dragon.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/dama_03_laughing.jpg" width="165" alt="Candid Laugh edit">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_03_laughing.png)<br>`--snapback on` · **`4.05 s`**<br>[PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_03_laughing.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/dama_04_outfit_2ref.jpg" width="165" alt="2-Ref Outfit Swap edit">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_04_outfit_2ref.png)<br>2-ref `--snapback on` · **`4.44 s`**<br>[PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_04_outfit_2ref.png) |
| **NASA Spacesuit (`4.05 s`)** | **Capybara in Shades (`4.05 s`)** | **Y2K Shades + Matcha (`4.05 s`)** | **Cyberpunk Milan Night (`4.06 s`)** | **2K `TELA` Cover (`9.46 s`)** |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/dama_05_astronaut.jpg" width="165" alt="NASA Spacesuit edit">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_05_astronaut.png)<br>`--snapback on` · **`4.05 s`**<br>[PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_05_astronaut.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/dama_06_capybara.jpg" width="165" alt="Capybara in Shades edit">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_06_capybara.png)<br>`--snapback on` · **`4.05 s`**<br>[PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_06_capybara.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/dama_07_y2k_matcha.jpg" width="165" alt="Y2K Shades + Matcha edit">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_07_y2k_matcha.png)<br>`--snapback on` · **`4.05 s`**<br>[PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_07_y2k_matcha.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/dama_08_cyberpunk_night.jpg" width="165" alt="Cyberpunk Milan Night relight">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_08_cyberpunk_night.png)<br>`--snapback off` · **`4.06 s`**<br>[PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/dama_08_cyberpunk_night.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/tela_cover_2k.jpg" width="165" alt="TELA 2K La Dama editorial cover">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/tela_cover_2k.png)<br>`1536×2048` · **`9.46 s`**<br>[PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/tela_cover_2k.png) |

**Multi-Ref Turnaround Outfit Transfer (`1920×960`, 2-Ref):**

| Ref 1 (La Dama Sheet) | Ref 2 (Outfit) | Output (`5.98 s` DiT · Front + Back + Face Locked) |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/sheet_00_dama_orig.jpg" width="330" alt="Ref 1 La Dama Character Sheet">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/sheet_00_dama_orig.png)<br>`1920×960` turnaround · [PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/sheet_00_dama_orig.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/sheet_01_outfit_ref.jpg" width="110" alt="Ref 2 Outfit Reference">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/sheet_01_outfit_ref.jpg)<br>Outfit ref · [JPG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/sheet_01_outfit_ref.jpg) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/ideogram4-launch/previews/sheet_02_dama_outfit_swap.jpg" width="330" alt="La Dama Sheet Outfit Swap Output">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/sheet_02_dama_outfit_swap.png)<br>**`5.98 s`** DiT · Front + Back + Face Locked · [PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/ideogram4-launch/sheet_02_dama_outfit_swap.png) |

**Exact End-to-End Speed Table (12 Steps · `dit=int8 text=int8`):**

| Workload | GPU | DiT (`sample_ms`) | VAE (`decode_ms`) | CLI Render (`s=`) | True CLI Wall | Warm `tela serve` |
|---|---|---:|---:|---:|---:|---:|
| **`1024×1024` T2I** (`TELA` 1K poster) | **RTX 4090 (`sm_89`)** | **`2.20–2.25 s`** | **`108 ms`** (`60 ms` warm) | **`3.52 s`** | **`3.84 s`** | **`2.33 s`** (`enc=0.03 s`) |
| **`1024×1408` 1-Ref Edit** (`--snapback on`) | **RTX 4090 (`sm_89`)** | **`4.05 s`** | **`314 ms`** *(incl. snapback)* | **`5.68 s`** | **`~6.0 s`** | **`~4.4 s`** |
| **`1024×1408` 1-Ref Relight** (`--snapback off`) | **RTX 4090 (`sm_89`)** | **`4.06 s`** | **`117 ms`** | **`5.47 s`** | **`~5.8 s`** | **`~4.2 s`** |
| **`1024×1408` 2-Ref Outfit Swap** (`--snapback on`) | **RTX 4090 (`sm_89`)** | **`4.44 s`** | **`357 ms`** *(incl. snapback)* | **`6.71 s`** | **`~7.0 s`** | **`~4.8 s`** |
| **`1920×960` 2-Ref Sheet Swap** (`3-panel`) | **RTX 4090 (`sm_89`)** | **`5.98 s`** | **`430 ms`** *(incl. snapback)* | **`7.80 s`** | **`~8.1 s`** | **`~6.4 s`** |
| **`1536×2048` 2K Editorial Cover** (`TELA` 2K) | **RTX 4090 (`sm_89`)** | **`9.46 s`** | **`279 ms`** | **`11.47 s`** | **`~11.8 s`** | **`~9.8 s`** |
| **`2048×2048` Native 2K T2I** (`16,384` tok) | **RTX 4090 (`sm_89`)** | **`11.98 s`** (`−25.5%`) | **`337 ms`** | **`13.55 s`** | **`13.90 s`** | **`~12.4 s`** |
| **`1024×1024` T2I** (`attn_d256_f16` bit-exact) | **RTX 3090 (`sm_86`)** | **`6.19 s`** | **`219 ms`** | **`8.46 s`** | **`8.93 s`** | **`6.55 s`** (`enc=0.03 s`) |
| **`2048×2048` Native 2K T2I** (`attn_d256_f16`) | **RTX 3090 (`sm_86`)** | **`40.18 s`** | **`766 ms`** | **`42.75 s`** | **`43.21 s`** | **`~41.0 s`** |

On `sm_89+` (RTX 4090 / Blackwell), `attn_d256_fp8` (WHT256 `INT8-QK + FP8-PV`) makes attention **`1.95×`** faster and cuts native 2K DiT by **`−25.5%`** (`16.06 s → 11.98 s`), while RTX 3090 (`sm_86`) stays bit-exact on `attn_d256_f16`. Zero hot register spills (`sm_86`/`sm_89`/`sm_120`), zero `racecheck` hazards, `0.00 MiB` VRAM leak.

```bash
# 1. Download INT8-ConvRot weights (license-gated HF repo: accept license & run `huggingface-cli login`)
#    Optional: also add diffusion_models/ideogram_4.6_bf16.safetensors for --quant dit=bf16.
huggingface-cli download ideogram-ai/Ideogram-4.6-dev-Comfy \
  diffusion_models/ideogram_4.6_int8_convrot.safetensors \
  text_encoders/qwen3vl_8b_int8_convrot.safetensors \
  vae/flux2-vae.safetensors \
  --local-dir "${TELA_MODELS:-$HOME/.tela/models}"

# 2. 1024x1024 Text-to-Image & typography (2.20 s DiT / 2.33 s warm serve on RTX 4090)
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --steps 12 --seed 42 \
  --prompt 'Minimalist Swiss brutalist tech launch poster on matte obsidian black paper reading "TELA" and "BARE-METAL C++20 / CUDA" with a minimalist GPU die diagram.' \
  -o tela_poster_1k.png

# 3. Single-ref edit (omit --size to match ref[0]; --snapback on [default] locks background pixel-exact)
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --ref photo.png --snapback on --steps 12 --seed 42 \
  --prompt "Change her denim jacket to a tailored charcoal wool blazer, keeping face, hair, and background unchanged." \
  -o edit_blazer.png

# 4. Multi-ref fusion / outfit transfer (pass --snapback on to lock ref[0] scene, or --snapback off for new scene)
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --ref subject.png --ref outfit.png --ref courtyard.png --size 1024x1280 --snapback off --steps 12 --seed 42 \
  --prompt "Photograph of the woman from the first image wearing the outfit from the second image inside the courtyard from the third image." \
  -o fusion_3ref.png

# 5. Native 2K editorial cover (9.46 s DiT), low-VRAM streaming (--vram-budget 8gb/3gb), BF16, or LoRA :fold
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --ref portrait.png --size 1536x2048 --snapback off --steps 12 --seed 77 \
  --prompt 'Editorial magazine cover of the woman from the first image with huge ivory Didot masthead "TELA" behind her head and footer "SFUMATO AI · MILANO".' -o tela_cover_2k.png
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --vram-budget 8gb --ref photo.png --snapback on \
  --prompt "Replace the coffee mug with a matte black stoneware cup." -o edit_8gb.png
tela render --checkpoint ideogram_4.6_bf16.safetensors --quant dit=bf16 --quant text=int8 --size 1024x1024 \
  --prompt "Macro studio still life of brushed titanium watch gears on dark slate." -o out_bf16.png
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --lora adapter.safetensors:1.0:fold --size 1024x1024 \
  --prompt "Editorial portrait on warm grey seamless backdrop, 85mm lens." -o out_lora.png
```

See [`skills/tela/tasks/image-edit.md`](skills/tela/tasks/image-edit.md) for the task-based image-editing playbook (Ideogram 4.6 vs MiniMax-H3 `i2i`, `--snapback on`/`off`, multi-ref outfit & turnaround sheet swaps, chained turns, and `--from` remixes), [`skills/tela/models/ideogram-4.6.md`](skills/tela/models/ideogram-4.6.md) for full model craft, and [`docs/cli.md`](docs/cli.md) for all flags.

### Native 2D/3D Upscaling (`--upscaler` · RelayVSR & SeedVR2)

`tela` ships two zero-Python native C++20/CUDA 2D image and 3D video upscalers behind **one unified `--upscaler` flag** (defaulting to **`×2` scale** and **`INT8-ConvRot`**, with short aliases or full filepaths) — run standalone on any existing `.mp4` or `.png` with `-i` (preserving original FPS and audio untouched) or chained after any generator with automatic hard VRAM deload down to **`--vram-budget 3gb`**:

- **RelayVSR (`--upscaler relayvsr` / `relayvsr-x4`):** 1-step keyframe `INT8-ConvRot` Wan2.2-5B DiT + per-frame Flash VAE using shared zero-spill WMMA 2D sliding-window attention (`kernels/attn/window2d.cu`). Runs at **`×2` or `×4`** from the matching checkpoint. Upscales 73 frames (`736×1312 → 1472×2624`) in **`3.07 s`** (`auto`, `5.97 GiB`) or **`2.81 s`** (`--vram-budget 3gb`, **`2.61 GiB`**, bit-exact) — **`2.63×–2.87×` faster than ComfyUI (`8.07 s`)** at `41.02 dB` / `0.983` SSIM, and **`0.88 s`** on 2D stills (`2244×2804`).
- **SeedVR2 (`--upscaler seedvr2` / `seedvr2-7b`):** 1-step 3D shifted-window NaDiT + causal 3D EMA VAE + CIELAB/wavelet color matching. Defaults to **`×2` + `INT8-ConvRot`** (native pre-quantized 3B, or automatic on-the-fly ConvRot-256 INT8 on 7B Sharp FP16; pass `:quant=bf16` for BF16) — running **`1.75×–2.02×` faster than ComfyUI** (`62.7 s` 3B / `66.5 s` 7B INT8 / `76.8 s` 7B BF16 vs `116.9 s` / `134.5 s` on 73f `1472×2624`), and **`2.60–4.61 s`** on 2D stills.

All renders below ran on **RTX 4090 (`sm_89`)** with `0` hot register spills and `0.00 MiB` VRAM leak; click any preview for the full-resolution MP4 with audio (or PNG):

| Scene (Row) | Original `1×` | RelayVSR ×2 | SeedVR2 3B INT8 ×2 | SeedVR2 7B INT8 ×2 *(default)* | SeedVR2 7B BF16 ×2 (`:quant=bf16`) |
|---|:---:|:---:|:---:|:---:|:---:|
| **`2 · crush`**<br>73f · `736×1312 → 1472×2624` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/dama_1x.gif" width="110" alt="2 · crush Original 1x">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/upscalers-x2/previews/inputs/dama_crush_1x.mp4)<br>`736×1312`<br>[MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/upscalers-x2/previews/inputs/dama_crush_1x.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/dama_relayvsr.gif" width="110" alt="2 · crush RelayVSR x2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/relayvsr-native/dama_crush_x2_auto.mp4)<br>**`3.07 s`** (`2.81 s` @ `3gb`)<br>**`2.63–2.87×`** vs ComfyUI · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/relayvsr-native/dama_crush_x2_auto.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/dama_svr3b.gif" width="110" alt="2 · crush SeedVR2 3B INT8 x2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/dama_3b_int8_x2.mp4)<br>**`62.7 s`** (`1.87×` vs ComfyUI)<br>`37.4 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/dama_3b_int8_x2.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/dama_svr7b_i8.gif" width="110" alt="2 · crush SeedVR2 7B INT8 x2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/dama_7b_int8_x2.mp4)<br>**`66.5 s`** (`2.02×` vs ComfyUI)<br>`38.2 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/dama_7b_int8_x2.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/dama_svr7b_bf16.gif" width="110" alt="2 · crush SeedVR2 7B BF16 x2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/dama_7b_bf16_x2.mp4)<br>**`76.8 s`** (`1.75×` vs ComfyUI)<br>`39.1 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/dama_7b_bf16_x2.mp4) |
| **`3 · Night Car`**<br>73f · `×2` + Audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/night_1x.gif" width="110" alt="Night Car Original 1x">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/upscalers-x2/previews/inputs/night_car_1x.mp4)<br>Original `1×`<br>[MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/upscalers-x2/previews/inputs/night_car_1x.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/night_relayvsr.gif" width="110" alt="Night Car RelayVSR x2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/relayvsr-native/night_car_x2.mp4)<br>**`3.95 s`** · `5.97 GiB`<br>AAC+24fps · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/relayvsr-native/night_car_x2.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/night_svr3b.gif" width="110" alt="Night Car SeedVR2 3B x2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/night_car_3b_int8_x2.mp4)<br>`75.8 s` · `16.5 GiB`<br>AAC+24fps · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/night_car_3b_int8_x2.mp4) | — | — |
| **`crush_res_2s_6s`**<br>73f · `736×1312 → 1472×2624` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/crush6_1x.gif" width="110" alt="crush_res_2s_6s Original 1x">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/upscalers-x2/previews/inputs/crush_6s_1x.mp4)<br>`736×1312`<br>[MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/upscalers-x2/previews/inputs/crush_6s_1x.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/crush6_relayvsr.gif" width="110" alt="crush_res_2s_6s RelayVSR x2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/relayvsr-native/crush_6s_x2.mp4)<br>**`3.93 s`** · `5.97 GiB`<br>AAC+24fps · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/relayvsr-native/crush_6s_x2.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/crush6_svr3b.gif" width="110" alt="crush_res_2s_6s SeedVR2 3B x2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/crush_6s_3b_int8_x2.mp4)<br>`73.1 s` · `16.5 GiB`<br>AAC+24fps · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/crush_6s_3b_int8_x2.mp4) | — | — |
| **`cara-face.png`**<br>2D Still · `1122×1402 → 2244×2804` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/cara_1x.jpg" width="110" alt="cara-face Original 1x">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/upscalers-x2/previews/inputs/cara_1x.png)<br>`1122×1402`<br>[PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/upscalers-x2/previews/inputs/cara_1x.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/cara_relayvsr.jpg" width="110" alt="cara-face RelayVSR x2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/relayvsr-native/cara_x2_auto.png)<br>**`1.03 s`** (`0.88 s` @ `3gb`)<br>`2.20–5.56 GiB` · [PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/relayvsr-native/cara_x2_auto.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/cara_svr3b.jpg" width="110" alt="cara-face SeedVR2 3B INT8 x2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/cara_3b_int8_auto.png)<br>**`2.79 s`** (`2.60 s` @ `3gb`)<br>`2.80–7.33 GiB` · [PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/cara_3b_int8_auto.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/cara_svr7b_i8.jpg" width="110" alt="cara-face SeedVR2 7B INT8 x2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/cara_7b_int8.png)<br>**`3.92 s`** warm · `9.87 GiB`<br>`51.4 dB` · [PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/cara_7b_int8.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/upscalers-x2/previews/cara_svr7b_bf16.jpg" width="110" alt="cara-face SeedVR2 7B BF16 x2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/cara_7b_bf16.png)<br>**`4.61 s`** · `17.4 GiB`<br>[PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/seedvr2-native/cara_7b_bf16.png) |

```bash
# 1. Standalone: upscale any existing video or image (defaults to x2 + INT8-ConvRot, keeps audio & FPS)
tela render -i clip.mp4 --upscaler relayvsr -o clip_2x.mp4
tela render -i clip.mp4 --upscaler seedvr2 -o clip_seedvr2_2x.mp4
tela render -i clip.mp4 --upscaler seedvr2-7b -o clip_7b_int8_2x.mp4
tela render -i face.png --upscaler /path/to/seedvr2_7b_sharp_fp16.safetensors:x2:quant=bf16 -o face_2x.png

# RelayVSR also runs x4 from the x4 checkpoint (73f 736x1312 -> 2944x5248 in 51 s on one Ada card)
tela render -i clip.mp4 --upscaler relayvsr-x4 -o clip_4x.mp4

# 2. Chained: generate with MiniMax-H3 -> hard-deload -> 2x upscale in one command (works down to 3 GB VRAM)
tela render --checkpoint minimax_h3_image_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --vram-budget 3gb \
  --frames 1 --size 1024x1376 --prompt @prompt.txt \
  --upscaler relayvsr -o out_2x.png
```

See [`docs/cli.md`](docs/cli.md) (`10d`) and [`skills/tela/tasks/upscale.md`](skills/tela/tasks/upscale.md) for explicit filepaths, modifiers (`:x<scale>`, `:quant=int8|bf16`, `:detail=`, `:interval=`, `:color-fix=`, `:batch=`, `:overlap=`, `:tile=`, `:vae=`), and `tela serve` HTTP `/v1/*` usage.

### Blackwell `NVFP4` & `NVFP4A8` on Rented RTX PRO 6000

<p align="center">
  <img src="docs/assets/fig_blackwell_nvfp4.png" alt="Blackwell RTX PRO 6000 Speed and Peak VRAM Across Modalities: INT8 vs W4A8 vs NVFP4" width="100%">
</p>

All Blackwell numbers below were measured warm on a rented **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`sm_120`, 96 GB, CUDA 12.9) in identical dense attention mode with `--spark off`, default `attn=fp8`, and identical prompts, seeds, and VAEs. Ref2VA INT8 folds the Pika LoRA with `:fold`, while W4A8 and NVFP4 run the released `11.8 GB` and `12.8 GB` base checkpoints with runtime Pika `:branch` LoRA.

| Modality · Dense `--spark off` | INT8 DiT | W4A8 DiT | NVFP4 DiT | NVFP4 + `attn=fp4` | Max Speedup | INT8 VRAM | W4A8 VRAM | NVFP4 VRAM | NVFP4 VRAM Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ref2VA 3 s · 0.92 MP · `736×1312`** | `21.70 s` | `25.95 s` | **`21.60 s`** | **`19.49 s`** | **`1.11×`** | `23.84 GiB` | `17.17 GiB` | `18.15 GiB` | `−24%` |
| **T2V 3 s + Audio · `736×1312`** | `13.18 s` | `14.03 s` | **`11.07 s`** | **`9.98 s`** | **`1.32×`** | `23.84 GiB` | `15.35 GiB` | `16.33 GiB` | `−32%` |
| **16.82 MP Still · `3552×4736`** | `10.14 s` | `10.82 s` | **`8.38 s`** | **`7.64 s`** | **`1.33×`** | `21.69 GiB` | `13.19 GiB` | `14.17 GiB` | `−35%` |
| **I2V 3 s + Audio · `736×1024`** | `10.94 s` | `11.71 s` | **`9.11 s`** | **`8.30 s`** | **`1.32×`** | `23.60 GiB` | `15.10 GiB` | `16.08 GiB` | `−32%` |

**NVFP4** pairs Full-Hessian Schur-Replay GPTQ with a rank-32 BF16 SVDQuant branch and Four Over Six scales. It reaches `24.67 dB` mean Ref2VA PSNR and `0.815` SSIM against the INT8 oracle with zero register spills; raw fidelity logs live in [`quant_eval_summary.json`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/metrics/quant_eval_summary.json). Passing `--quant dit=nvfp4a8` on the same `12.83 GB` checkpoint switches activations to 8-bit `MXFP8` at the same VRAM, lifting 4-clip Ref2VA fidelity to **`25.43 dB`** PSNR and `0.839` SSIM, and lifting `H3-Image` Pure T2I from `18.58` to **`20.50 dB`** PSNR.

Passing `--quant attn=fp4` on Blackwell swaps FP8 attention for micro-scaled NVFP4 `m16n8k64` kernels across both Dense and Spark-H3 Sparse attention at `0` register spills and `0 MiB` extra VRAM. Dense attention hits **`837.3 TFLOPS`**, running `1.44×` faster than `mma_fp8` by cutting a 56-head 30,433-token step from `45.6 ms` to `31.7 ms`. Spark sparse attention drops from `20.7 ms` to **`15.9 ms`**, and Ref2VA `crush` keeps `23.10 dB` PSNR against `attn=fp8`.

### Optional 4-Bit Qwen3-VL 32B Text Encoders

<p align="center">
  <img src="docs/assets/fig_text_encoder_4bit.png" alt="Qwen3-VL 32B 4-Bit Text Encoders Prompt Encode and Total Render Time Across RTX 3090, RTX 4090, and RTX PRO 6000 Blackwell" width="100%">
</p>

**INT8 (`--quant text=int8`) is the default for full fidelity.** On 60–64 GB workstations where the `27.14 GB` INT8 Qwen3-VL 32B encoder overflows the pinned-RAM budget alongside a DiT checkpoint and falls back to `mmap_stream`, optional 4-bit Qwen3-VL weights shrink disk and host RAM by `42%–46%` so the encoder stays pinned in RAM while matching INT8 hidden states above `0.9999` cosine similarity (pass `--quant text=int8` whenever you want INT8 while 4-bit weights are installed):

- **All GPUs (`sm_86` / `sm_89` / `sm_120`):** Drop [`qwen3vl_32b_minimax_h3_int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors) into `text_encoders/`. `tela` auto-selects `text=w4a8`, cutting warm uncached prompt encode from `9.81 s` to **`0.54–0.58 s`** on RTX 3090 and from `5.32 s` to **`0.49–0.53 s`** on RTX 4090 at `31.88 dB` T2V parity.
- **Blackwell (`sm_120` / `sm_121`):** Drop official [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) [`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) into `text_encoders/`. `tela` loads it with zero conversion as `text=nvfp4a8`, cutting pinned 3-prompt encode `1.74×` from `0.452 s` to **`0.260 s`**.

| Text Encoder Checkpoint | GPU Arch | Disk Size | Size Δ | Cosine vs INT8 ↑ | Pinned Encode | Measured On |
|---|---|---:|---:|---:|---:|---|
| `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | All | `27.14 GB` | base | `1.000000` | `0.452 s` | RTX PRO 6000 |
| [`qwen3vl_32b_minimax_h3_int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors) | `sm_86` / `89` / `120` | **`14.73 GB`** | **`−45.7%`** | **`0.999951`** | **`0.49–0.58 s`** | RTX 4090 / 3090 |
| [`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) | `sm_120` / `121` | **`15.69 GB`** | **`−42.2%`** | **`0.999904`** | **`0.260 s`** | RTX PRO 6000 |

With `text=w4a8` pinned, uncached renders finish in **`1.17 s`** for a still and **`4.19 s`** for 22-frame T2V on RTX 4090, or **`9.95 s`** for 22-frame T2V on RTX 3090. On RTX PRO 6000, `text=nvfp4a8` finishes uncached 22-frame T2V in **`3.44 s`**, 73-frame T2V in **`13.29 s`**, and 73-frame Ref2VA in **`25.14 s`**.

Same-seed visual and speech parity against the 27.14 GB INT8 oracle with zero spoken word errors across both 4-bit encoders. Click any preview for the full HD MP4 with synchronized audio:

| INT8 Baseline · 27.1 GB | INT4 W4A8 · 14.7 GB · All GPUs | NVFP4-AWQ · 15.7 GB · Blackwell |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/qwen3vl/cara_int8.gif" width="210" alt="Cara Bed Whisper 4.46s Qwen3-VL INT8 baseline">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/qwen3vl/cara_int8.mp4)<br>**Cara Bed Whisper** · `4.46 s` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/qwen3vl/cara_int8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/qwen3vl/cara_w4a8.gif" width="210" alt="Cara Bed Whisper 4.46s Qwen3-VL INT4 W4A8">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/qwen3vl/cara_w4a8.mp4)<br>**30.1 dB** · **`2.15×`** enc · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/qwen3vl/cara_w4a8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/qwen3vl/cara_nvfp4.gif" width="210" alt="Cara Bed Whisper 4.46s Qwen3-VL NVFP4-AWQ">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/qwen3vl/cara_nvfp4.mp4)<br>**27.6 dB** · **`1.88×`** enc · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/qwen3vl/cara_nvfp4.mp4) |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/qwen3vl/dama_int8.gif" width="210" alt="La Dama Espresso 3.0s Qwen3-VL INT8 baseline">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/qwen3vl/dama_int8.mp4)<br>**La Dama Espresso** · `3.0 s` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/qwen3vl/dama_int8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/qwen3vl/dama_w4a8.gif" width="210" alt="La Dama Espresso 3.0s Qwen3-VL INT4 W4A8">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/qwen3vl/dama_w4a8.mp4)<br>**`1.70×`** enc · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/qwen3vl/dama_w4a8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/qwen3vl/dama_nvfp4.gif" width="210" alt="La Dama Espresso 3.0s Qwen3-VL NVFP4-AWQ">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/qwen3vl/dama_nvfp4.mp4)<br>**`1.72×`** enc · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/qwen3vl/dama_nvfp4.mp4) |

### Plato Keys (`--plato-key`) · Small Qwen3-VL (`2B / 4B / 8B`) Encoders

`tela` dynamically auto-sizes any `Qwen3-VL` (`2B / 4B / 8B / 32B`) checkpoint directly from its safetensors header and projects smaller donor hidden states into MiniMax-H3's `5120`-d conditioning space with a single `--plato-key <file.safetensors>` (~41–81 MB). Both standard (`weight`/`mu_x`/`mu_y` + optional `weight_vision`) and H3/Procrustes (`R`/`donor_mean`/`target_mean`/`scale` + optional `vision_R`) schemas are auto-detected, along with `token0_sink` attention-sink replacement and `plato.contrast` metadata.

All 24 renders below ran cold (`prompt_cache=miss`) on an idle **RTX 3090 (`sm_86`)** with `--quant dit=int8` across 4 verbatim canonical scenes using closed-form `float64` Ridge keys calibrated on 240 strictly held-out multimodal prompts ([calibrated keys &amp; full archive](https://huggingface.co/datasets/sfumato-ai/tela-showcase/tree/main/plato-keys)). Click any preview for the full-resolution MP4 with audio (or 16.82 MP PNG):

| Scene (Row) | 32B INT8 (`25.6 GB`, base) | 32B INT4 (`14.0 GB`) | 8B + PK (`15.0 GB`) | 4B + PK (`8.1 GB`) | 2B + PK (`3.6 GB`) | 2B + PK · `3 GB` (`--vram-budget 3gb`) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`2 · crush`**<br>Ref2VA · 73f · s1489 | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/32b_int8/crush.gif" width="110" alt="2 · crush 32B INT8">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int8/crush.mp4)<br>`93.9 s` · te `8.82 s`<br>`22.2 GB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int8/crush.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/32b_int4/crush.gif" width="110" alt="2 · crush 32B INT4">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int4/crush.mp4)<br>`89.6 s` · te `4.55 s`<br>`25.0 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int4/crush.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/8b_pk/crush.gif" width="110" alt="2 · crush 8B + PlatoKey">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/8b_pk/crush.mp4)<br>`90.4 s` · te `6.64 s`<br>`17.9 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/8b_pk/crush.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/4b_pk/crush.gif" width="110" alt="2 · crush 4B + PlatoKey">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/4b_pk/crush.mp4)<br>`88.6 s` · te `4.02 s`<br>`16.3 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/4b_pk/crush.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/2b_pk/crush.gif" width="110" alt="2 · crush 2B + PlatoKey">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk/crush.mp4)<br>**`87.0 s`** · te **`2.33 s`**<br>`15.6 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk/crush.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/2b_pk_3gb/crush.gif" width="110" alt="2 · crush 2B + PlatoKey 3GB">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk_3gb/crush.mp4)<br>`89.2 s` · **`2.82 GiB`**<br>`15.5 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk_3gb/crush.mp4) |
| **`3 · Night Car`**<br>Ref2VA · 73f · s1490 | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/32b_int8/night_car.gif" width="110" alt="3 · Night Car 32B INT8">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int8/night_car.mp4)<br>`94.5 s` · te `9.24 s`<br>`22.2 GB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int8/night_car.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/32b_int4/night_car.gif" width="110" alt="3 · Night Car 32B INT4">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int4/night_car.mp4)<br>`90.2 s` · te `4.78 s`<br>`31.8 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int4/night_car.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/8b_pk/night_car.gif" width="110" alt="3 · Night Car 8B + PlatoKey">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/8b_pk/night_car.mp4)<br>`91.6 s` · te `6.71 s`<br>`29.9 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/8b_pk/night_car.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/4b_pk/night_car.gif" width="110" alt="3 · Night Car 4B + PlatoKey">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/4b_pk/night_car.mp4)<br>`89.2 s` · te `4.07 s`<br>`30.3 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/4b_pk/night_car.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/2b_pk/night_car.gif" width="110" alt="3 · Night Car 2B + PlatoKey">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk/night_car.mp4)<br>**`87.5 s`** · te **`2.33 s`**<br>**`30.3 dB`** · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk/night_car.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/2b_pk_3gb/night_car.gif" width="110" alt="3 · Night Car 2B + PlatoKey 3GB">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk_3gb/night_car.mp4)<br>`89.0 s` · **`2.83 GiB`**<br>`30.2 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk_3gb/night_car.mp4) |
| **`Cara Bed Whisper`**<br>UGC Speech · 73f · s42 | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/32b_int8/cara_whisper.gif" width="110" alt="Cara Bed Whisper 32B INT8">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int8/cara_whisper.mp4)<br>`75.0 s` · te `9.67 s`<br>`23.0 GB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int8/cara_whisper.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/32b_int4/cara_whisper.gif" width="110" alt="Cara Bed Whisper 32B INT4">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int4/cara_whisper.mp4)<br>`69.8 s` · te `4.56 s`<br>`29.3 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int4/cara_whisper.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/8b_pk/cara_whisper.gif" width="110" alt="Cara Bed Whisper 8B + PlatoKey">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/8b_pk/cara_whisper.mp4)<br>`71.3 s` · te `6.49 s`<br>`16.2 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/8b_pk/cara_whisper.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/4b_pk/cara_whisper.gif" width="110" alt="Cara Bed Whisper 4B + PlatoKey">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/4b_pk/cara_whisper.mp4)<br>`68.8 s` · te `3.94 s`<br>`12.9 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/4b_pk/cara_whisper.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/2b_pk/cara_whisper.gif" width="110" alt="Cara Bed Whisper 2B + PlatoKey">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk/cara_whisper.mp4)<br>**`67.0 s`** · te **`2.16 s`**<br>`12.7 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk/cara_whisper.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/2b_pk_3gb/cara_whisper.gif" width="110" alt="Cara Bed Whisper 2B + PlatoKey 3GB">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk_3gb/cara_whisper.mp4)<br>`68.1 s` · **`2.60 GiB`**<br>`12.1 dB` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk_3gb/cara_whisper.mp4) |
| **`ig_01_diner_cara`**<br>16.82 MP Still · s101 | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/32b_int8/diner_cara.jpg" width="110" alt="ig_01_diner_cara 32B INT8">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int8/diner_cara.png)<br>`43.5 s` · te `8.05 s`<br>`22.1 GB` · [PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int8/diner_cara.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/32b_int4/diner_cara.jpg" width="110" alt="ig_01_diner_cara 32B INT4">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int4/diner_cara.png)<br>`38.9 s` · te `3.54 s`<br>`17.3 dB` · [PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/32b_int4/diner_cara.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/8b_pk/diner_cara.jpg" width="110" alt="ig_01_diner_cara 8B + PlatoKey">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/8b_pk/diner_cara.png)<br>`41.7 s` · te `7.00 s`<br>`8.5 dB` · [PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/8b_pk/diner_cara.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/4b_pk/diner_cara.jpg" width="110" alt="ig_01_diner_cara 4B + PlatoKey">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/4b_pk/diner_cara.png)<br>`38.6 s` · te `3.72 s`<br>`10.1 dB` · [PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/4b_pk/diner_cara.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/2b_pk/diner_cara.jpg" width="110" alt="ig_01_diner_cara 2B + PlatoKey">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk/diner_cara.png)<br>**`37.0 s`** · te **`2.04 s`**<br>`9.9 dB` · [PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk/diner_cara.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/plato-keys/previews/2b_pk_3gb/diner_cara.jpg" width="110" alt="ig_01_diner_cara 2B + PlatoKey 3GB">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk_3gb/diner_cara.png)<br>`40.2 s` · **`2.51 GiB`**<br>`9.8 dB` · [PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/plato-keys/2b_pk_3gb/diner_cara.png) |

```bash
# Run with a 2B / 4B / 8B Qwen3-VL encoder + calibrated Plato Key (bare filenames resolve in plato_keys/)
tela render --quant dit=int8 \
  --text-encoder Qwen3-VL-2B-Instruct \
  --plato-key qwen3vl_2b_to_h3_32b_ridge.safetensors \
  --vram-budget 3gb --ref sheet.png:0.92mp --ref guide.mp4 --audio forced \
  --prompt @prompt.txt -o out.mp4

# Calibrate your own closed-form FP64 Ridge key (text + optional vision branch + token0_sink)
python3 tools/calibrate_plato_key.py \
  --source Qwen/Qwen3-VL-4B-Instruct --target Qwen/Qwen3-VL-32B-Instruct \
  --prompts-file prompts.txt --capture-token0-sink -o my_4b_plato_key.safetensors
```

See [`docs/cli.md`](docs/cli.md#plato-keys---plato-key--toolscalibrate_plato_keypy) for supported schemas, pre-extracted multimodal calibration flags (`--train-x`/`--train-y`, `--vision-x`/`--vision-y`, `--token0-sink`), and `tela serve` usage.

### ControlNet (`--controlnet` & `--control`)

`tela` exposes a model-agnostic ControlNet interface (`--controlnet <file>[:strength[:start[:end]]]` + `--control <image|video>`) with upfront capability gating, shared guide-media loading/clamping (`fit_cover`), and full integration into dynamic VRAM/RAM residency — starting with **MiniMax-H3 Fun ControlNet-Union v2** (`Depth`, `Pose`, `Canny`, `INT8`/`BF16`, bare filenames resolve in `model_patches/`).

ControlNet runs with **`0.00 MiB` VRAM leak** and bit-exact streaming parity across full residency (`auto`), 16 GB GPUs (`--vram-budget 13.5gb`, `12.65 GiB` peak), and tight budgets down to **`--vram-budget 6gb --ram-budget 16gb`** (`6.50 GiB` peak, `0 MB` swap), and fails fast upfront with an exact byte-budget explanation whenever the requested `--vram-budget` cannot fit the ControlNet weights (`4.20 GiB` in INT8). Click any preview for the full side-by-side MP4 (`Guide | Output`):

| La Dama · Depth (`auto` VRAM) | La Dama · Depth (`13.5gb` VRAM sim) | La Dama · Pose (`auto` VRAM) | Cara · Canny (`auto` VRAM) |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/controlnet/previews/pair_dama_depth_auto.jpg" width="210" alt="La Dama Depth ControlNet auto VRAM">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/controlnet/pair_dama_depth_auto.mp4)<br>Full VRAM · `0.00 MiB` leak<br>[MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/controlnet/pair_dama_depth_auto.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/controlnet/previews/pair_dama_depth_13_5gb.jpg" width="210" alt="La Dama Depth ControlNet 13.5 GB VRAM">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/controlnet/pair_dama_depth_13_5gb.mp4)<br>`13.5gb` sim · `34.05 dB` parity<br>[MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/controlnet/pair_dama_depth_13_5gb.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/controlnet/previews/pair_dama_pose_auto.jpg" width="210" alt="La Dama Pose ControlNet auto VRAM">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/controlnet/pair_dama_pose_auto.mp4)<br>Full VRAM · Pose guide<br>[MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/controlnet/pair_dama_pose_auto.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/controlnet/previews/pair_cara_canny_auto.jpg" width="210" alt="Cara Canny ControlNet auto VRAM">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/controlnet/pair_cara_canny_auto.mp4)<br>Full VRAM · Canny guide<br>[MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/controlnet/pair_cara_canny_auto.mp4) |

```bash
# Model-agnostic ControlNet: bare checkpoint resolves in model_patches/, defaults to :1.0:0.0:1.0
tela render \
  --quant dit=int8 --quant text=int8 --vram-budget 13.5gb \
  --controlnet minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors:1.0:0.0:1.0 \
  --control /abs/depth_guide.mp4 \
  --ref /abs/character_sheet.png --frames 73 --size 640x1120 \
  --prompt @prompt.txt -o out_controlnet.mp4
```

### Sub-3 GB VRAM & 8 GiB Host RAM Scaling

A unified Roofline planner coordinates DiT, Qwen3-VL, and Video VAE streaming down to `2.69 GiB` VRAM with zero temporal windowing, while sharded NVMe `O_DIRECT` spillover keeps host RAM below `3.7 GiB` under hard cgroup caps with swap disabled. Below are same-seed 8.0 s single-pass RTX 4090 Ref2VA clips at `736×1312` across all seven VRAM tiers; click any preview for the full HD MP4 with audio.

| 24 GB | 16 GB | 12 GB | 8 GB | 6 GB | 4 GB | 3 GB |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/vram_3gb/cara_8s_24gb.gif" width="110" alt="RTX 4090 24 GB 8.0 s Cara Ref2VA">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_24gb.mp4)<br>75.9 s · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_24gb.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/vram_3gb/cara_8s_16gb.gif" width="110" alt="RTX 4090 16 GB 8.0 s Cara Ref2VA">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_16gb.mp4)<br>77.9 s · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_16gb.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/vram_3gb/cara_8s_12gb.gif" width="110" alt="RTX 4090 12 GB 8.0 s Cara Ref2VA">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_12gb.mp4)<br>77.6 s · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_12gb.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/vram_3gb/cara_8s_8gb.gif" width="110" alt="RTX 4090 8 GB 8.0 s Cara Ref2VA">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_8gb.mp4)<br>77.4 s · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_8gb.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/vram_3gb/cara_8s_6gb.gif" width="110" alt="RTX 4090 6 GB 8.0 s Cara Ref2VA">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_6gb.mp4)<br>76.8 s · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_6gb.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/vram_3gb/cara_8s_4gb.gif" width="110" alt="RTX 4090 4 GB 8.0 s Cara Ref2VA">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_4gb.mp4)<br>79.0 s · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_4gb.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/vram_3gb/cara_8s_3gb.gif" width="110" alt="RTX 4090 3 GB 8.0 s Cara Ref2VA">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_3gb.mp4)<br>89.5 s · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/vram_3gb/cara_8s_3gb.mp4) |

```bash
# Single-pass 8.0 s INT8 render inside 3 GB VRAM and 8 GiB Host RAM
# (Wrap with `systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 --` on Linux to verify under a hard zero-swap cgroup cap)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --lora none \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --lora MMH3-RealismSlider-V1.safetensors:1.0:fold \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 \
  --spark on --preview auto --encode-cache off --audio generate \
  --ref cara_sheet_camel_turtleneck.png:0.92mp \
  --size 736x1312 --frames 192 --seed 42 \
  --prompt @cara_nightcar_8s_lateral.txt \
  --vram-budget 3gb --ram-budget 8gb \
  -o cara_8s_3gb_8gb.mp4
```

<p align="center">
  <img src="docs/assets/fig_vram_scaling_3gb.png" alt="Sub-3 GB VRAM and 8 GiB Host RAM Scaling on RTX 4090 and RTX 3090" width="100%">
</p>

All 14 single-pass runs finish strictly below their hard VRAM cap on both RTX 4090 and RTX 3090. With NVMe `O_DIRECT` spillover enabled, `16 GiB` and `8 GiB` host RAM caps pass with zero swap and zero slowdown:

| VRAM Cap | 4090 Time | 4090 Δ | 4090 VRAM | 3090 Time | 3090 Δ | 3090 VRAM | DiT Plan | 16 GiB RAM | 8 GiB RAM |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **24 GB** | `75.9 s` | base | `22.66 GiB` | `208.1 s` | base | `22.81 GiB` | `50/50` resident | `75.8 s` | — |
| **16 GB** | `77.9 s` | `+2.6%` | `15.42 GiB` | `211.3 s` | `+1.6%` | `15.30 GiB` | `31/50` + ring | — | — |
| **12 GB** | `77.6 s` | `+2.3%` | `11.41 GiB` | `211.2 s` | `+1.5%` | `11.28 GiB` | `20/50` + ring | — | — |
| **8 GB** | `77.4 s` | `+1.9%` | `7.43 GiB` | `213.5 s` | `+2.6%` | `7.30 GiB` | `9/50` + ring | — | — |
| **6 GB** | `76.8 s` | `+1.2%` | `5.36 GiB` | `211.9 s` | `+1.8%` | `5.23 GiB` | `3/50` + ring | **`74.9 s`** | — |
| **4 GB** | `79.0 s` | `+4.1%` | `3.50 GiB` | `215.8 s` | `+3.7%` | `3.37 GiB` | `0/50` + `linear_2slot` | — | — |
| **3 GB** | `89.5 s` | `+17.9%` | `2.82 GiB` | `227.6 s` | `+9.4%` | `2.69 GiB` | `0/50` + `linear_2slot, G=4` | **`88.1 s`** | **`88.4 s`** |

Measured cgroup `memory.peak` across those hard-cap runs is **`3.67 GiB`** at `6 GB + 16 GiB`, **`3.59 GiB`** at `3 GB + 16 GiB`, and **`3.57 GiB`** at `3 GB + 8 GiB`, including OS page cache, with `0` OOM kills and `0 B` leftover spill files on exit. At `736×1312`, the streamed Video VAE already fits in `1.32 GiB`; for 1080p and 1440p decodes under tight budgets, `blend_per_batch` trims VAE scratch by 36% to 42% at `99.997%` pixel parity.

**Measurement method:**
- **Peak VRAM:** external 100 ms `nvidia-smi --query-compute-apps=pid,used_gpu_memory` PID polling capturing CUDA context, weights, activations, and VAEs together.
- **Host RAM:** `/proc/<pid>/status` `VmHWM` for uncapped baselines and Linux cgroup v2 `memory.peak` under `systemd-run --user --scope` with `MemorySwapMax=0`.

### RTX 4090 Duration Scaling & Built-In Spark `2d/20%`

<p align="center">
  <img src="docs/assets/fig_ref2va_scaling.png" alt="Ref2VA Duration Scaling 3s 5s 10s on RTX 4090 Dense" width="100%">
</p>

Turning on built-in Spark sparse attention adds a large speedup over dense attention, especially on long video where quadratic attention dominates. Spark's shared-memory-derived sparse ceiling is `197,632` rows, supporting single-pass sparse video up to `651` frames before dense fallback. **Wall Flicker** measures frame-to-frame shimmer on static backgrounds; lower is steadier.

| Mode | DiT Size | `crush` 3 s DiT | `swap_00270` 8.71 s DiT | Wall Flicker ↓ | Cold Load · 4090 |
|---|---:|---:|---:|---:|---:|
| **ComfyUI 0.45 INT8 Dense** | `21.0 GB` | `34.6 s` | — | — | `4.41 s` |
| **`tela` `dit=int8` + Spark** | `21.0 GB` | **`25.4 s`** | **`116.6 s`** | `0.599` | **`1.66 s`** |
| **`tela` `dit=w4a8` + Spark** | **`11.8 GB`** | **`26.9 s`** | `132.5 s` | **`0.470`** | **`1.11 s`** |

### Spectral Tracing (`--spectral`)

`--spectral` implements [Spectral Tracing for Fast Diffusion](https://arxiv.org/abs/2612.12113) with [SPEED](https://arxiv.org/abs/2605.18736) DCT spectral noise expansion directly in C++20 and CUDA. Early noisy steps run at `0.65×` latent width and height, then lift cleanly to full resolution in 2D DCT frequency space before fine detail forms. It requires zero extra weights or calibration files, stacks directly on top of `--spark on`, and adds `+7` to `+9 MiB` VRAM.

```bash
tela render --prompt "..." --ref sheet.png --spark on --spectral -o out.mp4
```

Measured on RTX 4090 with default INT8 DiT and INT8 text encoder, 6-step Pika `lcm`, `--spark on`, `73` frames, and warm prompt cache:

| Canonical Scene | Resolution · Audio | DiT OFF → ON | DiT Speedup | Total OFF → ON | Total Speedup | VRAM Δ |
|---|---|---:|---:|---:|---:|---:|
| **`1 · crush`** | `736×1312` · forced | `26.98 s → 21.23 s` | `−21.3%` · `1.27×` | `33.19 s → 27.43 s` | `−17.4%` · `1.21×` | `+9 MiB` |
| **`2 · Night Car`** | `1120×864` · forced | `27.48 s → 21.89 s` | `−20.3%` · `1.26×` | `33.22 s → 27.74 s` | `−16.5%` · `1.20×` | `+9 MiB` |
| **`3 · Milan Café`** | `736×1024` · generate | `13.36 s → 10.16 s` | `−24.0%` · `1.31×` | `17.11 s → 13.52 s` | `−21.0%` · `1.27×` | `+7 MiB` |
| **`4 · Cara Bed Whisper`** | `736×1312` · generate | `18.06 s → 13.43 s` | `−25.6%` · `1.34×` | `22.15 s → 17.66 s` | `−20.3%` · `1.25×` | `+9 MiB` |
| **Average** | **4 canonical scenes** | **21.47 s → 16.68 s** | **`−22.8%` · `1.30×`** | **26.42 s → 21.59 s** | **`−18.8%` · `1.23×`** | **`+8.5 MiB`** |

---

## Visual Showcase

All generated videos, stills, and character sheets below were produced by `tela`, excluding credited source reference footage and Leonardo da Vinci's public-domain painting.

*Sfumato* means "in the manner of smoke" in Leonardo da Vinci's painting method. We turn his public-domain *Lady with an Ermine* from 1489 into one studio character sheet, `dama_sheet_final.png`, and pass that single `<Picture 1>` into every swap, animation, and still below with zero subject LoRA training. Click any preview to open the full HD MP4 with audio or lossless PNG on [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase).

| Source Painting · Leonardo da Vinci, c. 1489 | Input Character Sheet · `<Picture 1>` `dama_sheet_final.png` |
|:---:|:---:|
| <img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_painting_1489.jpg" height="230" alt="Leonardo da Vinci Lady with an Ermine 1489"> | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_sheet_final.jpg" height="230" alt="La Dama studio character sheet front back and close-up">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_sheet_final.png) |
| Public-domain oil on walnut panel · Czartoryski Museum | Single `<Picture 1>` passed to every Ref2VA swap and still below |

**Reading PSNR and SSIM:** Every quantized run is compared pixel-for-pixel against the 21 GB INT8 oracle at the exact same seed. Higher PSNR means closer to INT8, with `20 dB+` a close visual match on diffusion video and `23–26 dB` nearly indistinguishable. SSIM runs from `0.0` to `1.0`, with `0.85+` indicating tight facial and structural lock.

### 1 · Character Swap From 21 GB Down to 6 GB VRAM (`Ref2VA`)

Every row uses identical `dama_sheet_final.png`, motion guide `<Video 1>`, prompt, seed, and forced 48 kHz guide audio. The `INT8`, `W4A8`, and `6 GB Stream` columns ran on RTX 4090; the `NVFP4` column ran on a rented **NVIDIA RTX PRO 6000** with PSNR measured against the same-GPU INT8 oracle.

| Input Guide · `<Video 1>` | INT8 Oracle · 21 GB | W4A8 · 11.8 GB | 6 GB Stream | NVFP4 · 12.8 GB · PRO 6000 |
|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-steps-5s.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-steps-5s.mp4)<br>**1 · Full-Body Steps**<br>5.17 s · 124 f | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_int8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_int8.mp4)<br>4090 · Oracle<br>DiT `55.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_w4a8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_w4a8.mp4)<br>4090 · **24.46 dB**<br>DiT `73.8 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_6gb.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_6gb.mp4)<br>4090 · **21.50 dB**<br>Peak `6.0 GiB` · 0 OOM | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_nvfp4_sm120.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_nvfp4_sm120.mp4)<br>PRO 6000 · **22.23 dB**<br>DiT `36.6 s` |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-crush-3s.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-crush-3s.mp4)<br>**2 · `crush`**<br>3.0 s · 73 f | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_int8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_int8.mp4)<br>4090 · Oracle<br>DiT `27.5 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_w4a8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_w4a8.mp4)<br>4090 · **20.85 dB**<br>DiT `33.6 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_6gb.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_6gb.mp4)<br>4090 · **20.56 dB**<br>Peak `5.4 GiB` · 0 OOM | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_nvfp4_sm120.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_nvfp4_sm120.mp4)<br>PRO 6000 · **21.58 dB**<br>DiT `17.8 s` |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/drive-car-night-3s.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/drive-car-night-3s.mp4)<br>**3 · Night Car**<br>3.0 s · 73 f | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_int8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_int8.mp4)<br>4090 · Oracle<br>DiT `28.0 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_w4a8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_w4a8.mp4)<br>4090 · **26.16 dB**<br>DiT `34.4 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_6gb.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_6gb.mp4)<br>4090 · **26.15 dB**<br>Peak `6.0 GiB` · 0 OOM | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_nvfp4_sm120.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_nvfp4_sm120.mp4)<br>PRO 6000 · **30.06 dB**<br>DiT `18.2 s` |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-mountain-3s.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-mountain-3s.mp4)<br>**4 · Alpine Ridge**<br>3.0 s · 73 f | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_int8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_int8.mp4)<br>4090 · Oracle<br>DiT `27.0 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_w4a8.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_w4a8.mp4)<br>4090 · **23.65 dB**<br>DiT `41.7 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_6gb.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_6gb.mp4)<br>4090 · **23.60 dB**<br>Peak `6.0 GiB` · 0 OOM | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_nvfp4_sm120.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_nvfp4_sm120.mp4)<br>PRO 6000 · **24.80 dB**<br>DiT `17.5 s` |

Opt-in [CodecOPSD](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_codecopsd.mp4) prunes reference tokens down to `18.9 s` DiT and `25.0 s` wall, or `1.94×` faster than ComfyUI. Additional pure-Ref2VA scenes with generated 32 kHz [BigVGAN](https://arxiv.org/abs/2206.04658) audio: [Candlelit Palazzo + Live Ermine](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_palazzo_ermine_w4a8.mp4) in `24.5 s` and [Rainy Shinjuku Walk](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_tokyo_walk_w4a8.mp4) in `26.4 s`.

### 2 · Multi-Reference Videos (`<Video 1..K>`)

Repeat `--ref video1.mp4 --ref video2.mp4` to fuse up to 16 reference videos in one `Ref2VA` render, with optional per-video `:Xmp` sizing and `<Picture 1..N>` character sheets. Multi-video renders default to `--audio generate` and bind each clip's soundtrack as `<Audio 1..J>`, combining multiple speakers, languages, and motions in one pass. Append `:prompt` to any image or video `--ref` (e.g. `--ref mood.jpg:prompt` or `--ref clip.mp4:0.23mp:prompt`) for prompt-only semantic guidance without encoding VAE reference latents into the DiT sequence.

Repeat standalone audio refs like `--ref voice1.wav --ref voice2.wav` up to 16 tracks to bind discrete speaker voices as `<Audio 1..N>` in CLI order. Multi-audio renders auto-switch to `--audio generate` for two or more tracks and compose cleanly with `--window-blend warmup:4:5`: see the [two-speaker 107 f clip](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/prs/pr119/pr119_multi_audio_107f.mp4) and [windowed warmup 124 f clip](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/prs/pr119/pr119_windowed_warmup_124f.mp4). For partial dialogue locks (ComfyUI `MiniMaxH3DialogueAudioLock` parity), append `:<start>-<end>` with explicit `s` or `ms` units directly to `--audio` (e.g. `--audio voice.wav:0.4s-2.8s` or `--audio forced:400ms-2800ms` with a guide/`--canvas` video) to keep the recorded line sample-exact inside the window while regenerating ambience and SFX around it.

| `<Video 1>` | `<Video 2>` | Output · Click for MP4 With Audio |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/multi-video/cara_input_v1.gif" width="185" alt="Cara reference video 1 English">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/multi-video/cara_input_v1.mp4)<br>**Pure 2-Video · Cara**<br>English · `4.46 s` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/multi-video/cara_input_v1.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/multi-video/dama_espresso_input_v2.gif" width="185" alt="La Dama Cafe reference video 2 Italian">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/multi-video/dama_espresso_input_v2.mp4)<br>**La Dama Café**<br>Italian · `3.04 s` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/multi-video/dama_espresso_input_v2.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/multi-video/cara_and_dama_cafe_out.gif" width="290" alt="Merged 16:9 Cafe output with Cara and La Dama">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/multi-video/cara_and_dama_cafe_out.mp4)<br>**16:9 Merged Café · `71.4 s` RTX 4090**<br>Zero image sheets · both characters &amp; languages · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/multi-video/cara_and_dama_cafe_out.mp4) |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/multi-video/crush_input_v1.gif" width="185" alt="crush expression and motion reference video 1">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/multi-video/crush_input_v1.mp4)<br>**2-Video + Sheet · `crush`**<br>Expression &amp; motion · `3.04 s` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/multi-video/crush_input_v1.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/multi-video/night_car_input_v2.gif" width="230" alt="Night Car scene and lighting reference video 2">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/multi-video/night_car_input_v2.mp4)<br>**Night Car**<br>Scene &amp; lighting · `3.07 s` · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/multi-video/night_car_input_v2.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/multi-video/dama_crush_nightcar_out.gif" width="185" alt="Merged La Dama Night Car output with Italian speech">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/multi-video/dama_crush_nightcar_out.mp4)<br>**La Dama Night Car · `53.4 s` RTX 4090**<br>With [`dama_sheet_final.png`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/refs/dama_sheet_final.png) · Italian speech · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/multi-video/dama_crush_nightcar_out.mp4) |

```bash
# Pure 2-video multi-character fusion with automatic dual-voice audio generation
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref cara_input_v1.mp4:0.23mp --ref dama_espresso_input_v2.mp4:0.23mp \
  --size 1312x736 --frames 107 --seed 1489 \
  --prompt @cara_and_dama_cafe_prompt.txt -o cara_and_dama_cafe_out.mp4

# 2-video + character sheet (<Picture 1> identity + <Video 1> motion + <Video 2> scene & lighting)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref dama_sheet_final.png:0.92mp --ref crush_input_v1.mp4 --ref night_car_input_v2.mp4:0.23mp \
  --frames 73 --seed 1489 \
  --prompt @dama_crush_nightcar_prompt.txt -o dama_crush_nightcar_out.mp4

# Discrete multi-speaker standalone audio refs (<Audio 1..N>, auto-switches to --audio generate)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref speaker1.png:0.92mp --ref speaker2.png:0.92mp --ref voice1.wav --ref voice2.wav \
  --frames 107 --prompt @dialogue.txt -o dialogue.mp4
```

### 3 · Long-Video Windowing From 6 s to 60 s (`average`, `pin` & `warmup`)

Single-pass Spark sparse attention reaches `651` frames before dense fallback. For longer durations at flat VRAM, `tela` runs overlapping `--window-frames 141` context windows on MiniMax-H3's `5k+2` latent grid with `||` per-window story beats and three overlap merge modes: `average`, `pin`, and `warmup:4:5`. Append `:w0`, `:w0-2`, or `:w0,2` to any `--ref` to scope that reference and its soundtrack to specific 0-based windows while keeping `<Video K>` indices stable: see the [`:w0` windowed speech continuation MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/prs/pr118/pr118_w0_speech_continuation.mp4).

| `--window-blend average` · Parallel Joint | `--window-blend pin` · Sequential Lock + `\|\|` | `--window-blend warmup:4:5` · Warm-Up + Polish |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/warmup/dama_join12_average.gif" width="210" alt="MultiDiffusion average 15.1 s La Dama clip">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/warmup/dama_15s_average.mp4)<br>**15.1 s · 4 Windows** · `156.5 s` RTX 4090<br>Seam jump `3.08` · Parallel averaging leaks motion backward · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/warmup/dama_15s_average.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/6ef82bb/gifs/dama_arcade_20s_5win_w4a8.gif" width="210" alt="Sequential pin 20.0 s 5-window single take">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_arcade_20s_5win_w4a8.mp4)<br>**20.0 s · 5 Windows** · `15.5 GiB` VRAM · RTX 3090<br>Locks prior tail frames for multi-beat continuity · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_arcade_20s_5win_w4a8.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/warmup/dama_join12_warmup4_5.gif" width="210" alt="Sequential warmup 15.1 s La Dama clip">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/warmup/dama_15s_warmup4_5.mp4)<br>**15.1 s · 4 Windows** · **`156.5 s`** · `0` extra steps<br>Seam jump **`1.52`** · `−50.6%` · Clean Italian &amp; motion · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/warmup/dama_15s_warmup4_5.mp4) |

Flat-VRAM MultiDiffusion scaling measured on RTX 4090 at 0.92 MP:

| Duration | Frames | Windows | Peak VRAM | DiT Time | Scaling Note |
|---|---:|---:|---:|---:|---|
| `5.9 s` | `141` | `1` | `17,425 MiB` | `61.4 s` | Single-window baseline |
| `10.1 s` | `243` | `2` | `17,423 MiB` | `123.6 s` | `18.3 s` faster than full-sequence attention |
| `20.0 s` | `481` | `5` | `17,423 MiB` | `311.5 s` | `−0.01%` VRAM delta |
| `60.0 s` | `1,433` | `14` | `17,423 MiB` | `1.001×` linear | Constant VRAM · seam ratio `0.959×` |

### 4 · Native 16.82 MP Stills & `I2V + Audio`

`MiniMax-H3-Image` renders native `3552×4736` stills in 6 PDD steps at `13.2 GiB` peak VRAM on RTX 4090. Warm wall time is `16.8 s` in INT8 or `17.8 s` in W4A8, plus `0.80 s` decode with `--image-vae auto`. Dropping `ostris_h3_image_vae_fp16.safetensors` into `~/.tela/models/vae/` cuts the official 2D ViT VAE's 16 px patch seam excess by 85% to 100% at zero extra decode time, falling back automatically to `minimax_h3_image_vae_fp16` when absent.

Rows 1 to 4 pass one raw face crop, [`cara-face.png`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/cara-face.png), via `--ref` with zero LoRA, and Row 5 is pure T2I. Click any preview for the lossless PNG. The `NVFP4` column ran on a rented **NVIDIA RTX PRO 6000** in `7.3` to `8.2 s` DiT plus `0.74 s` Ostris VAE decode at `14.1` to `14.3 GiB` VRAM.

| Scene | `Ref2VA` 4 MP · W4A8 | `H3-Image` 16.82 MP · INT8 | `H3-Image` 16.82 MP · W4A8 | `H3-Image` 16.82 MP · NVFP4 · PRO 6000 |
|:---:|:---:|:---:|:---:|:---:|
| **1 · Retro Diner**<br>Cara ref | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_ref2va_w4a8_4mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_ref2va_w4a8_4mp.png)<br>4090 · 4.09 MP | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_h3image_int8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_int8_16mp.png)<br>4090 · 16.82 MP Oracle<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_h3image_w4a8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_w4a8_16mp.png)<br>4090 · **15.10 dB** · LPIPS `0.272`<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_h3image_nvfp4_16mp_sm120.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_nvfp4_16mp_sm120.png)<br>PRO 6000 · **14.46 dB** · SSIM `0.737` |
| **2 · Matcha Café**<br>Cara ref | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_ref2va_w4a8_4mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_ref2va_w4a8_4mp.png)<br>4090 · 4.09 MP | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_h3image_int8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_int8_16mp.png)<br>4090 · 16.82 MP Oracle<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_h3image_w4a8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_w4a8_16mp.png)<br>4090 · **18.09 dB** · LPIPS `0.193`<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_h3image_nvfp4_16mp_sm120.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_nvfp4_16mp_sm120.png)<br>PRO 6000 · **17.68 dB** · SSIM `0.831` |
| **3 · Golden Hallway**<br>Cara ref | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_ref2va_w4a8_4mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_ref2va_w4a8_4mp.png)<br>4090 · 4.09 MP | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_h3image_int8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_int8_16mp.png)<br>4090 · 16.82 MP Oracle<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_h3image_w4a8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_w4a8_16mp.png)<br>4090 · **15.80 dB** · LPIPS `0.367`<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_h3image_nvfp4_16mp_sm120.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_nvfp4_16mp_sm120.png)<br>PRO 6000 · **15.21 dB** · SSIM `0.686` |
| **4 · Boutique Flash**<br>Cara ref | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_ref2va_w4a8_4mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_ref2va_w4a8_4mp.png)<br>4090 · 4.09 MP | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_h3image_int8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_int8_16mp.png)<br>4090 · 16.82 MP Oracle<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_h3image_w4a8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_w4a8_16mp.png)<br>4090 · **14.26 dB** · LPIPS `0.349`<br>[Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_h3image_nvfp4_16mp_sm120.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_nvfp4_16mp_sm120.png)<br>PRO 6000 · **11.81 dB** · SSIM `0.598` |
| **5 · Golden Hallway**<br>Pure T2I | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_ref2va_w4a8_4mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_ref2va_w4a8_4mp.png)<br>4090 · 4.09 MP | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_h3image_int8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_h3image_int8_16mp.png)<br>4090 · 16.82 MP Oracle | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_h3image_w4a8_16mp.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_h3image_w4a8_16mp.png)<br>4090 · **19.84 dB** · LPIPS `0.195` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_h3image_nvfp4_16mp_sm120.jpg" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_h3image_nvfp4_16mp_sm120.png)<br>PRO 6000 · **18.58 dB** · SSIM `0.824` |

**Image-to-Video + 32 kHz BigVGAN stereo audio** animates 4 MP *La Dama* stills at `736×1024` and 73 frames on RTX 4090. Across 5 warm Dense runs, ComfyUI 0.45 INT8 averages `26.64 s` at `23.3 GiB` VRAM. `tela` INT8 averages `18.36 s` at `1.45×` speedup, and `tela` W4A8 averages `19.17 s` at `1.39×` speedup and `15.0 GiB` VRAM, saving 36% memory.

| Input 4 MP Frame | INT8 Oracle · 21 GB | W4A8 · 11.8 GB |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_milan_cafe.jpg" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_milan_cafe.png)<br>**1 · Milan Café** · [16.82 MP](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_milan_cafe_h3image_w4a8_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_int8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_int8.mp4)<br>Wall `19.6 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_w4a8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_w4a8.mp4)<br>Wall `22.0 s` · **21.64 dB** |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_tokyo_neon.jpg" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_tokyo_neon.png)<br>**2 · Tokyo Neon** · [16.82 MP](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_tokyo_neon_h3image_w4a8_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_tokyo_int8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_tokyo_int8.mp4)<br>Wall `24.8 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_tokyo_w4a8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_tokyo_w4a8.mp4)<br>Wall `22.2 s` · **19.15 dB** |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_gallery_flash.jpg" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_gallery_flash.png)<br>**3 · Art Gallery Flash** · [16.82 MP](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_gallery_flash_h3image_w4a8_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_gallery_int8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_gallery_int8.mp4)<br>Wall `18.5 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_gallery_w4a8.gif" width="210">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_gallery_w4a8.mp4)<br>Wall `21.0 s` · **24.73 dB** |

### 5 · Synchronized Talking-Head Speech & Decoder-Free `pi-H3` DWD

Audio-safe TeaCache step skipping via `--step-cache tea --step-cache-thresh 0.30` pairs with `--spark-topk 0.15 --spark-warmup 0.12` to skip 8 to 9 of 25 steps at zero extra VRAM while keeping all 51 spoken words intact.

**15.1 s single-pass UGC speech** at `736×1312` and 362 frames, 50/50 resident in `11.78 GB` FL2VA W4A8 on RTX 4090, including a Kohya `RealismSlider 0.8` LoRA and 4-step `pi-H3` DWD:

| W4A8 25-Step Base | W4A8 + Spark + Tea | + `RealismSlider 0.8` LoRA | 4-Step `pi-H3` DWD |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_avbal_w4a8_base.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_avbal_w4a8_base.mp4)<br>Wall `11m 56s` · `1.00×` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_avbal_w4a8_spark_tea.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_avbal_w4a8_spark_tea.mp4)<br>Wall **`7m 21s`** · `1.62×` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_realism08_w4a8_fast.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_realism08_w4a8_fast.mp4)<br>Wall **`7m 37s`** · `1.57×` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_pih3_4step_dwd.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_pih3_4step_dwd.mp4)<br>Wall **`~1m 51s`** · `0 VAE` |

**20.0 s and 25.0 s continuous single-pass speech** at `576×1024`, 481 and 597 frames, 50/50 resident in `11.78 GB` FL2VA W4A8 with optional [RIFLEx](https://arxiv.org/abs/2502.15894) `j=8` RoPE extrapolation:

| 20.0 s Single-Pass Stock · 481 f | 20.0 s + RIFLEx `j=8` | 25.0 s Single-Pass Stock · 597 f | 25.0 s + RIFLEx `j=8` |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1a_20s_stock.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1a_20s_stock.mp4)<br>Wall `531 s` · 62/62 words | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1b_20s_riflex.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1b_20s_riflex.mp4)<br>Wall `531 s` · 62/62 words | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1c_25s_stock.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1c_25s_stock.mp4)<br>Wall `729 s` · 78/78 words | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1d_25s_riflex.gif" width="180">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1d_25s_riflex.mp4)<br>Wall `725 s` · 78/78 words |

**Stanford `pi-H3 1.5` and [FastH3 Omni](https://huggingface.co/FastVideo/FastH3-Omni-Comfy):** Passing `--dwd-adapter` applies all 544 adapter tensors and bypasses the 2.4B Video VAE with a `5.1 s` DWD head while generating 32 kHz stereo audio. To decode through the full 2.4B Video VAE instead, pass [`pi_h3_1_5_4step_adapter`](https://huggingface.co/Lakonik/pi-H3/tree/main/pi_h3_1_5_4step_adapter) via `--lora <adapter> --sampler piflow --steps 4 --shift 12/3` without `--dwd-adapter`. FastH3 Omni checkpoints with a 32-bin PDD `audio_out` head are auto-detected on load. On RTX 3090, reference PyTorch [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) 4-step DWD runs in `56.9 s`; `tela` finishes 4-step in **`33.1 s`** for `1.73×` speedup, 2-step draft in **`22.1 s`**, and 8-step HQ in **`58.3 s`**.

| Scene · 3 s · 73 f · Audio | FL2VA + [LightX2V](https://huggingface.co/lightx2v/Minimax-h3-Turbo) 8-Step | pi-H3 2-Step DWD | pi-H3 4-Step DWD · 1.73× | pi-H3 8-Step DWD |
|:---:|:---:|:---:|:---:|:---:|
| **1 · Tokyo Alley** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_tokyo_neon_fl2va.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_tokyo_neon_fl2va.mp4)<br>DiT `65.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_tokyo_2step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_tokyo_2step.mp4)<br>DiT **`13.9 s`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_tokyo_4step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_tokyo_4step.mp4)<br>DiT **`25.1 s`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_tokyo_8step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_tokyo_8step.mp4)<br>DiT **`50.4 s`** |
| **2 · Espresso** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_espresso_macro_fl2va.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_espresso_macro_fl2va.mp4)<br>DiT `65.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_espresso_2step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_espresso_2step.mp4)<br>DiT **`13.9 s`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_espresso_4step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_espresso_4step.mp4)<br>DiT **`24.9 s`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_espresso_8step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_espresso_8step.mp4)<br>DiT **`50.5 s`** |
| **3 · Amalfi Cliffs** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_amalfi_cliffs_fl2va.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_amalfi_cliffs_fl2va.mp4)<br>DiT `65.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_amalfi_2step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_amalfi_2step.mp4)<br>DiT **`14.2 s`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_amalfi_4step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_amalfi_4step.mp4)<br>DiT **`25.3 s`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_amalfi_8step.gif" width="155">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_amalfi_8step.mp4)<br>DiT **`50.5 s`** |

### 6 · First-Frame & First/Last-Frame Conditioning (`FL2VA`)

Pass `--first-frame`, `--last-frame`, or both on any `FL2VA` checkpoint to lock the opening frame, closing frame, or both endpoints while generating synchronized motion and 32 kHz stereo audio. Passing the same image to both flags encodes it once for a seamless loop, and canvas size is inferred automatically when `--size` is omitted.

Anchor PSNR and SSIM below measure how closely the rendered start or end frame matches the input PNG after Video VAE encode and decode. All four clips ran at `736×1312` with `FL2VA` INT8 and LightX2V 8-step turbo.

| Start Keyframe · `--first-frame` | End Keyframe · `--last-frame` |
|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/fl2va_dama_start.jpg" height="230" alt="FL2VA start keyframe">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/fl2va_dama_start.png)<br>`fl2va_dama_start.png` · 736×1312 | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/fl2va_dama_end.jpg" height="230" alt="FL2VA end keyframe">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/fl2va_dama_end.png)<br>`fl2va_dama_end.png` · 736×1312 |

| First + Last · 5.17 s · 124 f | Seamless Loop · 3.04 s · 73 f | First-Only · 3.04 s · 73 f | Last-Only · 3.04 s · 73 f |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/fl2va_first_last_ugc.gif" width="180" alt="FL2VA First + Last">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/fl2va_first_last_ugc.mp4)<br>f0 **32.63 dB** · f123 **37.02 dB**<br>SSIM `0.916` / `0.956` · DiT `49.7 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/fl2va_idle_loop.gif" width="180" alt="FL2VA Seamless Loop">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/fl2va_idle_loop.mp4)<br>f0 **32.47 dB** · f72 **32.54 dB**<br>SSIM `0.914` / `0.915` · DiT `24.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/fl2va_first_only.gif" width="180" alt="FL2VA First-Only">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/fl2va_first_only.mp4)<br>f0 **32.61 dB**<br>SSIM `0.916` · DiT `22.6 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/fl2va_last_only.gif" width="180" alt="FL2VA Last-Only">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/fl2va_last_only.mp4)<br>f72 **37.09 dB**<br>SSIM `0.956` · DiT `21.9 s` |

### 7 · Reference Cache (`--ref-cache`)

Implements [Divide and Accelerate](https://arxiv.org/abs/2612.06310) ([project page](https://cornell-vailab.github.io/DnA/)) by caching reference-token KV across denoising steps on top of Spark-H3. Pass `--ref-cache dna` or `--ref-cache dna:0,3` for explicit refresh steps, or `--ref-cache auto` to engage automatically when reference tokens reach at least 35% of the sequence.

| Default · `--spark on` | `--ref-cache dna` |
|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dna_crush_fullref_spark.gif" width="260" alt="Crush 1:1 default">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dna_crush_fullref_spark.mp4)<br>**Crush 1:1** · DiT `151.9 s` · Wall `195.7 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dna_crush_fullref_refcache.gif" width="260" alt="Crush 1:1 DnA">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dna_crush_fullref_refcache.mp4)<br>**Crush 1:1** · DiT **`104.4 s`** · `1.45×` · Wall **`154.8 s`** |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dna_bridge_fullref_spark.gif" width="260" alt="Bridge 1:1 default">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dna_bridge_fullref_spark.mp4)<br>**Bridge 1:1** · DiT `147.1 s` · Wall `190.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dna_bridge_fullref_refcache.gif" width="260" alt="Bridge 1:1 DnA">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dna_bridge_fullref_refcache.mp4)<br>**Bridge 1:1** · DiT **`100.1 s`** · `1.47×` · Wall **`150.0 s`** |

Measured sequentially on RTX 3090 with `Ref2VA` INT8, 6-step Pika LoRA, `--spark on`, `736×1312`, 73 frames, and all 50 blocks resident:

| Scene | Guide Size | Ref Share | Default DiT | DnA DiT | DiT Speedup | Default Wall | DnA Wall | PSNR ↑ | SSIM ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Crush** | `0.23 MP` | `21%` | `74.34 s` | **`63.72 s`** | **`1.17×`** | `110.7 s` | **`100.1 s`** | `21.14 dB` | `0.847` |
| **Crush 1:1** | `0.92 MP` | `45%` | `151.90 s` | **`104.41 s`** | **`1.45×`** | `195.7 s` | **`154.8 s`** | `20.35 dB` | `0.838` |
| **Bridge 1:1** | `0.92 MP` | `46%` | `147.12 s` | **`100.06 s`** | **`1.47×`** | `190.9 s` | **`150.0 s`** | **`22.11 dB`** | **`0.865`** |

### 8 · Viggle Remake Character Swap & Video Editing

`--preset viggle-remake` runs [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake) checkpoints in 6 Euler steps with forced guide audio, text-only 2 fps Qwen3-VL conditioning, and Spark-H3 enabled. Calibrated 4-bit drop-in checkpoints live at [`sfumato-ai/Viggle-Remake-INT4`](https://huggingface.co/sfumato-ai/Viggle-Remake-INT4) (`11.78 GB` W4A8 for all GPUs, saving `9.1 GB` VRAM at `36.99 dB` edit and `30.07 dB` swap parity) and [`sfumato-ai/Viggle-Remake-NVFP4`](https://huggingface.co/sfumato-ai/Viggle-Remake-NVFP4) at `12.83 GB` for Blackwell.

Leave `--pins` unset for unpinned character-sheet swaps, pass `--refmod <name>` to skip character-sheet PNG encoding, or pass `--pins 12,184` to lock painted keyframes until step 4. Mix unpinned sheets with pinned keyframes using `--pins none,0`: see the [partial `--pins none,0` MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/prs/pr121/pr121_pins_none_0_4090_int8.mp4). Passing `--ref source.mp4:0.28mp` lowers guide resolution while rendering at `--size 0.57mp`, cutting total wall time by 27.5% on RTX 3090.

| Character Sheet · `<Picture 1>` | Source Guide · `<Video 1>` | `tela` Viggle Remake · `0.57 MP` · `guide:0.28mp` |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/musk_sheet.jpg" height="200" alt="Elon Musk character sheet">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/viggle/musk_sheet.jpg)<br>**1 · Elon Musk**<br>3-view turnaround sheet | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/musk_source_90f.gif" height="200" alt="Elon Musk swap source guide">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/viggle/musk_source_90f.mp4)<br>90 f · 3.75 s · `832×480` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/musk_057_g028.gif" height="200" alt="Elon Musk Viggle Remake 0.57 MP output">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/viggle/musk_057_g028.mp4)<br>RTX 3090 · **`64.5 s`** wall · `1024×576` |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/dama_sheet.jpg" height="200" alt="La Dama character sheet">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/viggle/dama_sheet.jpg)<br>**2 · La Dama · Brooklyn Bridge**<br>3-panel turnaround sheet | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/dama_bridge_source_90f.gif" height="200" alt="Brooklyn Bridge source guide">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/viggle/dama_bridge_source_90f.mp4)<br>90 f · 3.75 s · raw unmasked clip | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/dama_057_g028.gif" height="200" alt="La Dama Viggle Remake 0.57 MP output">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/viggle/dama_057_g028.mp4)<br>RTX 3090 · **`66.7 s`** wall · `576×1024` |

Pinned keyframe swaps and video edits run single-pass at 9.4 s and 226 frames inside 24 GB VRAM with all 50 DiT blocks resident:

| Source Guide · 9.4 s · 226 f | Pinned Keyframe · `<Picture 1>` | `tela` Viggle Remake · 9.4 s Single-Pass |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/pineapple_source_226f.gif" height="175" alt="Pineapple swap source">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/viggle/pineapple_source_226f.mp4)<br>**Swap · `swap-pineapple-mascot`**<br>226 f · 9.4 s · `832×480` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/pineapple_ref1.jpg" height="175" alt="Pineapple pinned keyframe 12">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/viggle/pineapple_ref1.jpg)<br>`--pins 12,184`<br>frame 12 keyframe shown | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/pineapple_pinned_226f.gif" height="175" alt="Pineapple pinned swap output">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/viggle/pineapple_pinned_226f.mp4)<br>RTX 3090 · **`193.7 s`** wall · 50/50 resident |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/edit_turbines_source_226f.gif" height="175" alt="Remove turbines edit source">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/viggle/edit_turbines_source_226f.mp4)<br>**Edit · `edit-remove-turbines`**<br>226 f · 9.4 s · `832×480` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/edit_turbines_ref1.jpg" height="175" alt="Remove turbines pinned keyframe 12">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/viggle/edit_turbines_ref1.jpg)<br>`--pins 12,190`<br>frame 12 keyframe shown | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/viggle/edit_turbines_226f.gif" height="175" alt="Remove turbines edit output">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/viggle/edit_turbines_226f.mp4)<br>RTX 3090 · **`189.3 s`** wall · 50/50 resident |

Measured on RTX 3090 with `dit=int8`, `vae-video-dec=int8`, Spark ON, 50/50 blocks resident, and 90 frames:

| Scene | Resolution | 480p · 1:1 Guide | 0.57 MP · 1:1 Guide | 0.57 MP · 0.28 MP Guide | Wall Δ vs 1:1 |
|---|---|---:|---:|---:|---:|
| **Elon Musk** | `1024×576` | `55.9 s` | `89.0 s` | **`64.5 s`** | **`−27.5%`** |
| **La Dama · Brooklyn Bridge** | `576×1024` | `58.2 s` | `92.1 s` | **`66.7 s`** | **`−27.6%`** |

```bash
# 1. Character-sheet swap at 0.57 MP (-27.5% wall time with guide:0.28mp)
tela render --preset viggle-remake \
  --checkpoint viggle_remake_swap_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref source.mp4:0.28mp --ref Musk_sheet.png --size 0.57mp --frames 90 --seed 104 \
  --prompt @prompt_sheet_swap.txt -o musk_swap.mp4

# 2. Pinned keyframe swap (use --pins none,0 to leave sheet.png unpinned and pin frame0.png at frame 0)
tela render --preset viggle-remake \
  --checkpoint viggle_remake_swap_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref source.mp4 --ref ref1.png --ref ref2.png --pins 12,184 --frames 226 --seed 0 \
  --prompt @prompt_pineapple.txt -o pinned_swap.mp4

# 3. Video editing with official edit sigma knots
tela render --preset viggle-remake \
  --checkpoint viggle_remake_edit_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --knots 1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0 \
  --ref edit_source.mp4 --ref edit_ref1.png --ref edit_ref2.png --pins 12,190 --frames 226 --seed 0 \
  --prompt @prompt_edit_remove_turbines.txt -o edit_remove_turbines.mp4
```

### 9 · Native RefMods

`tela refmod` encodes a character sheet, video clip, or voice sample through the 3D Video VAE once and saves the latent grid as a compact `.safetensors` file in `~/.tela/models/refmods/`. Future renders pass `--refmod <name>[:strength[:copies]]` at `0.0 ms` of VAE reference encoding time. Because MiniMax-H3 normalizes spatial 3D RoPE by `sqrt(H · W)`, one baked file works across both 16:9 and 9:16 outputs, stacks with community [ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod) `v1`–`v5` RefMods, and drives multi-shot `--shots` storyboards with zero weight reloads. See [`docs/refmod.md`](docs/refmod.md).

All four 1.0 MP clips below ran on RTX 4090 with `dit=w4a8` and `--spark on` from the same `389 KB` `la_dama_1mp.safetensors` baked once in `650.8 ms`. Click any preview for the full 1.0 MP MP4 with 32 kHz stereo audio.

| 1 · Pure RefMod · 16:9 | 2 · Video Inpaint + RefMod · 9:16 | 3 · Stacked `tela` + ComfyUI `v2` | 4 · 2-Shot Storyboard · `--shots` |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/dama_refmod_1mp_venice.gif" width="180" alt="Pure RefMod 1.0 MP Venice canal">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_refmod_1mp_venice.mp4)<br>`1344×768` · 73 f · **`24.4 s`**<br>`0.0 ms` ref-encode | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/dama_cafe_1mp_edit.gif" width="180" alt="Localized video inpaint 1.0 MP Milan cafe">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_cafe_1mp_edit.mp4)<br>`864×1184` · 56 f · **`24.3 s`**<br>**`42.60 dB`** outside mask · [Base](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_cafe_1mp_base.mp4) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/dama_vanellope_1mp_stack.gif" width="180" alt="La Dama and Vanellope stacked RefMods">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_vanellope_1mp_stack.mp4)<br>`1344×768` · 73 f · **`33.5 s`**<br>`la_dama_1mp` + `vanellope:0.85` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/dama_2shot_1mp.gif" width="180" alt="La Dama 2-shot 1.0 MP storyboard">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_2shot_1mp.mp4)<br>`1344×768` · 146 f · **`59.0 s`**<br>Venice → Milan · `0` reloads |

```bash
# Bake once (650.8 ms -> 389 KB v4 file in ~/.tela/models/refmods/)
tela refmod --ref dama_sheet_final.png:1.0mp --name "La Dama 1.0 MP" --concept character -o la_dama_1mp

# Reuse at 16:9, 9:16, stacked with ComfyUI-MiniMaxH3Mod, or inside --shots @storyboard.json
tela render --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --refmod la_dama_1mp --refmod vanellope_example.safetensors:0.85 \
  --size 1344x768 --frames 73 --audio generate --prompt "..." -o dama_vanellope_1mp_stack.mp4
```

### 10 · Localized Video & Image Inpainting + `--facefix`

**Localized inpainting (`--canvas` + `--mask`):** `tela` locks every untouched latent token at clean anchor `0.999` and denoises only masked tokens. Along gray feather edges, Differential Diffusion blends noise levels smoothly without a hard seam. Untouched regions hold `41–43 dB` PSNR on H.264 video and stay pixel-exact on stills at zero DiT slowdown.

**High-detail `--facefix`:** In wide shots, a distant face gets only 60–100 px of height and loses fine detail. `--facefix` finds the union bounding box of the face mask across all frames, crops and upscales it, re-renders only that crop `3–7×` faster than full-frame, and feathers it back while preserving background pixels and `--audio <base.mp4>`.

**`--mask` format:** Pass a black-and-white or grayscale PNG or MP4. `tela` reads RGB luminance scaled `0..1`, **not** the PNG alpha channel:

- **White (`255`):** edit and regenerate this region.
- **Black (`0`):** lock untouched.
- **Gray (`1..254`):** soft feathered blend via Differential Diffusion.
- **Inline modifiers:** `--mask mask.png:invert:grow=8:feather=12` flips polarity, expands the mask by 8 px, and feathers edges by 12 px.

**Localized Video Inpainting · La Dama 1.0 MP** at `864×1184` and 56 frames on RTX 4090: `24.3 s` total, `42.60 dB` outside the mask.

| Original · `--canvas` | Mask Overlay · `:feather=16` | Edited · Ermine → Ginger Kitten |
|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/dama_cafe_1mp_base.gif" width="210" alt="La Dama cafe 1.0 MP original video">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_cafe_1mp_base.mp4)<br>`864×1184` · 56 f · [Full MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_cafe_1mp_base.mp4) | <img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/overlay_ermine.jpg" width="210" alt="Ermine mask overlay"><br>6.8% of frame · white ermine path | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/refmod/dama_cafe_1mp_edit.gif" width="210" alt="La Dama cafe edited ginger kitten">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_cafe_1mp_edit.mp4)<br>Total **`24.3 s`** · **`42.60 dB`** outside · [Full MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/refmod/dama_cafe_1mp_edit.mp4) |

**Real-Video `--facefix`** on RTX 3090 with 56 frames, `dit=w4a8`, and `--refmod la_dama_1mp`. Sharpness is measured by Laplacian variance inside the face mask; outside-mask PSNR above `38 dB` looks visually identical to the input clip.

| Before · `Ref2VA` | `cv-tools` Face Mask | After · `--facefix` | Zoom A/B · Before vs `--facefix` |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/facefix/small_face_2_ref2va.gif" width="180" alt="Sunlit Courtyard Ref2VA before facefix">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/small_face_2_ref2va.mp4)<br>**Sunlit Courtyard** · `864×1088`<br>Full-frame DiT `72.3 s` · 74–104 px face | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/facefix/small_face_2_mask_bw.gif" width="180" alt="Sunlit Courtyard binary face mask">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/small_face_2_mask_overlay.png)<br>Binary mask · [Overlay PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/small_face_2_mask_overlay.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/facefix/small_face_2_facefix.gif" width="180" alt="Sunlit Courtyard after facefix">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/small_face_2_facefix.mp4)<br>Total **`20.4 s`** · DiT **`9.4 s`** · `7.7×`<br>**`41.85 dB`** outside · **`+10.3%`** sharper | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/facefix/small_face_2_zoom_sbs.gif" width="180" alt="Sunlit Courtyard 4x face zoom comparison">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/small_face_2_zoom_sbs.mp4)<br>4× Zoom · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/small_face_2_zoom_sbs.mp4) · [Contact PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/small_face_2_zoom_sbs.png) |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/facefix/face_small_ref2va.gif" width="180" alt="Shanghai Bund Night Ref2VA before facefix">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/face_small_ref2va.mp4)<br>**Shanghai Bund Night** · `736×1312`<br>Full-frame DiT `76.0 s` · audio kept | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/facefix/face_small_mask_bw.gif" width="180" alt="Shanghai Bund Night binary face mask">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/face_small_mask_overlay.png)<br>Binary mask · [Overlay PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/face_small_mask_overlay.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/facefix/face_small_facefix.gif" width="180" alt="Shanghai Bund Night after facefix">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/face_small_facefix.mp4)<br>Total **`22.2 s`** · DiT **`10.4 s`** · `7.3×`<br>**`43.06 dB`** outside · **`+3.9%`** sharper | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/facefix/face_small_zoom_sbs.gif" width="180" alt="Shanghai Bund Night 3x face zoom comparison">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/face_small_zoom_sbs.mp4)<br>3× Zoom · [MP4](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/face_small_zoom_sbs.mp4) · [Contact PNG](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/facefix/face_small_zoom_sbs.png) |

```bash
# Localized video inpainting (locks untouched pixels, preserves base clip audio via --audio)
tela render --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --canvas dama_cafe_1mp_base.mp4 --mask mask_ermine.png:feather=16 \
  --refmod la_dama_1mp --denoise 1.0 --audio dama_cafe_1mp_base.mp4 --seed 42 \
  --prompt "A fluffy ginger tabby kitten blinks on the marble cafe table beside the woman." \
  -o dama_cafe_1mp_edit.mp4

# High-detail FaceFix crop-and-paste (auto-crops mask bbox, upscales, renders, feathers back)
tela render --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --canvas base_swap.mp4 --mask face_mask_bw.mp4:feather=12 --facefix \
  --refmod la_dama_1mp --denoise 0.65 --audio base_swap.mp4 --seed 42 \
  --prompt "Close sharp portrait preserving her exact eyes, nose, lips, and natural skin texture." \
  -o base_swap_facefix.mp4
```

### 11 · Flow-Matching Samplers (`--sampler`)

`tela` ships 10 Flow-Matching samplers unified in [`models/common/sampler.cu`](native/src/models/common/sampler.cu): `lcm`, `euler`, `piflow`, `res_multistep`, `res_2s`, `er_sde`, `euler_ancestral`, `dpmpp_2m`, `dpmpp_2m_sde`, and `dpmpp_3m_sde`. All 6 Cara UGC clips below ran on RTX 4090 at `736×1312` and 22 frames with `dit=int8`, Pika 6-step `:fold`, and `seed 42`, finishing at the same `5.1 s` DiT time.

| `euler` | `er_sde` | `euler_ancestral` | `dpmpp_2m` | `dpmpp_2m_sde` | `dpmpp_3m_sde` |
|:---:|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/prs/pr141/pr141_cara22f_euler.gif" width="125" alt="euler sampler">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/prs/pr141/pr141_cara22f_euler.mp4)<br>DiT 5.1 s · Total 8.0 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/prs/pr141/pr141_cara22f_er_sde.gif" width="125" alt="er_sde sampler">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/prs/pr141/pr141_cara22f_er_sde.mp4)<br>DiT 5.1 s · Total 8.8 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/prs/pr141/pr141_cara22f_euler_ancestral.gif" width="125" alt="euler_ancestral sampler">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/prs/pr141/pr141_cara22f_euler_ancestral.mp4)<br>DiT 5.1 s · Total 8.9 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/prs/pr141/pr141_cara22f_dpmpp_2m.gif" width="125" alt="dpmpp_2m sampler">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/prs/pr141/pr141_cara22f_dpmpp_2m.mp4)<br>DiT 5.1 s · Total 10.1 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/prs/pr141/pr141_cara22f_dpmpp_2m_sde.gif" width="125" alt="dpmpp_2m_sde sampler">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/prs/pr141/pr141_cara22f_dpmpp_2m_sde.mp4)<br>DiT 5.1 s · Total 9.1 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/prs/pr141/pr141_cara22f_dpmpp_3m_sde.gif" width="125" alt="dpmpp_3m_sde sampler">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/prs/pr141/pr141_cara22f_dpmpp_3m_sde.mp4)<br>DiT 5.1 s · Total 8.9 s |

```bash
# Any of the 10 samplers (e.g. er_sde, res_2s, dpmpp_2m, dpmpp_3m_sde)
tela render --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold --spark on \
  --ref cara-face.png:0.5mp --size 736x1312 --frames 22 --audio generate --seed 42 \
  --sampler res_2s --prompt @04_cara_bed_whisper_ugc.txt -o cara_res_2s.mp4
```

### 12 · AnyFlow 2.0

`tela` natively runs [NVIDIA AnyFlow 2.0](https://github.com/NVlabs/AnyFlow) 4-step continuous-horizon distillation across `Ref2VA`, `T2VA`, `FL2VA`, and `H3-Image`. Ready-to-use Apache-2.0 weights live at [`sfumato-ai/AnyFlow2-H3-safetensors`](https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors), and upstream `.pt` checkpoints from [`dc-ai/AnyFlow2-LoRA-Collections`](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) convert directly with [`scripts/convert_anyflow2.py`](scripts/convert_anyflow2.py). Loading an AnyFlow 2.0 adapter auto-configures 4-step `euler`, `cfg=1.0`, and `shift=12/3` with zero extra block compute when `:fold`-ed, supports `--steps 4`, `6`, or `8`, and bakes into INT4 or Blackwell NVFP4 checkpoints via `tela quantize`.

All six 4-step renders below ran on RTX 4090 with `dit=int8`, `text=int8`, and `--spark on`, running `1.63–1.67×` faster DiT than 6-step Pika INT8. Click any preview for the full HD MP4 with audio:

| Full-Body Steps | `crush` | Night Car | Alpine Ridge | Cara UGC | La Dama Espresso |
|:---:|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_anyflow2_4step.gif" width="135" alt="Full-Body Steps AnyFlow 2.0 4-step">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_anyflow2_4step.mp4)<br>Total **`45.4 s`**<br>DiT **`33.4 s`** · `124 f` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_anyflow2_4step.gif" width="135" alt="crush AnyFlow 2.0 4-step">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_anyflow2_4step.mp4)<br>Total **`29.2 s`**<br>DiT **`16.8 s`** · `73 f` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_anyflow2_4step.gif" width="135" alt="Night Car AnyFlow 2.0 4-step">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_anyflow2_4step.mp4)<br>Total **`26.7 s`**<br>DiT **`17.1 s`** · `73 f` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_anyflow2_4step.gif" width="135" alt="Alpine Ridge AnyFlow 2.0 4-step">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_anyflow2_4step.mp4)<br>Total **`26.4 s`**<br>DiT **`16.6 s`** · `73 f` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/prs/pr154/cara_anyflow2_4step.gif" width="135" alt="Cara UGC AnyFlow 2.0 4-step">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/prs/pr154/cara_anyflow2_4step.mp4)<br>Total **`28.0 s`**<br>DiT **`17.6 s`** · `107 f` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/prs/pr154/dama_espresso_anyflow2_4step.gif" width="135" alt="La Dama Espresso AnyFlow 2.0 4-step">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/prs/pr154/dama_espresso_anyflow2_4step.mp4)<br>Total **`19.7 s`**<br>DiT **`11.5 s`** · `73 f` |

```bash
# 4-step Ref2VA with built-in preset (add --steps 6 or --steps 8 for higher step counts)
tela render --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 \
  --ref cara-face.png --size 736x1312 --frames 107 --audio generate --seed 42 \
  --prompt @04_cara_bed_whisper_ugc.txt -o cara_anyflow2_4step.mp4

# Optional: bake AnyFlow 2.0 into a self-contained INT4 or Blackwell NVFP4 checkpoint
tela quantize --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --lora anyflow2_h3_ref2va_33b_4step_bf16.safetensors:1.0 -o minimax-h3-ref2va-anyflow2-int4.safetensors
```

---

## Getting Started

### 1. Install the Binary

Use the one-liner in [Quick Install](#quick-install) above. Prebuilt Linux and Windows releases ship as multi-arch fatbins (`sm_86`, `sm_89`, `sm_120`) in `cu134` (CUDA 13.0+) and `cu128` (CUDA 12.8+) builds, auto-selected from `nvidia-smi` (`ffmpeg` and `ffprobe` required on `PATH`). Optional overrides: `TELA_CUDA`, `TELA_VERSION`, `TELA_INSTALL_DIR`.

<details>
<summary><strong>Manual tarball / zip download</strong></summary>

Download `tela-linux-x86_64-cu134.tar.gz` or `tela-windows-x86_64-cu134.zip` (or `-cu128` for CUDA 12.8+ drivers) from [GitHub Releases](https://github.com/sfumato-ai/tela/releases/latest):

```bash
tar -xzf tela-linux-x86_64-cu134.tar.gz -C ~/.local
export PATH="$HOME/.local/bin:$PATH"
tela doctor
```

</details>

<details>
<summary><strong>Build from source (Linux, Windows &amp; ARM64 / DGX Spark)</strong></summary>

Requires CUDA Toolkit 12.8+, CMake 3.28+, Ninja, and `g++-13`/`g++-15` on Linux or MSVC 2022 on Windows:

```bash
git clone https://github.com/sfumato-ai/tela.git && cd tela

# Local GPU build (on Ubuntu 22.04 add -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13)
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --parallel && cmake --install build --prefix ~/.local

# Optional CPU unit tests (no GPU required)
ctest --test-dir build -L cpu --output-on-failure
```

For portable release fatbins, replace `-DCMAKE_CUDA_ARCHITECTURES=native` with `-DCMAKE_CUDA_ARCHITECTURES="86;89;120"`. On Windows, run from an **x64 Native Tools Command Prompt for VS 2022**.

</details>

### 2. Download Weights (INT8 Default Stack)

`tela` resolves bare model filenames across `~/.tela/models` (`$TELA_MODELS`) first and falls back read-only to `$COMFYUI_MODELS` or `~/ComfyUI/models` with zero symlinks (`COMFYUI_MODELS=off` disables fallback; `--models <dir>` isolates one root). Need smaller downloads or tighter VRAM/RAM? See [Optional: Low-VRAM / 4-Bit Quantization](#optional-low-vram--4-bit-quantization-w4a8--blackwell-nvfp4).

```bash
export TELA_MODELS="${TELA_MODELS:-$HOME/.tela/models}"
mkdir -p "$TELA_MODELS"/{diffusion_models,text_encoders,vae,loras,refmods}

# 1. Official INT8 base stack: Qwen3-VL 32B INT8, Video VAE (INT8 convrot includes full encoder), BigVGAN Audio VAE, Ref2VA & FL2VA INT8 DiTs
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors \
  --local-dir "$TELA_MODELS"

# 2. Native 16.82 MP Image DiT (INT8) + Ostris 2D Image VAE (1.11 GB, default for stills)
huggingface-cli download Comfy-Org/MiniMax-H3-Image \
  diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors \
  --local-dir "$TELA_MODELS"
huggingface-cli download ostris/ostris_h3_image_vae \
  ostris_h3_image_vae_fp16.safetensors \
  --local-dir "$TELA_MODELS/vae"
```

### 3. Run via CLI or OpenAI-Compatible Server

> **Prompting tip:** For `Ref2VA` swaps and multi-reference videos, read the official MiniMax-H3 [Ref2VA guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md) and [Base video guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md), and pass six-section prompts via `--prompt @prompt.txt`. Templates live in [`docs/cli.md#prompting-minimax-h3`](docs/cli.md#prompting-minimax-h3).

All default commands below use full-fidelity **INT8** (`--quant dit=int8 --quant text=int8`) and `:fold` LoRAs (`0 ms` runtime overhead). Passing `--quant text=int8` explicitly keeps INT8 even if optional 4-bit text encoders are also installed on disk.

```bash
# Native 16.82 MP still with zero-shot face reference
tela render \
  --checkpoint minimax_h3_image_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --lora none --image-vae auto \
  --ref face.png:640x768 --size 3552x4736 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan." \
  -o portrait_16mp.png

# Ref2VA character swap with guide motion and audio (auto-sizes from guide when --size is omitted)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, matching motion and lighting." \
  -o swap.mp4

# FL2VA first/last-frame transition with synchronized audio (omit --last-frame for I2V, or pass the same file for a loop)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0:fold \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --first-frame start.png --last-frame end.png --frames 124 --audio generate --seed 42 \
  --prompt "Smooth handheld transition as she raises the skincare bottle toward the camera." \
  -o transition.mp4

# Persistent OpenAI-compatible HTTP server (also powers the thin ComfyUI nodes in comfyui/)
tela serve \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --listen 127.0.0.1:8765

# Synchronous image generation (/v1/images/generations)
curl -s -X POST http://127.0.0.1:8765/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Sunlit Milanese cafe portrait, 35mm f/1.8","size":"736x1024","seed":42,"response_format":"b64_json"}'

# Async video render (/v1/videos -> poll -> download /content)
JOB_ID=$(curl -s -X POST http://127.0.0.1:8765/v1/videos \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Ocean waves at golden hour","size":"736x1024","frames":73,"audio":"generate","seed":42}' | jq -r .id)
curl -s "http://127.0.0.1:8765/v1/videos/$JOB_ID/content" -o out.mp4
```

For the full `/v1/*` API (`/v1/models`, `/v1/images/edits`, `/free`), see [`docs/cli.md`](docs/cli.md#persistent-server--tela-serve). For zero-dependency ComfyUI nodes talking to `tela serve`, see [`comfyui/README.md`](comfyui/README.md).

#### API Key Authentication (`--api-key`)

`tela serve` is unauthenticated on `127.0.0.1` by default. Gate all `/v1/*`, `/free`, and `/render` routes with `--api-key <key>`, `--api-key-file <path>`, or `TELA_API_KEY` (`/health`, `/livez`, `/readyz`, and `/metrics` remain open; keys are compared in constant time and never logged):

```bash
tela serve --listen 0.0.0.0:8765 --api-key-file /etc/tela/api.key
curl -s http://127.0.0.1:8765/v1/models -H "Authorization: Bearer s3cret"   # or -H "x-api-key: s3cret"
```

#### Official Turbo / Distiller Knots

| Model / Distiller | Preset / Mode | Steps | Sampler | CFG | `--knots` / Schedule |
|---|---|---:|---|---:|---|
| **AnyFlow 2.0 Ref2VA** | `--preset anyflow2-ref2va` | `4` | `euler` | `1.0` | `1.0,0.968944,0.905660,0.705882,0.0` · auto, 6/8 steps supported |
| **AnyFlow 2.0 T2VA** | `--preset anyflow2-t2va` | `4` | `euler` | `1.0` | `1.0,0.967742,0.900000,0.666667,0.0` · auto, 6/8 steps supported |
| **Pika H3 Flex** | `Ref2VA` default | `6` | `lcm` | `1.0` | `1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0` |
| **FastH3 Omni** | 32-bin PDD | `8` | `euler` | `1.0` | Auto from checkpoint `pdd_sigmas` |
| **pi-H3 1.5** | DWD / Video VAE | `4` | `piflow` | `1.0` | Auto from `--steps 4` · `--shift 12/3` |
| **Viggle Remake** | `--preset viggle-remake` | `6` | `euler` | `1.0` | `1.0,0.990476,0.965243,0.923077,0.8,0.631579,0.0` |
| **Base MiniMax-H3** | Undistilled | `32` | `euler` | `4.5–5.0` | Auto from `--steps 32` · `--shift 6/3` video, `3/3` stills |

> **Warning (`default.txt` + `--lora`):** Omitting both `--checkpoint` and `--preset` auto-loads `presets/default.txt` (Singularity + Pika 6-step LoRA + Pika 6-step `--knots`). Passing `--lora <style>` stacks cleanly on Pika, **but passing another turbo/distilled LoRA without `--checkpoint` or `--preset` stacks two turbo LoRAs and inherits Pika's knots.** Always pass `--checkpoint <base>` or `--preset <name>`, or pass `--lora none` first, when switching distilled LoRAs.

### Documentation

- [CLI Recipes, Context Windows, Server API, Flags & Env Vars](docs/cli.md)
- [Native RefMods & Storyboards Guide](docs/refmod.md)
- [Thin ComfyUI Custom Nodes (`comfyui/`)](comfyui/README.md)
- [Performance Profiling (`nsys`, `[tela:perf]`, `perf_lint`)](docs/PERF_ENGINEERING.md)
- [Contributing & Building from Source](CONTRIBUTING.md)
- [Coding Style](docs/CODING_STYLE.md)

---

## Optional: Low-VRAM / 4-Bit Quantization (`w4a8` & Blackwell `nvfp4`)

**INT8 (`--quant dit=int8 --quant text=int8`) is the default for full fidelity.** When you want smaller downloads (`11.8 GB` vs `21.0 GB`), `34%–43%` lower VRAM, tighter host RAM, or maximum Blackwell throughput, `tela` ships optional pre-calibrated **INT4/W4A8** (all GPUs) and **Blackwell NVFP4** (`sm_120`/`sm_121`) checkpoints plus a zero-Python C++/CUDA calibrator (`tela quantize`). Note: LoRAs on pre-quantized 4-bit checkpoints use `:branch` instead of `:fold`.

```bash
# Optional universal 4-bit weights (sm_86 / sm_89 / sm_120 / sm_121)
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors \
  dit/minimax-h3-ref2va-int4.safetensors \
  dit/minimax-h3-fl2va-int4.safetensors \
  dit/minimax-h3-image-int4.safetensors \
  --local-dir /tmp/h3-int4
mv /tmp/h3-int4/text_encoders/* "$TELA_MODELS/text_encoders/"
mv /tmp/h3-int4/dit/* "$TELA_MODELS/diffusion_models/"

# Optional Blackwell-only (sm_120 / sm_121) 12.8 GB NVFP4 trio + 15.7 GB NVFP4-AWQ text encoder
huggingface-cli download sfumato-ai/MiniMax-H3-NVFP4 \
  dit/minimax-h3-ref2va-nvfp4.safetensors \
  dit/minimax-h3-fl2va-nvfp4.safetensors \
  dit/minimax-h3-image-nvfp4.safetensors \
  --local-dir /tmp/h3-nvfp4
mv /tmp/h3-nvfp4/dit/* "$TELA_MODELS/diffusion_models/"
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --local-dir "$TELA_MODELS"

# Optional W4A8 Ref2VA swap (use :branch on 4-bit checkpoints)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt @prompt.txt -o swap_w4a8.mp4

# Optional Blackwell NVFP4 / NVFP4A8 (dit=nvfp4 auto-selected; dit=nvfp4a8 adds MXFP8 activations)
tela render \
  --checkpoint minimax-h3-ref2va-nvfp4.safetensors --quant dit=nvfp4a8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt @prompt.txt -o swap_nvfp4a8.mp4
```

### Checkpoints (INT8 Defaults & Optional 4-Bit)

| Checkpoint | Size | Precision | Arch | Calibration & Role |
|---|---:|---|---|---|
| [`minimax_h3_ref2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3) | `21.0 GB` | `dit=int8` *(default)* | All | Official Ref2VA INT8 oracle for swaps, multi-ref, and I2V |
| [`minimax_h3_fl2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3) | `21.0 GB` | `dit=int8` *(default)* | All | Official FL2VA INT8 oracle for T2V, LightX2V 8-step turbo, and [`pi-H3 1.5`](https://huggingface.co/Lakonik/pi-H3) |
| [`minimax_h3_image_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | `21.0 GB` | `dit=int8` *(default)* | All | Official native 8–16 MP H3-Image INT8 oracle |
| `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors` | `21.0 GB` | `dit=int8` *(default)* | All | Singularity v1.3 Ref2VA INT8 oracle (used by `presets/default.txt`) |
| [`viggle_remake_swap_pruned_int8_convrot.safetensors`](https://huggingface.co/Viggle/Viggle-Remake/blob/main/int8/viggle_remake_swap_pruned_int8_convrot.safetensors) | `21.0 GB` | `dit=int8` *(default)* | All | Official [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake) 6-step sheet and pinned keyframe swap |
| [`viggle_remake_edit_pruned_int8_convrot.safetensors`](https://huggingface.co/Viggle/Viggle-Remake/blob/main/int8/viggle_remake_edit_pruned_int8_convrot.safetensors) | `21.0 GB` | `dit=int8` *(default)* | All | Official [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake) 6-step pinned keyframe video editing |
| [`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3) | `27.14 GB` | `text=int8` *(default)* | All | Official Qwen3-VL 32B INT8 text/vision encoder oracle |
| [`ideogram_4.6_int8_convrot.safetensors`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) | `9.0 GB` | `dit=int8` *(default)* | All | Official [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) 9.3B INT8-ConvRot DiT (`2.20 s` 1K, `11.98 s` 2K) |
| [`ideogram_4.6_bf16.safetensors`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) | `18.0 GB` | `dit=bf16` *(opt)* | All | Official Ideogram 4.6 dev BF16 DiT (native BF16 or on-the-fly ConvRot-256 INT8) |
| [`qwen3vl_8b_int8_convrot.safetensors`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) | `8.8 GB` | `text=int8` *(default)* | All | Official Qwen3-VL-8B INT8 text encoder for Ideogram 4.6 dev (13-layer taps) |
| [`minimax-h3-ref2va-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-ref2va-int4.safetensors) | `11.77 GB` | `dit=w4a8` *(opt)* | All | Full-Hessian HSVDQuant + Hadamard-GPTQ of `Singularity v1.3` for Ref2VA and I2V |
| [`minimax-h3-fl2va-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-fl2va-int4.safetensors) | `11.78 GB` | `dit=w4a8` *(opt)* | All | Audio+Video balanced Full-Hessian quant of `FL2VA`; 50/50 resident on 24 GB up to 25 s |
| [`minimax-h3-image-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-image-int4.safetensors) | `11.79 GB` | `dit=w4a8` *(opt)* | All | Native 8–16 MP T2I and `--ref` Full-Hessian quant · `−59.7%` Hessian error · `13.1 GiB` VRAM |
| [`minimax-h3-ref2va-nvfp4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4/blob/main/dit/minimax-h3-ref2va-nvfp4.safetensors) | `12.83 GB` | `dit=nvfp4` *(opt)* | `sm_120`/`121` | Full-Hessian Schur-Replay + rank-32 SVDQuant Ref2VA · `24.67 dB` mean PSNR |
| [`minimax-h3-fl2va-nvfp4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4/blob/main/dit/minimax-h3-fl2va-nvfp4.safetensors) | `12.83 GB` | `dit=nvfp4` *(opt)* | `sm_120`/`121` | Full-Hessian Schur-Replay + rank-32 SVDQuant FL2VA for T2V, first/last-frame, and speech |
| [`minimax-h3-image-nvfp4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4/blob/main/dit/minimax-h3-image-nvfp4.safetensors) | `12.84 GB` | `dit=nvfp4` *(opt)* | `sm_120`/`121` | Full-Hessian Schur-Replay + rank-32 SVDQuant H3-Image · `7.3–8.2 s` DiT at 16.82 MP |
| [`viggle-remake-swap-int4.safetensors`](https://huggingface.co/sfumato-ai/Viggle-Remake-INT4/blob/main/dit/viggle-remake-swap-int4.safetensors) | `11.78 GB` | `dit=w4a8` *(opt)* | All | Calibrated [Viggle Remake](https://huggingface.co/sfumato-ai/Viggle-Remake-INT4) swap · `30.07 dB` vs INT8 · `−9.1 GB` VRAM |
| [`viggle-remake-edit-int4.safetensors`](https://huggingface.co/sfumato-ai/Viggle-Remake-INT4/blob/main/dit/viggle-remake-edit-int4.safetensors) | `11.78 GB` | `dit=w4a8` *(opt)* | All | Calibrated [Viggle Remake](https://huggingface.co/sfumato-ai/Viggle-Remake-INT4) video edit · `36.99 dB` vs INT8 |
| [`viggle-remake-swap-nvfp4.safetensors`](https://huggingface.co/sfumato-ai/Viggle-Remake-NVFP4/blob/main/dit/viggle-remake-swap-nvfp4.safetensors) | `12.83 GB` | `dit=nvfp4` *(opt)* | `sm_120`/`121` | Blackwell calibrated [Viggle Remake](https://huggingface.co/sfumato-ai/Viggle-Remake-NVFP4) swap |
| [`viggle-remake-edit-nvfp4.safetensors`](https://huggingface.co/sfumato-ai/Viggle-Remake-NVFP4/blob/main/dit/viggle-remake-edit-nvfp4.safetensors) | `12.83 GB` | `dit=nvfp4` *(opt)* | `sm_120`/`121` | Blackwell calibrated [Viggle Remake](https://huggingface.co/sfumato-ai/Viggle-Remake-NVFP4) video edit |
| [`qwen3vl_32b_minimax_h3_int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors) | `14.73 GB` | `text=w4a8` *(opt)* | All | Universal 4-bit Qwen3-VL 32B · `0.999951` cos · `0.49–0.58 s` pinned encode |
| [`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) | `15.69 GB` | `text=nvfp4a8` *(opt)* | `sm_120`/`121` | Official `Comfy-Org` NVFP4-AWQ Qwen3-VL 32B · `0.260 s` encode · `0.999904` cos |

Audio tokens make up roughly 1% of MiniMax-H3's joint sequence, so video-only calibration misses `25×–52×` SwiGLU outliers in `blocks.41..49.mlp.fc2`. Balancing trace-normalized video and audio Hessians (`H_bal = H_v/tr(H_v) + 0.15·H_a/tr(H_a)`) and ratio-capped [`h3-act-scales.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/calibration/h3-act-scales.safetensors) cuts FL2VA audio Hessian error by `68.7%`.

### Native C++/CUDA Calibration (`tela quantize`)

Bundled activation scales in `native/assets/` (`h3-act-scales.safetensors` and `h3-image-act-scales.safetensors`) are selected automatically by checkpoint modality. For exact empirical `[K × K]` Hessians `H = E[X^T X]`, capture with `--capture-hessians <dir>` (`< 1 GB` extra VRAM, multi-run accumulative, auto-splits `<dir>/video/` and `<dir>/audio/`) using starter prompts in [`docs/calibration/`](docs/calibration/), then pass `--hessians <dir>` to `tela quantize`:

```bash
# 1. Fast zero-dataset calibration (~30 s on RTX 4090 for INT4/W4A8; ~19 s on RTX PRO 6000 for NVFP4)
tela quantize --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors -o my-ref2va-int4.safetensors
tela quantize --format nvfp4 --in minimax_h3_image_pruned_int8_convrot.safetensors -o my-image-nvfp4.safetensors

# 2. Optional: capture empirical Hessians and run native FP64 Cholesky Full-Hessian GPTQ
while IFS= read -r p; do
  [[ -z "$p" || "$p" == \#* ]] && continue
  tela render --checkpoint minimax_h3_image_pruned_int8_convrot.safetensors \
    --quant dit=int8 --quant text=int8 \
    --capture-hessians ./calib_hessians --frames 1 --size 1024x1024 --prompt "$p" -o /tmp/calib.png
done < docs/calibration/image_prompts.txt

tela quantize --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --hessians ./calib_hessians -o my-ref2va-full-hessian-int4.safetensors
tela quantize --format nvfp4 --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --hessians ./calib_hessians -o my-ref2va-full-hessian-nvfp4.safetensors
```

---

## Architecture

Everything in `tela` is written from scratch in C++20 and CUDA with zero register spills, zero compiler warnings, zero `scripts/perf_lint.py` violations, and full ASan/UBSan/TSan and GPU L0 test coverage in `native/tests`.

- **Memory and zero-OOM streaming:** 2 MiB hugepage-aligned pinned rings stream DiT blocks, Qwen3-VL, Video VAE, and `:ref` LoRAs at `26.9 GB/s` on RTX 4090 and `24.0 GB/s` on RTX 3090. A Roofline VRAM planner, linear-ring streaming, head-group QKV slicing, and sharded NVMe `O_DIRECT` spillover fit the 54B stack under `2.82 GiB` VRAM and `3.57 GiB` host RAM. A CUDA Driver VMM heap reclaims `12.69 GiB` on `POST /free` and restores in `473 ms`.
- **Quantization and tri-mode LoRA:** Full-Hessian [SVDQuant](https://arxiv.org/abs/2411.05007)-style rank-32 residuals, [QuaRot](https://arxiv.org/abs/2404.00456)/[SpinQuant](https://arxiv.org/abs/2405.16406) rotations, and Group-ActOrder GPTQ run natively alongside `:fold`, `:branch`, and `:ref` LoRAs plus a zero-dependency `tela quantize` calibrator.
- **Custom CUDA kernels:** Native PTX `W4A8` GEMM using `mma.m16n8k32.s32.s8.s8` with 9-instruction SWAR `s4→s8` unpack, fused `AdaLN + Residual + Smooth + H_256 + Quant + lora_down`, and L2-adaptive CTA swizzling across `sm_86` and `sm_89`.
- **Attention and caching:** [SageAttention2](https://arxiv.org/abs/2411.10958) FP8/INT8, FlashAttention-2, Spark-H3 Landmark-Tree block-sparse attention, H.264 CodecOPSD and PCRG reference-token pruning, audio-safe TeaCache, and MMSE-damped [TaylorSeer](https://arxiv.org/abs/2503.06923).
- **Codecs and terminal UX:** Seam-free 2D pixel-feathered ViT3D Video VAE decoding, native 24-layer FP16 2D Image VAE, decoder-free `SolH3DWDHead` matching PyTorch at `51.72 dB`, halo-chunked BigVGAN/DAC audio, streaming `mmap` Qwen3-VL 32B, and an inline Kitty Graphics HUD.

---

## ComfyUI Integration

- **Available now — Thin ComfyUI Nodes ([`comfyui/`](comfyui/README.md)):** Zero-dependency `TelaImageRender` and `TelaVideoRender` nodes using Python stdlib `urllib` only, talking to a local or remote `tela serve` over OpenAI-compatible `/v1/*` endpoints. Symlink `comfyui/` into `ComfyUI/custom_nodes/tela-comfyui` with no `pip install`.
- **Coming soon — Native `ComfyUI-Tela` C ABI Loader:** Brings `11.77 GB` MiniMax-H3 quantized checkpoints directly into ComfyUI with no `nvcc` and no `libtorch` via a prebuilt pure-CUDA `libtela_w4a4.so` / `tela_w4a4.dll` with native `LoraLoader` and `rgthree` support.

| ComfyUI Loader · RTX 4090 · 3 s · 73 f · 0.50 MP + Pika LoRA | Model VRAM | Peak VRAM | Peak Δ | PSNR vs INT8 | Unload Leak |
|---|---:|---:|---:|---:|---:|
| ComfyUI `UNETLoader` INT8 · `Singularity v1.3` | `20.97 GB` | `23.76 GB` | base | baseline | — |
| **`ComfyUI-Tela` W4A8 High Quality** | **`11.77 GB`** | **`17.48 GB`** | **`−6.29 GB`** | **`28.55 dB`** | **`0 B`** |

---

## Sources

<details>
<summary><strong>Papers, Models &amp; Tools Referenced</strong></summary>

| Paper / Project | Reference | Usage in `tela` |
|---|---|---|
| **MiniMax-H3 & H3-Image** | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | 50-block 20B Ref2VA/FL2VA/Image DiT, 2.4B ViT3D Video VAE, 2D Image VAE, BigVGAN Audio VAE |
| **Ideogram 4.6 dev & Flux.2 VAE** | [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) | 34-layer 9.3B single-stream DiT (`D=256`, 12-step CFG-free Euler), Qwen3-VL-8B 13-layer taps, Flux.2 32-ch VAE, `--snapback` |
| **Ostris 2D Image VAE** | [ostris/ostris_h3_image_vae](https://huggingface.co/ostris/ostris_h3_image_vae) | Default `--image-vae auto` 2D FP16 decoder eliminating 16 px ViT patch seams at zero extra decode cost |
| **HSVDQuant** | [`arXiv:2610.11315`](https://arxiv.org/abs/2610.11315) | Coupled Hadamard + low-rank SVD quantization with `g=256`, `r=32`, `T=3` alternating deflation |
| **SVDQuant / Nunchaku** | [`arXiv:2411.05007`](https://arxiv.org/abs/2411.05007) | Rank-32 BF16 residual branch absorbing activation outliers alongside INT4 and Blackwell NVFP4 GEMMs |
| **GPTQ & Schur Replay** | [`arXiv:2210.17323`](https://arxiv.org/abs/2210.17323) · [`arXiv:2609.36654`](https://arxiv.org/abs/2609.36654) | Native C++ empirical Hessian `H = E[XᵀX]` error compensation for Group-ActOrder INT4 and `4/6`-aware NVFP4 |
| **Four Over Six** | [`arXiv:2512.02010`](https://arxiv.org/abs/2512.02010) | Activation-weighted Blackwell `NVFP4` block-16 `UE4M3` scale selection |
| **SmoothQuant, AWQ & H-Scale** | [`arXiv:2211.10438`](https://arxiv.org/abs/2211.10438) · [`arXiv:2306.00978`](https://arxiv.org/abs/2306.00978) · [`arXiv:2608.28113`](https://arxiv.org/abs/2608.28113) | Scale-invariant channel migration and diagonal second-order scale search inside `tela quantize` |
| **QEffect** | [`arXiv:2609.23536`](https://arxiv.org/abs/2609.23536) | Bitwise-exact static-shape CUDA Graph state and resource capture contracts for `--cuda-graph` |
| **QuaRot & SpinQuant** | [`arXiv:2404.00456`](https://arxiv.org/abs/2404.00456) · [`arXiv:2405.16406`](https://arxiv.org/abs/2405.16406) | Online Walsh-Hadamard `H_256` and ConvRot channel rotations suppressing outliers before quantization |
| **Spark-H3 & SpargeAttn** | [`arXiv:2611.24256`](https://arxiv.org/abs/2611.24256) · [`arXiv:2502.18137`](https://arxiv.org/abs/2502.18137) | Adaptive block-sparse attention with Landmark-Tree reblocking and Stage-2 PV-Skip |
| **SageAttention & SageAttention2** | [`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367) · [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958) | Full-rate FP8 `mma.m16n8k32.f16.e4m3` P·V on `sm_89` and tile-median-centered INT8 P·V on `sm_86` |
| **FlashAttention-2** | [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691) | `<48 KB` SMEM online-softmax tiled dense attention and block-sparse Stage-2 kernels |
| **TeaCache & TaylorSeer** | [`arXiv:2411.19108`](https://arxiv.org/abs/2411.19108) · [`arXiv:2503.06923`](https://arxiv.org/abs/2503.06923) | Audio-safe `x0`-space step skipping and MMSE-damped feature forecasting for 25-step Euler |
| **Spectral Tracing & SPEED** | [`arXiv:2612.12113`](https://arxiv.org/abs/2612.12113) · [`arXiv:2605.18736`](https://arxiv.org/abs/2605.18736) | Coarse-to-fine 2D DCT latent diffusion with spectral noise expansion via `--spectral` |
| **RIFLEx** | [`arXiv:2502.15894`](https://arxiv.org/abs/2502.15894) | Training-free intrinsic-frequency RoPE extrapolation tested on 20 s and 25 s continuous speech |
| **Decoding Without a Decoder · `pi-H3 1.5`** | [`arXiv:2611.22287`](https://arxiv.org/abs/2611.22287) · [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3) · [Lakonik/ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) | Native C++/CUDA 8-block `SolH3DWDHead` plus `pi-H3 1.5` `piflow` schedule bypassing the 2.4B Video VAE |
| **On-Policy Codec Distillation · `CodecOPSD`** | [`arXiv:2611.31184`](https://arxiv.org/abs/2611.31184) · [HikariDawn/CodecOPSD-H3-Ref2VA](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA) · [demo Space](https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Ref2VA) · [Kiteretsu77/CodecOPSD](https://github.com/Kiteretsu77/CodecOPSD) | Optional `--ref-tokens codec`: H.264 motion-vector and residual pruning plus `:ref` LoRA |
| **MultiDiffusion** | [`arXiv:2302.08113`](https://arxiv.org/abs/2302.08113) | Overlapping temporal context windows with pyramid blending for 10 s to 60 s+ constant-VRAM video |
| **LCM & Rectified Flow / FlowMatch** | [`arXiv:2310.04378`](https://arxiv.org/abs/2310.04378) · [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003) | Distilled 6/8-step LCM sampler, 25-step FlowMatch Euler + CFG, dual-clock shifted sigma schedules |
| **Qwen3-VL 32B** | [Qwen / Qwen3-VL](https://huggingface.co/Qwen) | Bare-metal C++/CUDA streaming multimodal text/vision encoder with `<Picture 1..N>` KV prefix cache |
| **BigVGAN** | [`arXiv:2206.04658`](https://arxiv.org/abs/2206.04658) | Chunked native C++/CUDA audio neural vocoder producing 32 kHz stereo AAC output |
| **Kitty Graphics Protocol** | [sw.kovidgoyal.net/kitty/graphics-protocol](https://sw.kovidgoyal.net/kitty/graphics-protocol/) | Zero-dependency inline RGB24 terminal rendering using `a=T,f=24` |
| **NVIDIA AnyFlow 2.0** | [NVlabs/AnyFlow](https://github.com/NVlabs/AnyFlow) · [dc-ai/AnyFlow2-LoRA-Collections](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) · [`sfumato-ai/AnyFlow2-H3-safetensors`](https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors) | Apache-2.0 4-step continuous-horizon basis distillation via `--preset anyflow2-ref2va` and `--preset anyflow2-t2va` |
| **Pika Flex & LightX2V Turbo LoRAs** | [Pika-Labs/Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex) · [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) | 6-step Pika Ref2VA and 8-step LightX2V FL2VA distilled LoRAs |
| **Viggle Remake** | [Viggle/Viggle-Remake](https://huggingface.co/Viggle/Viggle-Remake) | 6-step character-sheet swap, pinned keyframe swap, and video editing via `--preset viggle-remake` |
| **ComfyUI-MiniMaxH3Mod** | [Luisacaotica/ComfyUI-MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod) | `v1`–`v5` RefMod `.safetensors` schema and on-manifold blur weakening via `tela refmod` and `--refmod` |
| **Sfumato INT4, NVFP4 & Showcase** | [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) · [`sfumato-ai/MiniMax-H3-NVFP4`](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4) · [`sfumato-ai/Viggle-Remake-INT4`](https://huggingface.co/sfumato-ai/Viggle-Remake-INT4) · [`sfumato-ai/Viggle-Remake-NVFP4`](https://huggingface.co/sfumato-ai/Viggle-Remake-NVFP4) · [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase) | Pre-calibrated Full-Hessian INT4/W4A8 and Blackwell NVFP4 checkpoints, plus full-HD showcase media |
| ***Lady with an Ermine*, c. 1489** | Leonardo da Vinci · Public Domain · Wikimedia Commons | Reference painting for zero-shot multi-modality verification |

</details>

---

## License

`tela` is licensed by **ScrapeGraphAI Inc. (Sfumato AI)** under the **[Business Source License 1.1](LICENSE)** (`BUSL-1.1`), converting automatically to **Apache-2.0** four years after each version's release date.

- **Free for personal, academic, non-production, and small-business use:** Individuals, accredited academic/non-profit researchers, non-production evaluation/benchmarking (for any organization), and solo operators or companies with **Total Finances < USD $1,000,000** (consolidated TTM/FY gross revenue, cumulative external funding, or annual operating budget) may use `tela` in production free of charge — including embedded inside their own applications — with a **60-day grace period** if they grow past $1M.
- **Commercial License required for:** Organizations with **Total Finances >= USD $1,000,000** using `tela` in production, white-label/managed hosting on behalf of `>= $1M` entities, or standalone general-purpose hosted inference APIs competing with Sfumato AI.
- **Third-party notices & weights:** Vendored library and runtime notices are documented in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). Pretrained model weights (`MiniMax-H3`, `MiniMax-H3-Image`, `Viggle-Remake`, `Qwen3-VL-32B`, `Ostris 2D Image VAE`, `pi-H3`, community LoRAs, etc.) are not covered by `tela`'s license and remain subject to their respective upstream licenses.
- **Contributing:** All external pull requests require signing the [Sfumato AI CLA](CLA.md) (see [CONTRIBUTING.md](CONTRIBUTING.md)).

### Commercial Licensing & Enterprise

Running open video, image, or audio models in production and need a commercial license, custom model/quantization kernels (INT4 / W4A8 / Blackwell NVFP4), or direct engineering support?

- **Email:** [enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com)
- **Book a licensing call:** [calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license)

Built by **Sfumato AI** at [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela).
