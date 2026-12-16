# `tela` Agent Instructions

> **External contributor or coding agent?** Start with **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## Read First

Before editing `native/src/` or `native/apps/`, read:
1. **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — C++20/CUDA architecture, Code Judo, layer boundaries, RAII, Windows invariants.
2. **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — `[tela:perf]`, `perf_lint.py`, `nsys`, and `ncu`.

## House Personas

C++/CUDA personas read `docs/CODING_STYLE.md` first (never external coding/style skills under `~/.agents/skills/...`) and run repo-local scripts; maintainer loop agents still use `local-artifacts` for `/gh-check`.

| Agent | Use When |
| :--- | :--- |
| **[FUCKING_BIG_DICK_BUILDER](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md)** | Default C++20/CUDA implementation & visual verification standard. |
| **[BIG_CHIEF_UNSLOP](docs/HOUSE/BIG_CHIEF_UNSLOP.md)** | Pre-PR / pre-merge structural & hygiene audit. |
| **[GENERAL_OF_PRS](docs/HOUSE/GENERAL_OF_PRS.md)** | External PR gatekeeper, scorer (`0–10`), & merge router. |
| **[THE_ISSUE_SURGEON](docs/HOUSE/THE_ISSUE_SURGEON.md)** | Issue triage, Iron Repro Law, and Anti-Band-Aid fixes. |
| **[AUDITOR_CODE_SIMPLICITY](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md)** | Spec/architecture panel (run in parallel with Maintainability + Extensibility before coding). |
| **[AUDITOR_CODE_MAINTAINABILITY](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md)** | Single source of truth, RAII, atomic commits, CUDA/thread safety. |
| **[AUDITOR_CODE_EXTENSIBILITY](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md)** | Multi-model boundaries, Rule of Two, C ABI, Windows portability. |
| **[ROOFLINE_WARLORD](docs/HOUSE/ROOFLINE_WARLORD.md)** | Any `.cu`/`.cuh` kernel edit: Cold-L2 Graph `% SOL`, `0` hot spills, `check_cuda_sanitizers.py`. |
| **[THE_SEGFAULT_BUTCHER](docs/HOUSE/THE_SEGFAULT_BUTCHER.md)** | Adversarial bug hunts, live `nsys`/`perf`/`compute-sanitizer`, OOM/race audits. |
| **[PROFESSOR_LOOP_PROMPT](docs/HOUSE/PROFESSOR_LOOP_PROMPT.md)** | Autonomous maintainer GitHub/`/gh-check` loop, workstation locks (`sfumato-guard`, `3090`), & post-merge cleanup. |

## Single-Source-of-Truth Runbooks

- **Pre-PR loop, Model-Agnostic Placement, Build & Local Gates:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Visual vs. Non-Visual Paths (fail-closed) & Escalation Matrix:** [docs/HOUSE/GENERAL_OF_PRS.md](docs/HOUSE/GENERAL_OF_PRS.md)
- **Structural Audit Trigger & Blocker Ratings:** [docs/HOUSE/BIG_CHIEF_UNSLOP.md](docs/HOUSE/BIG_CHIEF_UNSLOP.md)
- **Canonical Visual Gate & H3 Prompt Gate:** [docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md#canonical-visual-gate)
- **Maintainer Autonomous Loop, `gh_poll.py`, Workstation Locks & Post-Merge Cleanup:** [docs/HOUSE/PROFESSOR_LOOP_PROMPT.md](docs/HOUSE/PROFESSOR_LOOP_PROMPT.md)

## Audience-Split Explanations

- **Francesco chat, `/gh-check`, & user issue replies:** Proactive plain first-year CS English (~150–250 words; zero ML/CUDA jargon, raw math, or `file:line`; define proper names like `Spark` inline once).
  Cover 4 beats in order: (1) What works today, (2) The problem, (3) What this changes, (4) What it buys & tradeoffs.
- **Technical reviews (`GENERAL_OF_PRS`, `BIG_CHIEF_UNSLOP`, PR proofs):** Keep exact `file:line`, CLI flags, and measured metrics.

## User-Facing Documentation Writing Style

Applies to every public README, HuggingFace model or dataset card, `docs/` page, changelog, and release note across `sfumato-ai/` repos:

- **Zero parenthesis walls:** Never stack inline `(...)` asides inside prose, headings, or table cells. If a detail matters, give it its own short sentence or table column; otherwise cut it.
- **Direct, concise human prose:** Lead with what the tool or model does, a copy-pasteable quickstart, and measured numbers. Skip throat-clearing, marketing hype, and repeating the same point twice.
- **No AI clichés or filler:** Cut words like "seamlessly", "comprehensive", "robust", "cutting-edge", "leverages", "delves into", and "state-of-the-art" unless backed by a measured metric. Avoid nested em-dashes and stacked qualifiers.
- **Show exact reproducible commands and clean tables:** Put real verbatim CLI commands and before/after metric tables front and center so a reader can verify results in one scan.
- **Consistent visual presentation:** Match banner dimensions, badge style, and repo layout across `sfumato-ai/` repositories.

## Mandatory Visual Inspection Law (Zero-Lie Rule)

Every agent touching a model, kernel, sampler, VAE, quantizer, or visual feature **MUST open and inspect the actual rendered frames itself** — never claim "clean", "works", or approve from metrics, subagent summaries, or zoomed-out contact sheets:

1. **Open the real media + 1:1 crops:** Open the playable `.mp4` (or full `.png`) directly via `read_file`, **and** crop & open **1:1 native-resolution crops of faces, eyes, hands, held objects, and fine edges at start (`f0`), middle, and end**.
2. **Defect checklist (ANY hit = FAIL / HOLD, zero exceptions):** zombie/dead/asymmetrical eyes; hollow, melted, or plastic faces; doubled/ghosted headbands, eyebrows, or hairlines; smeared, extra, or melted fingers/hands/held objects; Frame-0 blowup, color inversion, or fried highlights; block/mosaic/speckle artifacts; temporal flicker or warping backgrounds; softness, desaturation, or audio/lip-sync drift vs baseline or official PyTorch reference.
3. **Strict 1:1 Model-Port Fidelity Law (NEVER Re-Invent Architecture):** When porting an existing model (spec, builder, or debugger), **NEVER** invent or swap in custom stages, bridges, samplers, schedulers, resizers, normalizers, or post-processing workarounds (e.g., never invent an `rgb_reencode` bridge when upstream uses `latent_trilinear`, never alter CFG/noise schedules/letterboxing). First read the upstream repo's **README, PRs, Issues, and inference code**, match the official implementation **1:1 tensor-for-tensor across the entire end-to-end pipeline** (tokenizer/prompt → text/ref encoders → every diffusion step → stage handoffs/refiner → VAE decode → RGB) in BF16 BEFORE touching quantization or optimization. If output looks wrong, prove it by diffing tensors against official upstream on identical inputs — never paper over a bug with an invented hack.
4. **`/gh-check` publishing law (NON-NEGOTIABLE):** Every visual/render section on `/gh-check` **MUST** carry an explicit top badge (**`FINAL RENDER`** or **`DEBUG EXPERIMENT`** — never mix them, never put `✅` on anything with a visible defect) and **these 5 mandatory plain-English lines in exact order at the very top of the section (directly above the media)** (non-visual / Gate 0 / issue decision sections use the 4-beat summary above with no `FINAL RENDER` / `DEBUG EXPERIMENT` badge):
   - **`What it is:`** 1 plain-English sentence (zero ML/CUDA jargon) explaining what this PR, feature, or model actually is.
   - **`What problem it solves:`** 1 plain-English sentence explaining what was broken, missing, or slow before and why it matters.
   - **`Exact config & timings:`** exact engine/model/quant/VAE/resolution/duration/wall time/speedup/VRAM.
   - **`What is being tested:`** what the renders compare or prove.
   - **`1:1 crop & video verdict:`** every defect observed after opening the real `.mp4`/`.png` + 1:1 start/mid/end crops (or `0 defects on 1:1 start/mid/end crops`).

## Mandatory Quantization & Calibration Law

Every agent or contributor capturing Hessians, exporting 4-bit weights (`INT4` / `NVFP4`), or publishing quantized model cards **MUST follow these rules without exception**:

1. **Calibrate every checkpoint on its own weights (NEVER transfer Hessians):** Each model, variant, or fine-tune (e.g., Official Base `minimax_h3_ref2va`, `fl2va`, `h3-image`, `Viggle-Remake`, `Singularity`) **MUST** run `--capture-hessians <fresh_dir>` directly against that exact checkpoint (and folded LoRA, if baking one). Reusing Hessians from a fine-tune on a base checkpoint (or vice versa) causes `+2.5–3.0 dB` audio loudness drift and is strictly forbidden.
2. **Use the public calibration suite (`sfumato-ai/tela-calibration-suite`):** Calibrate audio-video DiT checkpoints across the full **64-clip AV corpus** (`>= 100k` audio tokens) and image DiT checkpoints across the **32-still corpus** from [`sfumato-ai/tela-calibration-suite`](https://huggingface.co/datasets/sfumato-ai/tela-calibration-suite) — never 2–4 ad-hoc prompts.
3. **Default recipe (`K=0`):** Export pure 4-bit (`K=0`, zero kept INT8 blocks) with **`--av-lambda 0.25`** for `--format int4` (W4A8) and **`--av-lambda 0.35`** for `--format nvfp4`. `--keep-int8-blocks` is an optional power-user flag (verified bug-free via `K=49` convergence, but partial mid-block subsets like `K=8` can introduce `+1.5–2.8 dB` whisper loudness drift via non-monotonic 6-step error cancellation).
4. **True-parent audio + visual audit & mandatory HF model cards:** Measure every export apples-to-apples against its exact INT8/BF16 parent on locked canonical scenes (`Cara` speech + whisper + `2 · crush` forced/gen) across video (eye-checked 1:1 512px crops, PSNR/SSIM) and audio (`|ΔdBFS| <= 1.0 dB`, `env_r`, `MR-STFT`, spectral centroid `<= ±6%`). Every published HuggingFace quantized model card **MUST** include the exact verbatim `tela render --capture-hessians` and `tela quantize` CLI commands used to produce each file, the BEFORE vs AFTER error table, and a link to `sfumato-ai/tela-calibration-suite`.

## Pre-Merge Gates & Code Discipline

- **Single-command verification gate (SSOT):** Run **`python3 scripts/premerge_gate.py --build build --mode <lint|cpu|gpu|auto>`** (`lint`: `style_scan --strict`, `perf_lint --strict`, all `scripts/test_*.py`, `comfyui` unittest; `cpu`: `lint` + 0-skip `ctest -L cpu` under `CUDA_VISIBLE_DEVICES=""` incl. `c_abi_smoke`/`abi_exports`/`c_abi_concurrency`/`fuzz_corpus_replay`/`engine_serve` + `5×` `ctest -L mt`; `gpu`: `cpu` + `check_spills.py --strict-hot` + `ctest -L l0` + CUDA sanitizers). Full build & multi-arch steps live in **[CONTRIBUTING.md Step 2](CONTRIBUTING.md#step-2--build--local-gates)**.
- **Mandatory nested `<wt>/build` + Ninja + native-arch dev loop (`ccache` 100% hit rule):** Always build in a nested `<wt>/build` directory inside the worktree with `-G Ninja -DCMAKE_CUDA_ARCHITECTURES=<native>` (e.g., `89` on RTX 4090, `86` on RTX 3090) during dev iteration so `CCACHE_BASEDIR` normalizes paths identically across worktrees for ~100% cross-worktree `ccache` hits; reserve multi-arch `-DCMAKE_CUDA_ARCHITECTURES="86;89;120"` for the final pre-merge spill check (`scripts/check_spills.py build --strict-hot --baseline scripts/spills_baseline.json`).
- **Code & benchmark discipline:** Check prior art (`transformers`, `llama.cpp`, `vLLM`, `ComfyUI`); read live callers first; add a general regression test per fix (`docs/CODING_STYLE.md` §6); apples-to-apples timings only.

### SOTA Verification & Test Suite Matrix

| Layer / Gate | Exact Command / Build Flag | What It Guards & When Agents Must Run / Extend |
| :--- | :--- | :--- |
| **Single-command pre-merge gate** | `python3 scripts/premerge_gate.py --build build --mode <lint\|cpu\|gpu\|auto>` | Mandatory before every PR/handoff (`lint` < 3 s; `cpu` 0-skip CPU + ABI + `5×` `-L mt`; `gpu` adds spills + `-L l0` + CUDA sanitizers). |
| **Host ASan + LSan + UBSan** | `cmake -S native -B build-asan -G Ninja -DTELA_TESTS=ON -DTELA_SANITIZER=asan` (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:protect_shadow_gap=0`) | Memory/UB/leak gate (Clang 18 or GCC); `protect_shadow_gap=0` keeps CUDA VA coexistence clean. Run on parser, HTTP, C ABI, RAII, or memory edits. |
| **Host ThreadSanitizer (`5×`)** | `cmake -S native -B build-tsan -G Ninja -DTELA_TESTS=ON -DTELA_SANITIZER=tsan` + `ctest --test-dir build-tsan -L mt --repeat until-fail:5 --output-on-failure` | Data-race & lock-order gate across `c_abi_concurrency`, `engine_serve`, cache/worker paths. Run on any concurrency, engine, or server edit. |
| **CUDA sanitizers (GPU)** | `python3 scripts/check_cuda_sanitizers.py --build build` (`--full` adds `initcheck` + `--leak-check full`; `--filter <regex>`) | Auto-discovers all `-L l0` GPU tests via CTest JSON (`memcheck+synccheck+racecheck` by default; honors exit-77 skips & `sanitizer_fast`). |
| **SASS register spills** | `python3 scripts/check_spills.py build --strict-hot --baseline scripts/spills_baseline.json` | Enforces `0` hot spills (`STACK:0 LOCAL:0 0 STL/LDL`) across `sm_86`/`sm_89`/`sm_120`/`sm_120a` and tracks cold-kernel baseline regressions. |
| **C11 ABI v5 & exports** | `test_c_abi_smoke`, `abi_exports` (`scripts/check_abi.py`), `test_c_abi_concurrency` | Strict C11 header cleanliness, exact exported symbol manifests (`scripts/abi_exports_{tela,w4a4}.txt`), and concurrent handle safety. |
| **Cartesian FP64 linear matrix** | `test_kernels_fuzz`, `test_kernels_linear_matrix` (`-L l0`) | Full `Format × Path × Input` (`plain`/`swiglu`/`gelu_tanh`) + `quantize_norm` + Hadamard + `cuBLASLt` sweep vs FP64 oracles. |
| **Parser fuzz corpus replay** | `test_fuzz_corpus_replay` + `native/tests/fuzz/corpus/` (`-L cpu`) | Deterministic malformed-input replay across safetensors, audio resample, BPE tokenizer, HTTP, and refmod/blob parsers; commit a seed per parser bug fix. |
| **Raw-socket server torture** | `test_engine_serve` (`-L cpu;mt`) | Zero-sleep `std::barrier` raw-socket tests for SSE disconnect, shutdown ordering, concurrent cancel isolation, and artifact cleanup. |
| **Residency & Graph parity** | `test_residency_and_graph_parity` (`-L l0`) | Eager == CUDA Graph parity, repeat `rel_l2 == 0`, park/rebudget/restore, `ring_slots=1`, `Ring::lease_pair` unwind, and `delta_free == 0` VRAM leak check. |
| **GPU L0 subsystem suites** | `wan_vae_ops`, `audio_vae_conv1d`, `video_vae_patch_and_conv3d`, `w4a4_c_gpu` (`-L l0`) | Sub-second FP64-oracle GPU coverage for Wan VAE, H3 Audio/Video VAE ops, and standalone shared `libtela_w4a4` C ABI GPU execution. |
