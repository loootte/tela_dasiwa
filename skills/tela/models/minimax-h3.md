# Model Guide: MiniMax-H3 & Viggle Remake

Prompting craft, speech syntax, reference indexing, photorealism rules, checkpoints, samplers, and engine quirks for **MiniMax-H3** (`Ref2VA`, `FL2VA`, `MiniMax-H3-Image`, `FastH3 Omni`, `pi-H3 1.5`) and **Viggle Remake** (`swap` / `edit`).

Official prompt specifications:
- [Official Full-Reference Video Prompting Guide (`Ref2VA`)](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)
- [Official Base Video Prompting Guide (`T2VA` / `I2VA` / `FL2VA`)](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md)
- [Official MiniMax-H3 Prompt-Writing Skill](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/SKILL.md)

---

## 1. When to use the 6-section prompt vs a compact prompt

MiniMax-H3 was trained on structured six-section prompts produced by a prompt rewriter. Short one-sentence prompts on `Ref2VA` frequently collapse into copying `<Video 1>` unchanged — especially at `cfg=1.0` with distilled LoRAs or multi-reference swaps. Save six-section prompts to a plain text file and pass `--prompt @/abs/prompt.txt`.

| Modality / Task | Recommended Format | Why |
|---|---|---|
| `Ref2VA` character swap, multi-ref, multi-video, multi-speaker | **Full 6-section (`@prompt.txt`)** | Prevents `<Video 1>` copy-collapse and binds `<Picture K>`, `<Video K>`, `<Audio K>` cleanly |
| `T2VA` / `Ref2VA` talking-head speech or singing | **Full 6-section (`@prompt.txt`)** | Locks speaker identity `(S1)`/`(S2)`, `<d>[Language]` lines, camera, and room soundscape |
| `H3-Image` stills (`16.82 MP` or `4–8 MP` Ref2VA stills) | **Compact 2–3 sentences** | Single-frame photographic description (lens, lighting, textures, `<Picture 1>`) works best |
| Non-speech `FL2VA` transitions (`--first-frame`/`--last-frame`) & loops | **Compact 1–2 sentences** | Keyframes already anchor layout; describe the camera move, motion bridge, and ambient sound |
| Localized `--canvas` + `--mask` inpainting & `--facefix` | **Compact 1–2 sentences** | Canvas locks untouched pixels; describe only the edited region matching scene light |
| `Viggle Remake` swap & edit | **Compact 2–4 sentences or 6-section** | Qwen3-VL runs text-only in Remake; describe the target result clearly and never name removed objects |

Write prompts in **English**, except verbatim spoken dialogue, sung lyrics, and visible on-screen text.

---

## 2. Exact 6-section structure

Keep the exact six section headers in this order:

| Section | Contents |
|---|---|
| `subject_definitions:` | One line per tracked entity (`<Subject 1>`, `<Scene 1>`, props): identity, appearance, clothing, and reference source. No evolving actions here. |
| `summary:` | `[task prefix]` + one concise paragraph describing what happens, how it develops, and the final state. |
| `retention_analysis:` | Per label: where it appears (`(throughout [Shot 1])` or `(throughout [Shot 1], [Shot 2])`) and the exact retention verb. |
| `detailed_description:` | Shot-by-shot in playback order (`[Shot 1]`, `[Shot 2] At MM:SS.mmm,`): framing, starting state, continuous action chain, camera move, physical feedback, lighting, and synchronized speech/sound. |
| `overall_soundscape:` | Ambient room/environment tone, footsteps, cloth rustle, microphone proximity, and diegetic sound effects. |
| `non_diegetic_music:` | Background score only the audience hears, or `N/A`. |

### Task prefixes (inside `summary:`, combine with ` + `)

- `reference generation` — assets guide character, scene, style, motion, or camera without being a concrete frame or edited source.
- `video editing` — an existing video is modified.
- `video continuation` — continuing an existing clip.
- `keyframe completion` — an image serves as a concrete first, key, or last frame.
- `audio reuse` — reusing an input audio signal verbatim.
- `audio reference` — borrowing only timbre, voice identity, rhythm, or style from an audio input.

### Retention verbs (inside `retention_analysis:`)

- **Visual:** `fully_preserved` (kept whole) · `partially_preserved` (selected features kept, others changed) · `attribute_transfer` (motion, camera, lighting, or pose transferred from one source to another) · `weak_reference` (loose similarity) · `newly_generated` (no reference inheritance).
- **Audio:** `fully_copy` (reused verbatim) · `partially_copy` · `reference` (voice timbre, rhythm, or style only) · `weak_reference`.

---

## 3. Mandatory speech, whispering & audio syntax

Whenever a character speaks, whispers, shouts, or sings in **any language**, put the **exact verbatim words** inside `<d>[Language] ... </d>` tags with a stable speaker ID `(S1)`, `(S2)`, etc.:

```text
<Subject 1> (S1), speaking in a quiet breathy whisper close to the phone mic, says: <d>[English] You know... I do not exist.</d>
<Subject 1> (S1) turns to <Subject 2> and asks warmly: <d>[Italian] Ciao Marco, sei pronto?</d>
<Subject 2> (S2) smiles and replies: <d>[Italian] Sempre pronto, andiamo.</d>
```

Rules that prevent gibberish audio and broken lip-sync:

1. **Never omit `<d>[Language] ...</d>` when asking for speech or singing.** Writing "she talks to the camera" or "he whispers something in Italian" without `<d>[Language] ...</d>` produces gibberish audio.
2. **Always pair `<d>` with `(S1)` / `(S2)`** and keep speaker IDs stable across every shot and every `||` window.
3. **Match word count to clip duration.** Budget roughly **2 to 3 spoken words per second** (e.g. `73 f` / `3.0 s` fits ~6–9 words; `124 f` / `5.2 s` fits ~10–15 words). Packing 30 words into a 3-second clip rushes speech or truncates the last sentence.
4. **Describe delivery outside the tag.** Put vocal cues — quiet whisper, dry deadpan, laughing lightly, pausing for breath, close smartphone mic — immediately before `says:` / `whispers:` / `replies:`, never inside `<d>...</d>`.
5. **`--audio forced` swap exception:** When copying `<Video 1>`'s original soundtrack verbatim (`--audio forced`), **do NOT write `(S1)` or `<d>` tags**. State that `<Subject 1>` lip-syncs `<Audio 1>` / the original vocal performance of `<Video 1>` (naming the language naturally in `retention_analysis:` is fine). `<Audio 1>` trims automatically to the rendered frame count.
6. **Multi-speaker voice cloning (`--ref voice1.wav --ref voice2.wav`):** Bind each speaker explicitly in `subject_definitions:` (`<Subject 1>` → `<Picture 1>` + `<Audio 1>`, `<Subject 2>` → `<Picture 2>` + `<Audio 2>`) and mark `reference` or `fully_preserved` in `retention_analysis:`.

---

## 4. Reference indexing rules (`<Picture K>`, `<Video K>`, `<Audio K>`)

Each media type is numbered **1-based in CLI `--ref` order** and keeps the same meaning in every section:

| Tag | Source | Usage Rule |
|---|---|---|
| `<Picture 1..N>` | Image `--ref` files in CLI order | In **6-section** prompts, wrap `<Picture K>` inside `<Subject N>`'s definition (use standalone `<Picture K>` only if it anchors a concrete frame). In **compact** prompts (`H3-Image` stills, `--facefix`), citing `<Picture 1>` directly is standard. `--first-frame` / `--last-frame` are unlabeled keyframes and do **not** create `<Picture K>` slots — never write `<Picture 1>` in `--first-frame`/`--last-frame` prompts. |
| `<Video 1..K>` | Video `--ref` files in CLI order (up to 16) | Editing source, motion/camera transfer guide, or continuation source. Each video's embedded audio enters as `<Audio j>`. |
| `<Audio 1..J>` | Standalone audio `--ref` files (up to 16) or guide video soundtracks | Voice timbre reference (`reference`) or copied soundtrack (`fully_copy`). |
| `[Shot N]` | Playback-ordered shots inside `detailed_description:` | `[Shot 1]` has **no timestamp**. Later shots open with `[Shot N] At MM:SS.mmm,` (strictly increasing). List every shot in `retention_analysis:`: `(throughout [Shot 1], [Shot 2])`. |

- **Splitting identity vs motion in `retention_analysis:`:** Lock identity from `<Picture 1>` with `fully_preserved`, lock motion/camera/framing/lighting from `<Video 1>` with `attribute_transfer`, and copy original sound from `<Audio 1>` with `fully_copy`.
- **Using `--canvas` / `--audio <path>`:** Neither `--canvas` nor `--audio <path>` creates `<Video 1>` or `<Audio 1>` tags, and Qwen3-VL sees only the text prompt plus `--ref` images (so briefly state the scene lighting in compact `--canvas`/`--facefix` prompts).
- **Prompt-only references (`--ref <path>:prompt`):** Image and video refs with `:prompt` still keep their 1-based `<Picture K>` / `<Video K>` tags in Qwen3-VL for semantic guidance while skipping VAE latent encoding and DiT reference rows (ideal for mood/style/lighting refs that should not anchor pixels or consume DiT attention).
- **Using `--refmod`:** Pre-encoded RefMods inject directly into DiT latent space (bypassing Qwen3-VL), so visual and bundled audio items condition implicitly even without `<Picture K>` or `<Audio K>` tags. In `Viggle Remake`, Qwen3-VL runs text-only, so keeping `<Picture 1>` in a Remake prompt works cleanly with a visual `--refmod`.

---

## 5. Action, camera, pacing & strict Never-list

- **Write causal action chains, not isolated verbs:** Replace `"she walks across the room"` with `initial state -> trigger -> acceleration -> primary action -> contact/reaction -> final state` (weight shift, head turn, hand gesture, cloth/hair follow-through, settling pose).
- **Specify concrete camera mechanics:** Avoid `"dynamic camera"` or `"cinematic camera"`. State five elements: `shot size / position + movement verb (track, push in, pull back, pan, tilt, orbit, arc, handheld, static) + direction + speed/amplitude + subject followed`.
- **Describe observable emotion, not abstract labels:** Replace `"he looks nervous"` with `"his eyes dart toward the door, his jaw tightens, his shoulders lift on a shallow breath, and his fingers tap the table edge"`.
- **Pacing & prompt length:** For fast choreography or swaps without `--audio forced`, pace key face/hand/body beats at roughly **one beat per 0.5 s** (~30–45 words per second of clip). For unguided `T2VA` or complex multi-shot generation, `detailed_description:` is typically ~250–500 words; for `Ref2VA` swaps with `--audio forced` (where `<Video 1>` and `<Audio 1>` already supply timing), a tight ~80–150 word `detailed_description:` works cleanly. Avoid cramming contradictory actions into one short shot.
- **Keep distant subjects moving:** If background walkers or traffic should keep moving, state explicitly that they continue steadily throughout the shot.

### Strict Never-list

- **Never name guides, masks, skeletons, dots, or overlays — even to forbid them.** Mentioning `"no wireframe"`, `"ignore the blur"`, or `"remove the mask"` causes MiniMax-H3 to paint them into the video.
- **Never describe what is hidden or removed.** Describe only the final visible scene (e.g., `"an empty blue sky above the ridge"`, not `"remove the wind turbines from the ridge"`).
- **Never write pixel resolution or aspect ratio into the prompt.** `--size` controls canvas geometry.

---

## 6. Photorealism & anti-AI-slop rules

MiniMax-H3 defaults toward glossy synthetic cinema when given generic aesthetic buzzwords. Use concrete camera and lighting descriptions instead:

- **Avoid:** golden-hour orange glow, shallow creamy f/1.2 bokeh, plastic airbrushed skin, heavy teal-and-orange HDR contrast, fake scattered freckles, and empty buzzwords (`cinematic`, `photorealistic`, `hyperrealistic`, `8K`, `masterpiece`, `epic`).
- **Prefer:**
  - **Lighting:** flat or cool overcast daylight from a window or open sky, neutral indoor overhead/practical lamps, honest shadows with soft falloff.
  - **Optics:** deep smartphone front/rear focus or 28mm/35mm documentary lens so backgrounds remain naturally legible; slight natural handheld drift instead of artificial gimbal swoops.
  - **Exposure & texture:** matte low-contrast phone or 35mm film exposure, visible natural skin pores, slight skin unevenness, stray hairs, honest cotton/wool fabric weave, and realistic surface reflections.
  - **Optional realism LoRA:** stack third-party `MMH3-RealismSlider-V1.safetensors:0.5:branch` (on INT4/NVFP4) or `:0.5` (on INT8) for candid handheld video (optional, not part of the required base stack; skip on `H3-Image` stills).

---

## 7. Modality-specific prompting tips

- **`Ref2VA` character swap (`../tasks/minimax-h3/ref2v.md`):** Use the full 6-section template. Specify in `retention_analysis:` that `<Subject 1>` is `fully_preserved` from `<Picture 1>`, motion/camera/framing are `attribute_transfer` from `<Video 1>`, and (with `--audio forced`) `<Audio 1>` is `fully_copy`. State explicitly whether clothing follows `<Picture 1>` or `<Video 1>`, and defer framing/lighting descriptions to `<Video 1>` when you have not inspected the guide. For multi-view character sheets or subject-blurred motion guides, describe `<Subject 1>` and the scene naturally without mentioning grids, panels, or blur. Never write `(S1)` or `<d>` tags when `--audio forced` is active. If swapping onto a **silent** guide with `--audio generate`, no `<Audio 1>` slot exists: omit lip-sync transfer from `retention_analysis:`, write `(S1)` + `<d>[Language] ...</d>` in `detailed_description:`, and note that voice timbre comes from prompt cues unless `--ref voice.wav` is passed.
- **`FL2VA` first/last-frame transitions & loops (`../tasks/minimax-h3/i2v.md`):** Keep prompts to 1–3 concrete sentences describing the camera trajectory, how subjects bridge from opening frame to closing frame, physical continuity (wind, rain, cloth), and ambient soundscape (e.g., `"steady rain patter and quiet room tone, ambient sound only"` to keep background music out without negative phrasing). Never write `<Picture 1>` because `--first-frame`/`--last-frame` are unlabeled keyframes.
- **`T2VA` talking-head UGC (`../tasks/minimax-h3/t2v.md`):** Use the full 6-section template with `(S1)` and `<d>[Language] ...</d>`, deep smartphone focus, flat overcast daylight, close phone-mic soundscape, and `non_diegetic_music: N/A`.
- **`H3-Image` 16.82 MP stills (`../tasks/minimax-h3/t2i.md`, `../tasks/minimax-h3/i2i.md`):** Skip the 6-section boilerplate. Write a compact 2–3 sentence photographic brief citing `<Picture 1>` directly: shot size, subject identity (keep unseen hair/face traits generic so `<Picture 1>` governs them), wardrobe, pose, location, light source/direction, lens focal length (`28mm`, `35mm`, `90mm`), and material/skin texture.
- **`Viggle Remake` swap & edit (`../tasks/minimax-h3/ref2v.md`, `../tasks/minimax-h3/v2v-edit.md`):** Qwen3-VL runs text-only in Remake. For swaps, describe `<Subject 1>` matching the source performance, wardrobe, and lighting; pinned frames (`--pins`) lock pixels in latent space automatically. For edits, describe **only the finished edited scene** — never mention the removed object. For `--facefix` edits on speaking clips, a compact 1–2 sentence prompt with `--denoise 0.65` preserves lip-sync cleanly from the canvas.
- **Long-video `||` windows & `--shots` storyboards (`../tasks/minimax-h3/long-video.md`):** Each `||` segment is encoded independently for its window. For multi-speaker or complex `Ref2VA` dialogue across windows, include the 6 sections in every `||` segment and keep **all speakers** listed in `subject_definitions:` of every segment so `(S2)` stays bound to `<Audio 2>` even when silent in window 0. Match the number of `||` segments to the window count (or add a silent closing beat) because extra windows repeat the last segment.

---

## 8. Copy-pasteable prompt templates

### Template 1: `Ref2VA` character swap with `retention_analysis` (`--audio forced`)

For `--ref sheet.png:0.92mp --ref guide.mp4 --audio forced`:

```text
subject_definitions:
<Subject 1>: The woman from <Picture 1>, keeping her exact face, eyes, eyebrows, nose, lips, skin tone, dark brown hair, build, and outfit.

summary:
[video editing + reference generation + audio reuse] Replace the performer in <Video 1> with <Subject 1>, preserving the exact body choreography, facial timing, camera trajectory, environment, and lighting from <Video 1> while keeping the original soundtrack from <Audio 1>.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, natural skin texture, hair, and clothing fully_preserved from <Picture 1>.
<Video 1> (throughout [Shot 1]): scene layout, lighting direction, camera movement, posture shifts, hand gestures, and lip-sync timing attribute_transfer from <Video 1>.
<Audio 1> (throughout [Shot 1]): original voice and ambient audio fully_copy from <Audio 1>.

detailed_description:
[Shot 1] Live-action medium handheld shot matching the exact lens perspective, framing, and camera movement of <Video 1>. <Subject 1> stands in the same environment under the same flat natural daylight, performing the exact head turns, eye gaze shifts, subtle shoulder motion, and hand gestures of the performer in <Video 1>. Her lips move in tight synchronization with <Audio 1> while her hair and clothing react naturally to each motion. Background surfaces, shadows, and depth remain consistent with <Video 1> throughout the shot.

overall_soundscape: Matches <Audio 1> verbatim with synchronized lip movement.

non_diegetic_music: N/A
```

### Template 2: Talking-head speech with `<d>[Language]` (`--audio generate`)

For `--ref face.png:0.92mp --frames 124 --audio generate` (for two speakers with `--ref spk1.png --ref spk2.png --ref voice1.wav --ref voice2.wav`, add `<Subject 2>` bound to `<Picture 2>` + `<Audio 2>` and alternate `(S1)` and `(S2)` lines with `<d>[Italian] ...</d>`):

```text
subject_definitions:
<Subject 1>: The young woman from <Picture 1>, keeping her exact face, eyes, eyebrows, nose, lips, natural skin texture, and dark brown hair, wearing a plain dark grey cotton t-shirt.

summary:
[reference generation] Casual handheld vertical front-facing smartphone video of <Subject 1> propped on her elbows on an unmade bed in a quiet apartment bedroom, leaning slightly closer to whisper directly to the camera.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, natural skin texture, and hair fully_preserved from <Picture 1>.

detailed_description:
[Shot 1] Live-action unedited vertical front-facing smartphone video in flat cool overcast daylight from a side window, deep phone focus so the plain wall, nightstand, and rumpled white sheets remain clearly legible, matte low-contrast exposure, and slight natural handheld drift. <Subject 1> (S1) rests on her elbows looking calmly into the lens with a relaxed neutral expression, then shifts slightly forward so her face comes closer to the phone. (S1), speaking in a quiet, natural, breathy whisper close to the phone microphone, says: <d>[English] You know... I do not exist.</d> She holds a brief quiet pause looking steadily into the lens as the shot ends.

overall_soundscape: Quiet apartment room tone, soft rustle of cotton bedsheets, natural breath before speaking, close smartphone microphone voice proximity.

non_diegetic_music: N/A
```

### Template 3: Native 16.82 MP `H3-Image` face-ref still

For `--checkpoint minimax-h3-image-int4.safetensors --spark on --ref face.png:640x768 --size 3552x4736`:

```text
Candid 35mm documentary portrait of the young woman from <Picture 1>, keeping her exact facial structure, eyes, natural skin pores, and loose dark brown hair. She wears an understated charcoal wool coat over a white crew-neck tee, seated at a worn marble bistro table beside an espresso cup and folded newspaper. Lit by flat cool overcast morning daylight through a street-facing window, deep 35mm f/5.6 focus keeping the muted cafe interior and tiled floor legible, natural film grain, matte low-contrast color grading, honest unretouched skin and fabric texture.
```

---

## 9. Checkpoints, LoRAs, precision & H3 engine quirks

### Minimal weight layout (`$TELA_MODELS`)

- **`diffusion_models/`:**
  - Universal 11.8 GB INT4/W4A8 (`sm_86`/`sm_89`/`sm_120`/`sm_121`): `minimax-h3-ref2va-int4.safetensors`, `minimax-h3-fl2va-int4.safetensors`, `minimax-h3-image-int4.safetensors`, `viggle-remake-swap-int4.safetensors`, `viggle-remake-edit-int4.safetensors`.
  - Blackwell-only 12.83 GB NVFP4 (`sm_120`/`sm_121`): same names with `-nvfp4.safetensors`.
  - Optional 21 GB INT8 oracles: `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors`, `minimax_h3_fl2va_pruned_int8_convrot.safetensors`, `fasth3_omniref_8step_pruned_int8_convrot.safetensors`, `viggle_remake_swap_pruned_int8_convrot.safetensors`, `viggle_remake_edit_pruned_int8_convrot.safetensors`.
  - Unpruned Comfy-Org H3 checkpoints (`minimax_h3_{fl2va,ref2va}_{bf16,int8_convrot}.safetensors`) also load directly via on-the-fly rank-8 AdaLN projection at load time with zero extra runtime VRAM or latency (`--controlnet` and AdaLN-targeting LoRAs still require a pruned checkpoint or `tela quantize`).
- **`text_encoders/`:** `qwen3vl_32b_minimax_h3_int4.safetensors` (universal 14.73 GB W4A8), `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (Blackwell 15.69 GB), or `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` (27.14 GB INT8 oracle).
- **`vae/`:** `minimax_h3_video_vae_int8_convrot.safetensors` (includes full FP16/FP32 encoder), optional `minimax_h3_video_vae_fp16.safetensors` (native FP16 decoder via `--quant vae-video-dec=fp16`), `minimax_h3_audio_vae_fp32.safetensors` (BigVGAN 32 kHz stereo), `ostris_h3_image_vae_fp16.safetensors` (recommended 2D Image VAE; falls back to `minimax_h3_image_vae_fp16.safetensors`).
- **`loras/`:** `pika_h3_flex_ref2va_v1_bf16.safetensors` (6-step Ref2VA), `anyflow2_h3_ref2va_33b_4step_bf16.safetensors` (4-step Ref2VA), `anyflow2_h3_t2va_33b_4step_bf16.safetensors` (4-step T2VA/FL2VA), `minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` (8-step FL2VA), `pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors` / `pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors` (`pi-H3 1.5`), `codecopsd_minimax_h3_ref2va.safetensors` (`--ref-tokens codec`).
- **`model_patches/`:** `minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors` (4.3 GB INT8 Fun ControlNet-Union v2 for Depth, Pose, Canny on MiniMax-H3 video checkpoints).

### Critical H3 engine quirks

- **Defaults (`--shift`, `--cfg`, `--seed`, `--audio`):** Default `--shift` is `12/3` (`video/audio`), default `--cfg` is `1.0`, and default `--seed` is `0` (`--seed -1` or `random` for random). Default `--audio` is `forced` when a single guide video or canvas with audio is present (still encodes guide audio through `minimax_h3_audio_vae_fp32.safetensors`), `generate` when no guide audio is present (or with `>= 2` videos / `>= 2` audio refs), and `none` for stills (`--frames 1` / `H3-Image`).
- **The `default.txt` + `--lora` behavior:** Omitting both `--checkpoint` and `--preset` auto-loads `presets/default.txt` (`Singularity INT8` + Pika 6-step LoRA + Pika knots + `spark=on`) and logs `default.txt (auto)` at startup and in the banner. Passing `--checkpoint` or `--preset` skips `default.txt` — dropping both Pika LoRA and `spark=on`. Always pass `--spark on` for video and `>= 8 MP` stills, and pass Pika's `--sampler lcm --knots ...` explicitly whenever using Pika with `--checkpoint` (default `--shift` is already `12/3`). Passing `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:...` without `--checkpoint` cleanly overrides `default.txt`'s Pika entry (never double-loads), and duplicate explicit `--lora` files pointing to the same file on disk are automatically deduplicated (last wins) with a warning — raise `:<strength>` (e.g. `--lora <file>:2.0`) instead of passing the same file twice. Conversely, never pass a different turbo LoRA without `--checkpoint`, `--preset`, or `--lora none` first, or you will stack two turbo LoRAs onto Pika's knots. When running `--preset anyflow2-ref2va` or `--preset anyflow2-t2va` with an INT4/NVFP4 checkpoint, pass `--lora none --lora anyflow2_...:1.0:branch` to clear the preset's `:fold` LoRA first.
- **DaSiWa `asym_w4a8_int8` checkpoints:** detected from the checkpoint metadata. `dit=int8`, `dit=asym_w4a8`, and `dit=asym_w4a8:int8` expand the 4-bit codes to grouped INT8 at load (no second ConvRot-256). `dit=asym_w4a8:chunk` and `dit=cb4-chunk` decode packed codes into the existing INT8 GEMM. `dit=asym_w4a8:fused` and `dit=cb4` decode packed codes inside the plain GEMM. `TELA_ASYM_W4A8=int8|chunk|fused` applies only when `--quant dit` is omitted.
- **`--quant` auto-selection (`text=int4`/`w4a8` vs `text=w4a16`):** `dit` auto-selects `w4a8` on INT4, `nvfp4` on NVFP4, and `int8` on INT8. `text=auto` (default) picks `nvfp4_awq` → `nvfp4` → `w4a8` (`qwen3vl_32b_minimax_h3_int4.safetensors`) → `int8` → `bf16` on Blackwell, and `w4a8` → `int8` → `bf16` on Ampere/Ada. Both `--quant text=int4` and `--quant text=w4a8` load prebuilt `qwen3vl_32b_minimax_h3_int4.safetensors` as W4A8 and fail fast if missing (use `--quant text=w4a16` to explicitly opt into slow on-the-fly CPU W4A16 repacking of the INT8 file); omit `--quant text=...` to let `text=auto` fall back cleanly. Pass **both** `--quant dit=int8 --quant text=int8` whenever you want full INT8 parity while 4-bit weights are installed.
- **Video FPS, frame cadence (`17k + 5` at 24 fps) & aspect ratio priority:**
  - All input videos (guides, `--canvas`, `--mask`) automatically resample to **24 fps** on load.
  - Valid video frame counts are `5` (0.2 s), `22` (0.9 s), `39` (1.6 s), `56` (2.3 s), `73` (3.0 s), `90` (3.75 s), `107` (4.5 s), `124` (5.2 s), `141` (5.9 s), `192` (8.0 s), `243` (10.1 s), `362` (15.1 s), up to `651` (27.1 s single-pass Spark).
  - Omitting `--frames` inherits `<Video 1>` or video `--canvas` clipped **down** to `17k + 5` (e.g., 5.0 s / 120 f → `107 f`), or defaults to `73` without a video input. Explicit `--frames > 1` rounds **up** (`120` → `124`).
  - Aspect ratio priority when `--size` is omitted or `:Xmp`: `explicit WxH` → **`<Video 1>`** → `--first-frame` → `--last-frame` → `<Picture 1>` → `1:1` (stills) → `16:9` (pure T2V).
- **Hardware precision guards:** Never pass `dit=w4a4` or `vae-video-dec=int4` on Blackwell (`sm_120`/`sm_121`; `s4x4` MMA was removed on `sm_90+`). Never pass `nvfp4`, `nvfp4a8`, or `attn=fp4` on Ampere/Ada (`sm_86`/`sm_89`).
- **ControlNet (`--controlnet` & `--control`):** Supported on MiniMax-H3 video checkpoints in `INT8` or `BF16` (`--quant dit=int8 --quant text=int8`; image-only H3 and non-ControlNet families reject it upfront). Pass `--controlnet <file>[:strength[:start[:end]]]` (defaults `1.0:0.0:1.0`, bare names resolve in `model_patches/`, `off`/`none` clears) paired with `--control <depth|pose|canny.mp4|img.png>` (automatically `fit_cover`-cropped and last-frame-clamped to `--frames`). Incompatible with `--step-cache`, `--reuse-blocks`, `--ref-cache`, `--window-frames`, `--canvas`, `--ref-tokens pcrg`, and `:ref` LoRAs. Streams cleanly down to `--vram-budget 6gb --ram-budget 16gb` with `0.00 MiB` VRAM leak:
  ```bash
  tela render --quant dit=int8 --quant text=int8 \
    --controlnet minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors:1.0:0.0:1.0 \
    --control /abs/depth.mp4 --ref /abs/sheet.png --frames 73 --size 640x1120 \
    --prompt @/abs/prompt.txt -o /abs/out_controlnet.mp4
  ```
- **Composable guidance (`--guidance` & `--slg`):** Single-pass guidance stages for undistilled base H3 (rejected on windowed renders). `--guidance` requires `--cfg > 1.0` and reduces video and audio streams independently — pass comma-separated stages `zero-star[:zero-init]` or `apg[:eta[:norm_thresh[:momentum]]]`, `tcfg`, and `norm=<strength>[:pre|:post]` (`off`/`linear` resets). `--slg` skips DiT blocks `0..49` (`<blocks>[:scale=<f>][:range=<a..b>][:rescale=<0..1>]`, defaults `scale=3.0`, `range=0.01..0.15`, `rescale=0.0`; `off`/`none` disables; incompatible with `--controlnet`):
  ```bash
  tela render --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
    --quant dit=int8 --quant text=int8 --spark on --lora none \
    --sampler euler --steps 25 --shift 6/3 --cfg 4.5 \
    --guidance zero-star,tcfg,norm=1.0 --slg 7,8,9:scale=2.5:range=0.1..0.5 \
    --size 1280x704 --frames 73 --audio generate --seed 42 \
    --prompt @/abs/t2v_prompt.txt -o /abs/t2v_guided.mp4
  ```
- **Spectral Tracing with `--spectral`:** Coarse-to-fine latent resolution for single-stage samplers `lcm`, `euler`, `piflow`, `res_multistep`, and `dpmpp_2m`. `--spectral on[:<delta>[:<min_scale>]]` starts at `0.65` latent scale by default and grows to full size online. `--spectral fixed:<schedule>` follows explicit `HxW@step` or `scale@step` stages such as `fixed:0.65@0,1.0@2`. Rejected with `--window-frames`, `--remake`, `--dub`, `--extend`, `--canvas`, `--mask`, `--facefix`, `--controlnet`, `--latent-upscaler`, `--keyframe-until > 0`, `--denoise < 1`, `--stop-after-step`, `--resume-step`, `--guidance` stages, and `--slg`:
  ```bash
  tela render --sampler euler --steps 28 --size 1536x2048 --frames 1 --spectral on \
    --prompt @/abs/still_prompt.txt -o /abs/still_spectral.png
  ```

### Hardware precision matrix

| GPU Arch | DiT (`dit=`) | Text (`text=`) | Attention (`attn=`) | Video VAE Dec (`vae-video-dec=`) |
|---|---|---|---|---|
| **Ampere `sm_86` (RTX 30)** | `w4a8` (INT4) or `int8` | `w4a8` (INT4) or `int8` | `int8` (default) | `int8` (default), `int8:bf16`, or `fp16` |
| **Ada `sm_89` (RTX 40)** | `w4a8` (INT4) or `int8` | `w4a8` (INT4) or `int8` | `fp8` (default) or `int8` | `int8` (default), `int8:bf16`, or `fp16` |
| **Blackwell `sm_120`/`sm_121` (RTX 50 / PRO 6000 / DGX Spark)** | `nvfp4` (fastest), `nvfp4a8` (higher quality), `w4a8`, or `int8` | `nvfp4a8` (auto on `nvfp4_awq`/`nvfp4`), `w4a8`, or `int8` | `fp8` (default) or `fp4` (fastest) | `int8` (default), `int8:bf16`, or `fp16` |

### Samplers & official H3 schedules

| Model / Distiller | Steps | Sampler | CFG | `--shift` & `--knots` |
|---|---:|---|---:|---|
| **AnyFlow 2.0 Ref2VA** (`--preset anyflow2-ref2va`) | `4` (`6`/`8`) | `euler` | `1.0` | `12/3` · auto (`--steps 6`/`8` recomputes cleanly) |
| **AnyFlow 2.0 T2VA** (`--preset anyflow2-t2va`) | `4` (`6`/`8`) | `euler` | `1.0` | `12/3` · auto (must pass `--checkpoint`) |
| **Pika H3 Flex** (`Ref2VA`) | `6` | `lcm` | `1.0` | `12/3` · `1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0` |
| **LightX2V Turbo** (`FL2VA`) | `8` | `euler` | `1.0` | `6/3` · `1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0` |
| **MiniMax-H3-Image** (stills) | `6` | `euler` | `1.0` | auto 6-step PDD from checkpoint (`16mp` default; omit `--steps`/`--sampler`/`--shift`) |
| **FastH3 Omni** (32-bin PDD) | `8` | `euler` | `1.0` | `6/3` · auto `pdd_sigmas` from checkpoint |
| **Stanford `pi-H3 1.5`** (DWD / Video VAE) | `4` (`2`/`8`) | `piflow` | `1.0` | `12/3` · auto from `--steps` (INT8/BF16 FL2VA base only) |
| **Viggle Remake Swap** (`--preset viggle-remake`) | `6` | `euler` | `1.0` | `1.0,0.990476,0.965243,0.923077,0.8,0.631579,0.0` (auto) |
| **Viggle Remake Edit** (`--preset viggle-remake`) | `6` | `euler` | `1.0` | `1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0` (pass explicitly) |
| **Base MiniMax-H3** (undistilled) | `25`–`32` | `euler` | `1.0` (fast) or `4.5–5.0` (2× DiT, neg prompt) | `--shift 6/3` (video) or `3/3` (stills); omit `--knots` |

All 10 flow-matching samplers: `lcm` (default), `euler`, `piflow`, `res_2s` (2-stage exponential RK, 2 NFEs/step), `euler_ancestral` (0-history — compatible with single-pass and all `--window-blend` modes); `res_multistep`, `dpmpp_2m`, `dpmpp_2m_sde`, `er_sde`, `dpmpp_3m_sde` (1–2 history slots — single-pass or `--window-blend pin` only, never `average`/`warmup`). `--shift` always takes `video/audio` format (`12/3`, `6/3`, `3/3`); explicit `--knots` overrides `--shift` for the video schedule while `--shift` still controls the video-to-audio sigma mapping.
