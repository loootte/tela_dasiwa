#pragma once

#include <array>
#include <string_view>

namespace tela::model {

inline constexpr int block_count = 50;
inline constexpr int refiner_block_count = 2;
inline constexpr int max_control_blocks = 10;
inline constexpr int hidden = 5376;
inline constexpr int heads = 56;
inline constexpr int head_dim = 128;
inline constexpr int ffn = 14336;
inline constexpr int text_dim = 5120;
inline constexpr int latent_channels = 24;
inline constexpr int patch = 2;
inline constexpr int latent_pixels = 16;
inline constexpr int video_in = latent_channels * patch * patch;
inline constexpr int audio_in = 32;
inline constexpr int audio_streams = 2;
inline constexpr int curve_dim = 8;
inline constexpr int curve_rows = 1025;
inline constexpr int rope_freqs = 16;
inline constexpr int modalities = 3;
inline constexpr int mlp_rows = 4096;
inline constexpr float eps = 1e-5f;
inline constexpr float shift_video = 12.f;
inline constexpr float shift_audio = 3.f;
inline constexpr std::string_view k_video_basis_stem = "proj_out.basis_proj";
inline constexpr std::string_view k_audio_basis_stem = "audio_proj_out.basis_proj";
inline constexpr std::string_view k_dial_family = "minimax_h3";
inline constexpr std::array<std::string_view, 2> k_dial_shift_names = {
    "diffusion_model.token_refiner.dials_shift", "token_refiner.dials_shift"};
inline constexpr std::array<std::string_view, 2> k_dial_bias_names = {
    "diffusion_model.condition_proj.diff_b", "condition_proj.diff_b"};

}
