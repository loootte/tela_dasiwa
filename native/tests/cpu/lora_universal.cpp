#include "check.h"
#include "core/cast.cuh"
#include "core/safetensors.h"
#include "kernels/linear/nvfp4_format.h"
#include "lora/lora.h"
#include "lora_oracle.h"
#include "models/common/horizon_basis.h"
#include "models/h3/adaln_prune.h"
#include "models/h3/dit.h"
#include "models/h3/lora_policy.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using check::require;
using lora_oracle::Rng;
using lora_oracle::StBuilder;
namespace fs = std::filesystem;

bool near(double a, double b, double tol = 1e-3) { return std::fabs(a - b) <= tol; }

bool fails_with(auto&& fn, std::string_view needle) {
  const std::string err = check::error_of(fn);
  return !err.empty() && (needle.empty() || err.find(needle) != std::string::npos);
}

void test_lora_suffix_styles_and_mid(const fs::path& dir, int& cases) {
  Rng rng(101);
  constexpr int R = 6, M = 32, K = 24;
  const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", M, K}};
  const auto a_f = lora_oracle::rand_f32(rng, std::size_t(R) * K, 0.3f);
  const auto b_f = lora_oracle::rand_f32(rng, std::size_t(M) * R, 0.3f);

  struct Style {
    const char* tag;
    const char* down;
    const char* up;
  };
  const Style styles[] = {
      {"kohya", ".lora_down.weight", ".lora_up.weight"},
      {"diffusers", ".lora_A.weight", ".lora_B.weight"},
      {"dot", ".lora.down.weight", ".lora.up.weight"},
      {"under", "_lora.down.weight", "_lora.up.weight"},
      {"lin", ".lora_linear_layer.down.weight", ".lora_linear_layer.up.weight"},
      {"bare", ".lora_A", ".lora_B"},
  };
  for (const Style& s : styles) {
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj" + std::string(s.down), {R, K}, a_f);
    st.add_bf16("blocks.0.attn.out_proj" + std::string(s.up), {M, R}, b_f);
    st.add_scalar<float>("blocks.0.attn.out_proj.alpha", Dtype::f32, 12.f);
    const fs::path p = dir / (std::string("style_") + s.tag + ".safetensors");
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 0.5f}}, lins);
    const lora::HostFactors hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(hf.items.size() == 1 && hf.items[0].kind == lora::AdapterKind::lora, s.tag);
    require(hf.items[0].lora.rank == R && near(hf.items[0].scale, 1.0f, 1e-5), s.tag);
    ++cases;
  }

  for (bool is_4d : {false, true}) {
    constexpr int R_in = 4, R_out = 6;
    const auto a2 = lora_oracle::rand_f32(rng, std::size_t(R_in) * K, 0.3f);
    const auto b2 = lora_oracle::rand_f32(rng, std::size_t(M) * R_out, 0.3f);
    const auto mid = lora_oracle::rand_f32(rng, std::size_t(R_out) * R_in, 0.3f);
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_down.weight", {R_in, K}, a2);
    st.add_bf16("blocks.0.attn.out_proj.lora_up.weight", {M, R_out}, b2);
    st.add_bf16("blocks.0.attn.out_proj.lora_mid.weight",
                is_4d ? std::vector<std::int64_t>{R_out, R_in, 1, 1} : std::vector<std::int64_t>{R_out, R_in}, mid);
    st.add_scalar<float>("blocks.0.attn.out_proj.alpha", Dtype::f32, 8.f);
    const fs::path p = dir / (is_4d ? "mid_4d.safetensors" : "mid_2d.safetensors");
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, lins);
    const lora::HostFactors hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(hf.items.size() == 1 && hf.items[0].lora.rank == R_out, "lora_mid rank");
    require(near(hf.items[0].alpha_scale, 8.0 / double(R_in), 1e-5), "lora_mid alpha uses R_in");
    const auto mid_d = lora_oracle::bf16_to_f64(lora_oracle::to_bf16(mid));
    const auto a2_d = lora_oracle::bf16_to_f64(lora_oracle::to_bf16(a2));
    const auto want_a = lora_oracle::matmul(mid_d, R_out, R_in, a2_d, K);
    const double err = lora_oracle::rel_l2_bf16({hf.items[0].lora.a, std::size_t(R_out) * K}, want_a);
    require(err < 1e-2, "lora_mid contraction mismatch");
    ++cases;
  }
}

void test_peft_infixes(const fs::path& dir, int& cases) {
  Rng rng(202);
  constexpr int R = 4, M = 16, K = 16;
  const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", M, K}};
  const auto a = lora_oracle::rand_f32(rng, std::size_t(R) * K, 0.2f);
  const auto b = lora_oracle::rand_f32(rng, std::size_t(M) * R, 0.2f);

  {
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.default.weight", {R, K}, a);
    st.add_bf16("blocks.0.attn.out_proj.lora_B.default.weight", {M, R}, b);
    st.add_scalar<float>("blocks.0.attn.out_proj.alpha", Dtype::f32, 8.f);
    const fs::path p = dir / "peft_default_alpha.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, lins);
    require(stack.stats[0].skipped_tensors == 0 && stack.stats[0].matched_adapters == 1, "peft default+.alpha");
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(near(hf.items[0].scale, 2.0, 1e-5), "peft default alpha scale");
    ++cases;
  }
  {
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_down.custom.weight", {R, K}, a);
    st.add_bf16("blocks.0.attn.out_proj.lora_up.custom.weight", {M, R}, b);
    st.add_scalar<float>("blocks.0.attn.out_proj.custom.alpha", Dtype::f32, 12.f);
    const fs::path p = dir / "peft_custom_alpha.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, lins);
    require(stack.stats[0].skipped_tensors == 0, "peft custom.alpha consumed");
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(near(hf.items[0].scale, 3.0, 1e-5), "peft custom alpha scale");
    ++cases;
  }
  {
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.default.weight", {R, K}, a);
    st.add_bf16("blocks.0.attn.out_proj.lora_B.default.weight", {M, R}, b);
    const fs::path p = dir / "peft_no_alpha.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 0.75f}}, lins);
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(near(hf.items[0].scale, 0.75, 1e-5), "peft no alpha defaults to rank");
    ++cases;
  }
  {
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.default.weight", {R, K}, a);
    st.add_bf16("blocks.0.attn.out_proj.lora_B.default.weight", {M, R}, b);
    st.add_scalar<float>("blocks.0.attn.out_proj.alpha", Dtype::f32, 4.f);
    st.add_scalar<float>("blocks.0.attn.out_proj.default.alpha", Dtype::f32, 8.f);
    const fs::path p = dir / "peft_alpha_coexist.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, lins);
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(near(hf.items[0].scale, 2.0, 1e-5), "adapter-specific alpha wins");
    ++cases;
  }
  {
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.style_a.weight", {R, K}, a);
    st.add_bf16("blocks.0.attn.out_proj.lora_B.style_b.weight", {M, R}, b);
    const fs::path p = dir / "peft_conflict.safetensors";
    st.write(p);
    require(fails_with([&] { (void)lora::open(std::array{lora::File{p, 1.f}}, lins); }, "style_a"), "peft conflict");
    ++cases;
  }
}

void test_prefixes_and_custom_keymap(const fs::path& dir, int& cases) {
  Rng rng(303);
  constexpr int R = 4, M = 16, K = 16;
  const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", M, K}};
  const auto a = lora_oracle::rand_f32(rng, std::size_t(R) * K, 0.2f);
  const auto b = lora_oracle::rand_f32(rng, std::size_t(M) * R, 0.2f);

  const char* prefixes[] = {
      "base_model.model.diffusion_model.blocks.0.attn.out_proj",
      "unet.base_model.model.blocks.0.attn.out_proj",
      "transformer.blocks.0.attn.out_proj",
      "blocks.0.attn.out_proj",
      "lora_unet_blocks_0_attn_out_proj",
      "lycoris_blocks_0_attn_out_proj",
  };
  for (int i = 0; i < 6; ++i) {
    StBuilder st;
    st.add_bf16(std::string(prefixes[i]) + ".lora_down.weight", {R, K}, a);
    st.add_bf16(std::string(prefixes[i]) + ".lora_up.weight", {M, R}, b);
    const fs::path p = dir / ("pfx_" + std::to_string(i) + ".safetensors");
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, lins);
    require(lora::has_entries(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj"), prefixes[i]);
    require(lora::has_entries(stack, lora::Apply::fold, "blocks.0.attn.out_proj"), prefixes[i]);
    ++cases;
  }

  struct GqaCtx { int q_dim; int kv_dim; };
  const GqaCtx gqa{32, 16};
  const std::vector<lora::Linear> custom_lins{{"transformer.layers.0.qkv_proj", 64, 16}};
  const lora::KeyPolicy custom_pol{
      .ctx = &gqa,
      .alias = [](const void* ctx, std::string_view key) -> std::optional<lora::Alias> {
        const auto* c = static_cast<const GqaCtx*>(ctx);
        if (key == "layers.0.q_proj") return lora::Alias{"layers.0.qkv_proj", 0, false};
        if (key == "layers.0.k_proj") return lora::Alias{"layers.0.qkv_proj", c->q_dim, false};
        if (key == "layers.0.v_proj") return lora::Alias{"layers.0.qkv_proj", c->q_dim + c->kv_dim, false};
        return std::nullopt;
      },
  };
  StBuilder st;
  st.add_bf16("lora_transformer_layers_0_qkv_proj.lora_down.weight", {R, 16}, lora_oracle::rand_f32(rng, R * 16));
  st.add_bf16("lora_transformer_layers_0_qkv_proj.lora_up.weight", {64, R}, lora_oracle::rand_f32(rng, 64 * R));
  st.add_bf16("transformer.layers.0.k_proj.lora_A.weight", {R, 16}, lora_oracle::rand_f32(rng, R * 16));
  st.add_bf16("transformer.layers.0.k_proj.lora_B.weight", {16, R}, lora_oracle::rand_f32(rng, 16 * R));
  const fs::path p = dir / "custom_gqa.safetensors";
  st.write(p);
  const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, custom_lins, custom_pol);
  const auto hf = lora::read_host(stack, lora::Apply::fold, "layers.0.qkv_proj");
  require(hf.items.size() == 2 && hf.items[1].row_offset == 32 && hf.items[1].out_rows == 16, "stateful GQA ctx");
  ++cases;
}

void test_h3_aliases_and_264_linears(const fs::path& dir, int& cases) {
  const model::H3Linears full = model::linears_for(true, 1, 1);
  const model::H3Linears img = model::linears_for(false, 4, 1);
  require(full.all.size() == 264 && full.block_gemms().size() == 200 && full.block_adalns().size() == 50 &&
              full.refiner_gemms().size() == 8 && full.head_io().size() == 5, "264 H3 linears");
  {
    const std::vector<lora::Linear> linears = model::linears();
    require(linears.size() == 264, "model::linears() has 264 entries");
    std::set<std::string> keys;
    for (const lora::Linear& linear : linears) keys.insert(linear.key);
    require(keys.size() == linears.size(), "model::linears(): duplicate key");
    require(lora::seed_of("diffusion_model.") == 3401395496u, "seed_of(\"diffusion_model.\")");
    require(lora::seed_of("diffusion_model.blocks.0.attn.qkv_proj") == 2595994588u, "seed_of block key");
    require(lora::seed_of("diffusion_model.token_refiner.blocks.1.mlp.fc2") == 3991290294u, "seed_of refiner key");
    require(lora::seed_of("") == 0, "seed_of(\"\")");
    require(lora::factor_bytes(lora::open({}, linears, model::lora_policy()), lora::Apply::fold,
                               "diffusion_model.blocks.0.attn.out_proj") == 0,
            "empty stack has 0 factor_bytes");
  }
  ++cases;
  require(img.all.size() == 262 && img.head_io().size() == 3, "262 H3-Image linears");
  ++cases;

  for (const auto& [raw, target, off, swap] : std::vector<std::tuple<std::string_view, std::string_view, int, bool>>{
           {"transformer_blocks.7.attn.to_q", "blocks.7.attn.qkv_proj", 0, false},
           {"transformer_blocks.7.attn.to_k", "blocks.7.attn.qkv_proj", model::heads * model::head_dim, false},
           {"transformer_blocks.7.attn.to_v", "blocks.7.attn.qkv_proj", 2 * model::heads * model::head_dim, false},
           {"transformer_blocks.7.ff.net.0.proj", "blocks.7.mlp.fc1", 0, true},
           {"transformer_blocks.7.norm1.linear", "blocks.7.adaln_proj.linear", 0, false},
           {"proj_in", "video_patch_proj", 0, false},
           {"audio_proj_in", "audio_patch_proj", 0, false},
           {"norm_out.linear", "final_layer.adaln_proj.linear", 0, false},
           {"proj_out", "final_layer.video_out", 0, false},
           {"audio_proj_out", "final_layer.audio_out", 0, false},
           {"lora_unet_transformer_blocks_7_attn_to_q", "blocks.7.attn.qkv_proj", 0, false},
           {"lycoris_transformer_blocks_7_ff_net_0_proj", "blocks.7.mlp.fc1", 0, true},
           {"lora_transformer_norm_out_linear", "final_layer.adaln_proj.linear", 0, false},
           {"lora_unet_token_refiner_refiner_blocks_0_attn_to_v", "token_refiner.blocks.0.attn.qkv_proj",
            2 * model::heads * model::head_dim, false}}) {
    const auto a = model::h3_lora_alias(raw);
    require(a && a->target_key == target && a->row_offset == off && a->swap_up_halves == swap, std::string(raw));
  }
  ++cases;

  const model::H3Linears pdd = model::linears_for(true, 4, 2);
  Rng rng(404);
  {
    StBuilder st;
    st.add_bf16("diffusion_model.final_layer.video_out.lora_A.weight", {4, model::hidden},
                lora_oracle::rand_f32(rng, 4 * model::hidden, 0.05f));
    st.add_bf16("diffusion_model.final_layer.video_out.lora_B.weight", {model::video_in, 4},
                lora_oracle::rand_f32(rng, model::video_in * 4, 0.05f));
    const fs::path p = dir / "pdd_single.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, pdd.all, model::lora_policy());
    const auto hf = lora::read_host(stack, lora::Apply::fold, "diffusion_model.final_layer.video_out");
    require(hf.items.size() == 1 && hf.items[0].out_rows == model::video_in && hf.items[0].row_offset == 0,
            "PDD single-head base_rows");
    ++cases;
  }
  {
    StBuilder st;
    st.add_bf16("diffusion_model.final_layer.video_out.lora_A.weight", {4, model::hidden},
                lora_oracle::rand_f32(rng, 4 * model::hidden, 0.05f));
    st.add_bf16("diffusion_model.final_layer.video_out.lora_B.weight", {4 * model::video_in, 4},
                lora_oracle::rand_f32(rng, 4 * model::video_in * 4, 0.05f));
    const fs::path p = dir / "pdd_full.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, pdd.all, model::lora_policy());
    const auto hf = lora::read_host(stack, lora::Apply::fold, "diffusion_model.final_layer.video_out");
    require(hf.items.size() == 1 && hf.items[0].out_rows == 4 * model::video_in, "PDD full-bank");
    ++cases;
  }
  require(model::is_h3_basis_tensor("proj_out.basis_proj.lora_A.default.weight") &&
              model::is_h3_basis_tensor("base_model.model.audio_proj_out.basis_proj.lora_B.default.weight") &&
              !model::is_h3_basis_tensor("blocks.0.attn.qkv_proj.lora_A.default.weight"),
          "horizon_basis PEFT .default.");
  ++cases;
}

void test_lycoris_lokr_loha_dora_diff(const fs::path& dir, int& cases) {
  Rng rng(505);
  constexpr int M = 32, K = 24;
  const std::vector<lora::Linear> lins{
      {"blocks.0.mlp.fc1", M, K, 0, lora::BranchKind::shadow_fold, true},
  };

  {
    StBuilder st;
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_w1", {4, 4}, lora_oracle::rand_f32(rng, 16));
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_w2", {8, 6}, lora_oracle::rand_f32(rng, 48));
    st.add_scalar<float>("lycoris_blocks_0_mlp_fc1.alpha", Dtype::f32, 99.f);
    const fs::path p = dir / "lokr_direct.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 0.7f}}, lins);
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(hf.items.size() == 1 && hf.items[0].kind == lora::AdapterKind::kron &&
                near(hf.items[0].scale, 0.7, 1e-5) && near(hf.items[0].alpha_scale, 1.0, 1e-5),
            "direct LoKr ignores .alpha");
    ++cases;
  }
  {
    const auto w1a = lora_oracle::rand_f32(rng, 4 * 2), w1b = lora_oracle::rand_f32(rng, 2 * 4);
    const auto w2a = lora_oracle::rand_f32(rng, 8 * 3), w2b = lora_oracle::rand_f32(rng, 3 * 6);
    StBuilder st;
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_w1_a", {4, 2}, w1a);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_w1_b", {2, 4}, w1b);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_w2_a", {8, 3}, w2a);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_w2_b", {3, 6}, w2b);
    st.add_scalar<float>("lycoris_blocks_0_mlp_fc1.alpha", Dtype::f32, 6.f);
    const fs::path p = dir / "lokr_decomp_both.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 0.5f}}, lins);
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(hf.items.size() == 1 && hf.items[0].kind == lora::AdapterKind::kron &&
                near(hf.items[0].alpha_scale, 6.0 / 3.0, 1e-5) && near(hf.items[0].scale, 1.0, 1e-5),
            "decomposed LoKr dim=w2_b.shape[0]");
    ++cases;
  }
  {
    const auto w1a = lora_oracle::rand_f32(rng, 4 * 2), w1b = lora_oracle::rand_f32(rng, 2 * 4);
    StBuilder st;
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_w1_a", {4, 2}, w1a);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_w1_b", {2, 4}, w1b);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_w2", {8, 6}, lora_oracle::rand_f32(rng, 48));
    st.add_scalar<float>("lycoris_blocks_0_mlp_fc1.alpha", Dtype::f32, 4.f);
    const fs::path p = dir / "lokr_decomp_w1.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, lins);
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(near(hf.items[0].alpha_scale, 4.0 / 2.0, 1e-5), "decomposed w1 uses w1_b.shape[0]");
    ++cases;
  }
  {
    constexpr int ra = 3, rb = 4;
    const auto w1 = lora_oracle::rand_f32(rng, 4 * 4);
    const auto t2 = lora_oracle::rand_f32(rng, ra * rb);
    const auto w2a = lora_oracle::rand_f32(rng, ra * 8);
    const auto w2b = lora_oracle::rand_f32(rng, rb * 6);
    StBuilder st;
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_w1", {4, 4}, w1);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_t2", {ra, rb, 1, 1}, t2);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_w2_a", {ra, 8}, w2a);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.lokr_w2_b", {rb, 6}, w2b);
    st.add_scalar<float>("lycoris_blocks_0_mlp_fc1.alpha", Dtype::f32, 8.f);
    const fs::path p = dir / "lokr_tucker.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, lins);
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    const auto wa_eff = lora_oracle::tucker_contract_wa(
        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2a)), ra, 8,
        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(t2)), rb);
    const auto want_w2 = lora_oracle::matmul(wa_eff, 8, rb, lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w2b)), 6);
    require(near(hf.items[0].alpha_scale, 8.0 / double(rb), 1e-5), "Tucker LoKr alpha dim=rb");
    require(lora_oracle::rel_l2_bf16({hf.items[0].kron.w2, 48}, want_w2) < 1e-2, "Tucker LoKr w2 math");
    ++cases;
  }
  {
    StBuilder st;
    st.add_bf16("lycoris_blocks_0_mlp_fc1.hada_w1_a", {M, 4}, lora_oracle::rand_f32(rng, M * 4));
    st.add_bf16("lycoris_blocks_0_mlp_fc1.hada_w1_b", {4, K}, lora_oracle::rand_f32(rng, 4 * K));
    st.add_bf16("lycoris_blocks_0_mlp_fc1.hada_w2_a", {M, 6}, lora_oracle::rand_f32(rng, M * 6));
    st.add_bf16("lycoris_blocks_0_mlp_fc1.hada_w2_b", {6, K}, lora_oracle::rand_f32(rng, 6 * K));
    st.add_scalar<float>("lycoris_blocks_0_mlp_fc1.alpha", Dtype::f32, 8.f);
    const fs::path p = dir / "loha_std.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 0.5f}}, lins);
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(hf.items.size() == 1 && hf.items[0].kind == lora::AdapterKind::loha &&
                hf.items[0].loha.r1 == 4 && hf.items[0].loha.r2 == 6 && near(hf.items[0].scale, 1.0, 1e-5),
            "LoHa std");
    ++cases;
  }
  {
    constexpr int ra = 3, rb = 5;
    const auto t1 = lora_oracle::rand_f32(rng, ra * rb), w1a = lora_oracle::rand_f32(rng, ra * M), w1b = lora_oracle::rand_f32(rng, rb * K);
    const auto t2 = lora_oracle::rand_f32(rng, ra * rb), w2a = lora_oracle::rand_f32(rng, ra * M), w2b = lora_oracle::rand_f32(rng, rb * K);
    StBuilder st;
    st.add_bf16("lycoris_blocks_0_mlp_fc1.hada_t1", {ra, rb, 1, 1}, t1);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.hada_w1_a", {ra, M}, w1a);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.hada_w1_b", {rb, K}, w1b);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.hada_t2", {ra, rb, 1, 1}, t2);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.hada_w2_a", {ra, M}, w2a);
    st.add_bf16("lycoris_blocks_0_mlp_fc1.hada_w2_b", {rb, K}, w2b);
    const fs::path p = dir / "loha_tucker.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, lins);
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    const auto want_w1a = lora_oracle::tucker_contract_wa(
        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(w1a)), ra, M,
        lora_oracle::bf16_to_f64(lora_oracle::to_bf16(t1)), rb);
    require(hf.items[0].loha.r1 == rb && lora_oracle::rel_l2_bf16({hf.items[0].loha.w1_a, M * rb}, want_w1a) < 1e-2,
            "Tucker LoHa contraction");
    ++cases;
  }
  {
    const std::vector<std::vector<std::int64_t>> shapes = {{M}, {M, 1}, {M, 1, 1, 1}, {1, K}};
    for (std::size_t si = 0; si < shapes.size(); ++si) {
      const bool is_in = (si == 3);
      const auto ds = lora_oracle::rand_pos_f32(rng, is_in ? K : M);
      StBuilder st;
      st.add_bf16("blocks.0.mlp.fc1.lora_down.weight", {4, K}, lora_oracle::rand_f32(rng, 4 * K));
      st.add_bf16("blocks.0.mlp.fc1.lora_up.weight", {M, 4}, lora_oracle::rand_f32(rng, M * 4));
      st.add_f32("blocks.0.mlp.fc1.dora_scale", shapes[si], ds);
      const fs::path p = dir / ("dora_shape_" + std::to_string(si) + ".safetensors");
      st.write(p);
      const lora::Stack stack = lora::open(std::array{lora::File{p, 0.6f}}, lins);
      const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
      require(hf.items[0].dora_scale != nullptr && hf.items[0].dora_input_axis == is_in &&
                  near(hf.items[0].strength, 0.6, 1e-5), "DoRA shape");
    }
    ++cases;
  }
  {
    const auto diff_w = lora_oracle::rand_f32(rng, M * K, 0.2f);
    const auto diff_b = lora_oracle::rand_f32(rng, M, 0.2f);
    StBuilder st;
    st.add_bf16("transformer_blocks.0.ff.net.0.proj.diff", {M, K}, diff_w);
    st.add_f32("transformer_blocks.0.ff.net.0.proj.diff_b", {M}, diff_b);
    const fs::path p = dir / "diff_and_bias.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 0.5f}}, lins, model::lora_policy());
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(hf.items.size() == 1 && hf.items[0].kind == lora::AdapterKind::diff, "diff entry");
    require(lora::has_bias_entries(stack, lora::Apply::fold, lins[0].key), "diff_b entry");
    std::vector<float> bias(M, 1.0f);
    lora::fold_bias(stack, lora::Apply::fold, lins[0].key, bias);
    for (int r = 0; r < M; ++r) {
      const int src_r = (r < M / 2) ? (r + M / 2) : (r - M / 2);
      require(near(bias[r], 1.0 + 0.5 * double(diff_b[src_r]), 1e-5), "diff_b swap_up_halves");
    }
    ++cases;
  }
}

void test_dtypes_and_alpha_encodings(const fs::path& dir, int& cases) {
  Rng rng(606);
  constexpr int R = 4, M = 16, K = 16;
  const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", M, K}};
  const auto a = lora_oracle::rand_f32(rng, R * K, 0.4f);
  const auto b = lora_oracle::rand_f32(rng, M * R, 0.4f);

  for (int dt_case = 0; dt_case < 3; ++dt_case) {
    StBuilder st;
    if (dt_case == 0) { st.add_f32("blocks.0.attn.out_proj.lora_A.weight", {R, K}, a); st.add_f32("blocks.0.attn.out_proj.lora_B.weight", {M, R}, b); }
    else if (dt_case == 1) { st.add_f16("blocks.0.attn.out_proj.lora_A.weight", {R, K}, a); st.add_f16("blocks.0.attn.out_proj.lora_B.weight", {M, R}, b); }
    else { st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {R, K}, a); st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {M, R}, b); }
    const fs::path p = dir / ("dt_" + std::to_string(dt_case) + ".safetensors");
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, lins);
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(lora_oracle::rel_l2_bf16({hf.items[0].lora.a, R * K}, lora_oracle::f32_to_f64(a)) < 2e-2, "float dtype");
    ++cases;
  }
  {
    require(std::isnan(decode_e4m3(0x7Fu)) && std::isnan(decode_e4m3(0xFFu)), "e4m3 NaN");
    require(std::signbit(decode_e4m3(0x80u)) && decode_e4m3(0x80u) == 0.f, "e4m3 -0.0");
    require(decode_e4m3(0x38u) == 1.f && decode_e4m3(0xB8u) == -1.f && decode_ue4m3(0x38u) == 1.f, "e4m3 +-1");
    const auto a8 = lora_oracle::to_e4m3(a), b8 = lora_oracle::to_e4m3(b);
    StBuilder st;
    st.add_f8("blocks.0.attn.out_proj.lora_A.weight", {R, K}, a8);
    st.add_f8("blocks.0.attn.out_proj.lora_B.weight", {M, R}, b8);
    const fs::path p = dir / "dt_fp8.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, lins);
    const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
    require(lora_oracle::rel_l2_bf16({hf.items[0].lora.a, R * K}, lora_oracle::e4m3_to_f64(a8)) < 1e-2, "F8_E4M3 decode");
    ++cases;
  }
  {
    for (int mode = 0; mode < 3; ++mode) {
      StBuilder st;
      st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {R, K}, a);
      st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {M, R}, b);
      if (mode == 0) st.add_scalar<std::int32_t>("blocks.0.attn.out_proj.alpha", Dtype::i32, 8, false);
      else if (mode == 1) st.add_scalar<std::int64_t>("blocks.0.attn.out_proj.alpha", Dtype::i64, 12, true);
      else st.add_meta("lora_alpha", "16");
      const fs::path p = dir / ("alpha_mode_" + std::to_string(mode) + ".safetensors");
      st.write(p);
      const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, lins);
      const auto hf = lora::read_host(stack, lora::Apply::fold, lins[0].key);
      const double want = mode == 0 ? 2.0 : (mode == 1 ? 3.0 : 4.0);
      require(near(hf.items[0].scale, want, 1e-5), "int/meta alpha");
    }
    ++cases;
  }
}

void test_warn_skip_and_fail_fast(const fs::path& dir, int& cases) {
  Rng rng(707);
  constexpr int R = 4, M = 16, K = 16;
  const std::vector<lora::Linear> lins{
      {"blocks.0.attn.out_proj", M, K, 0, lora::BranchKind::kernel, false},
      {"blocks.0.adaln_proj.linear", M, K, 0, lora::BranchKind::shadow_fold, true},
  };
  const auto a = lora_oracle::rand_f32(rng, R * K, 0.2f);
  const auto b = lora_oracle::rand_f32(rng, M * R, 0.2f);

  {
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {R, K}, a);
    st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {M, R}, b);
    st.add_bf16("unknown.layer1.lora_A.weight", {R, K}, a);
    st.add_bf16("unknown.layer2.lora_A.weight", {R, K}, a);
    st.add_bf16("unknown.layer3.lora_A.weight", {R, K}, a);
    st.add_bf16("unknown.layer4.lora_A.weight", {R, K}, a);
    const fs::path p = dir / "partial_skip.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, lins);
    const auto& s = stack.stats[0];
    require(s.matched_adapters == 1 && s.skipped_tensors == 4 && s.skipped_samples.size() == 3 &&
                s.skipped_params == std::size_t(4) * R * K, "FileStats partial skip");
    ++cases;
  }
  {
    StBuilder st;
    st.add_bf16("flux.double_blocks.0.lora_A.weight", {R, K}, a);
    st.add_bf16("flux.double_blocks.0.lora_B.weight", {M, R}, b);
    const fs::path p = dir / "zero_match.safetensors";
    st.write(p);
    require(fails_with([&] { (void)lora::open(std::array{lora::File{p, 1.f}}, lins); }, "0 adapter tensors matched"),
            "0-match guard");
    ++cases;
  }
  {
    const std::vector<std::pair<const char*, std::function<void(StBuilder&)>>> orphans = {
        {"orphan_b", [&](StBuilder& st) { st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {M, R}, b); }},
        {"orphan_alpha", [&](StBuilder& st) { st.add_scalar<float>("blocks.0.attn.out_proj.alpha", Dtype::f32, 4.f); }},
        {"orphan_dora", [&](StBuilder& st) { st.add_f32("blocks.0.attn.out_proj.dora_scale", {M}, lora_oracle::rand_pos_f32(rng, M)); }},
        {"orphan_mid", [&](StBuilder& st) { st.add_bf16("blocks.0.attn.out_proj.lora_mid.weight", {R, R}, lora_oracle::rand_f32(rng, R * R)); }},
    };
    for (const auto& [name, fill] : orphans) {
      StBuilder st;
      fill(st);
      const fs::path p = dir / (std::string(name) + ".safetensors");
      st.write(p);
      require(fails_with([&] { (void)lora::open(std::array{lora::File{p, 1.f}}, lins); }, ""), name);
    }
    ++cases;
  }
  {
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {R, K + 4}, lora_oracle::rand_f32(rng, R * (K + 4)));
    st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {M, R}, b);
    const fs::path p = dir / "bad_shape.safetensors";
    st.write(p);
    require(fails_with([&] { (void)lora::open(std::array{lora::File{p, 1.f}}, lins); }, "expected"), "shape mismatch");
    ++cases;
  }
  {
    StBuilder st;
    st.add_bf16("blocks.0.adaln_proj.linear.lokr_w1", {4, 4}, lora_oracle::rand_f32(rng, 16));
    st.add_bf16("blocks.0.adaln_proj.linear.lokr_t2", {2, 2, 3, 3}, lora_oracle::rand_f32(rng, 36));
    st.add_bf16("blocks.0.adaln_proj.linear.lokr_w2_a", {2, 4}, lora_oracle::rand_f32(rng, 8));
    st.add_bf16("blocks.0.adaln_proj.linear.lokr_w2_b", {2, 4}, lora_oracle::rand_f32(rng, 8));
    const fs::path p = dir / "bad_tucker_3x3.safetensors";
    st.write(p);
    require(fails_with([&] { (void)lora::open(std::array{lora::File{p, 1.f}}, lins); }, "1x1"), "non-1x1 Tucker");
    ++cases;
  }
  {
    std::vector<float> bad_dora(M, 1.f);
    bad_dora[3] = std::numeric_limits<float>::quiet_NaN();
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {R, K}, a);
    st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {M, R}, b);
    st.add_f32("blocks.0.attn.out_proj.dora_scale", {M}, bad_dora);
    const fs::path p = dir / "nan_dora.safetensors";
    st.write(p);
    require(fails_with([&] { (void)lora::open(std::array{lora::File{p, 1.f}}, lins); }, "non-finite"), "NaN dora_scale");

    StBuilder st2;
    st2.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {R, K}, a);
    st2.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {M, R}, b);
    st2.add_scalar<float>("blocks.0.attn.out_proj.alpha", Dtype::f32, std::numeric_limits<float>::infinity());
    const fs::path p2 = dir / "inf_alpha.safetensors";
    st2.write(p2);
    require(fails_with([&] { (void)lora::open(std::array{lora::File{p2, 1.f}}, lins); }, "non-finite"), "Inf alpha");
    ++cases;
  }
  {
    const auto dora_v = lora_oracle::rand_pos_f32(rng, M);
    auto make_and_check = [&](const char* stem, const char* tag, bool allow_branch) {
      StBuilder st_dora, st_loha, st_diff, st_db;
      st_dora.add_bf16(std::string(stem) + ".lora_A.weight", {R, K}, a);
      st_dora.add_bf16(std::string(stem) + ".lora_B.weight", {M, R}, b);
      st_dora.add_f32(std::string(stem) + ".dora_scale", {M}, dora_v);
      const fs::path p1 = dir / (std::string(tag) + "_dora.safetensors");
      st_dora.write(p1);

      st_loha.add_bf16(std::string(stem) + ".hada_w1_a", {M, R}, b);
      st_loha.add_bf16(std::string(stem) + ".hada_w1_b", {R, K}, a);
      st_loha.add_bf16(std::string(stem) + ".hada_w2_a", {M, R}, b);
      st_loha.add_bf16(std::string(stem) + ".hada_w2_b", {R, K}, a);
      const fs::path p2 = dir / (std::string(tag) + "_loha.safetensors");
      st_loha.write(p2);

      st_diff.add_bf16(std::string(stem) + ".diff", {M, K}, lora_oracle::rand_f32(rng, M * K));
      const fs::path p3 = dir / (std::string(tag) + "_diff.safetensors");
      st_diff.write(p3);

      st_db.add_f32(std::string(stem) + ".diff_b", {M}, lora_oracle::rand_f32(rng, M));
      const fs::path p4 = dir / (std::string(tag) + "_diffb.safetensors");
      st_db.write(p4);

      for (const fs::path& p : {p1, p2, p3, p4}) {
        if (allow_branch) {
          const lora::Stack s = lora::open(std::array{lora::File{p, 1.f, lora::Apply::branch}}, lins);
          require(s.stats[0].matched_adapters == 1, p.string());
        } else {
          require(fails_with([&] { (void)lora::open(std::array{lora::File{p, 1.f, lora::Apply::branch}}, lins); }, ":fold"),
                  p.string());
        }
      }
    };
    make_and_check("blocks.0.attn.out_proj", "kernel", false);
    make_and_check("blocks.0.adaln_proj.linear", "shadow", true);
    ++cases;
  }
  {
    StBuilder st;
    st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {R, K}, a);
    st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {M, R}, b);
    st.add_f32("blocks.0.attn.out_proj.diff_b", {M}, lora_oracle::rand_f32(rng, M));
    const fs::path p = dir / "biasless_diffb_mixed.safetensors";
    st.write(p);
    const lora::Stack s = lora::open(std::array{lora::File{p, 1.f}}, lins);
    require(s.stats[0].matched_adapters == 1 && s.stats[0].skipped_tensors == 1 &&
                !lora::has_bias_entries(s, lora::Apply::fold, "blocks.0.attn.out_proj"),
            "bias-less diff_b warns & skips");
    ++cases;
  }
  {
    StBuilder st;
    st.add_f32("blocks.0.attn.out_proj.diff_b", {M}, lora_oracle::rand_f32(rng, M));
    const fs::path p = dir / "biasless_diffb_only.safetensors";
    st.write(p);
    require(fails_with([&] { (void)lora::open(std::array{lora::File{p, 1.f}}, lins); }, "0 adapter tensors matched"),
            "bias-less diff_b only fails 0-match");
    ++cases;
  }
  {
    const float dummy_dora = 1.f;
    const __nv_bfloat16 dummy_w{};
    const lora::Factors zero_alpha_dora =
        lora::Factors::make_lora(&dummy_w, &dummy_w, 4, 16, 0.f, 0.f, 1.f, 0, &dummy_dora, false);
    std::vector<lora::Factors> sliced;
    require(!lora::try_slice_factors(std::span(&zero_alpha_dora, 1), 0, 8, sliced),
            "try_slice_factors rejects scale==0 DoRA");
    const lora::Factors zero_str_dora =
        lora::Factors::make_lora(&dummy_w, &dummy_w, 4, 16, 0.f, 0.f, 0.f, 0, &dummy_dora, false);
    require(lora::try_slice_factors(std::span(&zero_str_dora, 1), 0, 8, sliced) && sliced.empty(),
            "try_slice_factors skips strength==0 DoRA");
    ++cases;
  }
}

void test_skip_in_cols_fullwidth_adaln(const fs::path& dir, int& cases) {
  const model::H3Linears h3 = model::linears_for(true, 1, 1);
  constexpr int k_blk_adaln_rows = 6 * model::modalities * model::hidden;
  constexpr int k_head_adaln_rows = 2 * model::hidden;
  constexpr int k_qkv_rows = 3 * model::heads * model::head_dim;

  {
    StBuilder st;
    st.add_zeros("transformer_blocks.0.adaln_proj.linear.lora_A.default.weight", Dtype::bf16,
                 {32, model::k_time_out_dim});
    st.add_zeros("transformer_blocks.0.adaln_proj.linear.lora_B.default.weight", Dtype::bf16,
                 {k_blk_adaln_rows, 32});
    st.add_scalar<float>("transformer_blocks.0.adaln_proj.linear.default.alpha", Dtype::f32, 32.f);
    st.add_zeros("transformer_blocks.0.adaln_proj.linear.diff_b", Dtype::f32, {k_blk_adaln_rows});
    st.add_zeros("norm_out.linear.lora_A.default.weight", Dtype::bf16, {32, model::k_time_out_dim});
    st.add_zeros("norm_out.linear.lora_B.default.weight", Dtype::bf16, {k_head_adaln_rows, 32});
    st.add_scalar<float>("norm_out.linear.alpha", Dtype::f32, 32.f);
    st.add_zeros("transformer_blocks.0.attn.to_qkv.lora_A.default.weight", Dtype::bf16, {8, model::hidden});
    st.add_zeros("transformer_blocks.0.attn.to_qkv.lora_B.default.weight", Dtype::bf16, {k_qkv_rows, 8});
    const fs::path p = dir / "h3_peft_fullwidth_adaln.safetensors";
    st.write(p);

    const std::uint64_t want_skip_params = std::uint64_t(32) * model::k_time_out_dim +
                                           std::uint64_t(k_blk_adaln_rows) * 32 + 1 + std::uint64_t(k_blk_adaln_rows) +
                                           std::uint64_t(32) * model::k_time_out_dim +
                                           std::uint64_t(k_head_adaln_rows) * 32 + 1;
    for (lora::Apply apply : {lora::Apply::fold, lora::Apply::branch}) {
      const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f, apply}}, h3.all, model::lora_policy());
      const auto& s = stack.stats[0];
      require(s.matched_adapters == 1 && s.skipped_tensors == 7 && s.skipped_params == want_skip_params &&
                  s.skipped_samples.size() == 3,
              "PEFT full-width AdaLN stats");
      require(lora::has_entries(stack, apply, "blocks.0.attn.qkv_proj"), "PEFT valid qkv matched");
      require(!lora::has_entries(stack, apply, "blocks.0.adaln_proj.linear"), "PEFT block AdaLN skipped");
      require(!lora::has_bias_entries(stack, apply, "blocks.0.adaln_proj.linear"), "PEFT block AdaLN diff_b skipped");
      require(!lora::has_entries(stack, apply, "final_layer.adaln_proj.linear"), "PEFT norm_out skipped");
    }
    ++cases;
  }
  {
    StBuilder st;
    st.add_zeros("diffusion_model.blocks.0.adaln_proj.linear.lora_down.weight", Dtype::bf16,
                 {16, model::k_time_out_dim});
    st.add_zeros("diffusion_model.blocks.0.adaln_proj.linear.lora_up.weight", Dtype::bf16, {k_blk_adaln_rows, 16});
    st.add_scalar<float>("diffusion_model.blocks.0.adaln_proj.linear.alpha", Dtype::f32, 16.f);
    st.add_zeros("diffusion_model.final_layer.adaln_proj.linear.lora_down.weight", Dtype::bf16,
                 {16, model::k_time_out_dim});
    st.add_zeros("diffusion_model.final_layer.adaln_proj.linear.lora_up.weight", Dtype::bf16, {k_head_adaln_rows, 16});
    st.add_zeros("diffusion_model.blocks.0.mlp.fc2.lora_down.weight", Dtype::bf16, {8, model::ffn});
    st.add_zeros("diffusion_model.blocks.0.mlp.fc2.lora_up.weight", Dtype::bf16, {model::hidden, 8});
    const fs::path p = dir / "h3_comfy_fullwidth_adaln.safetensors";
    st.write(p);

    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, h3.all, model::lora_policy());
    const auto& s = stack.stats[0];
    require(s.matched_adapters == 1 && s.skipped_tensors == 5 && s.skipped_samples.size() == 3,
            "ComfyUI full-width AdaLN stats");
    require(lora::has_entries(stack, lora::Apply::fold, "blocks.0.mlp.fc2"), "ComfyUI fc2 matched");
    require(!lora::has_entries(stack, lora::Apply::fold, "blocks.0.adaln_proj.linear"), "ComfyUI block AdaLN skipped");
    require(!lora::has_entries(stack, lora::Apply::fold, "final_layer.adaln_proj.linear"),
            "ComfyUI final AdaLN skipped");
    ++cases;
  }
  {
    const std::vector<lora::Linear> lins{
        {"blocks.0.adaln_proj.linear", 32, model::curve_dim, 0, lora::BranchKind::kernel, true, model::k_time_out_dim},
        {"blocks.0.attn.out_proj", 16, 16},
    };
    auto check_skipped = [&](const char* tag, auto&& fill_adaln, std::size_t want_skip) {
      StBuilder st;
      fill_adaln(st);
      st.add_zeros("blocks.0.attn.out_proj.lora_A.weight", Dtype::bf16, {4, 16});
      st.add_zeros("blocks.0.attn.out_proj.lora_B.weight", Dtype::bf16, {16, 4});
      const fs::path p = dir / (std::string("skip_fw_") + tag + ".safetensors");
      st.write(p);
      for (lora::Apply apply : {lora::Apply::fold, lora::Apply::branch}) {
        const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f, apply}}, lins);
        require(stack.stats[0].matched_adapters == 1 && stack.stats[0].skipped_tensors == want_skip, tag);
        require(!lora::has_entries(stack, apply, "blocks.0.adaln_proj.linear"), tag);
        require(lora::has_entries(stack, apply, "blocks.0.attn.out_proj"), tag);
      }
    };
    check_skipped("lokr_direct", [](StBuilder& st) {
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.lokr_w1", Dtype::bf16, {4, 42});
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.lokr_w2", Dtype::bf16, {8, 64});
    }, 2);
    check_skipped("lokr_decomp", [](StBuilder& st) {
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.lokr_w1_a", Dtype::bf16, {4, 2});
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.lokr_w1_b", Dtype::bf16, {2, 42});
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.lokr_w2_a", Dtype::bf16, {8, 4});
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.lokr_w2_b", Dtype::bf16, {4, 64});
      st.add_scalar<float>("lycoris_blocks_0_adaln_proj_linear.alpha", Dtype::f32, 4.f);
    }, 5);
    check_skipped("lokr_tucker", [](StBuilder& st) {
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.lokr_w1", Dtype::bf16, {4, 42});
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.lokr_t2", Dtype::bf16, {2, 3, 1, 1});
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.lokr_w2_a", Dtype::bf16, {2, 8});
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.lokr_w2_b", Dtype::bf16, {3, 64});
    }, 4);
    check_skipped("loha", [](StBuilder& st) {
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.hada_w1_a", Dtype::bf16, {32, 4});
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.hada_w1_b", Dtype::bf16, {4, model::k_time_out_dim});
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.hada_w2_a", Dtype::bf16, {32, 4});
      st.add_zeros("lycoris_blocks_0_adaln_proj_linear.hada_w2_b", Dtype::bf16, {4, model::k_time_out_dim});
    }, 4);
    check_skipped("diff", [](StBuilder& st) {
      st.add_zeros("blocks.0.adaln_proj.linear.diff", Dtype::bf16, {32, model::k_time_out_dim});
    }, 1);
    ++cases;
  }
  {
    StBuilder st;
    st.add_zeros("blocks.0.adaln_proj.linear.lora_A.weight", Dtype::bf16, {8, model::curve_dim});
    st.add_zeros("blocks.0.adaln_proj.linear.lora_B.weight", Dtype::bf16, {k_blk_adaln_rows, 8});
    st.add_zeros("norm_out.linear.lora_A.default.weight", Dtype::bf16, {8, model::curve_dim});
    st.add_zeros("norm_out.linear.lora_B.default.weight", Dtype::bf16, {k_head_adaln_rows, 8});
    const fs::path p = dir / "h3_curve_adaln_ok.safetensors";
    st.write(p);

    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, h3.all, model::lora_policy());
    require(stack.stats[0].matched_adapters == 2 && stack.stats[0].skipped_tensors == 0, "curve-form AdaLN matches");
    require(lora::has_entries(stack, lora::Apply::fold, "blocks.0.adaln_proj.linear"), "curve block AdaLN active");
    require(lora::has_entries(stack, lora::Apply::fold, "final_layer.adaln_proj.linear"), "curve head AdaLN active");
    ++cases;
  }
  {
    StBuilder st;
    st.add_zeros("final_layer.adaln_proj.linear.diff_b", Dtype::f32, {k_head_adaln_rows});
    const fs::path p = dir / "h3_adaln_bias_only.safetensors";
    st.write(p);
    const lora::Stack stack = lora::open(std::array{lora::File{p, 1.f}}, h3.all, model::lora_policy());
    require(stack.stats[0].matched_adapters == 1 && stack.stats[0].skipped_tensors == 0 &&
                lora::has_bias_entries(stack, lora::Apply::fold, "final_layer.adaln_proj.linear"),
            "bias-only AdaLN diff_b still applies");
    ++cases;
  }
  {
    StBuilder st;
    st.add_zeros("blocks.0.adaln_proj.linear.lora_A.weight", Dtype::bf16, {16, 1024});
    st.add_zeros("blocks.0.adaln_proj.linear.lora_B.weight", Dtype::bf16, {k_blk_adaln_rows, 16});
    st.add_zeros("blocks.0.attn.out_proj.lora_A.weight", Dtype::bf16, {4, model::heads * model::head_dim});
    st.add_zeros("blocks.0.attn.out_proj.lora_B.weight", Dtype::bf16, {model::hidden, 4});
    const fs::path p = dir / "h3_wrong_width_adaln.safetensors";
    st.write(p);
    require(fails_with([&] { (void)lora::open(std::array{lora::File{p, 1.f}}, h3.all, model::lora_policy()); },
                       "expected [rank, 8]"),
            "wrong-width AdaLN still throws");

    StBuilder st_inc;
    st_inc.add_zeros("blocks.0.adaln_proj.linear.lora_A.weight", Dtype::bf16, {32, model::k_time_out_dim});
    const fs::path p_inc = dir / "h3_incomplete_fw_adaln.safetensors";
    st_inc.write(p_inc);
    require(fails_with([&] { (void)lora::open(std::array{lora::File{p_inc, 1.f}}, h3.all, model::lora_policy()); },
                       "incomplete LoRA pair"),
            "incomplete full-width AdaLN still throws");
    ++cases;
  }
  {
    StBuilder st;
    st.add_zeros("transformer_blocks.0.adaln_proj.linear.lora_A.default.weight", Dtype::bf16,
                 {32, model::k_time_out_dim});
    st.add_zeros("transformer_blocks.0.adaln_proj.linear.lora_B.default.weight", Dtype::bf16,
                 {k_blk_adaln_rows, 32});
    st.add_zeros("norm_out.linear.lora_A.default.weight", Dtype::bf16, {32, model::k_time_out_dim});
    st.add_zeros("norm_out.linear.lora_B.default.weight", Dtype::bf16, {k_head_adaln_rows, 32});
    const fs::path p = dir / "h3_adaln_only_fullwidth.safetensors";
    st.write(p);
    require(fails_with([&] { (void)lora::open(std::array{lora::File{p, 1.f}}, h3.all, model::lora_policy()); },
                       "0 adapter tensors matched"),
            "AdaLN-only full-width LoRA throws 0-match");
    ++cases;
  }
}

void test_concurrent_open_tsan(const fs::path& dir) {
  Rng rng(808);
  constexpr int R = 4, M = 32, K = 32;
  const std::vector<lora::Linear> lins{{"blocks.0.attn.out_proj", M, K}};
  StBuilder st;
  st.add_bf16("blocks.0.attn.out_proj.lora_A.weight", {R, K}, lora_oracle::rand_f32(rng, R * K));
  st.add_bf16("blocks.0.attn.out_proj.lora_B.weight", {M, R}, lora_oracle::rand_f32(rng, M * R));
  const fs::path p = dir / "tsan_open.safetensors";
  st.write(p);

  std::atomic<int> ok{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&] {
      for (int iter = 0; iter < 5; ++iter) {
        const lora::Stack s = lora::open(std::array{lora::File{p, 1.f}}, lins);
        const auto hf = lora::read_host(s, lora::Apply::fold, lins[0].key);
        if (hf.items.size() == 1 && hf.items[0].lora.rank == R) ok.fetch_add(1);
      }
    });
  }
  for (auto& th : threads) th.join();
  require(ok.load() == 40, "concurrent lora::open failed");
}

}

int main() {
  return check::run("lora_universal", [] {
    const check::ScratchDir scratch("lora_universal");
    int cases = 0;
    test_lora_suffix_styles_and_mid(scratch.dir, cases);
    test_peft_infixes(scratch.dir, cases);
    test_prefixes_and_custom_keymap(scratch.dir, cases);
    test_h3_aliases_and_264_linears(scratch.dir, cases);
    test_lycoris_lokr_loha_dora_diff(scratch.dir, cases);
    test_dtypes_and_alpha_encodings(scratch.dir, cases);
    test_warn_skip_and_fail_fast(scratch.dir, cases);
    test_skip_in_cols_fullwidth_adaln(scratch.dir, cases);
    test_concurrent_open_tsan(scratch.dir);
    require(cases == 56, "expected 56 CPU matrix cases, ran " + std::to_string(cases));
  });
}
