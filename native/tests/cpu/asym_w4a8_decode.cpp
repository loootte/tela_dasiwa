#include "check.h"

#include "asym_w4a8_oracle.h"
#include "core/cast.cuh"
#include "core/os.h"
#include "models/common/quantize.h"
#include "models/h3/asym.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

using check::error_of;
using check::require;
using tela::test::asym_w4a8::View;
using tela::test::asym_w4a8::build_lut;
using tela::test::asym_w4a8::code_at;
using tela::test::asym_w4a8::dequant_fp32;
using tela::test::asym_w4a8::grouped_int8;
using tela::test::asym_w4a8::lut_at;
using tela::test::asym_w4a8::nibble;
using tela::test::asym_w4a8::round_i8;
using tela::test::asym_w4a8::s_rel_at;

namespace fs = std::filesystem;

struct TempDir {
  fs::path path;
  TempDir() : path(fs::temp_directory_path() / ("tela_asym_w4a8_" + std::to_string(tela::os::process_id()) + "_" +
                                               std::to_string(next_id()))) {
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    if (!path.empty()) fs::remove_all(path, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  TempDir(TempDir&& other) noexcept : path(std::move(other.path)) { other.path.clear(); }
  TempDir& operator=(TempDir&&) = delete;

  static unsigned next_id() {
    static unsigned n = 0;
    return ++n;
  }
};

void test_nibble_and_round() {
  require(nibble(0xAB, 0) == 0xB && nibble(0xAB, 1) == 0xA, "even column is the low nibble");
  require(nibble(0x10, 0) == 0 && nibble(0x10, 1) == 1, "high nibble of 0x10 is 1");
  require(round_i8(1.5f) == 2 && round_i8(0.5f) == 0, "half-to-even");
  require(round_i8(200.f) == 127 && round_i8(-200.f) == -127, "saturate to +/-127");
  require(round_i8(127.4f) == 127 && round_i8(-127.4f) == -127, "inside the int8 range");
  require(tela::decode_e4m3(0x38) == 1.f && tela::decode_e4m3(0xB8) == -1.f, "e4m3 +/-1");
}

void test_grouped_int8_matches_lut() {
  constexpr int k_rows = 3;
  constexpr int k_cols = 32;
  constexpr int k_group = 16;
  float codebook[16];
  for (int c = 0; c < 16; ++c) codebook[c] = (static_cast<float>(c) - 8.f) * 0.11f;
  codebook[0] = -0.981f;
  codebook[15] = 0.981f;
  std::vector<std::uint8_t> packed(static_cast<std::size_t>(k_rows * k_cols / 2));
  std::vector<std::uint8_t> rel(static_cast<std::size_t>(k_rows * (k_cols / k_group)));
  std::vector<float> channel(k_rows);
  for (int n = 0; n < k_rows; ++n) {
    channel[n] = 0.25f * static_cast<float>(n + 1);
    for (int g = 0; g < k_cols / k_group; ++g) rel[n * (k_cols / k_group) + g] = static_cast<std::uint8_t>(0x30 + n + g);
    for (int b = 0; b < k_cols / 2; ++b) packed[n * (k_cols / 2) + b] = static_cast<std::uint8_t>(0x10 * ((n + b) % 16) + ((b + 3) % 16));
  }
  View view{packed.data(), codebook, channel.data(), rel.data(), nullptr, k_rows, k_cols, k_group};
  std::vector<std::int8_t> codes(static_cast<std::size_t>(k_rows * k_cols));
  std::vector<float> scale(k_rows);
  grouped_int8(view, codes.data(), scale.data());
  std::vector<std::int8_t> lut(256 * 16);
  build_lut(codebook, lut.data());
  for (int n = 0; n < k_rows; ++n) {
    require(scale[n] == channel[n], "s_channel is the INT8 row scale");
    for (int k = 0; k < k_cols; ++k) {
      const int code = code_at(view, n, k);
      const float s = tela::decode_e4m3(rel[n * (k_cols / k_group) + k / k_group]);
      const int expect = round_i8(codebook[code] * s);
      require(codes[n * k_cols + k] == static_cast<std::int8_t>(expect), "grouped INT8 must match round(codebook*s_rel)");
      require(codes[n * k_cols + k] == lut_at(lut.data(), rel[n * (k_cols / k_group) + k / k_group], code),
              "LUT must match the grouped INT8 code");
      require(std::abs(static_cast<int>(codes[n * k_cols + k])) <= 127, "codes stay inside +/-127");
    }
  }
  codebook[0] = 20.f;
  rel[0] = 0x4C;
  grouped_int8(view, codes.data(), scale.data());
  require(codes[0] == 127 || codes[0] == -127 || std::abs(static_cast<int>(codes[0])) <= 127, "saturation stays in range");
  const int saturated = round_i8(codebook[code_at(view, 0, 0)] * tela::decode_e4m3(rel[0]));
  require(codes[0] == static_cast<std::int8_t>(saturated), "explicit saturation matches round_i8");
}

void test_convrot_matches_hadamard() {
  auto h4 = [](int r, int c) {
    constexpr int k[4][4] = {{1, 1, 1, -1}, {1, 1, -1, 1}, {1, -1, 1, 1}, {-1, 1, 1, 1}};
    return k[r][c];
  };
  std::vector<float> m(16), next;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) m[r * 4 + c] = static_cast<float>(h4(r, c));
  int n = 4;
  for (int level = 0; level < 3; ++level) {
    const int nxt = n * 4;
    next.assign(static_cast<std::size_t>(nxt * nxt), 0.f);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        const float a = m[i * n + j];
        for (int bi = 0; bi < 4; ++bi)
          for (int bj = 0; bj < 4; ++bj) next[(i * 4 + bi) * nxt + (j * 4 + bj)] = a * static_cast<float>(h4(bi, bj));
      }
    m.swap(next);
    n = nxt;
  }
  require(n == 256, "H4 kronecker is 256");
  std::vector<float> x(256), y(256), z(256);
  for (int i = 0; i < 256; ++i) x[i] = static_cast<float>((i * 17 % 50) - 25) * 0.01f;
  for (int i = 0; i < 256; ++i) {
    double s = 0.0;
    for (int j = 0; j < 256; ++j) s += static_cast<double>(m[i * 256 + j]) * x[j] / 16.0;
    y[i] = static_cast<float>(s);
  }
  z = x;
  tela::quant::convrot_256_inplace(z.data(), 256);
  float worst = 0.f;
  for (int i = 0; i < 256; ++i) worst = std::max(worst, std::fabs(z[i] - y[i]));
  require(worst < 1e-4f, "convrot_256 matches kron(H4,H4,H4,H4)/16");
  tela::quant::convrot_256_inplace(z.data(), 256);
  worst = 0.f;
  for (int i = 0; i < 256; ++i) worst = std::max(worst, std::fabs(z[i] - x[i]));
  require(worst < 1e-4f, "convrot_256 is an involution");
}

void test_metadata_roundtrip() {
  const fs::path dir = fs::temp_directory_path() / ("tela_asym_w4a8_" + std::to_string(tela::os::process_id()));
  fs::create_directories(dir);
  const fs::path path = dir / "layer.safetensors";
  constexpr int k_rows = 2;
  constexpr int k_cols = 256;
  std::vector<std::uint8_t> packed(static_cast<std::size_t>(k_rows * k_cols / 2), 0x5A);
  std::vector<float> book(16);
  for (int i = 0; i < 16; ++i) book[i] = (static_cast<float>(i) - 7.5f) * 0.05f;
  std::vector<float> channel = {0.5f, 1.25f};
  std::vector<std::uint8_t> rel(static_cast<std::size_t>(k_rows * (k_cols / 16)), 0x38);
  const std::string meta =
      R"({"format_version":"1.0","layers":{"blocks.0.attn.qkv_proj":{"format":"asym_w4a8_int8","group_size":16,"convrot":true,"convrot_groupsize":256}}})";
  std::vector<std::pair<std::string, tela::TensorView>> tensors = {
      {"blocks.0.attn.qkv_proj.weight", {tela::Dtype::i8, {k_rows, k_cols / 2}, reinterpret_cast<const std::byte*>(packed.data()), packed.size()}},
      {"blocks.0.attn.qkv_proj.weight_codebook",
       {tela::Dtype::f32, {16}, reinterpret_cast<const std::byte*>(book.data()), book.size() * sizeof(float)}},
      {"blocks.0.attn.qkv_proj.weight_s_channel",
       {tela::Dtype::f32, {k_rows}, reinterpret_cast<const std::byte*>(channel.data()), channel.size() * sizeof(float)}},
      {"blocks.0.attn.qkv_proj.weight_s_rel",
       {tela::Dtype::f8_e4m3, {k_rows, k_cols / 16}, reinterpret_cast<const std::byte*>(rel.data()), rel.size()}},
  };
  const std::pair<std::string, std::string> md[] = {{"_quantization_metadata", meta}};
  tela::write_safetensors(path, tensors, md);
  const tela::Safetensors st(path);
  const auto catalog = tela::model::read_asym_catalog(st);
  auto layer = tela::model::find_asym_layer(catalog, st, "diffusion_model.blocks.0.attn.qkv_proj");
  require(layer.has_value(), "header metadata is found under the diffusion_model prefix");
  require(layer->group_size == 16 && layer->convrot && layer->convrot_groupsize == 256, "layer fields");
  tela::model::expect_asym_tensors(st, "blocks.0.attn.qkv_proj", *layer, k_rows, k_cols);
  require(layer->s_rel_fp8, "s_rel is FP8");
  std::vector<std::int8_t> got(static_cast<std::size_t>(k_rows * k_cols));
  std::vector<float> scale(k_rows);
  tela::model::expand_asym_int8(st, "blocks.0.attn.qkv_proj", *layer, k_rows, k_cols, got.data(), scale.data());
  View view{packed.data(), book.data(), channel.data(), rel.data(), nullptr, k_rows, k_cols, 16};
  std::vector<std::int8_t> expect(got.size());
  std::vector<float> expect_scale(k_rows);
  grouped_int8(view, expect.data(), expect_scale.data());
  require(got == expect && scale == expect_scale, "loader expand matches the reference");
  layer->convrot = false;
  require(!error_of([&] { tela::model::expect_asym_tensors(st, "blocks.0.attn.qkv_proj", *layer, k_rows, k_cols); }).empty(),
          "convrot=false is rejected");
  require(!error_of([&] { tela::quant::verify_convrot_256(st, "blocks.0.attn.qkv_proj", k_cols); }).empty(),
          "verify_convrot_256 still rejects a file with no .comfy_quant");
}

TempDir scratch_dir() { return TempDir(); }

void write_layer(const fs::path& path, int rows, int cols, const std::vector<std::uint8_t>& packed,
                 const std::vector<float>& book, const std::vector<float>& channel, tela::Dtype rel_dtype,
                 const void* rel, std::size_t rel_bytes, std::string_view meta, std::string_view comfy) {
  std::vector<std::pair<std::string, tela::TensorView>> tensors = {
      {"blocks.0.attn.qkv_proj.weight",
       {tela::Dtype::i8, {rows, cols / 2}, reinterpret_cast<const std::byte*>(packed.data()), packed.size()}},
      {"blocks.0.attn.qkv_proj.weight_codebook",
       {tela::Dtype::f32, {16}, reinterpret_cast<const std::byte*>(book.data()), book.size() * sizeof(float)}},
      {"blocks.0.attn.qkv_proj.weight_s_channel",
       {tela::Dtype::f32, {rows}, reinterpret_cast<const std::byte*>(channel.data()), channel.size() * sizeof(float)}},
      {"blocks.0.attn.qkv_proj.weight_s_rel",
       {rel_dtype, {rows, cols / 16}, reinterpret_cast<const std::byte*>(rel), rel_bytes}},
  };
  std::string comfy_owned;
  if (!comfy.empty()) {
    comfy_owned.assign(comfy);
    tensors.push_back({"blocks.0.attn.qkv_proj.comfy_quant",
                       {tela::Dtype::u8, {static_cast<std::int64_t>(comfy_owned.size())},
                        reinterpret_cast<const std::byte*>(comfy_owned.data()), comfy_owned.size()}});
  }
  if (meta.empty()) {
    tela::write_safetensors(path, tensors);
  } else {
    const std::pair<std::string, std::string> md[] = {{"_quantization_metadata", std::string(meta)}};
    tela::write_safetensors(path, tensors, md);
  }
}

void test_expand_original_and_f32_rel() {
  constexpr int k_rows = 2;
  constexpr int k_cols = 256;
  std::vector<std::uint8_t> packed(static_cast<std::size_t>(k_rows * k_cols / 2), 0x3C);
  std::vector<float> book(16);
  for (int i = 0; i < 16; ++i) book[i] = (static_cast<float>(i) - 7.5f) * 0.07f;
  std::vector<float> channel = {0.5f, 1.25f};
  std::vector<float> rel(static_cast<std::size_t>(k_rows * (k_cols / 16)), 0.5f);
  const TempDir dir = scratch_dir();
  const fs::path path = dir.path / "f32_rel.safetensors";
  const std::string meta =
      R"({"format_version":"1.0","layers":{"blocks.0.attn.qkv_proj":{"format":"asym_w4a8_int8","group_size":16,"convrot":true,"convrot_groupsize":256}}})";
  write_layer(path, k_rows, k_cols, packed, book, channel, tela::Dtype::f32, rel.data(), rel.size() * sizeof(float), meta,
              {});
  const tela::Safetensors st(path);
  auto layer = tela::model::find_asym_layer(tela::model::read_asym_catalog(st), st, "blocks.0.attn.qkv_proj");
  require(layer.has_value(), "f32 s_rel layer is found");
  tela::model::expect_asym_tensors(st, "blocks.0.attn.qkv_proj", *layer, k_rows, k_cols);
  require(!layer->s_rel_fp8, "F32 s_rel clears the FP8 flag");
  std::vector<std::int8_t> got(static_cast<std::size_t>(k_rows * k_cols));
  std::vector<float> scale(k_rows);
  tela::model::expand_asym_int8(st, "blocks.0.attn.qkv_proj", *layer, k_rows, k_cols, got.data(), scale.data());
  View view{packed.data(), book.data(), channel.data(), nullptr, rel.data(), k_rows, k_cols, 16};
  std::vector<std::int8_t> expect(got.size());
  std::vector<float> expect_scale(k_rows);
  grouped_int8(view, expect.data(), expect_scale.data());
  require(got == expect && scale == expect_scale, "F32 s_rel expand matches the oracle");
  std::vector<float> original(got.size()), oracle(got.size());
  tela::model::expand_asym_original(st, "blocks.0.attn.qkv_proj", *layer, k_rows, k_cols, original.data());
  dequant_fp32(view, oracle.data());
  for (int n = 0; n < k_rows; ++n) tela::quant::convrot_256_inplace(oracle.data() + static_cast<std::size_t>(n) * k_cols, k_cols);
  float worst = 0.f;
  for (std::size_t i = 0; i < oracle.size(); ++i) worst = std::max(worst, std::fabs(original[i] - oracle[i]));
  require(worst == 0.f, "expand_asym_original matches dequant plus ConvRot-256");
  tela::model::AsymPacked packed_out;
  const std::string err = error_of([&] {
    tela::model::read_asym_packed(st, "blocks.0.attn.qkv_proj", *layer, k_rows, k_cols, packed_out);
  });
  require(err.find("grouped INT8") != std::string::npos, "F32 s_rel cannot stay packed");
}

void test_packed_lut_and_corrupt_inputs() {
  constexpr int k_rows = 2;
  constexpr int k_cols = 256;
  std::vector<std::uint8_t> packed(static_cast<std::size_t>(k_rows * k_cols / 2), 0x5A);
  std::vector<float> book(16, 0.1f);
  std::vector<float> channel = {0.5f, 0.75f};
  std::vector<std::uint8_t> rel(static_cast<std::size_t>(k_rows * (k_cols / 16)), 0x38);
  const TempDir scratch = scratch_dir();
  const fs::path& dir = scratch.path;
  const std::string meta =
      R"({"format_version":"1.0","layers":{"blocks.0.attn.qkv_proj":{"format":"asym_w4a8_int8","group_size":16,"convrot":true,"convrot_groupsize":256}}})";
  const fs::path ok = dir / "packed.safetensors";
  write_layer(ok, k_rows, k_cols, packed, book, channel, tela::Dtype::f8_e4m3, rel.data(), rel.size(), meta, {});
  const tela::Safetensors st(ok);
  auto layer = tela::model::find_asym_layer(tela::model::read_asym_catalog(st), st, "blocks.0.attn.qkv_proj");
  require(layer.has_value(), "packed layer");
  tela::model::expect_asym_tensors(st, "blocks.0.attn.qkv_proj", *layer, k_rows, k_cols);
  tela::model::AsymPacked out;
  tela::model::read_asym_packed(st, "blocks.0.attn.qkv_proj", *layer, k_rows, k_cols, out);
  std::vector<std::int8_t> lut(256 * 16);
  build_lut(book.data(), lut.data());
  require(out.lut == lut && out.codes == packed && out.s_rel == rel && out.s_channel == channel, "packed LUT matches the oracle");

  std::vector<float> bad_book = book;
  bad_book[3] = std::numeric_limits<float>::quiet_NaN();
  const fs::path nan_path = dir / "nan.safetensors";
  write_layer(nan_path, k_rows, k_cols, packed, bad_book, channel, tela::Dtype::f8_e4m3, rel.data(), rel.size(), meta, {});
  const tela::Safetensors nan_st(nan_path);
  auto nan_layer = tela::model::find_asym_layer(tela::model::read_asym_catalog(nan_st), nan_st, "blocks.0.attn.qkv_proj");
  require(nan_layer.has_value(), "NaN codebook file still has layer metadata");
  tela::model::expect_asym_tensors(nan_st, "blocks.0.attn.qkv_proj", *nan_layer, k_rows, k_cols);
  std::vector<std::int8_t> sink(static_cast<std::size_t>(k_rows * k_cols));
  std::vector<float> sink_scale(k_rows);
  require(!error_of([&] {
            tela::model::expand_asym_int8(nan_st, "blocks.0.attn.qkv_proj", *nan_layer, k_rows, k_cols, sink.data(),
                                          sink_scale.data());
          }).empty(),
          "NaN codebook is rejected");

  std::vector<float> neg = channel;
  neg[0] = -0.2f;
  const fs::path neg_path = dir / "neg.safetensors";
  write_layer(neg_path, k_rows, k_cols, packed, book, neg, tela::Dtype::f8_e4m3, rel.data(), rel.size(), meta, {});
  const tela::Safetensors neg_st(neg_path);
  auto neg_layer = tela::model::find_asym_layer(tela::model::read_asym_catalog(neg_st), neg_st, "blocks.0.attn.qkv_proj");
  require(neg_layer.has_value(), "negative s_channel file still has layer metadata");
  tela::model::expect_asym_tensors(neg_st, "blocks.0.attn.qkv_proj", *neg_layer, k_rows, k_cols);
  require(!error_of([&] {
            tela::model::expand_asym_int8(neg_st, "blocks.0.attn.qkv_proj", *neg_layer, k_rows, k_cols, sink.data(),
                                          sink_scale.data());
          }).empty(),
          "non-positive s_channel is rejected");

  const fs::path comfy_path = dir / "comfy.safetensors";
  write_layer(comfy_path, k_rows, k_cols, packed, book, channel, tela::Dtype::f8_e4m3, rel.data(), rel.size(), {},
              R"({"format":"asym_w4a8_int8","group_size":16,"convrot":true,"convrot_groupsize":256})");
  const tela::Safetensors comfy_st(comfy_path);
  auto comfy = tela::model::find_asym_layer({}, comfy_st, "blocks.0.attn.qkv_proj");
  require(comfy.has_value() && comfy->group_size == 16 && comfy->convrot, ".comfy_quant JSON selects the layer");

  const fs::path bad_json = dir / "bad_json.safetensors";
  write_layer(bad_json, k_rows, k_cols, packed, book, channel, tela::Dtype::f8_e4m3, rel.data(), rel.size(), {}, "{");
  const tela::Safetensors bad_st(bad_json);
  require(!error_of([&] { tela::model::find_asym_layer({}, bad_st, "blocks.0.attn.qkv_proj"); }).empty(),
          "malformed .comfy_quant JSON throws");

  std::string huge(5000, 'x');
  const fs::path huge_path = dir / "huge.safetensors";
  write_layer(huge_path, k_rows, k_cols, packed, book, channel, tela::Dtype::f8_e4m3, rel.data(), rel.size(), {}, huge);
  const tela::Safetensors huge_st(huge_path);
  require(!error_of([&] { tela::model::find_asym_layer({}, huge_st, "blocks.0.attn.qkv_proj"); }).empty(),
          "oversized .comfy_quant throws");
}

}

int main() {
  return check::run("asym_w4a8_decode", [] {
    test_nibble_and_round();
    test_grouped_int8_matches_lut();
    test_convrot_matches_hadamard();
    test_metadata_roundtrip();
    test_expand_original_and_f32_rel();
    test_packed_lut_and_corrupt_inputs();
  });
}
