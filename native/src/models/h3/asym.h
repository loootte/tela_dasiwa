#pragma once

#include "core/safetensors.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tela::model {

struct AsymLayer {
  int group_size = 16;
  bool convrot = true;
  int convrot_groupsize = 256;
  bool s_rel_fp8 = true;
};

struct AsymCatalog {
  std::unordered_map<std::string, AsymLayer> layers;
};

struct AsymPacked {
  std::vector<std::uint8_t> codes;
  std::vector<std::uint8_t> s_rel;
  std::vector<float> s_channel;
  std::vector<std::int8_t> lut;
};

AsymCatalog read_asym_catalog(const Safetensors& st);
std::optional<AsymLayer> find_asym_layer(const AsymCatalog& catalog, const Safetensors& st, std::string_view stem);
void expect_asym_tensors(const Safetensors& st, std::string_view stem, AsymLayer& layer, int rows, int cols);
void expand_asym_int8(const Safetensors& st, std::string_view stem, const AsymLayer& layer, int rows, int cols,
                      std::int8_t* codes, float* scale);
void expand_asym_original(const Safetensors& st, std::string_view stem, const AsymLayer& layer, int rows, int cols,
                          float* out);
void read_asym_packed(const Safetensors& st, std::string_view stem, const AsymLayer& layer, int rows, int cols,
                      AsymPacked& out);

}
