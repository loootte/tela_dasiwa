#include "models/h3/asym.h"

#include "core/cast.cuh"
#include "models/common/quantize.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace tela::model {
namespace {

void read_bytes(const Safetensors& st, const std::string& key, void* dst, std::size_t bytes) {
  const TensorView& tv = st.at(key);
  if (tv.bytes != bytes)
    throw std::runtime_error(st.path().string() + ": " + key + " byte size " + std::to_string(tv.bytes) + " != " +
                             std::to_string(bytes));
  const ByteSource src = st.slice(tv);
  if (src.file) src.file->read_cached(src.offset_bytes, dst, src.bytes);
  else std::memcpy(dst, tv.data, src.bytes);
}

void require_finite(const float* v, std::size_t n, const std::string& where) {
  for (std::size_t i = 0; i < n; ++i)
    if (!std::isfinite(v[i]))
      throw std::runtime_error(where + " contains a non-finite value at index " + std::to_string(i));
}

void require_positive(const float* v, std::size_t n, const std::string& where) {
  for (std::size_t i = 0; i < n; ++i)
    if (!std::isfinite(v[i]) || v[i] <= 0.f)
      throw std::runtime_error(where + " must be finite and positive at index " + std::to_string(i));
}

int nibble(std::uint8_t packed, int k) noexcept {
  return (k & 1) ? static_cast<int>((packed >> 4) & 0x0Fu) : static_cast<int>(packed & 0x0Fu);
}

int round_i8(float x) noexcept {
  if (!std::isfinite(x)) return 0;
  const float q = std::nearbyint(x);
  if (q > 127.f) return 127;
  if (q < -127.f) return -127;
  return static_cast<int>(q);
}

struct HostView {
  const std::uint8_t* packed = nullptr;
  const float* codebook = nullptr;
  const float* s_channel = nullptr;
  const std::uint8_t* s_rel_fp8 = nullptr;
  const float* s_rel_f32 = nullptr;
  int rows = 0;
  int cols = 0;
  int group = 16;
};

float s_rel_at(const HostView& v, int row, int k) noexcept {
  const int groups = v.cols / v.group;
  const std::size_t i = static_cast<std::size_t>(row) * static_cast<std::size_t>(groups) +
                        static_cast<std::size_t>(k / v.group);
  if (v.s_rel_f32) return v.s_rel_f32[i];
  return decode_e4m3(v.s_rel_fp8[i]);
}

int code_at(const HostView& v, int row, int k) noexcept {
  const std::size_t i =
      static_cast<std::size_t>(row) * static_cast<std::size_t>(v.cols / 2) + static_cast<std::size_t>(k / 2);
  return nibble(v.packed[i], k);
}

void grouped_int8(const HostView& v, std::int8_t* codes, float* scale) noexcept {
  for (int n = 0; n < v.rows; ++n) {
    if (scale) scale[n] = v.s_channel[n];
    std::int8_t* dst = codes + static_cast<std::size_t>(n) * static_cast<std::size_t>(v.cols);
    for (int k = 0; k < v.cols; ++k)
      dst[k] = static_cast<std::int8_t>(round_i8(v.codebook[code_at(v, n, k)] * s_rel_at(v, n, k)));
  }
}

void dequant_fp32(const HostView& v, float* out) noexcept {
  for (int n = 0; n < v.rows; ++n) {
    float* dst = out + static_cast<std::size_t>(n) * static_cast<std::size_t>(v.cols);
    for (int k = 0; k < v.cols; ++k)
      dst[k] = v.codebook[code_at(v, n, k)] * v.s_channel[n] * s_rel_at(v, n, k);
  }
}

void build_lut(const float codebook[16], std::int8_t* lut) noexcept {
  for (int b = 0; b < 256; ++b) {
    const float s = decode_e4m3(static_cast<std::uint8_t>(b));
    std::int8_t* row = lut + static_cast<std::size_t>(b) * 16;
    for (int c = 0; c < 16; ++c) row[c] = static_cast<std::int8_t>(round_i8(codebook[c] * s));
  }
}

int json_int(const nlohmann::json& node, std::string_view key, const std::string& where) {
  if (!node.is_number_integer() || node.is_boolean())
    throw std::runtime_error(where + " '" + std::string(key) + "' must be an integer");
  const std::int64_t v = node.get<std::int64_t>();
  if (v <= 0 || v > (1 << 20)) throw std::runtime_error(where + " '" + std::string(key) + "' is out of range");
  return static_cast<int>(v);
}

std::optional<AsymLayer> parse_conf(const nlohmann::json& conf, const std::string& where) {
  if (!conf.is_object() || !conf.contains("format") || !conf["format"].is_string()) return std::nullopt;
  if (conf["format"].get<std::string>() != "asym_w4a8_int8") return std::nullopt;
  const nlohmann::json* params = nullptr;
  if (conf.contains("params") && conf["params"].is_object()) params = &conf["params"];
  auto field = [&](const char* key) -> const nlohmann::json* {
    if (conf.contains(key)) return &conf[key];
    if (params && params->contains(key)) return &(*params)[key];
    return nullptr;
  };
  AsymLayer layer;
  if (const nlohmann::json* gs = field("group_size")) layer.group_size = json_int(*gs, "group_size", where);
  if (const nlohmann::json* cr = field("convrot")) {
    if (!cr->is_boolean()) throw std::runtime_error(where + " 'convrot' must be a boolean");
    layer.convrot = cr->get<bool>();
  }
  if (const nlohmann::json* cg = field("convrot_groupsize"))
    layer.convrot_groupsize = json_int(*cg, "convrot_groupsize", where);
  return layer;
}

std::optional<AsymLayer> read_comfy(const Safetensors& st, std::string_view stem) {
  const std::string key = std::string(stem) + ".comfy_quant";
  if (!st.has(key)) return std::nullopt;
  const TensorView& cq = st.at(key);
  const std::string where = st.path().string() + ": " + key;
  if (cq.dtype != Dtype::u8 || cq.bytes == 0 || cq.bytes > 4096)
    throw std::runtime_error(where + " must be U8 with 1..4096 bytes");
  std::string raw(cq.bytes, '\0');
  read_bytes(st, key, raw.data(), cq.bytes);
  const nlohmann::json j = nlohmann::json::parse(raw, nullptr, false);
  if (j.is_discarded() || !j.is_object()) throw std::runtime_error(where + " is not a JSON object");
  if (!j.contains("format") || !j["format"].is_string() || j["format"].get<std::string>() != "asym_w4a8_int8")
    return std::nullopt;
  return parse_conf(j, where);
}

bool shape_is(const TensorView& v, std::initializer_list<std::int64_t> shape) {
  if (v.shape.size() != shape.size()) return false;
  std::size_t i = 0;
  for (std::int64_t d : shape)
    if (v.shape[i++] != d) return false;
  return true;
}

struct HostAsym {
  HostView view;
  std::vector<std::uint8_t> packed;
  std::vector<float> codebook;
  std::vector<float> channel;
  std::vector<std::uint8_t> rel_fp8;
  std::vector<float> rel_f32;
};

HostAsym read_host(const Safetensors& st, std::string_view stem, const AsymLayer& layer, int rows, int cols) {
  const std::string base(stem);
  const std::string where = st.path().string() + ": " + base;
  HostAsym host;
  host.packed.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2));
  host.codebook.resize(16);
  host.channel.resize(static_cast<std::size_t>(rows));
  read_bytes(st, base + ".weight", host.packed.data(), host.packed.size());
  read_bytes(st, base + ".weight_codebook", host.codebook.data(), host.codebook.size() * sizeof(float));
  read_bytes(st, base + ".weight_s_channel", host.channel.data(), host.channel.size() * sizeof(float));
  require_finite(host.codebook.data(), host.codebook.size(), where + ".weight_codebook");
  require_positive(host.channel.data(), host.channel.size(), where + ".weight_s_channel");
  const int groups = cols / layer.group_size;
  host.view.packed = host.packed.data();
  host.view.codebook = host.codebook.data();
  host.view.s_channel = host.channel.data();
  host.view.rows = rows;
  host.view.cols = cols;
  host.view.group = layer.group_size;
  if (layer.s_rel_fp8) {
    host.rel_fp8.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(groups));
    read_bytes(st, base + ".weight_s_rel", host.rel_fp8.data(), host.rel_fp8.size());
    host.view.s_rel_fp8 = host.rel_fp8.data();
  } else {
    host.rel_f32.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(groups));
    read_bytes(st, base + ".weight_s_rel", host.rel_f32.data(), host.rel_f32.size() * sizeof(float));
    require_finite(host.rel_f32.data(), host.rel_f32.size(), where + ".weight_s_rel");
    host.view.s_rel_f32 = host.rel_f32.data();
  }
  return host;
}

}

AsymCatalog read_asym_catalog(const Safetensors& st) {
  AsymCatalog cat;
  const auto& meta = st.metadata();
  const auto it = meta.find("_quantization_metadata");
  if (it == meta.end() || it->second.empty()) return cat;
  const nlohmann::json root = nlohmann::json::parse(it->second, nullptr, false);
  if (root.is_discarded() || !root.is_object())
    throw std::runtime_error(st.path().string() + ": __metadata__._quantization_metadata is not a JSON object");
  if (root.contains("format_version")) {
    if (!root["format_version"].is_string() || root["format_version"].get<std::string>() != "1.0")
      throw std::runtime_error(st.path().string() + ": _quantization_metadata format_version must be \"1.0\"");
  }
  if (!root.contains("layers") || !root["layers"].is_object()) return cat;
  for (const auto& [name, conf] : root["layers"].items()) {
    const std::string where = st.path().string() + ": _quantization_metadata layer " + name;
    if (auto layer = parse_conf(conf, where)) cat.layers.emplace(name, *layer);
  }
  return cat;
}

std::optional<AsymLayer> find_asym_layer(const AsymCatalog& catalog, const Safetensors& st, std::string_view stem) {
  auto from_catalog = [&](std::string_view key) -> std::optional<AsymLayer> {
    const auto it = catalog.layers.find(std::string(key));
    if (it == catalog.layers.end()) return std::nullopt;
    return it->second;
  };
  if (auto hit = from_catalog(stem)) return hit;
  for (const std::string_view prefix : {"diffusion_model.", "transformer.", "model.diffusion_model.", "model."}) {
    if (stem.starts_with(prefix)) {
      if (auto hit = from_catalog(stem.substr(prefix.size()))) return hit;
    }
  }
  return read_comfy(st, stem);
}

void expect_asym_tensors(const Safetensors& st, std::string_view stem, AsymLayer& layer, int rows, int cols) {
  const std::string base(stem);
  const std::string where = st.path().string() + ": " + base;
  if (rows <= 0 || cols <= 0 || (cols % 2) != 0)
    throw std::runtime_error(where + ": asym_w4a8_int8 requires positive rows and even cols");
  if (layer.group_size <= 0 || (cols % layer.group_size) != 0)
    throw std::runtime_error(where + ": group_size " + std::to_string(layer.group_size) +
                             " does not divide K=" + std::to_string(cols));
  if ((cols % 256) != 0)
    throw std::runtime_error(where + ": ConvRot-256 requires K divisible by 256 (got " + std::to_string(cols) + ")");
  if (!layer.convrot || layer.convrot_groupsize != 256)
    throw std::runtime_error(where +
                             ": asym_w4a8_int8 must be stored in the ConvRot-256 domain (convrot=true, convrot_groupsize=256)");
  const TensorView& weight = st.at(base + ".weight");
  if (weight.dtype != Dtype::i8 || !shape_is(weight, {rows, cols / 2}))
    throw std::runtime_error(where + ".weight must be I8 [" + std::to_string(rows) + ", " + std::to_string(cols / 2) +
                             "] for asym_w4a8_int8 (got " + dtype_name(weight.dtype) + " " + format_shape(weight.shape) +
                             ")");
  const TensorView& book = st.at(base + ".weight_codebook");
  if (book.dtype != Dtype::f32 || !shape_is(book, {16}))
    throw std::runtime_error(where + ".weight_codebook must be F32 [16]");
  const TensorView& channel = st.at(base + ".weight_s_channel");
  const bool channel_ok =
      channel.dtype == Dtype::f32 && (shape_is(channel, {rows}) || shape_is(channel, {rows, 1}));
  if (!channel_ok)
    throw std::runtime_error(where + ".weight_s_channel must be F32 [" + std::to_string(rows) + "] or [" +
                             std::to_string(rows) + ", 1] (got " + dtype_name(channel.dtype) + " " +
                             format_shape(channel.shape) + ")");
  const int groups = cols / layer.group_size;
  const TensorView& rel = st.at(base + ".weight_s_rel");
  if (!shape_is(rel, {rows, groups}))
    throw std::runtime_error(where + ".weight_s_rel must be [" + std::to_string(rows) + ", " + std::to_string(groups) +
                             "] (got " + format_shape(rel.shape) + ")");
  if (rel.dtype == Dtype::f8_e4m3) layer.s_rel_fp8 = true;
  else if (rel.dtype == Dtype::f32) layer.s_rel_fp8 = false;
  else
    throw std::runtime_error(where + ".weight_s_rel must be F8_E4M3 or F32 (got " + dtype_name(rel.dtype) + ")");
}

void expand_asym_int8(const Safetensors& st, std::string_view stem, const AsymLayer& layer, int rows, int cols,
                      std::int8_t* codes, float* scale) {
  const HostAsym host = read_host(st, stem, layer, rows, cols);
  grouped_int8(host.view, codes, scale);
}

void expand_asym_original(const Safetensors& st, std::string_view stem, const AsymLayer& layer, int rows, int cols,
                          float* out) {
  const HostAsym host = read_host(st, stem, layer, rows, cols);
  dequant_fp32(host.view, out);
  for (int n = 0; n < rows; ++n)
    quant::convrot_256_inplace(out + static_cast<std::size_t>(n) * static_cast<std::size_t>(cols), cols);
}

void read_asym_packed(const Safetensors& st, std::string_view stem, const AsymLayer& layer, int rows, int cols,
                      AsymPacked& out) {
  if (!layer.s_rel_fp8 || layer.group_size != 16)
    throw std::runtime_error(std::string(stem) +
                             ": packed runtime needs FP8 E4M3 s_rel and group_size 16; this layer stays grouped INT8");
  HostAsym host = read_host(st, stem, layer, rows, cols);
  out.codes = std::move(host.packed);
  out.s_rel = std::move(host.rel_fp8);
  out.s_channel = std::move(host.channel);
  out.lut.assign(static_cast<std::size_t>(256 * 16), 0);
  build_lut(host.codebook.data(), out.lut.data());
}

}
