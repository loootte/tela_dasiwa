#pragma once

#include "kernels/attn/attn.h"
#include "kernels/linear/linear.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace tela::gpu {

struct Facts {
  int cc = 0;
  int sms = 0;
  std::size_t l2 = 0;
  std::size_t persisting_l2_max = 0;
  std::size_t smem_per_sm = 0;
  std::size_t smem = 0;
  std::size_t vram = 0;
  bool has_fp8 = false;
  bool has_fp4 = false;
  bool is_integrated = false;
};

enum class Support : std::uint8_t {
  tested,
  untested,
  unsupported,
};

enum class Residency : std::uint8_t {
  keep,
  park,
};
inline constexpr std::pair<std::string_view, Residency> residency_names[] = {{"keep", Residency::keep}, {"park", Residency::park}};

struct Precision {
  linear::Format weights;
  linear::Path linear;
  attn::Path dense;
  attn::Path sparse;
  linear::AsymMode asym = linear::AsymMode::int8;
};
std::string name(const Precision& precision);

struct Overrides {
  std::optional<linear::Format> weights;
  std::optional<linear::Path> linear;
  std::optional<attn::Path> dense, sparse;
  std::optional<Residency> residency;
  std::optional<linear::AsymMode> asym;
};

struct Profile {
  Facts facts;
  Support support;
  Precision precision;
  Residency residency;
};

Facts read(int device);
std::string device_name(int device);
bool has_fp4_device(int device) noexcept;
double dram_peak_gbps(int mem_clock_khz, int bus_bits, bool is_integrated) noexcept;
attn::Device device(const Facts& facts);
Profile pick(const Facts& facts, const Overrides& overrides);

bool supported(linear::Format format, const Facts& facts);
bool supported(linear::Path path, const Facts& facts);
bool supported(linear::Format format, linear::Path path, const Facts& facts);
bool supported(attn::Path path, const Facts& facts);

}
