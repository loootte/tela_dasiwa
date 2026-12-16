#include "lora/lora.h"
#include "lora/lora_internal.cuh"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <deque>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tela::lora {
namespace {

constexpr std::size_t k_align = 256;
constexpr std::size_t k_role_count = static_cast<std::size_t>(KeyRole::dora_scale) + 1;

constexpr std::size_t role_idx(KeyRole r) noexcept { return static_cast<std::size_t>(r); }
bool is_adapter_dtype(Dtype d) noexcept { return is_float_dtype(d) || d == Dtype::f8_e4m3; }

std::uint64_t tensor_numel(const TensorView& v) noexcept {
  std::uint64_t n = 1;
  for (std::int64_t d : v.shape) n *= static_cast<std::uint64_t>(d);
  return n;
}

std::string dot_to_under(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) out.push_back(c == '.' ? '_' : c);
  return out;
}

template <class T>
void swap_halves_vec(std::vector<T>& v, std::size_t rows, std::size_t cols, std::string_view name) {
  if ((rows & 1u) != 0) throw std::runtime_error("lora: swap_row_halves requires even row count for " + std::string(name));
  const std::ptrdiff_t half = static_cast<std::ptrdiff_t>((rows / 2) * cols);
  const std::ptrdiff_t total = static_cast<std::ptrdiff_t>(rows * cols);
  std::rotate(v.begin(), v.begin() + half, v.begin() + total);
}

std::vector<float> read_f32_flat(const Safetensors& map, std::string_view name) {
  const std::size_t n = static_cast<std::size_t>(tensor_numel(map.at(name)));
  std::vector<float> out(n);
  if (n > 0) read_into(map, name, out.data(), n);
  return out;
}

std::vector<float> matmul_f32(const float* a, int m, int k, const float* b, int n, bool trans_a = false) {
  std::vector<float> out(std::size_t(m) * std::size_t(n), 0.f);
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      double acc = 0.0;
      for (int p = 0; p < k; ++p)
        acc += double(trans_a ? a[std::size_t(p) * m + i] : a[std::size_t(i) * k + p]) * double(b[std::size_t(p) * n + j]);
      out[std::size_t(i) * n + j] = float(acc);
    }
  }
  return out;
}

std::vector<__nv_bfloat16> to_bf16_padded(const std::vector<float>& src, int sr, int sc, int dr, int dc, bool swap_halves,
                                          std::string_view name) {
  std::vector<__nv_bfloat16> out(std::size_t(dr) * std::size_t(dc), __float2bfloat16_rn(0.f));
  for (int r = 0; r < sr; ++r)
    for (int c = 0; c < sc; ++c) out[std::size_t(r) * dc + c] = __float2bfloat16_rn(src[std::size_t(r) * sc + c]);
  if (swap_halves) swap_halves_vec(out, std::size_t(sr), std::size_t(dc), name);
  return out;
}

std::vector<__nv_bfloat16> read_bf16_2d(const Safetensors& map, const std::string& name, const TensorView& view,
                                        int dr, int dc, bool swap_halves) {
  const std::size_t sr = std::size_t(view.shape[0]), sc = std::size_t(view.shape[1]);
  std::vector<__nv_bfloat16> out(std::size_t(dr) * std::size_t(dc), __float2bfloat16_rn(0.f));
  if (sc == std::size_t(dc)) {
    read_into(map, name, out.data(), sr * sc);
  } else {
    std::vector<__nv_bfloat16> raw(sr * sc);
    read_into(map, name, raw.data(), raw.size());
    for (std::size_t r = 0; r < sr; ++r) std::copy_n(raw.data() + r * sc, sc, out.data() + r * std::size_t(dc));
  }
  if (swap_halves) swap_halves_vec(out, sr, std::size_t(dc), name);
  return out;
}

struct TargetMatch {
  const Linear* linear = nullptr;
  int row_offset = 0;
  bool swap_up_halves = false;
  bool from_alias = false;
};

struct StemGroup {
  TargetMatch target{};
  std::string adapter_name;
  std::array<std::string, k_role_count> tensors{};
  std::string peft_alpha;
  bool has(KeyRole r) const noexcept { return !tensors[role_idx(r)].empty(); }
  const std::string& at(KeyRole r) const noexcept { return tensors[role_idx(r)]; }
};

struct Entry {
  std::size_t file_idx = 0;
  AdapterKind kind = AdapterKind::lora;
  int row_offset = 0, out_rows = 0, in_cols = 0;
  bool swap_up_halves = false;
  float alpha_scale = 1.f, strength = 1.f, scale = 0.f;
  std::string dora_name;
  bool dora_input_axis = false;
  int dora_elems = 0;
  int rank = 0, r1 = 0, c1 = 0, r2 = 0, c2 = 0, loha_r1 = 0, loha_r2 = 0;
  std::string t0, t1, t2, t3, t4, t5, t6;
};

struct BiasEntry {
  std::size_t file_idx = 0;
  std::string name;
  int row_offset = 0, rows = 0;
  bool swap_halves = false;
  float strength = 1.f;
};

struct PlannedItem {
  AdapterKind kind = AdapterKind::lora;
  int row_offset = 0, out_rows = 0, in_cols = 0, pad_rank = 0;
  float scale = 0.f, alpha_scale = 1.f, strength = 1.f;
  bool dora_input_axis = false;
  int dora_elems = 0, r1 = 0, c1 = 0, r2 = 0, c2 = 0;
  bool swap_kron_halves = false;
  int loha_r1 = 0, loha_r2 = 0;
  std::vector<const Entry*> entries;
};

void check_out_rows(const std::string& where, int actual, const Linear& lin, int row_offset, bool from_alias) {
  if (from_alias) {
    if (row_offset < 0 || actual < 1 || std::int64_t(row_offset) + actual > lin.rows)
      throw std::runtime_error(where + "sliced rows " + std::to_string(actual) + " at row_offset " +
                               std::to_string(row_offset) + " exceeds [" + std::to_string(lin.rows) + ", " +
                               std::to_string(lin.cols) + "]");
    return;
  }
  const bool exact = (actual == lin.rows);
  const bool prefix = (lin.base_rows > 0 && lin.rows > lin.base_rows && actual == lin.base_rows);
  if (!exact && !prefix)
    throw std::runtime_error(where + "output rows " + std::to_string(actual) + " does not match linear [" +
                             std::to_string(lin.rows) + ", " + std::to_string(lin.cols) + "]");
}

void check_2d_dtype(const std::string& where, const std::string& name, const TensorView& v) {
  if (!is_adapter_dtype(v.dtype))
    throw std::runtime_error(where + "tensor '" + name + "' has unsupported dtype " + dtype_name(v.dtype));
  if (v.shape.size() != 2 || v.shape[0] < 1 || v.shape[1] < 1)
    throw std::runtime_error(where + "tensor '" + name + "' has shape " + format_shape(v.shape) + ", expected 2-D");
}

void check_tucker_1x1(const std::string& where, const std::string& name, const TensorView& v) {
  if (!is_adapter_dtype(v.dtype))
    throw std::runtime_error(where + "tensor '" + name + "' has unsupported dtype " + dtype_name(v.dtype));
  const bool ok2 = v.shape.size() == 2 && v.shape[0] >= 1 && v.shape[1] >= 1;
  const bool ok4 = v.shape.size() == 4 && v.shape[0] >= 1 && v.shape[1] >= 1 && v.shape[2] == 1 && v.shape[3] == 1;
  if (!ok2 && !ok4)
    throw std::runtime_error(where + "Tucker tensor '" + name + "' has shape " + format_shape(v.shape) +
                             ", expected [r_a, r_b] or 1x1 [r_a, r_b, 1, 1]");
}

bool is_overlay_tensor(std::string_view name, const KeyPolicy& policy,
                       const std::unordered_map<std::string, const Linear*>& by_key) {
  if (policy.is_overlay && policy.is_overlay(policy.ctx, name)) return true;
  const std::string_view bare = strip_prefixes(name);
  for (std::string_view sfx : {".weight", ".weight_scale", ".comfy_quant"}) {
    if (!bare.ends_with(sfx)) continue;
    if (by_key.contains(std::string(bare.substr(0, bare.size() - sfx.size())))) return true;
  }
  return false;
}

const Linear* lookup_linear(const std::unordered_map<std::string, const Linear*>& by_key, std::string_view key) {
  if (const auto it = by_key.find(std::string(key)); it != by_key.end()) return it->second;
  const std::string_view bare = strip_prefixes(key);
  if (bare != key)
    if (const auto it = by_key.find(std::string(bare)); it != by_key.end()) return it->second;
  return nullptr;
}

TargetMatch resolve_target(std::string_view raw_stem, const std::unordered_map<std::string, const Linear*>& by_key,
                           const KeyPolicy& policy) {
  const std::string_view canonical = strip_prefixes(raw_stem);
  if (const Linear* lin = lookup_linear(by_key, canonical)) return {lin, 0, false, false};
  if (canonical != raw_stem)
    if (const Linear* lin = lookup_linear(by_key, raw_stem)) return {lin, 0, false, false};
  if (policy.alias) {
    std::optional<Alias> alias = policy.alias(policy.ctx, canonical);
    if (!alias && canonical != raw_stem) alias = policy.alias(policy.ctx, raw_stem);
    if (alias)
      if (const Linear* lin = lookup_linear(by_key, alias->target_key))
        return {lin, alias->row_offset, alias->swap_up_halves, true};
  }
  return {};
}

void record_skip(FileStats& st, const std::string& name, const TensorView& v) {
  ++st.skipped_tensors;
  st.skipped_params += tensor_numel(v);
  if (st.skipped_samples.size() < 3) st.skipped_samples.push_back(name);
}

bool matches_skip_in_cols(const Safetensors& map, const StemGroup& g, int skip_in_cols) {
  if (skip_in_cols <= 0) return false;
  auto dim1 = [&](KeyRole r) -> std::int64_t {
    if (!g.has(r)) return 0;
    const TensorView& v = map.at(g.at(r));
    return (v.shape.size() == 2 && v.shape[0] >= 1 && v.shape[1] >= 1) ? v.shape[1] : 0;
  };
  if (g.has(KeyRole::lora_down) && g.has(KeyRole::lora_up)) return dim1(KeyRole::lora_down) == skip_in_cols;
  if (g.has(KeyRole::diff)) return dim1(KeyRole::diff) == skip_in_cols;
  if (g.has(KeyRole::hada_w1_a) && g.has(KeyRole::hada_w1_b) && g.has(KeyRole::hada_w2_a) &&
      g.has(KeyRole::hada_w2_b) && g.has(KeyRole::hada_t1) == g.has(KeyRole::hada_t2))
    return dim1(KeyRole::hada_w1_b) == skip_in_cols && dim1(KeyRole::hada_w2_b) == skip_in_cols;
  auto kron_cols = [&](KeyRole dir, KeyRole dec_a, KeyRole dec_b, bool extra_dec = false) -> std::int64_t {
    const bool has_dir = g.has(dir);
    const bool has_dec = g.has(dec_a) || g.has(dec_b) || extra_dec;
    if (has_dir == has_dec) return 0;
    if (has_dir) return dim1(dir);
    return (g.has(dec_a) && g.has(dec_b)) ? dim1(dec_b) : 0;
  };
  const std::int64_t c1 = kron_cols(KeyRole::lokr_w1, KeyRole::lokr_w1_a, KeyRole::lokr_w1_b);
  const std::int64_t c2 = kron_cols(KeyRole::lokr_w2, KeyRole::lokr_w2_a, KeyRole::lokr_w2_b, g.has(KeyRole::lokr_t2));
  return c1 > 0 && c2 > 0 && c1 <= skip_in_cols && c2 <= skip_in_cols && c1 * c2 == skip_in_cols;
}

std::string join_samples(const std::vector<std::string>& samples) {
  std::string out;
  for (std::size_t i = 0; i < samples.size(); ++i) {
    if (i > 0) out += ", ";
    out += samples[i];
  }
  return out;
}

void validate_dora(const std::string& where, const Safetensors& map, const std::string& name, int out_rows, int in_cols,
                   bool& input_axis, int& elems) {
  const TensorView& v = map.at(name);
  if (!is_adapter_dtype(v.dtype))
    throw std::runtime_error(where + "dora_scale '" + name + "' has unsupported dtype " + dtype_name(v.dtype));
  const bool out_1d = v.shape.size() == 1 && v.shape[0] == out_rows;
  const bool out_2d = v.shape.size() == 2 && v.shape[0] == out_rows && v.shape[1] == 1;
  const bool out_4d = v.shape.size() == 4 && v.shape[0] == out_rows && v.shape[1] == 1 && v.shape[2] == 1 && v.shape[3] == 1;
  const bool in_2d = v.shape.size() == 2 && v.shape[0] == 1 && v.shape[1] == in_cols;
  if (out_1d || out_2d || out_4d) { input_axis = false; elems = out_rows; }
  else if (in_2d) { input_axis = true; elems = in_cols; }
  else
    throw std::runtime_error(where + "dora_scale '" + name + "' has shape " + format_shape(v.shape) +
                             ", expected [" + std::to_string(out_rows) + "] or [1, " + std::to_string(in_cols) + "]");
  for (float x : read_f32_flat(map, name))
    if (!std::isfinite(x)) throw std::runtime_error(where + "non-finite value in dora_scale '" + name + "'");
}

void parse_lora_entry(const std::string& where, const Safetensors& map, const StemGroup& g, const Linear& lin,
                      std::optional<double> tensor_alpha, std::optional<double> meta_alpha, float strength, Entry& e) {
  if (!g.has(KeyRole::lora_down) || !g.has(KeyRole::lora_up))
    throw std::runtime_error(where + "incomplete LoRA pair (missing down or up weight)");
  const TensorView &va = map.at(g.at(KeyRole::lora_down)), &vb = map.at(g.at(KeyRole::lora_up));
  check_2d_dtype(where, g.at(KeyRole::lora_down), va);
  check_2d_dtype(where, g.at(KeyRole::lora_up), vb);
  if (va.shape[1] != lin.cols)
    throw std::runtime_error(where + "lora_A is " + format_shape(va.shape) + ", expected [rank, " +
                             std::to_string(lin.cols) + "]");
  const int rank_in = int(va.shape[0]), rank_out = int(vb.shape[1]);
  check_out_rows(where, int(vb.shape[0]), lin, g.target.row_offset, g.target.from_alias);
  if (g.has(KeyRole::lora_mid)) {
    const TensorView& vm = map.at(g.at(KeyRole::lora_mid));
    check_tucker_1x1(where, g.at(KeyRole::lora_mid), vm);
    if (vm.shape[0] != rank_out || vm.shape[1] != rank_in)
      throw std::runtime_error(where + "lora_mid shape " + format_shape(vm.shape) + " disagrees with ranks");
    e.t2 = g.at(KeyRole::lora_mid);
  } else if (rank_in != rank_out) {
    throw std::runtime_error(where + "lora_B rank " + std::to_string(rank_out) + " != lora_A rank " +
                             std::to_string(rank_in));
  }
  const double alpha = tensor_alpha.value_or(meta_alpha.value_or(double(rank_in)));
  e.kind = AdapterKind::lora;
  e.out_rows = int(vb.shape[0]);
  e.rank = rank_out;
  e.alpha_scale = float(alpha / double(rank_in));
  e.scale = float(double(strength) * (alpha / double(rank_in)));
  e.t0 = g.at(KeyRole::lora_down);
  e.t1 = g.at(KeyRole::lora_up);
}

void parse_kron_entry(const std::string& where, const Safetensors& map, const StemGroup& g, const Linear& lin,
                      std::optional<double> tensor_alpha, float strength, Entry& e) {
  const bool w1_dir = g.has(KeyRole::lokr_w1), w1_dec = g.has(KeyRole::lokr_w1_a) || g.has(KeyRole::lokr_w1_b);
  const bool w2_dir = g.has(KeyRole::lokr_w2),
             w2_dec = g.has(KeyRole::lokr_w2_a) || g.has(KeyRole::lokr_w2_b) || g.has(KeyRole::lokr_t2);
  if ((w1_dir == w1_dec) || (w2_dir == w2_dec) || (w1_dec && (!g.has(KeyRole::lokr_w1_a) || !g.has(KeyRole::lokr_w1_b))) ||
      (w2_dec && (!g.has(KeyRole::lokr_w2_a) || !g.has(KeyRole::lokr_w2_b))))
    throw std::runtime_error(where + "incomplete or conflicting LoKr tensors");
  int dim = 0;
  if (w1_dir) {
    const TensorView& v = map.at(g.at(KeyRole::lokr_w1));
    check_2d_dtype(where, g.at(KeyRole::lokr_w1), v);
    e.r1 = int(v.shape[0]); e.c1 = int(v.shape[1]); e.t0 = g.at(KeyRole::lokr_w1);
  } else {
    const TensorView &va = map.at(g.at(KeyRole::lokr_w1_a)), &vb = map.at(g.at(KeyRole::lokr_w1_b));
    check_2d_dtype(where, g.at(KeyRole::lokr_w1_a), va);
    check_2d_dtype(where, g.at(KeyRole::lokr_w1_b), vb);
    if (va.shape[1] != vb.shape[0]) throw std::runtime_error(where + "lokr_w1_a/b inner rank mismatch");
    e.r1 = int(va.shape[0]); e.c1 = int(vb.shape[1]); dim = int(vb.shape[0]);
    e.t2 = g.at(KeyRole::lokr_w1_a); e.t3 = g.at(KeyRole::lokr_w1_b);
  }
  if (w2_dir) {
    const TensorView& v = map.at(g.at(KeyRole::lokr_w2));
    check_2d_dtype(where, g.at(KeyRole::lokr_w2), v);
    e.r2 = int(v.shape[0]); e.c2 = int(v.shape[1]); e.t1 = g.at(KeyRole::lokr_w2);
  } else {
    const TensorView &va = map.at(g.at(KeyRole::lokr_w2_a)), &vb = map.at(g.at(KeyRole::lokr_w2_b));
    check_2d_dtype(where, g.at(KeyRole::lokr_w2_a), va);
    check_2d_dtype(where, g.at(KeyRole::lokr_w2_b), vb);
    if (g.has(KeyRole::lokr_t2)) {
      const TensorView& vt = map.at(g.at(KeyRole::lokr_t2));
      check_tucker_1x1(where, g.at(KeyRole::lokr_t2), vt);
      if (va.shape[0] != vt.shape[0] || vb.shape[0] != vt.shape[1])
        throw std::runtime_error(where + "lokr_t2 shape disagrees with lokr_w2_a/b");
      e.r2 = int(va.shape[1]); e.c2 = int(vb.shape[1]); dim = int(vb.shape[0]); e.t6 = g.at(KeyRole::lokr_t2);
    } else {
      if (va.shape[1] != vb.shape[0]) throw std::runtime_error(where + "lokr_w2_a/b inner rank mismatch");
      e.r2 = int(va.shape[0]); e.c2 = int(vb.shape[1]); dim = int(vb.shape[0]);
    }
    e.t4 = g.at(KeyRole::lokr_w2_a); e.t5 = g.at(KeyRole::lokr_w2_b);
  }
  if (std::int64_t(e.c1) * e.c2 != lin.cols)
    throw std::runtime_error(where + "LoKr input cols mismatch");
  const std::int64_t kron_rows = std::int64_t(e.r1) * e.r2;
  if (kron_rows <= 0 || kron_rows > lin.rows) throw std::runtime_error(where + "LoKr output rows exceed linear");
  check_out_rows(where, int(kron_rows), lin, g.target.row_offset, g.target.from_alias);
  if (e.swap_up_halves && (kron_rows % 2 != 0))
    throw std::runtime_error(where + "LoKr swap_up_halves requires even output rows");
  const double alpha_sc = (dim > 0 && tensor_alpha) ? (*tensor_alpha / double(dim)) : 1.0;
  e.kind = AdapterKind::kron;
  e.out_rows = int(kron_rows);
  e.alpha_scale = float(alpha_sc);
  e.scale = float(double(strength) * alpha_sc);
}

void parse_loha_entry(const std::string& where, const Safetensors& map, const StemGroup& g, const Linear& lin,
                      std::optional<double> tensor_alpha, float strength, Entry& e) {
  if (!g.has(KeyRole::hada_w1_a) || !g.has(KeyRole::hada_w1_b) || !g.has(KeyRole::hada_w2_a) ||
      !g.has(KeyRole::hada_w2_b) || (g.has(KeyRole::hada_t1) != g.has(KeyRole::hada_t2)))
    throw std::runtime_error(where + "incomplete LoHa tensors");
  const TensorView &w1a = map.at(g.at(KeyRole::hada_w1_a)), &w1b = map.at(g.at(KeyRole::hada_w1_b));
  const TensorView &w2a = map.at(g.at(KeyRole::hada_w2_a)), &w2b = map.at(g.at(KeyRole::hada_w2_b));
  check_2d_dtype(where, g.at(KeyRole::hada_w1_a), w1a);
  check_2d_dtype(where, g.at(KeyRole::hada_w1_b), w1b);
  check_2d_dtype(where, g.at(KeyRole::hada_w2_a), w2a);
  check_2d_dtype(where, g.at(KeyRole::hada_w2_b), w2b);
  int out_rows = 0;
  if (g.has(KeyRole::hada_t1)) {
    const TensorView &t1 = map.at(g.at(KeyRole::hada_t1)), &t2 = map.at(g.at(KeyRole::hada_t2));
    check_tucker_1x1(where, g.at(KeyRole::hada_t1), t1);
    check_tucker_1x1(where, g.at(KeyRole::hada_t2), t2);
    if (w1a.shape[0] != t1.shape[0] || w1b.shape[0] != t1.shape[1] || w1b.shape[1] != lin.cols ||
        w2a.shape[0] != t2.shape[0] || w2b.shape[0] != t2.shape[1] || w2b.shape[1] != lin.cols ||
        w1a.shape[1] != w2a.shape[1])
      throw std::runtime_error(where + "Tucker LoHa shape mismatch");
    out_rows = int(w1a.shape[1]); e.loha_r1 = int(w1b.shape[0]); e.loha_r2 = int(w2b.shape[0]);
    e.t4 = g.at(KeyRole::hada_t1); e.t5 = g.at(KeyRole::hada_t2);
  } else {
    if (w1a.shape[1] != w1b.shape[0] || w1b.shape[1] != lin.cols || w2a.shape[1] != w2b.shape[0] ||
        w2b.shape[1] != lin.cols || w1a.shape[0] != w2a.shape[0])
      throw std::runtime_error(where + "LoHa shape mismatch");
    out_rows = int(w1a.shape[0]); e.loha_r1 = int(w1b.shape[0]); e.loha_r2 = int(w2b.shape[0]);
  }
  check_out_rows(where, out_rows, lin, g.target.row_offset, g.target.from_alias);
  const double alpha_sc = tensor_alpha ? (*tensor_alpha / double(e.loha_r1)) : 1.0;
  e.kind = AdapterKind::loha;
  e.out_rows = out_rows;
  e.alpha_scale = float(alpha_sc);
  e.scale = float(double(strength) * alpha_sc);
  e.t0 = g.at(KeyRole::hada_w1_a); e.t1 = g.at(KeyRole::hada_w1_b);
  e.t2 = g.at(KeyRole::hada_w2_a); e.t3 = g.at(KeyRole::hada_w2_b);
}

std::vector<__nv_bfloat16> build_lora_a(const Safetensors& map, const Entry& e, int pad_rank) {
  if (e.t2.empty()) return read_bf16_2d(map, e.t0, map.at(e.t0), pad_rank, e.in_cols, false);
  const TensorView &va = map.at(e.t0), &vm = map.at(e.t2);
  const auto eff = matmul_f32(read_f32_flat(map, e.t2).data(), int(vm.shape[0]), int(va.shape[0]),
                              read_f32_flat(map, e.t0).data(), e.in_cols, false);
  return to_bf16_padded(eff, int(vm.shape[0]), e.in_cols, pad_rank, e.in_cols, false, e.t0);
}

std::vector<__nv_bfloat16> build_kron_w1(const Safetensors& map, const Entry& e, bool swap_now) {
  if (!e.t0.empty()) return read_bf16_2d(map, e.t0, map.at(e.t0), e.r1, e.c1, swap_now);
  const auto prod = matmul_f32(read_f32_flat(map, e.t2).data(), e.r1, int(map.at(e.t2).shape[1]),
                               read_f32_flat(map, e.t3).data(), e.c1, false);
  return to_bf16_padded(prod, e.r1, e.c1, e.r1, e.c1, swap_now, e.t2);
}

std::vector<__nv_bfloat16> build_kron_w2(const Safetensors& map, const Entry& e) {
  if (!e.t1.empty()) return read_bf16_2d(map, e.t1, map.at(e.t1), e.r2, e.c2, false);
  const auto a = read_f32_flat(map, e.t4), b = read_f32_flat(map, e.t5);
  if (e.t6.empty()) {
    const auto prod = matmul_f32(a.data(), e.r2, int(map.at(e.t4).shape[1]), b.data(), e.c2, false);
    return to_bf16_padded(prod, e.r2, e.c2, e.r2, e.c2, false, e.t4);
  }
  const TensorView& vt = map.at(e.t6);
  const int ra = int(vt.shape[0]), rb = int(vt.shape[1]);
  const auto at = matmul_f32(a.data(), e.r2, ra, read_f32_flat(map, e.t6).data(), rb, true);
  return to_bf16_padded(matmul_f32(at.data(), e.r2, rb, b.data(), e.c2, false), e.r2, e.c2, e.r2, e.c2, false, e.t6);
}

std::vector<__nv_bfloat16> build_loha_wa(const Safetensors& map, const std::string& wa_name, const std::string& t_name,
                                         int out_rows, int rank, bool swap_halves) {
  if (t_name.empty()) return read_bf16_2d(map, wa_name, map.at(wa_name), out_rows, rank, swap_halves);
  const TensorView& vt = map.at(t_name);
  const auto eff = matmul_f32(read_f32_flat(map, wa_name).data(), out_rows, int(vt.shape[0]),
                              read_f32_flat(map, t_name).data(), int(vt.shape[1]), true);
  return to_bf16_padded(eff, out_rows, int(vt.shape[1]), out_rows, int(vt.shape[1]), swap_halves, wa_name);
}

std::vector<float> build_dora(const Safetensors& map, const Entry& e) {
  auto d = read_f32_flat(map, e.dora_name);
  if (!e.dora_input_axis && e.swap_up_halves) swap_halves_vec(d, std::size_t(e.out_rows), 1, e.dora_name);
  return d;
}

std::size_t bf16_aligned(std::int64_t r, std::int64_t c) noexcept {
  return round_up(std::size_t(r) * std::size_t(c) * sizeof(__nv_bfloat16), k_align);
}

}

struct Stack::Impl {
  std::vector<Linear> linears;
  std::unordered_map<std::string, const Linear*> linear_by_bare;
  std::unordered_map<std::string, std::vector<Entry>> by_target;
  std::unordered_map<std::string, std::vector<BiasEntry>> bias_by_target;
};

Stack::Stack() : impl(std::make_unique<Impl>()) {}
Stack::~Stack() = default;
Stack::Stack(Stack&&) noexcept = default;
Stack& Stack::operator=(Stack&&) noexcept = default;

namespace {

std::vector<PlannedItem> plan_target(const Stack& stack, Apply apply, std::string_view key) {
  std::vector<PlannedItem> out;
  if (!stack.impl) return out;
  const std::string bare(strip_prefixes(key));
  const auto it = stack.impl->by_target.find(bare);
  if (it == stack.impl->by_target.end()) return out;
  const auto lit = stack.impl->linear_by_bare.find(bare);
  const BranchKind branch_kind = (lit != stack.impl->linear_by_bare.end()) ? lit->second->branch : BranchKind::kernel;
  const bool pack_kernel_branch = (apply == Apply::branch && branch_kind == BranchKind::kernel);

  for (const Entry& e : it->second) {
    if (stack.files[e.file_idx].apply != apply) continue;
    if (e.strength == 0.f || (e.dora_name.empty() && e.scale == 0.f)) continue;
    if (pack_kernel_branch && e.kind == AdapterKind::lora) {
      PlannedItem* grp = nullptr;
      for (PlannedItem& p : out)
        if (p.kind == AdapterKind::lora && p.row_offset == e.row_offset && p.out_rows == e.out_rows) { grp = &p; break; }
      if (!grp)
        grp = &out.emplace_back(PlannedItem{.kind = AdapterKind::lora, .row_offset = e.row_offset,
                                            .out_rows = e.out_rows, .in_cols = e.in_cols});
      grp->entries.push_back(&e);
      continue;
    }
    PlannedItem item{.kind = e.kind, .row_offset = e.row_offset, .out_rows = e.out_rows, .in_cols = e.in_cols,
                     .pad_rank = e.rank, .scale = e.scale, .alpha_scale = e.alpha_scale, .strength = e.strength,
                     .dora_input_axis = e.dora_input_axis, .dora_elems = e.dora_elems, .r1 = e.r1, .c1 = e.c1,
                     .r2 = e.r2, .c2 = e.c2,
                     .swap_kron_halves = (e.kind == AdapterKind::kron) && e.swap_up_halves && (e.r1 % 2 != 0),
                     .loha_r1 = e.loha_r1, .loha_r2 = e.loha_r2, .entries = {&e}};
    out.push_back(std::move(item));
  }
  if (pack_kernel_branch) {
    for (PlannedItem& p : out) {
      if (p.kind != AdapterKind::lora) continue;
      int sum_r = 0;
      for (const Entry* e : p.entries) sum_r += e->rank;
      p.pad_rank = int(round_up(std::size_t(sum_r), std::size_t(8)));
      p.scale = p.entries.size() == 1 ? p.entries[0]->scale : 1.f;
      p.alpha_scale = p.entries.size() == 1 ? p.entries[0]->alpha_scale : 1.f;
      p.strength = p.entries.size() == 1 ? p.entries[0]->strength : 1.f;
    }
  }
  return out;
}

template <class EmitBf16, class EmitRaw, class EmitF32>
std::vector<Factors> emit_planned(const Stack& stack, const std::vector<PlannedItem>& items, EmitBf16&& emit_bf16,
                                  EmitRaw&& emit_raw, EmitF32&& emit_f32) {
  auto emit_view = [&](const Safetensors& map, const std::string& name, int dr, int dc, bool swap_halves) {
    const TensorView& v = map.at(name);
    const std::size_t bytes = std::size_t(dr) * std::size_t(dc) * sizeof(__nv_bfloat16);
    if (v.dtype == Dtype::bf16 && !swap_halves && v.shape[0] == dr && v.shape[1] == dc) return emit_raw(map, v, bytes);
    return emit_bf16(read_bf16_2d(map, name, v, dr, dc, swap_halves));
  };
  std::vector<Factors> out;
  out.reserve(items.size());
  for (const PlannedItem& p : items) {
    const Entry& e = *p.entries[0];
    const Safetensors& map = stack.maps[e.file_idx];
    const float* dora_ptr = p.dora_elems > 0 ? emit_f32(build_dora(map, e)) : nullptr;
    switch (p.kind) {
      case AdapterKind::lora: {
        if (p.entries.size() == 1) {
          const __nv_bfloat16* a = e.t2.empty() ? emit_view(map, e.t0, p.pad_rank, p.in_cols, false)
                                                : emit_bf16(build_lora_a(map, e, p.pad_rank));
          const __nv_bfloat16* b = emit_view(map, e.t1, p.out_rows, p.pad_rank, e.swap_up_halves);
          out.push_back(Factors::make_lora(a, b, p.pad_rank, p.out_rows, p.scale, p.alpha_scale, p.strength,
                                           p.row_offset, dora_ptr, p.dora_input_axis));
        } else {
          std::vector<__nv_bfloat16> a_buf(std::size_t(p.pad_rank) * p.in_cols, __float2bfloat16_rn(0.f));
          std::vector<__nv_bfloat16> b_buf(std::size_t(p.out_rows) * p.pad_rank, __float2bfloat16_rn(0.f));
          int r_off = 0;
          for (const Entry* pe : p.entries) {
            const Safetensors& pmap = stack.maps[pe->file_idx];
            const auto ap = build_lora_a(pmap, *pe, pe->rank);
            std::copy_n(ap.data(), ap.size(), a_buf.data() + std::size_t(r_off) * p.in_cols);
            const auto bp = read_bf16_2d(pmap, pe->t1, pmap.at(pe->t1), p.out_rows, pe->rank, pe->swap_up_halves);
            for (int row = 0; row < p.out_rows; ++row) {
              const __nv_bfloat16* src = bp.data() + std::size_t(row) * pe->rank;
              __nv_bfloat16* dst = b_buf.data() + std::size_t(row) * p.pad_rank + r_off;
              for (int k = 0; k < pe->rank; ++k) dst[k] = __float2bfloat16_rn(__bfloat162float(src[k]) * pe->scale);
            }
            r_off += pe->rank;
          }
          out.push_back(Factors::make_lora(emit_bf16(std::move(a_buf)), emit_bf16(std::move(b_buf)), p.pad_rank,
                                           p.out_rows, 1.f, 1.f, 1.f, p.row_offset));
        }
        break;
      }
      case AdapterKind::kron: {
        const bool swap_w1 = e.swap_up_halves && (e.r1 % 2 == 0);
        const __nv_bfloat16* w1 =
            !e.t0.empty() ? emit_view(map, e.t0, e.r1, e.c1, swap_w1) : emit_bf16(build_kron_w1(map, e, swap_w1));
        const __nv_bfloat16* w2 =
            !e.t1.empty() ? emit_view(map, e.t1, e.r2, e.c2, false) : emit_bf16(build_kron_w2(map, e));
        out.push_back(Factors::make_kron(w1, w2, e.r1, e.c1, e.r2, e.c2, p.swap_kron_halves, p.scale, p.alpha_scale,
                                         p.strength, p.row_offset, dora_ptr, p.dora_input_axis));
        break;
      }
      case AdapterKind::loha: {
        const __nv_bfloat16* w1_a =
            e.t4.empty() ? emit_view(map, e.t0, p.out_rows, p.loha_r1, e.swap_up_halves)
                         : emit_bf16(build_loha_wa(map, e.t0, e.t4, p.out_rows, p.loha_r1, e.swap_up_halves));
        const __nv_bfloat16* w1_b = emit_view(map, e.t1, p.loha_r1, p.in_cols, false);
        const __nv_bfloat16* w2_a =
            e.t5.empty() ? emit_view(map, e.t2, p.out_rows, p.loha_r2, e.swap_up_halves)
                         : emit_bf16(build_loha_wa(map, e.t2, e.t5, p.out_rows, p.loha_r2, e.swap_up_halves));
        const __nv_bfloat16* w2_b = emit_view(map, e.t3, p.loha_r2, p.in_cols, false);
        out.push_back(Factors::make_loha(w1_a, w1_b, w2_a, w2_b, p.loha_r1, p.loha_r2, p.out_rows, p.scale,
                                         p.alpha_scale, p.strength, p.row_offset, dora_ptr, p.dora_input_axis));
        break;
      }
      case AdapterKind::diff: {
        const __nv_bfloat16* delta = emit_view(map, e.t0, p.out_rows, p.in_cols, e.swap_up_halves);
        out.push_back(Factors::make_diff(delta, p.out_rows, p.scale, p.strength, p.row_offset, dora_ptr,
                                         p.dora_input_axis));
        break;
      }
    }
  }
  return out;
}

}

Stack open(std::span<const File> files, std::span<const Linear> linears, KeyPolicy policy) {
  Stack stack;
  stack.files.assign(files.begin(), files.end());
  stack.maps.reserve(files.size());
  stack.stats.resize(files.size());
  stack.impl->linears.assign(linears.begin(), linears.end());

  std::unordered_map<std::string, const Linear*> by_key;
  by_key.reserve(linears.size() * 5);
  stack.impl->linear_by_bare.reserve(linears.size());
  for (const Linear& lin : stack.impl->linears) {
    const std::string bare_str(strip_prefixes(lin.key));
    const std::string under = dot_to_under(bare_str);
    stack.impl->linear_by_bare.emplace(bare_str, &lin);
    by_key.emplace(lin.key, &lin);
    by_key.emplace(bare_str, &lin);
    by_key.emplace("lora_unet_" + under, &lin);
    by_key.emplace("lycoris_" + under, &lin);
    by_key.emplace("lora_transformer_" + under, &lin);
  }

  for (std::size_t file_idx = 0; file_idx < files.size(); ++file_idx) {
    const File& file = files[file_idx];
    if (!std::isfinite(file.strength)) throw std::runtime_error(file.path.string() + ": non-finite LoRA strength");
    const Safetensors& map = stack.maps.emplace_back(file.path);
    const std::optional<double> meta_alpha = detail::metadata_alpha(map, file.path);
    FileStats& st = stack.stats[file_idx];
    bool claimed_by_policy = false;

    std::unordered_map<std::string, StemGroup> groups;
    std::vector<std::string> stem_order;
    std::vector<std::pair<std::string, ParsedKey>> alphas;

    for (const std::string& name : map.names()) {
      const std::optional<ParsedKey> pk = parse_adapter_key(name);
      if (!pk) {
        if (is_overlay_tensor(name, policy, by_key) ||
            (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, name))) {
          claimed_by_policy = true;
          continue;
        }
        record_skip(st, name, map.at(name));
        continue;
      }
      if (pk->role == KeyRole::alpha) { alphas.emplace_back(name, *pk); continue; }
      const TargetMatch match = resolve_target(pk->stem, by_key, policy);
      if (!match.linear) {
        if ((policy.is_overlay && policy.is_overlay(policy.ctx, name)) ||
            (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, name))) {
          claimed_by_policy = true;
          continue;
        }
        record_skip(st, name, map.at(name));
        continue;
      }
      const std::string stem_key(pk->stem);
      auto [git, inserted] = groups.try_emplace(stem_key);
      if (inserted) { git->second.target = match; stem_order.push_back(stem_key); }
      StemGroup& g = git->second;
      if (!pk->adapter_name.empty()) {
        if (g.adapter_name.empty()) g.adapter_name = std::string(pk->adapter_name);
        else if (g.adapter_name != pk->adapter_name)
          throw std::runtime_error(file.path.string() + ": stem '" + stem_key +
                                   "' has conflicting PEFT adapters '" + g.adapter_name + "' and '" +
                                   std::string(pk->adapter_name) + "'");
      }
      std::string& slot = g.tensors[role_idx(pk->role)];
      if (!slot.empty())
        throw std::runtime_error(file.path.string() + ": duplicate tensor '" + name + "' (conflicts with '" + slot + "')");
      slot = name;
    }

    for (const auto& [name, pk] : alphas) {
      if (const auto git = groups.find(std::string(pk.stem)); git != groups.end()) {
        git->second.tensors[role_idx(KeyRole::alpha)] = name;
        continue;
      }
      if (const std::size_t dot = pk.stem.rfind('.'); dot != std::string_view::npos) {
        const std::string base(pk.stem.substr(0, dot));
        if (const auto git = groups.find(base); git != groups.end() && !git->second.adapter_name.empty() &&
            git->second.adapter_name == pk.stem.substr(dot + 1)) {
          git->second.peft_alpha = name;
          continue;
        }
      }
      if (resolve_target(pk.stem, by_key, policy).linear != nullptr)
        throw std::runtime_error(file.path.string() + ": orphaned .alpha tensor '" + name + "' on matched linear");
      if (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, name)) {
        claimed_by_policy = true;
        continue;
      }
      record_skip(st, name, map.at(name));
    }

    for (const std::string& stem : stem_order) {
      const StemGroup& g = groups.at(stem);
      const Linear& lin = *g.target.linear;
      const std::string bare_target(strip_prefixes(lin.key));
      const std::string where = file.path.string() + ": key '" + stem + "': ";

      const bool has_lora = g.has(KeyRole::lora_down) || g.has(KeyRole::lora_up) || g.has(KeyRole::lora_mid);
      const bool has_kron = g.has(KeyRole::lokr_w1) || g.has(KeyRole::lokr_w2) || g.has(KeyRole::lokr_w1_a) ||
                            g.has(KeyRole::lokr_w1_b) || g.has(KeyRole::lokr_w2_a) || g.has(KeyRole::lokr_w2_b) ||
                            g.has(KeyRole::lokr_t2);
      const bool has_loha = g.has(KeyRole::hada_w1_a) || g.has(KeyRole::hada_w1_b) || g.has(KeyRole::hada_w2_a) ||
                            g.has(KeyRole::hada_w2_b) || g.has(KeyRole::hada_t1) || g.has(KeyRole::hada_t2);
      const bool has_diff = g.has(KeyRole::diff), has_diff_b = g.has(KeyRole::diff_b);
      const int family_count = int(has_lora) + int(has_kron) + int(has_loha) + int(has_diff);
      if (family_count > 1) throw std::runtime_error(where + "conflicting adapter types on the same linear");
      if (family_count == 0 && !has_diff_b)
        throw std::runtime_error(where + "orphaned modifier tensor without adapter weights");
      if (g.has(KeyRole::dora_scale) && family_count == 0)
        throw std::runtime_error(where + "orphaned dora_scale without adapter weights");
      if ((!g.peft_alpha.empty() || g.has(KeyRole::alpha)) && family_count == 0)
        throw std::runtime_error(where + "orphaned .alpha without adapter weights");

      if (lin.skip_in_cols > 0 && lin.skip_in_cols != lin.cols && matches_skip_in_cols(map, g, lin.skip_in_cols)) {
        for (const std::string& tn : g.tensors)
          if (!tn.empty()) record_skip(st, tn, map.at(tn));
        if (!g.peft_alpha.empty()) record_skip(st, g.peft_alpha, map.at(g.peft_alpha));
        continue;
      }

      std::optional<double> tensor_alpha;
      if (!g.peft_alpha.empty()) tensor_alpha = detail::read_alpha_checked(map, file.path, g.peft_alpha);
      else if (g.has(KeyRole::alpha)) tensor_alpha = detail::read_alpha_checked(map, file.path, g.at(KeyRole::alpha));

      auto reject_branch_kernel = [&](const char* what) {
        if (file.apply == Apply::branch && lin.branch == BranchKind::kernel) {
          throw std::runtime_error(file.path.string() + ": " + what + " on '" + lin.key +
                                   "' is not supported on kernel :branch; use :fold on BF16/INT8 or bake with "
                                   "`tela quantize --lora " + file.path.filename().string() + ":1.0:fold`");
        }
      };

      std::uint64_t params = 0;
      for (const std::string& tn : g.tensors)
        if (!tn.empty()) params += tensor_numel(map.at(tn));
      if (!g.peft_alpha.empty()) params += tensor_numel(map.at(g.peft_alpha));

      if (family_count == 1) {
        Entry e{.file_idx = file_idx, .row_offset = g.target.row_offset, .in_cols = lin.cols,
                .swap_up_halves = g.target.swap_up_halves, .strength = file.strength};
        if (has_lora) parse_lora_entry(where, map, g, lin, tensor_alpha, meta_alpha, file.strength, e);
        else if (has_kron) parse_kron_entry(where, map, g, lin, tensor_alpha, file.strength, e);
        else if (has_loha) {
          reject_branch_kernel("LoHa");
          parse_loha_entry(where, map, g, lin, tensor_alpha, file.strength, e);
        } else {
          reject_branch_kernel("full-rank .diff");
          const TensorView& vd = map.at(g.at(KeyRole::diff));
          check_2d_dtype(where, g.at(KeyRole::diff), vd);
          if (vd.shape[1] != lin.cols) throw std::runtime_error(where + "diff cols mismatch");
          check_out_rows(where, int(vd.shape[0]), lin, g.target.row_offset, g.target.from_alias);
          e.kind = AdapterKind::diff; e.out_rows = int(vd.shape[0]); e.scale = file.strength; e.t0 = g.at(KeyRole::diff);
        }
        if (g.has(KeyRole::dora_scale)) {
          reject_branch_kernel("DoRA");
          e.dora_name = g.at(KeyRole::dora_scale);
          validate_dora(where, map, e.dora_name, e.out_rows, lin.cols, e.dora_input_axis, e.dora_elems);
        }
        stack.impl->by_target[bare_target].push_back(std::move(e));
      }

      bool bias_matched = false;
      if (has_diff_b) {
        const std::string& bn = g.at(KeyRole::diff_b);
        const TensorView& vb = map.at(bn);
        if (!lin.has_bias) {
          if (file.apply == Apply::branch && lin.branch == BranchKind::kernel) reject_branch_kernel("bias .diff_b");
          params -= tensor_numel(vb);
          record_skip(st, bn, vb);
        } else {
          reject_branch_kernel("bias .diff_b");
          if (!is_adapter_dtype(vb.dtype) || vb.shape.size() != 1 || vb.shape[0] < 1)
            throw std::runtime_error(where + "diff_b '" + bn + "' must be 1-D float/FP8");
          check_out_rows(where, int(vb.shape[0]), lin, g.target.row_offset, g.target.from_alias);
          if (g.target.swap_up_halves && (vb.shape[0] % 2 != 0))
            throw std::runtime_error(where + "diff_b swap_up_halves requires even length");
          stack.impl->bias_by_target[bare_target].push_back(
              {file_idx, bn, g.target.row_offset, int(vb.shape[0]), g.target.swap_up_halves, file.strength});
          bias_matched = true;
        }
      }
      if (family_count == 1 || bias_matched) {
        ++st.matched_adapters;
        st.matched_params += params;
      }
    }

    if (st.matched_adapters == 0 && !claimed_by_policy) {
      if (policy.unmatched_hint) {
        for (const std::string& name : map.names()) {
          if (const std::string_view hint = policy.unmatched_hint(policy.ctx, name); !hint.empty())
            throw std::runtime_error(file.path.string() + ": '" + name + "' is " + std::string(hint));
        }
      }
      throw std::runtime_error(file.path.string() + ": 0 adapter tensors matched the model (skipped " +
                               std::to_string(st.skipped_tensors) + " tensors" +
                               (st.skipped_samples.empty() ? "" : (", e.g. " + join_samples(st.skipped_samples))) +
                               "); check model architecture");
    }
    if (st.matched_adapters > 0 && st.skipped_tensors > 0) {
      const std::uint64_t total_p = st.matched_params + st.skipped_params;
      const double pct = total_p > 0 ? (100.0 * double(st.skipped_params) / double(total_p)) : 0.0;
      log("lora",
          std::format("{}: loaded {} adapter(s); skipped {} unmatched/incompatible tensor(s) ({:.1f}% of params, e.g. {})",
                      file.path.filename().string(), st.matched_adapters, st.skipped_tensors, pct,
                      join_samples(st.skipped_samples)));
    }
  }
  return stack;
}

bool has_entries(const Stack& stack, Apply apply, std::string_view key) noexcept {
  if (!stack.impl) return false;
  const auto it = stack.impl->by_target.find(std::string(strip_prefixes(key)));
  if (it == stack.impl->by_target.end()) return false;
  for (const Entry& e : it->second) {
    if (stack.files[e.file_idx].apply != apply) continue;
    if (e.strength == 0.f || (e.dora_name.empty() && e.scale == 0.f)) continue;
    return true;
  }
  return false;
}

bool has_bias_entries(const Stack& stack, Apply apply, std::string_view key) noexcept {
  if (!stack.impl) return false;
  const auto it = stack.impl->bias_by_target.find(std::string(strip_prefixes(key)));
  if (it == stack.impl->bias_by_target.end()) return false;
  for (const BiasEntry& b : it->second)
    if (stack.files[b.file_idx].apply == apply && b.strength != 0.f) return true;
  return false;
}

std::size_t factor_bytes(const Stack& stack, Apply apply, std::string_view key) {
  std::size_t bytes = 0;
  for (const PlannedItem& p : plan_target(stack, apply, key)) {
    if (p.dora_elems > 0) bytes += round_up(std::size_t(p.dora_elems) * sizeof(float), k_align);
    switch (p.kind) {
      case AdapterKind::lora: bytes += bf16_aligned(p.pad_rank, p.in_cols) + bf16_aligned(p.out_rows, p.pad_rank); break;
      case AdapterKind::kron: bytes += bf16_aligned(p.r1, p.c1) + bf16_aligned(p.r2, p.c2); break;
      case AdapterKind::loha:
        bytes += bf16_aligned(p.out_rows, p.loha_r1) + bf16_aligned(p.loha_r1, p.in_cols) +
                 bf16_aligned(p.out_rows, p.loha_r2) + bf16_aligned(p.loha_r2, p.in_cols);
        break;
      case AdapterKind::diff: bytes += bf16_aligned(p.out_rows, p.in_cols); break;
    }
  }
  return bytes;
}

std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key, void* memory,
                                  cudaStream_t stream, PinnedUploader* uploader) {
  const std::vector<PlannedItem> items = plan_target(stack, apply, key);
  if (items.empty()) return {};
  std::vector<DevCopy> batch;
  std::deque<std::vector<__nv_bfloat16>> conv_bf16;
  std::deque<std::vector<float>> conv_f32;
  auto* at = static_cast<std::byte*>(memory);
  auto push_ptr = [&](const void* src, std::size_t bytes) -> const void* {
    void* dst = at;
    at += round_up(bytes, k_align);
    if (bytes > 0) {
      if (uploader) batch.push_back({dst, ByteSource{static_cast<const std::byte*>(src), bytes, nullptr, 0}});
      else CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
    }
    return dst;
  };
  auto factors = emit_planned(
      stack, items,
      [&](std::vector<__nv_bfloat16> vec) {
        conv_bf16.push_back(std::move(vec));
        return static_cast<const __nv_bfloat16*>(
            push_ptr(conv_bf16.back().data(), conv_bf16.back().size() * sizeof(__nv_bfloat16)));
      },
      [&](const Safetensors& map, const TensorView& view, std::size_t bytes) {
        void* dst = at;
        at += round_up(bytes, k_align);
        if (uploader) batch.push_back({dst, map.slice(view)});
        else if (bytes > 0) CUDA_CHECK(cudaMemcpyAsync(dst, view.data, bytes, cudaMemcpyHostToDevice, stream));
        return static_cast<const __nv_bfloat16*>(dst);
      },
      [&](std::vector<float> vec) {
        conv_f32.push_back(std::move(vec));
        return static_cast<const float*>(push_ptr(conv_f32.back().data(), conv_f32.back().size() * sizeof(float)));
      });
  if (uploader && !batch.empty()) uploader->upload_batch(batch, stream);
  else if (!conv_bf16.empty() || !conv_f32.empty()) gpu::sync_setup(stream);
  return factors;
}

std::vector<Factors> read_factors_host(const Stack& stack, Apply apply, std::string_view key, std::byte* host_dst,
                                       std::uintptr_t va_base, PinnedUploader* uploader) {
  const std::vector<PlannedItem> items = plan_target(stack, apply, key);
  if (items.empty()) return {};
  std::vector<HostCopy> host_batch;
  std::size_t off = 0;
  auto step = [&](std::size_t bytes) {
    const std::uintptr_t va = va_base + off;
    off += round_up(bytes, k_align);
    return va;
  };
  auto factors = emit_planned(
      stack, items,
      [&](const std::vector<__nv_bfloat16>& vec) {
        const std::size_t bytes = vec.size() * sizeof(__nv_bfloat16);
        if (bytes > 0) std::memcpy(host_dst + off, vec.data(), bytes);
        return reinterpret_cast<const __nv_bfloat16*>(step(bytes));
      },
      [&](const Safetensors& map, const TensorView& view, std::size_t bytes) {
        if (uploader) host_batch.push_back({host_dst + off, map.slice(view)});
        else if (bytes > 0) std::memcpy(host_dst + off, view.data, bytes);
        return reinterpret_cast<const __nv_bfloat16*>(step(bytes));
      },
      [&](const std::vector<float>& vec) {
        const std::size_t bytes = vec.size() * sizeof(float);
        if (bytes > 0) std::memcpy(host_dst + off, vec.data(), bytes);
        return reinterpret_cast<const float*>(step(bytes));
      });
  if (uploader && !host_batch.empty()) uploader->read_host_batch(host_batch);
  return factors;
}

HostFactors read_host(const Stack& stack, Apply apply, std::string_view key) {
  HostFactors hf;
  const std::size_t bytes = factor_bytes(stack, apply, key);
  if (bytes == 0) return hf;
  hf.storage.resize(bytes);
  hf.items = read_factors_host(stack, apply, key, hf.storage.data(), reinterpret_cast<std::uintptr_t>(hf.storage.data()),
                               nullptr);
  return hf;
}

void fold_bias(const Stack& stack, Apply apply, std::string_view key, std::span<float> host_bias) {
  if (!stack.impl) return;
  const auto it = stack.impl->bias_by_target.find(std::string(strip_prefixes(key)));
  if (it == stack.impl->bias_by_target.end()) return;
  for (const BiasEntry& b : it->second) {
    if (stack.files[b.file_idx].apply != apply || b.strength == 0.f) continue;
    if (b.row_offset < 0 || std::size_t(b.row_offset) + std::size_t(b.rows) > host_bias.size())
      throw std::out_of_range("lora fold_bias: diff_b slice exceeds host_bias");
    auto vals = read_f32_flat(stack.maps[b.file_idx], b.name);
    if (b.swap_halves) swap_halves_vec(vals, std::size_t(b.rows), 1, b.name);
    for (int i = 0; i < b.rows; ++i) host_bias[std::size_t(b.row_offset + i)] += b.strength * vals[std::size_t(i)];
  }
}

}
