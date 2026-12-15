#pragma once

#include "nn/linear.h"

#include <array>
#include <span>
#include <stdexcept>
#include <vector>

namespace tela::model {

struct QkvGroup {
  std::array<nn::Linear, 3> parts{};
  std::span<const lora::Factors> shared{};
  std::array<int, 3> offsets{};

  static void measure(nn::Ctx& c, const nn::Linear& qkv, const nn::CodedTensor& x, int width) {
    std::array<std::vector<lora::Factors>, 3> branches;
    for (int begin = 0; begin < qkv.out_features() / 3; begin += width) {
      auto scope = c.scope();
      QkvGroup group{};
      group.slice(qkv, begin, width, branches);
      group.forward(c, x);
      if (!qkv.has_branch() || !group.shared.empty()) break;
    }
  }

  void slice(const nn::Linear& qkv, int begin, int width, std::array<std::vector<lora::Factors>, 3>& branches) {
    const int stride = qkv.out_features() / 3;
    if (qkv.out_features() % 3 || begin < 0 || width <= 0 || begin > stride - width)
      throw std::invalid_argument("QkvGroup: invalid head slice");
    shared = {};
    if ((qkv.format == linear::Format::int8 || qkv.format == linear::Format::int8_cb4) &&
        lora::can_share_down(qkv.branch, qkv.in_features(), qkv.out_features()))
      shared = qkv.branch;
    for (int p = 0; p < 3; ++p) {
      const int row0 = p * stride + begin;
      offsets[p] = row0;
      parts[p] = qkv;
      parts[p].w = linear::slice_rows(qkv.w, qkv.format, row0, width);
      parts[p].branch = {};
      if (shared.empty() && qkv.has_branch()) {
        if (!lora::try_slice_factors(qkv.branch, row0, width, branches[p]))
          throw std::logic_error("QkvGroup: unslicable branch factor");
        parts[p].branch = branches[p];
      }
    }
  }

  std::array<nn::Tensor<__nv_bfloat16>, 3> forward(nn::Ctx& c, const nn::CodedTensor& x) const {
    if (!shared.empty() && x.rows > 0 && (x.plain_kind != linear::Input::plain ||
        (!c.is_measuring() && !x.plain.has_data()) || x.plain.cols != x.cols || x.plain.rows != x.rows))
      throw std::invalid_argument("QkvGroup: shared branch requires plain input");
    const int width = parts[0].out_features();
    std::array<nn::Tensor<__nv_bfloat16>, 3> out;
    for (int p = 0; p < 3; ++p) {
      out[p] = c.alloc<__nv_bfloat16>(x.rows, width);
      parts[p].forward_coded(c, x, out[p]);
    }
    if (shared.empty() || x.rows == 0) return out;

    auto scope = c.scope();
    const auto ws = c.alloc_ws(lora::branch_scratch_bytes(shared, x.rows, x.cols, linear::Input::plain, false));
    if (!c.is_measuring()) {
      std::array<lora::BranchSlice, 3> slices;
      for (int p = 0; p < 3; ++p) slices[p] = {offsets[p], out[p].data};
      lora::branch_slices(shared.front(), x.plain.data, x.rows, x.cols, width, slices, ws.data, c.stream);
    }
    return out;
  }
};

}
