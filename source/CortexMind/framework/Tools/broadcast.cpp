//
// Created by muham on 28.11.2026.
//

#include "CortexMind/framework/Tools/broadcast.hpp"

using namespace cortex::_fw;

bool cortex::_fw::broadcast_shape(const tlx::vec<std::int64_t, MAX_DIMS>& x1, const tlx::vec<std::int64_t, MAX_DIMS>& x2, tlx::vec<std::int64_t, MAX_DIMS>& x3) noexcept {
    const std::size_t r = x1.size() > x2.size() ? x1.size() : x2.size();
    x3.clear();
    x3.resize(r, 1);
    for (std::size_t i = 0; i < r; ++i) {
        const std::int64_t da = i < x1.size() ? x1[x1.size() - 1 - i] : 1;
        const std::int64_t db = i < x2.size() ? x2[x2.size() - 1 - i] : 1;
        if (da != db && da != 1 && db != 1) {
            return false;
        }
        x3[r - 1 - i] = (da == 1) ? db : da;
    }
    return true;
}

tlx::vec<std::int64_t, MAX_DIMS> cortex::_fw::expand_strides(const tlx::vec<std::int64_t, MAX_DIMS>& in_shape, const tlx::vec<std::int64_t, MAX_DIMS>& in_stride, const tlx::vec<std::int64_t, MAX_DIMS>& out_shape) noexcept {
    const std::size_t r = out_shape.size();
    tlx::vec<std::int64_t, MAX_DIMS> output;
    output.resize(r, 0);
    for (std::size_t i = 0; i < in_shape.size(); ++i) {
        const std::size_t o = r - in_shape.size() + i;
        output[o] = (in_shape[i] == 1 && out_shape[o] != 1) ? 0 : in_stride[i];
    }
    return output;
}

std::uint32_t cortex::_fw::reduce_axes(const tlx::vec<std::int64_t, 5> &x1, tlx::vec<std::int64_t, 5> &x3) noexcept {
    std::uint32_t output = 0;
    const std::size_t r = x3.size(), lead = r - x1.size();
    for (std::size_t o = 0; o < r; ++o) {
        const std::int64_t in_dim = o < lead ? 1 : x1[o - lead];
        if (in_dim == 1 && x3[o] != 1) {
            output |= 1u << o;
        }
    }
    return output;
}