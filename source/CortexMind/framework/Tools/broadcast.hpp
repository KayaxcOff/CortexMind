//
// Created by muham on 28.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_BROADCAST_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_BROADCAST_HPP

#include <CortexMind/framework/Tools/macros.hpp>
#include <tlx/vector.hpp>

namespace cortex::_fw {
    [[nodiscard]]
    bool broadcast_shape(const tlx::vec<std::int64_t, MAX_DIMS>& x1, const tlx::vec<std::int64_t, MAX_DIMS>& x2, tlx::vec<std::int64_t, MAX_DIMS>& x3) noexcept;
    [[nodiscard]]
    tlx::vec<std::int64_t, MAX_DIMS> expand_strides(const tlx::vec<std::int64_t, MAX_DIMS>& in_shape, const tlx::vec<std::int64_t, MAX_DIMS>& in_stride, const tlx::vec<std::int64_t, MAX_DIMS>& out_shape) noexcept;

    template<std::size_t K>
    struct BroadcastPlan {
        std::size_t ndim = 0;
        std::int64_t shape[MAX_DIMS]{};
        std::int64_t stride[K][MAX_DIMS]{};
    };

    template <std::size_t K>
    [[nodiscard]] BroadcastPlan<K> make_plan(const tlx::vec<std::int64_t, MAX_DIMS>& out_shape, const std::array<tlx::vec<std::int64_t, MAX_DIMS>, K>& strides) {
        BroadcastPlan<K> output;

        std::int64_t numel = 1;
        for (const auto item : out_shape) {
            numel *= item;
        }
        if (numel == 0) {
            output.ndim = 1; output.shape[0] = 0;
            return output;
        }

        std::int64_t shp[MAX_DIMS];
        std::int64_t st[K][MAX_DIMS];
        std::size_t d = 0;
        for (std::size_t ii = out_shape.size(); ii-- > 0;) {
            const std::int64_t n = out_shape[ii];
            if (n == 1) {
                continue;
            }
            if (d > 0) {
                bool merge = true;
                for (std::size_t k = 0; k < K; ++k) {
                    if (strides[k][ii] != st[k][d - 1] * shp[d - 1]) {
                        merge = false;
                        break;
                    }
                }
                if (merge) {
                    shp[d - 1] *= n;
                    continue;
                }
            }
            shp[d] = n;
            for (std::size_t k = 0; k < K; ++k) {
                st[k][d] = strides[k][ii];
            }
            ++d;
        }
        if (d == 0) {
            output.ndim = 1;
            output.shape[0] = 1;
            return output;
        }
        output.ndim = d;
        for (std::size_t i = 0; i < d; ++i) {
            output.shape[i] = shp[d - 1 - i];
            for (std::size_t k = 0; k < K; ++k) {
                output.stride[k][i] = st[k][d - 1 - i];
            }
        }
        return output;
    }

    [[nodiscard]]
    std::uint32_t reduce_axes(const tlx::vec<std::int64_t, MAX_DIMS>& x1, tlx::vec<std::int64_t, MAX_DIMS>& x3) noexcept;
} //namespace cortex::_fw
#endif //CORTEXMIND_FRAMEWORK_TOOLS_BROADCAST_HPP