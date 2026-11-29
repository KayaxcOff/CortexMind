//
// Created by muham on 28.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_BROADCAST_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_BROADCAST_HPP

#include <CortexMind/framework/Tools/macros.hpp>
#include <tlx/vector.hpp>

namespace cortex::_fw {
    /**
     * @brief Computes the broadcast-compatible shape of two tensors.
     *
     * Dimensions are compared from the trailing axis. Two dimensions are
     * compatible when they are equal or at least one of them is 1.
     *
     * @param x1 First input shape.
     * @param x2 Second input shape.
     * @param x3 Output shape produced by broadcasting.
     * @return True if the shapes are broadcast-compatible, false otherwise.
     */
    [[nodiscard]]
    bool broadcast_shape(const tlx::vec<std::int64_t, MAX_DIMS>& x1, const tlx::vec<std::int64_t, MAX_DIMS>& x2, tlx::vec<std::int64_t, MAX_DIMS>& x3) noexcept;
    /**
     * @brief Expands input strides to match a broadcast output shape.
     *
     * Missing leading dimensions are assigned a stride of zero.
     * Dimensions expanded from size 1 also receive a zero stride,
     * allowing the same input element to be reused across the output axis.
     *
     * @param in_shape Original input shape.
     * @param in_stride Original input strides.
     * @param out_shape Target broadcast shape.
     * @return Strides aligned with the target shape.
     */
    [[nodiscard]]
    tlx::vec<std::int64_t, MAX_DIMS> expand_strides(const tlx::vec<std::int64_t, MAX_DIMS>& in_shape, const tlx::vec<std::int64_t, MAX_DIMS>& in_stride, const tlx::vec<std::int64_t, MAX_DIMS>& out_shape) noexcept;

    /**
     * @brief Describes a simplified iteration plan for a broadcast operation.
     *
     * Adjacent dimensions that can be traversed contiguously across all
     * operands are merged into a single dimension. The resulting shape and
     * strides can be used to simplify multidimensional iteration.
     *
     * @tparam K Number of input operands represented by the plan.
     */
    template<std::size_t K>
    struct BroadcastPlan {
        std::size_t ndim = 0;
        std::int64_t shape[MAX_DIMS]{};
        std::int64_t stride[K][MAX_DIMS]{};
    };

    /**
     * @brief Builds a simplified iteration plan for broadcast operands.
     *
     * Singleton dimensions are removed, and adjacent dimensions are merged
     * when their strides are compatible for every operand.
     *
     * If the output contains zero elements, the plan is represented by
     * a single zero-sized dimension. If all dimensions are singleton
     * dimensions, the plan is represented as a single dimension of size 1.
     *
     * @tparam K Number of input operands.
     * @param out_shape Broadcast output shape.
     * @param strides Original strides for each input operand.
     * @return A simplified broadcast iteration plan.
     */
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

    /**
     * @brief Identifies the axes expanded during broadcasting.
     *
     * An output axis is marked when the corresponding input dimension
     * is 1 but the output dimension is greater than 1.
     *
     * @param x1 Input shape.
     * @param x3 Broadcast output shape.
     * @return Bitmask in which bit i indicates that axis i was expanded.
     */
    [[nodiscard]]
    std::uint32_t reduce_axes(const tlx::vec<std::int64_t, MAX_DIMS>& x1, tlx::vec<std::int64_t, MAX_DIMS>& x3) noexcept;
} //namespace cortex::_fw
#endif //CORTEXMIND_FRAMEWORK_TOOLS_BROADCAST_HPP