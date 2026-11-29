//
// Created by muham on 28.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_BROADCAST_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_BROADCAST_HPP

#include <CortexMind/framework/Engine/AVX2/functions.hpp>
#include <CortexMind/framework/Engine/KernelOps/Virtual/base.hpp>
#include <CortexMind/framework/Tools/broadcast.hpp>
#include <tlx/concepts.hpp>

namespace cortex::_fw::kernels {
    /**
     * @brief Applies a binary operation to a single row using AVX2.
     *
     * Supports contiguous, scalar-broadcast, and strided input access.
     * Processes eight elements per AVX2 iteration and handles any remaining
     * elements with a partial vector operation.
     *
     * @tparam T Element type.
     * @tparam Op Binary operation callable accepting two AVX2 vectors.
     * @param op Binary operation to apply.
     * @param a Pointer to the first input row.
     * @param sa Stride of the first input along the row.
     * @param b Pointer to the second input row.
     * @param sb Stride of the second input along the row.
     * @param o Pointer to the output row.
     * @param n Number of elements to process.
     */
    template <tlx::tmtype_like T, class Op>
    void binary_row(const Op& op, const T* a, std::int64_t sa, const T* b, std::int64_t sb, T* o, const std::int64_t n) noexcept {
        std::int64_t i = 0;
        if (sa == 1 && sb == 1) {
            for (; i + 8 <= n; i += 8) {
                avx2::storeu(o + i, op(avx2::loadu(a + i), avx2::loadu(b + i)));
            }
        } else if (sa == 1 && sb == 0) {
            const avx2::vec8f vb = avx2::set1(b[0]);
            for (; i + 8 <= n; i += 8) {
                avx2::storeu(o + i, op(avx2::loadu(a + i), vb));
            }
        } else if (sa == 0 && sb == 1) {
            const avx2::vec8f va = avx2::set1(a[0]);
            for (; i + 8 <= n; i += 8) {
                avx2::storeu(o + i, op(va, avx2::loadu(b + i)));
            }
        } else {
            for (; i + 8 <= n; i += 8) {
                avx2::storeu(o + i, op(avx2::loadn(a + i * sa, sa, 8), avx2::loadn(b + i * sb, sb, 8)));
            }
        }
        if (i < n) {
            const auto r = static_cast<std::size_t>(n - i);
            avx2::storen(o + i, op(avx2::loadn(a + i * sa, sa, r), avx2::loadn(b + i * sb, sb, r)), r);
        }
    }

    /**
     * @brief Executes a binary tensor operation with broadcasting support.
     *
     * Iterates over the simplified dimensions in the broadcast plan and
     * delegates each innermost row to binary_row. Input and output offsets
     * are advanced according to their respective strides.
     *
     * @tparam T Tensor element type.
     * @tparam OpType Binary operation type derived from ops::OpBase.
     * @param plan Broadcast iteration plan containing the output shape
     *             and the strides of both inputs and the output.
     * @param a Pointer to the first input tensor data.
     * @param b Pointer to the second input tensor data.
     * @param out Pointer to the output tensor data.
     */
    template <tlx::tmtype_like T, tlx::extend<ops::OpBase> OpType>
    void BinaryBroadcast(const BroadcastPlan<3>& plan, const T* a, const T* b, T* out) noexcept {
        const OpType op{};
        const std::size_t d = plan.ndim;
        const std::int64_t L = plan.shape[d - 1];
        if (L == 0) {
            return;
        }
        const std::int64_t sa = plan.stride[0][d - 1], sb = plan.stride[1][d - 1];

        std::int64_t idx[MAX_DIMS] = {};
        std::int64_t oa = 0, ob = 0, oo = 0;
        for (;;) {
            kernels::binary_row(op, a + oa, sa, b + ob, sb, out + oo, L);
            int dim = static_cast<int>(d) - 2;
            for (; dim >= 0; --dim) {
                ++idx[dim];
                oa += plan.stride[0][dim]; ob += plan.stride[1][dim]; oo += plan.stride[2][dim];
                if (idx[dim] < plan.shape[dim]) {
                    break;
                }
                oa -= plan.stride[0][dim] * plan.shape[dim];
                ob -= plan.stride[1][dim] * plan.shape[dim];
                oo -= plan.stride[2][dim] * plan.shape[dim];
                idx[dim] = 0;
            }
            if (dim < 0) {
                break;
            }
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_BROADCAST_HPP