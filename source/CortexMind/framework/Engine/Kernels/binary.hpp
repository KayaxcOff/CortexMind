//
// Created by muham on 22.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_BINARY_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_BINARY_HPP

#include <CortexMind/framework/Engine/AVX2/functions.hpp>
#include <CortexMind/framework/Engine/KernelOps/Virtual/base.hpp>
#include <tlx/concepts.hpp>

namespace cortex::_fw::kernels {
    /**
     * @brief Executes a binary operation on two input arrays.
     *
     * Processes elements in AVX2-sized chunks and handles remaining
     * elements using scalar operations.
     *
     * @tparam T Tensor element type.
     * @tparam OpType Binary operation type derived from OpBase.
     * @param x1 Pointer to the first input array.
     * @param x2 Pointer to the second input array.
     * @param x3 Pointer to the output array.
     * @param N Number of elements to process.
     */
    template<tlx::tmtype_like T, tlx::extend<ops::OpBase> OpType>
    void Binary(const T* __restrict x1, const T* __restrict x2, T* __restrict x3, const std::size_t N) {
        OpType op;

        std::size_t i = 0;
        for (; i + 8 <= N; i += 8) {
            const avx2::vec8f r0 = avx2::loadu(x1 + i);
            const avx2::vec8f r1 = avx2::loadu(x2 + i);
            const avx2::vec8f r3 = op(r0, r1);
            avx2::storeu(x3 + i, r3);
        }
        for (; i < N; ++i) {
            x3[i] = op(static_cast<float>(x1[i]), static_cast<float>(x2[i]));
        }
    }

    /**
     * @brief Executes a binary operation in-place on the first input array.
     *
     * The result is written back to the first input array.
     * Processes elements using AVX2 with a scalar fallback.
     *
     * @tparam T Tensor element type.
     * @tparam OpType Binary operation type derived from OpBase.
     * @param x1 Input and output array.
     * @param x2 Pointer to the second input array.
     * @param N Number of elements to process.
     */
    template<tlx::ttype_like T, tlx::extend<ops::OpBase> OpType>
    void Binary(T* x1, const T* __restrict x2, const std::size_t N) {
        OpType op;

        std::size_t i = 0;
        for (; i + 8 <= N; i += 8) {
            const avx2::vec8f r0 = avx2::loadu(x1 + i);
            const avx2::vec8f r1 = avx2::loadu(x2 + i);
            const avx2::vec8f r3 = op(r0, r1);
            avx2::storeu(x1 + i, r3);
        }
        for (; i < N; ++i) {
            x1[i] = op(static_cast<float>(x1[i]), static_cast<float>(x2[i]));
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_BINARY_HPP