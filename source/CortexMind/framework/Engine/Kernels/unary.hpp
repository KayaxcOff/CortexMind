//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_UNARY_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_UNARY_HPP

#include <CortexMind/framework/Engine/AVX2/functions.hpp>
#include <CortexMind/framework/Engine/KernelOps/Virtual/base.hpp>
#include <tlx/concepts.hpp>

namespace cortex::_fw::kernels {
    /**
     * @brief Executes a unary operation on an input array.
     *
     * Processes elements in AVX2-sized chunks and handles remaining
     * elements using scalar operations.
     *
     * @tparam T Tensor element type.
     * @tparam OpType Unary operation type derived from OpBase.
     * @param x1 Pointer to the input array.
     * @param x3 Pointer to the output array.
     * @param N Number of elements to process.
     */
    template<tlx::tmtype_like T, tlx::extend<ops::OpBase> OpType>
    void Unary(const T* __restrict x1, T* __restrict x3, const std::size_t N) {
        OpType op;

        std::size_t i = 0;
        for (; i + 8 <= N; i += 8) {
            const avx2::vec8f r0 = avx2::loadu(x1 + i);
            const avx2::vec8f r3 = op(r0);
            avx2::storeu(x3 + i, r3);
        }
        for (; i < N; ++i) {
            x3[i] = op(static_cast<float>(x1[i]));
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_UNARY_HPP