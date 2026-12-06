//
// Created by muham on 6.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_COMPARE_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_COMPARE_HPP

#include <CortexMind/framework/Engine/AVX2/functions.hpp>
#include <CortexMind/framework/Engine/KernelOps/Virtual/base.hpp>
#include <tlx/concepts.hpp>

namespace cortex::_fw::kernels {
    template<tlx::tmtype_like T, tlx::extend<ops::OpBase> OpType>
    void Compare(const T* __restrict x1, const T* __restrict x2, std::int32_t* __restrict x3, const std::size_t N) {
        OpType op;
        std::size_t i = 0;
        for (; i + 8 <= N; i += 8) {
            const avx2::vec8f r0 = avx2::loadu(x1 + i);
            const avx2::vec8f r1 = avx2::loadu(x2 + i);
            const avx2::vec8i r3 = op(r0, r1);
            avx2::storeu(x3 + i, r3);
        }

        for (; i < N; ++i) {
            x3[i] = op(static_cast<float>(x1[i]), static_cast<float>(x2[i]));
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_COMPARE_HPP