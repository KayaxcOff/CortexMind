//
// Created by muham on 22.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_SCALAR_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_SCALAR_HPP

#include <CortexMind/framework/Engine/AVX2/functions.hpp>
#include <CortexMind/framework/Engine/KernelOps/Virtual/base.hpp>
#include <tlx/concepts.hpp>

namespace cortex::_fw::kernels {
    template<tlx::tmtype_like T, tlx::extend<ops::OpBase> OpType>
    void Scalar(const T* __restrict x1, const float x2, T* __restrict x3, const std::size_t N) {
        OpType op;

        std::size_t i = 0;
        avx2::vec8f r1 = avx2::set1(x2);
        for (; i + 8 <= N; i += 8) {
            avx2::vec8f r0 = avx2::loadu(x1 + i);
            avx2::vec8f r3 = op(r0, r1);
            avx2::storeu(x3 + i, r3);
        }
        for (; i < N; ++i) {
            x3[i] = op(static_cast<float>(x1[i]), x2);
        }
    }

    template<tlx::tmtype_like T, tlx::extend<ops::OpBase> OpType>
    void Scalar(T* x1, const float x2, const std::size_t N) {
        OpType op;

        std::size_t i = 0;
        avx2::vec8f r1 = avx2::set1(x2);
        for (; i + 8 <= N; i += 8) {
            avx2::vec8f r0 = avx2::loadu(x1 + i);
            avx2::vec8f r3 = op(r0, r1);
            avx2::storeu(x1 + i, r3);
        }
        for (; i < N; ++i) {
            x1[i] = op(static_cast<float>(x1[i]), x2);
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_SCALAR_HPP