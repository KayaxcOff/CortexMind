//
// Created by muham on 12.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_COMPARE_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_COMPARE_CUH

#include <CortexMind/detail/defines.hpp>
#include <CortexMind/framework/Engine/KernelOps/Virtual/base.cuh>
#include <tlx/concepts.hpp>

namespace cortex::_fw::kernels {
    template<tlx::ttype_like T, tlx::extend<ops::OpBase> OpType>
    CXM_GLOBAL
    void Compare(const T* __restrict__ x1, const T* __restrict__ x2, int* __restrict__ x3, const std::size_t N) {
        OpType op;

        std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

        if (idx < N) {
            x3[idx] = op(x1[idx], x2[idx]);
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_COMPARE_CUH