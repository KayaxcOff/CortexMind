//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_SCALAR_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_SCALAR_CUH

#include <CortexMind/framework/Engine/KernelOps/Virtual/base.cuh>
#include <CortexMind/framework/Tools/macros.hpp>
#include <tlx/concepts.hpp>

namespace cortex::_fw::kernels {
    template<tlx::ttype_like T, tlx::extend<ops::OpBase> OpType>
    CXM_GLOBAL
    void Scalar(const T* __restrict__ x1, const T x2, T* __restrict__ x3, const std::size_t n) {
        OpType op;

        std::size_t i = threadIdx.x + blockIdx.x*blockDim.x;
        if(i < n) {
            x3[i] = op(x1[i], x2);
        }
    }

    template<tlx::ttype_like T, tlx::extend<ops::OpBase> OpType>
    CXM_GLOBAL
    void Scalar(T* x1, const T x2, const std::size_t n) {
        OpType op;

        std::size_t i = threadIdx.x + blockIdx.x*blockDim.x;
        if(i < n) {
            x1[i] = op(x1[i], x2);
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_SCALAR_CUH