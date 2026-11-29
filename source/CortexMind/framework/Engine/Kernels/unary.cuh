//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_UNARY_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_UNARY_CUH

#include <CortexMind/framework/Engine/CUDA/loops.cuh>
#include <CortexMind/framework/Engine/CUDA/reinterpret.cuh>
#include <CortexMind/framework/Engine/CUDA/traits.cuh>
#include <CortexMind/framework/Engine/KernelOps/Virtual/base.cuh>
#include <CortexMind/framework/Tools/macros.hpp>
#include <tlx/concepts.hpp>

namespace cortex::_fw::kernels {
    template<tlx::ttype_like T, tlx::extend<ops::OpBase> OpType>
    CXM_GLOBAL
    void Unary(const T* __restrict__ x1, T* __restrict__ x3, const std::size_t n) {
        using Traits = nv::DevTraits<T>;
        using Vec = Traits::vector_type;

        constexpr std::size_t vec_size = Traits::size;
        const std::size_t vector_count = n / vec_size;
        const std::size_t tail_start = vector_count * vec_size;

        OpType op;
        nv::reinterpret r;

        const Vec* x1v = r(x1);
        Vec* x3v = r(x3);

        CXM_VEC_FOR(i, vector_count) {
            x3v[i] = op(x1v[i]);
        }

        CUDA_TAIL_FOR(i, tail_start, n) {
            x3[i] = op(x1[i]);
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_UNARY_CUH