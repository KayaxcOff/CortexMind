//
// Created by muham on 6.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_REDUCE_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_REDUCE_CUH

#include <CortexMind/framework/Engine/CUDA/loops.cuh>
#include <CortexMind/framework/Engine/CUDA/reinterpret.cuh>
#include <CortexMind/framework/Tools/macros.hpp>
#include <tlx/concepts.hpp>

namespace cortex::_fw::kernels {
    template<tlx::ttype_like T>
    CXM_GLOBAL
    void Sum(const T* __restrict__ x1, T* __restrict__ x3, const std::size_t outer, const std::size_t dim, const std::size_t inner) {
        CXM_VEC_FOR(idx, outer * inner) {
            const std::size_t o = idx / inner;
            const std::size_t i = idx % inner;

            const std::size_t base = o * dim * inner + i;

            T sum{};

            for (std::size_t d = 0; d < dim; ++d) {
                sum += x1[base + d * inner];
            }

            x3[idx] = sum;
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_REDUCE_CUH