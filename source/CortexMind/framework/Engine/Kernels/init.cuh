//
// Created by muham on 12.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_INIT_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_INIT_CUH

#include <CortexMind/detail/defines.hpp>
#include <tlx/concepts.hpp>
#include <tlx/random.hpp>
#include <device_launch_parameters.h>

namespace cortex::_fw::kernels {
    template<tlx::ttype_like T>
    CXM_GLOBAL
    void Init(T* __restrict__ x, const std::int32_t seed, const std::size_t N) {
        const tlx::WyHash64 rng(seed);

        std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

        if (idx < N) {
            x[idx] = rng(idx);
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_INIT_CUH