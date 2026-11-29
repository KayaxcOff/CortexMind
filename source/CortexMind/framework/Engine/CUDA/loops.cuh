//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_LOOPS_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_LOOPS_CUH

#include <cstddef>
#include <device_launch_parameters.h>

#define CXM_VEC_FOR(idx, n)                                                                 \
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; \
        idx < static_cast<std::size_t>(n);                                                  \
        idx += static_cast<std::size_t>(blockDim.x) * gridDim.x)

#define CUDA_TAIL_FOR(idx, tail_start, total_elems)                                          \
    for (std::size_t idx = static_cast<std::size_t>(tail_start) +                            \
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;                     \
        idx < static_cast<std::size_t>(total_elems);                                         \
        idx += static_cast<std::size_t>(blockDim.x) * gridDim.x)

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_LOOPS_CUH