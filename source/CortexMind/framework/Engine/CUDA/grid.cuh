//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_GRID_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_GRID_CUH

#include <cstddef>

namespace cortex::_fw::nv {
    constexpr int kBlockSize = 256;

    [[nodiscard]]
    int grid_size(std::size_t n, std::size_t byte);
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_GRID_CUH