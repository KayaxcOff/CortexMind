//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_GRID_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_GRID_CUH

#include <cstddef>

namespace cortex::_fw::nv {
    inline constexpr std::size_t kBlockSize = 256;
    inline constexpr std::size_t kMaxGrid = 2147483647;

    [[nodiscard]]
    int grid_size(std::size_t n, std::size_t per_thread = 1) noexcept;
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_GRID_CUH