//
// Created by muham on 29.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/grid.cuh"

using namespace cortex::_fw::nv;

int cortex::_fw::nv::grid_size(const std::size_t n, const std::size_t per_thread) noexcept {
    if (n == 0 || per_thread == 0) {
        return 0;
    }

    const std::size_t threads = n / per_thread + (n % per_thread != 0);

    const std::size_t blocks = threads / kBlockSize + (threads % kBlockSize != 0);

    return static_cast<int>(
        blocks > kMaxGrid ? kMaxGrid : blocks
    );
}