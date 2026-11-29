//
// Created by muham on 29.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/grid.cuh"

using namespace cortex::_fw::nv;

int cortex::_fw::nv::grid_size(const std::size_t n, const std::size_t byte) {
    return static_cast<int>((n / byte + kBlockSize - 1) / kBlockSize);
}