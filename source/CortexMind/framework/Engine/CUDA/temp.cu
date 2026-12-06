//
// Created by muham on 5.12.2026.
//

#include "CortexMind/framework/Engine/CUDA/temp.cuh"
#include <CortexMind/framework/Tools/Errors/fn.cuh>
#include <CortexMind/framework/Tools/Errors/fn.hpp>
#include <tlx/memory.hpp>
#include <cuda_runtime.h>

using namespace cortex::_fw::nv;

namespace {
    constexpr std::size_t kAlignment = 256;
    constexpr std::size_t kCapacity = 10 * 1024 * 1024;
} //unnamed namespace

temp::temp() : m_value(nullptr), m_offset(0) {
    const auto err = cudaMallocAsync(&this->m_value, kCapacity, this->m_stream);
    CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
}

temp::~temp() {
    if (this->m_value) {
        const auto err = cudaFreeAsync(this->m_value, this->m_stream);
        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
    }
}

std::byte *temp::offset(const std::size_t bytes) {
    const std::size_t alignOffset = tlx::alignUp(this->m_offset, kAlignment);

    CXM_EXIT_IF(
        alignOffset > kCapacity || bytes > kCapacity - alignOffset,
        "Temp memory exhausted!"
    );

    std::byte* output = this->m_value + alignOffset;

    this->m_offset = alignOffset + bytes;

    return output;
}

cudaStream_t temp::getStream() const noexcept {
    return this->m_stream;
}

void temp::reset() noexcept {
    this->m_offset = 0;
}