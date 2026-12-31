//
// Created by muham on 5.12.2026.
//

#include "CortexMind/framework/Memory/forge.cuh"
#include <CortexMind/framework/Tools/Except/helper.hpp>
#include <tlx/memory.hpp>
#include <cuda_runtime.h>
#include <string>

namespace cortex::_fw::nv {
    /**
     * @brief Allocates memory on the CUDA device.
     *
     * Wraps cudaMalloc and handles CUDA allocation errors through
     * the CortexMind CUDA error handling mechanism.
     *
     * @param dst Pointer to the destination device pointer.
     * @param count The number of bytes to allocate.
     */
    void malloc(void** dst, const std::size_t count) noexcept {
        CXM_CUDA_EXIT_IF(cudaMalloc(dst, count));
    }
} //cortex::_fw::nv

using namespace cortex::_fw;

ForgeChunk::ForgeChunk(const std::size_t size) : ArenaBase(size) {
    this->m_buffer = nullptr;
    nv::malloc(reinterpret_cast<void **>(&this->m_buffer), tlx::alignUp(size, kAlignment));
    setAddress(reinterpret_cast<std::uintptr_t>(this->m_buffer));
}

ForgeChunk::~ForgeChunk() {
    CXM_CUDA_EXIT_IF(cudaFree(this->m_buffer));
}

std::byte *ForgeChunk::allocate(const std::size_t count, const std::size_t alignment) noexcept {
    const std::size_t off = reserve(count, alignment);
    CXM_EXIT_IF(off == kSizeMax, "Arena returned std::size_t max");
    return this->m_buffer + off;
}

void ForgeChunk::deallocate(std::byte *src) noexcept {
    if (src == nullptr) {
        return;
    }

    const auto a = reinterpret_cast<std::uintptr_t>(src);
    const auto b = reinterpret_cast<std::uintptr_t>(this->m_buffer);

    CXM_EXIT_IF(a < b || a - b >= capacity(), "Out of capacity");

    free(a - b);
}