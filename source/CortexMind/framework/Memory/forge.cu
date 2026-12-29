//
// Created by muham on 5.12.2026.
//

#include "CortexMind/framework/Memory/forge.cuh"
#include <CortexMind/framework/Tools/Errors/fn.cuh>
#include <CortexMind/framework/Tools/Errors/fn.hpp>
#include <tlx/memory.hpp>
#include <cuda_runtime.h>
#include <string>

namespace cortex::_fw::nv {
    /**
     * @brief Wraps a CUDA runtime error code.
     *
     * Provides access to the stored CUDA error and its textual
     * representation.
     */
     struct error {
        explicit error(const cudaError_t err) : m_value(err) {}

         /**
         * @brief Returns the stored CUDA error code.
         *
         * @return The wrapped CUDA error code.
         */
        [[nodiscard]]
        cudaError_t get() const noexcept {
            return this->m_value;
        }
         /**
         * @brief Returns the textual description of the stored CUDA error.
         *
         * @return A string describing the CUDA error.
         */
        [[nodiscard]]
        std::string ToString() const {
            return cudaGetErrorString(this->m_value);
        }
    private:
        cudaError_t m_value;
    };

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
        const error err(cudaMalloc(dst, count));
        CXM_CUDA_EXIT_IF(err.get(), err.ToString());
    }
} //cortex::_fw::nv

using namespace cortex::_fw;

ForgeChunk::ForgeChunk(const std::size_t size) : ArenaBase(size) {
    this->m_buffer = nullptr;
    nv::malloc(reinterpret_cast<void **>(&this->m_buffer), tlx::alignUp(size, kAlignment));
    setAddress(reinterpret_cast<std::uintptr_t>(this->m_buffer));
}

ForgeChunk::~ForgeChunk() {
    const nv::error err(cudaFree(this->m_buffer));
    CXM_CUDA_EXIT_IF(err.get(), err.ToString());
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