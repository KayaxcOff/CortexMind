//
// Created by muham on 5.12.2026.
//

#include "CortexMind/framework/Memory/forge.cuh"
#include <CortexMind/framework/Tools/Errors/fn.cuh>
#include <CortexMind/framework/Tools/Errors/fn.hpp>
#include <cuda_runtime.h>

using namespace cortex::_fw;

namespace {
    std::size_t checked_capacity(const std::size_t bytes) {
        CXM_EXIT_IF(!BlockPool::valid_capacity(bytes), "Invalid capacity for memory pool");
        return BlockPool::round_up(bytes);
    }

    std::byte* device_alloc(const std::size_t bytes) {
        void* p = nullptr;
        const auto err = cudaMalloc(&p, bytes);
        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
        return static_cast<std::byte *>(p);
    }
} //unnamed namespace

ForgeChunk::ForgeChunk(const std::size_t bytes) : m_capacity(checked_capacity(bytes)), m_buffer(device_alloc(this->m_capacity)), m_pool(this->m_capacity, reinterpret_cast<std::uintptr_t>(this->m_buffer)) {}

ForgeChunk::~ForgeChunk() {
    const auto err = cudaFree(this->m_buffer);
    if (err != cudaErrorCudartUnloading) {
        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
    }
}

std::byte *ForgeChunk::allocate(const std::size_t count, const std::size_t alignment) noexcept {
    const std::size_t off = this->m_pool.allocate(count, alignment);
    return off == BlockPool::npos ? nullptr : this->m_buffer + off;
}

void ForgeChunk::deallocate(const std::byte *dst) noexcept {
    if (dst == nullptr) {
        return;
    }

    const auto a = reinterpret_cast<std::uintptr_t>(dst);
    const auto b = reinterpret_cast<std::uintptr_t>(this->m_buffer);
    CXM_EXIT_IF(a < b || a - b >= this->m_capacity, "Out of capacity");

    const auto r = this->m_pool.deallocate(a - b);
    CXM_EXIT_IF(r == BlockPool::FreeResult::Invalid, "Invalid pointer");
    CXM_EXIT_IF(r == BlockPool::FreeResult::Double, "Double deallocate");
}

void ForgeChunk::reset() noexcept {
    this->m_pool.reset();
}

std::size_t ForgeChunk::capacity() const noexcept {
    return this->m_capacity;
}

std::size_t ForgeChunk::size() const noexcept {
    return this->m_pool.size();
}

std::size_t ForgeChunk::largest_free() const noexcept {
    return this->m_pool.largest_free();
}

bool ForgeChunk::check_invariants() const noexcept {
    return this->m_pool.check_invariants();
}

bool ForgeChunk::owns(const void* ptr) const noexcept {
    const auto a = reinterpret_cast<std::uintptr_t>(ptr);
    const auto b = reinterpret_cast<std::uintptr_t>(this->m_buffer);
    return a >= b && a - b < this->m_capacity;
}