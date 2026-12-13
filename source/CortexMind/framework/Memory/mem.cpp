//
// Created by muham on 28.11.2026.
//

#include "CortexMind/framework/Memory/mem.hpp"
#include <CortexMind/framework/Tools/Errors/fn.hpp>
#include <tlx/memory.hpp>
#include <cstdint>

using namespace cortex::_fw;

namespace {
    std::size_t checked_capacity(const std::size_t bytes) {
        CXM_EXIT_IF(!BlockPool::valid_capacity(bytes), "Invalid capacity for memory pool");
        return BlockPool::round_up(bytes);
    }

    std::byte* host_alloc(const std::size_t bytes) {
        auto* p = static_cast<std::byte *>(tlx::malloc(bytes, TrackedMem::kGranule));
        CXM_EXIT_IF(p == nullptr, "Buffer allocation failed");
        return p;
    }
} //unnamed namespace

TrackedMem::TrackedMem(const std::size_t bytes) : m_capacity(checked_capacity(bytes)), m_buffer(host_alloc(this->m_capacity)), m_pool(this->m_capacity, reinterpret_cast<std::uintptr_t>(this->m_buffer)) {}

TrackedMem::~TrackedMem() {
    tlx::free(this->m_buffer, kGranule);
}

std::byte *TrackedMem::allocate(const std::size_t count, const std::size_t alignment) noexcept {
    const std::size_t off = this->m_pool.allocate(count, alignment);
    return off == BlockPool::npos ? nullptr : this->m_buffer + off;
}

void TrackedMem::deallocate(const std::byte *dst) noexcept {
    if (dst == nullptr) {
        return;
    }

    const auto a = reinterpret_cast<std::uintptr_t>(dst);
    const auto b = reinterpret_cast<std::uintptr_t>(this->m_buffer);
    CXM_EXIT_IF(a < b || a - b >= this->m_capacity, "Out of capacity");

    const auto r = this->m_pool.deallocate(static_cast<std::size_t>(a - b));
    CXM_EXIT_IF(r == BlockPool::FreeResult::Invalid, "Invalid pointer");
    CXM_EXIT_IF(r == BlockPool::FreeResult::Double, "Double deallocate");
}

void TrackedMem::reset() noexcept {
    this->m_pool.reset();
}

std::size_t TrackedMem::capacity() const noexcept {
    return this->m_capacity;
}

std::size_t TrackedMem::size() const noexcept {
    return this->m_pool.size();
}

std::size_t TrackedMem::largest_free() const noexcept {
    return this->m_pool.largest_free();
}

bool TrackedMem::check_invariants() const noexcept {
    return this->m_pool.check_invariants();
}

bool TrackedMem::owns(const void* ptr) const noexcept {
    const auto a = reinterpret_cast<std::uintptr_t>(ptr);
    const auto b = reinterpret_cast<std::uintptr_t>(this->m_buffer);
    return a >= b && a - b < this->m_capacity;
}