//
// Created by muham on 28.11.2026.
//

#include "CortexMind/framework/Memory/mem.hpp"
#include <CortexMind/framework/Tools/Errors/fn.hpp>
#include <tlx/memory.hpp>

using namespace cortex::_fw;

TrackedMem::TrackedMem(const std::size_t size) : ArenaBase(size) {
    this->m_buffer = static_cast<std::byte*>(tlx::malloc(capacity(), kAlignment));
    CXM_EXIT_IF(this->m_buffer == nullptr, "Buffer couldn't allocated");
    setAddress(reinterpret_cast<std::uintptr_t>(this->m_buffer));
}

TrackedMem::~TrackedMem() {
    tlx::free(this->m_buffer, kAlignment);
}

std::byte *TrackedMem::allocate(const std::size_t count, const std::size_t alignment) noexcept {
    const std::size_t off = reserve(count, alignment);
    CXM_EXIT_IF(off == kSizeMax, "Arena returned std::size_t max");
    return this->m_buffer + off;
}

void TrackedMem::deallocate(std::byte *src) noexcept {
    if (src == nullptr) {
        return;
    }

    const auto a = reinterpret_cast<std::uintptr_t>(src);
    const auto b = reinterpret_cast<std::uintptr_t>(this->m_buffer);
    CXM_EXIT_IF(a < b || a - b >= capacity(), "Out of capacity");

    free(a - b);
}