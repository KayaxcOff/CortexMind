//
// Created by muham on 5.12.2026.
//

#include "CortexMind/framework/Memory/forge.cuh"
#include <CortexMind/framework/Tools/Errors/fn.cuh>
#include <tlx/memory.hpp>
#include <iterator>

using namespace cortex::_fw;

ForgeChunk::ForgeChunk(const std::size_t bytes) : m_buffer(nullptr) {
    this->m_capacity = bytes;
    this->m_size = 0;

    CXM_CUDA_EXIT_IF(cudaMalloc(&this->m_buffer, bytes), "Buffer is nullptr");

    this->m_arenas.emplace(0, Arena{0, bytes, false});
}

ForgeChunk::~ForgeChunk() {
    if (this->m_buffer != nullptr) {
        CXM_CUDA_EXIT_IF(cudaFree(this->m_buffer), "Allocated memory couldn't  give it back");
    }
}

std::byte *ForgeChunk::allocate(const std::size_t count, const std::size_t alignment) noexcept {
    std::lock_guard lock(this->m_mutex);

    for (auto it = this->m_arenas.begin(); it != this->m_arenas.end(); ++it) {
        if (it->second.used) {
            continue;
        }

        std::size_t rawOffset = it->second.offset;
        std::size_t alignedOffset = tlx::alignUp(rawOffset, alignment);
        const std::size_t padding = alignedOffset - rawOffset;

        if (it->second.size < padding + count) {
            continue;
        }

        const std::size_t remaining = it->second.size - padding - count;

        this->m_arenas.erase(it);

        if (padding > 0) {
            this->m_arenas.emplace(rawOffset, Arena{rawOffset, padding, false});
        }

        this->m_arenas.emplace(alignedOffset, Arena{alignedOffset, count, true});

        if (remaining > 0) {
            this->m_arenas.emplace(alignedOffset + count, Arena{alignedOffset + count, remaining, false});
        }

        this->m_size += count;
        return this->m_buffer + alignedOffset;
    }
    return nullptr;
}

void ForgeChunk::deallocate(const std::byte *dst) noexcept {
    if (!dst) {
        return;
    }

    std::lock_guard lock(this->m_mutex);
    const size_t offset = dst - this->m_buffer;

    if (offset >= this->m_capacity) {
        //
        return;
    }

    const auto item = this->m_arenas.find(offset);
    if (item == this->m_arenas.end()) {
        return;
    }
    item->second.used = false;
    this->m_size -= item->second.size;

    coalesce(item);
}

void ForgeChunk::reset() noexcept {
    std::lock_guard lock(this->m_mutex);

    this->m_arenas.clear();
    this->m_arenas.emplace(0, Arena{0, this->m_capacity, false});
    this->m_size = 0;
}

std::size_t ForgeChunk::capacity() const noexcept {
    return this->m_capacity;
}

std::size_t ForgeChunk::size() const noexcept {
    return this->m_size;
}

void ForgeChunk::coalesce(std::map<std::size_t, Arena>::iterator it) {
    if (it != this->m_arenas.begin()) {
        auto prev = std::prev(it);
        if (!prev->second.used) {
            prev->second.size += it->second.size;
            this->m_arenas.erase(it);
            it = prev;
        }
    }

    auto next = std::next(it);
    if (next != this->m_arenas.end() && !next->second.used) {
        it->second.size += next->second.size;
        this->m_arenas.erase(next);
    }
}
