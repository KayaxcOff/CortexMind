//
// Created by muham on 26.12.2026.
//

#include "CortexMind/framework/Memory/base.hpp"
#include <CortexMind/framework/Tools/Except/helper.hpp>
#include <tlx/memory.hpp>

using namespace cortex::_fw;

namespace {
    constexpr std::size_t kAlignment = ArenaBase::kAlignment;
    constexpr std::size_t kMax = ArenaBase::kSizeMax;

    [[nodiscard]]
    constexpr bool valid_capacity(const std::size_t bytes) noexcept {
        return bytes != 0 && bytes <= std::numeric_limits<std::size_t>::max() - (kAlignment - 1);
    }
    [[nodiscard]]
    constexpr bool is_pow2(const std::size_t x) noexcept {
        return x != 0 && (x & (x - 1)) == 0;
    }
} //unnamed namespace

ArenaBase::ArenaBase(const std::size_t capacity) {
    CXM_EXIT_IF(!valid_capacity(capacity) || capacity % kAlignment != 0, "Invalid capacity for memory pool");

    this->m_capacity = tlx::alignUp(capacity, kAlignment);
    this->m_base = 0;
    this->m_size = 0;

    this->m_blocks.emplace(0, Block{this->m_capacity, false});
    this->m_free.emplace(this->m_capacity, 0);
}

ArenaBase::~ArenaBase() = default;

void ArenaBase::reset() noexcept {
    std::lock_guard lock(this->m_mutex);

    this->m_blocks.clear();
    this->m_free.clear();
    this->m_blocks.emplace(0, Block{this->m_capacity, false});
    this->m_free.emplace(this->m_capacity, 0);
    this->m_size = 0;
}

std::size_t ArenaBase::capacity() const noexcept {
    return this->m_capacity;
}

std::size_t ArenaBase::size() const noexcept {
    return this->m_size;
}

std::size_t ArenaBase::largestFree() const noexcept {
    std::lock_guard lock(this->m_mutex);
    return this->m_free.empty() ? 0 : this->m_free.rbegin()->first;
}

bool ArenaBase::checkInvariant() const noexcept {
    std::lock_guard lock(this->m_mutex);

    std::size_t expect = 0, used = 0, free_count = 0;
    bool prev_free = false;

    for (const auto& [off, b] : this->m_blocks) {
        if (off != expect || b.size == 0 || b.size % kAlignment != 0) {
            return false;
        }
        if (b.used) {
            used += b.size;
        } else {
            if (prev_free || this->m_free.count({b.size, off}) != 1) {
                return false;
            }
            ++free_count;
        }
        prev_free = !b.used;
        expect += b.size;
    }
    return expect == this->m_capacity && used == this->m_size && free_count == this->m_free.size();
}

std::size_t ArenaBase::reserve(std::size_t count, std::size_t alignment) noexcept {
    if (!is_pow2(alignment)) {
        return kMax;
    }
    if (count == 0) {
        count = 1;
    }
    if (count > kMax - (kAlignment - 1)) {
        return kMax;
    }
    const std::size_t need = tlx::alignUp(count, kAlignment);
    if (alignment < kAlignment) {
        alignment = kAlignment;
    }

    std::lock_guard lock(this->m_mutex);

    for (auto f = this->m_free.lower_bound({need, 0}); f != this->m_free.end(); ++f) {
        const std::size_t size = f->first;
        const std::size_t off = f->second;

        const auto addr = this->m_base + off;
        const auto padding = alignment - (addr & alignment - 1) & alignment - 1;

        if (padding > size || need > size - padding) {
            continue;
        }

        const std::size_t aligned = off + padding;
        const std::size_t rest = size - padding - need;

        this->m_free.erase(f);
        const auto blk = this->m_blocks.find(off);

        if (padding > 0) {
            blk->second.size = padding;
            this->m_free.emplace(padding, off);
            this->m_blocks.emplace(aligned, Block{need, true});
        } else {
            blk->second = Block{need, true};
        }

        if (rest > 0) {
            this->m_blocks.emplace(aligned + need, Block{rest, false});
            this->m_free.emplace(rest, aligned + need);
        }

        this->m_size += need;
        return aligned;
    }
    return kMax;
}

void ArenaBase::free(const std::size_t offset) noexcept {
    std::lock_guard lock(this->m_mutex);

    const auto it = this->m_blocks.find(offset);

    CXM_EXIT_IF(it == this->m_blocks.end(), "Invalid block offset");
    CXM_EXIT_IF(!it->second.used, "Double deallocate");

    it->second.used = false;
    this->m_size -= it->second.size;
    coalesce(it);
}

void ArenaBase::coalesce(const std::map<std::size_t, Block>::iterator &it) {
    auto cur = it;
    std::size_t size = cur->second.size;
    std::size_t off = cur->first;

    const auto next = std::next(cur);
    if (next != this->m_blocks.end() && !next->second.used) {
        this->m_free.erase({next->second.size, next->first});
        size += next->second.size;
        this->m_blocks.erase(next);
    }

    if (cur != this->m_blocks.begin()) {
        const auto prev = std::prev(cur);
        if (!prev->second.used) {
            this->m_free.erase({prev->second.size, prev->first});
            size += prev->second.size;
            off = prev->first;
            this->m_blocks.erase(cur);
            cur = prev;
        }
    }

    cur->second.size = size;
    this->m_free.emplace(size, off);
}

void ArenaBase::setAddress(const std::uintptr_t address) noexcept {
    CXM_EXIT_IF(address % kAlignment != 0, "Pool base address is not aligned");
    this->m_base = address;
}