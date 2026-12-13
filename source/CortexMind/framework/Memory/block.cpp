//
// Created by muham on 13.12.2026.
//

#include "CortexMind/framework/Memory/block.hpp"
#include <CortexMind/framework/Tools/Errors/fn.hpp>
#include <iterator>

using namespace cortex::_fw;

namespace {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

    constexpr bool is_pow2(const std::size_t x) noexcept {
        return x != 0 && (x & (x - 1)) == 0;
    }
} //unnamed namespace

BlockPool::BlockPool(const std::size_t capacity, const std::uintptr_t base)
    : m_base(base), m_capacity(capacity), m_size(0) {
    CXM_EXIT_IF(!valid_capacity(capacity) || capacity % kGranule != 0, "Invalid capacity for memory pool");
    CXM_EXIT_IF(base % kGranule != 0, "Pool base address is not aligned");

    this->m_blocks.emplace(0, Block{capacity, false});
    this->m_free.emplace(capacity, 0);
}

std::size_t BlockPool::allocate(std::size_t count, std::size_t alignment) noexcept {
    if (!is_pow2(alignment)) {
        return npos;
    }
    if (count == 0) {
        count = 1;
    }
    if (count > kMax - (kGranule - 1)) {
        return npos;
    }
    const std::size_t need = round_up(count);
    if (alignment < kGranule) {
        alignment = kGranule;
    }

    std::lock_guard lock(this->m_mutex);

    // En küçük yeterli blok (eşitlikte en düşük ofset). Hizalama <= kGranule ise
    // ilk aday her zaman sığar; daha büyük hizalamada birkaç aday gezilebilir.
    for (auto f = this->m_free.lower_bound({need, 0}); f != this->m_free.end(); ++f) {
        const std::size_t size = f->first;
        const std::size_t off = f->second;

        // Mutlak adrese göre hizalama (taşmasız)
        const auto addr = this->m_base + off;
        const auto padding = static_cast<std::size_t>((alignment - (addr & (alignment - 1))) & (alignment - 1));

        if (padding > size || need > size - padding) {
            continue;
        }

        const std::size_t aligned = off + padding;
        const std::size_t rest = size - padding - need;

        this->m_free.erase(f);
        const auto blk = this->m_blocks.find(off);

        if (padding > 0) {
            blk->second.size = padding;               // serbest kalır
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
    return npos;
}

BlockPool::FreeResult BlockPool::deallocate(const std::size_t offset) noexcept {
    std::lock_guard lock(this->m_mutex);

    const auto it = this->m_blocks.find(offset);
    if (it == this->m_blocks.end()) {
        return FreeResult::Invalid;
    }
    if (!it->second.used) {
        return FreeResult::Double;
    }

    it->second.used = false;
    this->m_size -= it->second.size;
    this->release(it);
    return FreeResult::Ok;
}

void BlockPool::release(const BlockMap::iterator& it) {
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

void BlockPool::reset() noexcept {
    std::lock_guard lock(this->m_mutex);

    this->m_blocks.clear();
    this->m_free.clear();
    this->m_blocks.emplace(0, Block{this->m_capacity, false});
    this->m_free.emplace(this->m_capacity, 0);
    this->m_size = 0;
}

std::size_t BlockPool::capacity() const noexcept {
    return this->m_capacity;
}

std::size_t BlockPool::size() const noexcept {
    std::lock_guard lock(this->m_mutex);
    return this->m_size;
}

std::size_t BlockPool::largest_free() const noexcept {
    std::lock_guard lock(this->m_mutex);
    return this->m_free.empty() ? 0 : this->m_free.rbegin()->first;
}

bool BlockPool::check_invariants() const noexcept {
    std::lock_guard lock(this->m_mutex);

    std::size_t expect = 0, used = 0, free_count = 0;
    bool prev_free = false;

    for (const auto& [off, b] : this->m_blocks) {
        if (off != expect || b.size == 0 || b.size % kGranule != 0) {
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