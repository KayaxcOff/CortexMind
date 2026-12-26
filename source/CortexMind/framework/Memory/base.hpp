//
// Created by muham on 26.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_BASE_HPP
#define CORTEXMIND_FRAMEWORK_MEMORY_BASE_HPP

#include <CortexMind/framework/Memory/arena.hpp>
#include <cstddef>
#include <map>
#include <mutex>
#include <limits>
#include <set>

namespace cortex::_fw {
    class ArenaBase {
    public:
        constexpr static std::size_t kAlignment = 32;
        constexpr static std::size_t kSizeMax = std::numeric_limits<std::size_t>::max();

        explicit ArenaBase(std::size_t capacity);
        ArenaBase(const ArenaBase&) = delete;
        ArenaBase(ArenaBase&&) = delete;
        virtual ~ArenaBase();

        [[nodiscard]]
        virtual std::byte* allocate(std::size_t count, std::size_t alignment) noexcept = 0;
        virtual void deallocate(std::byte* src) noexcept = 0;

        void reset() noexcept;

        [[nodiscard]]
        std::size_t capacity() const noexcept;
        [[nodiscard]]
        std::size_t size() const noexcept;
        [[nodiscard]]
        std::size_t largestFree() const noexcept;
        [[nodiscard]]
        bool checkInvariant() const noexcept;

        ArenaBase& operator=(const ArenaBase&) = delete;
        ArenaBase& operator=(ArenaBase&&) = delete;
    protected:
        [[nodiscard]]
        std::size_t reserve(std::size_t count, std::size_t alignment = kAlignment) noexcept;

        void free(std::size_t offset) noexcept;
        void setAddress(std::uintptr_t address) noexcept;
    private:
        std::uintptr_t m_base;
        std::size_t m_capacity;
        std::size_t m_size;

        mutable std::mutex m_mutex;

        std::map<std::size_t, Block> m_blocks;
        std::set<std::pair<std::size_t, std::size_t>> m_free;

        void coalesce(const std::map<std::size_t, Block>::iterator& it);
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_MEMORY_BASE_HPP