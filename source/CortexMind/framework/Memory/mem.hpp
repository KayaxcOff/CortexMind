//
// Created by muham on 28.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_MEM_HPP
#define CORTEXMIND_FRAMEWORK_MEMORY_MEM_HPP

#include <CortexMind/framework/Memory/block.hpp>
#include <cstddef>

namespace cortex::_fw {
    class TrackedMem {
    public:
        static constexpr std::size_t kGranule = BlockPool::kGranule;

        explicit TrackedMem(std::size_t bytes);
        TrackedMem(const TrackedMem&) = delete;
        TrackedMem(TrackedMem&&) = delete;
        ~TrackedMem();

        [[nodiscard]]
        std::byte* allocate(std::size_t count, std::size_t alignment = kGranule) noexcept;
        void deallocate(const std::byte* dst) noexcept;
        void reset() noexcept;

        [[nodiscard]]
        std::size_t capacity() const noexcept;
        [[nodiscard]]
        std::size_t size() const noexcept;
        [[nodiscard]]
        std::size_t largest_free() const noexcept;
        [[nodiscard]]
        bool owns(const void* ptr) const noexcept;
        [[nodiscard]]
        bool check_invariants() const noexcept;

        TrackedMem &operator=(const TrackedMem &) = delete;
        TrackedMem &operator=(TrackedMem &&) = delete;
    private:
        std::size_t m_capacity;
        std::byte* m_buffer;
        BlockPool m_pool;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_MEMORY_MEM_HPP