//
// Created by muham on 28.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_MEM_HPP
#define CORTEXMIND_FRAMEWORK_MEMORY_MEM_HPP

#include <CortexMind/framework/Memory/arena.hpp>
#include <cstddef>
#include <map>
#include <mutex>

namespace cortex::_fw {
    class TrackedMem {
    public:
        explicit TrackedMem(std::size_t bytes);
        TrackedMem(const TrackedMem&) = delete;
        TrackedMem(TrackedMem&&) = delete;
        ~TrackedMem();

        [[nodiscard]]
        std::byte* allocate(std::size_t count, std::size_t alignment = 32) noexcept;
        void deallocate(const std::byte* dst) noexcept;
        void reset() noexcept;

        [[nodiscard]]
        std::size_t capacity() const noexcept;
        [[nodiscard]]
        std::size_t size() const noexcept;

        TrackedMem &operator=(const TrackedMem &) = delete;
        TrackedMem &operator=(TrackedMem &&) = delete;
    private:
        std::byte* m_buffer;
        std::size_t m_capacity;
        std::size_t m_size;

        std::mutex m_mutex;

        std::map<std::size_t, Arena> m_arenas;

        void coalesce(std::map<std::size_t, Arena>::iterator it);
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_MEMORY_MEM_HPP