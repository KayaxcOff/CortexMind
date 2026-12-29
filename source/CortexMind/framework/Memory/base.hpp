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
    /**
     * @brief Abstract base class for memory arena implementations.
     *
     * ArenaBase manages a fixed-capacity memory region using aligned
     * allocation, deallocation, and free-block tracking.
     *
     * It maintains allocated and free blocks, merges adjacent free blocks,
     * and provides information about memory usage and pool invariants.
     * Derived classes implement the actual memory allocation interface.
     *
     * Internal allocation metadata is protected by a mutex.
     */
    class ArenaBase {
    public:
        constexpr static std::size_t kAlignment = 32;
        constexpr static std::size_t kSizeMax = std::numeric_limits<std::size_t>::max();

        explicit ArenaBase(std::size_t capacity);
        ArenaBase(const ArenaBase&) = delete;
        ArenaBase(ArenaBase&&) = delete;
        virtual ~ArenaBase();

        /**
         * @brief Allocates a block of memory from the arena.
         *
         * Implemented by derived classes to obtain a memory address
         * corresponding to a reserved block.
         *
         * @param count Number of bytes to allocate.
         * @param alignment Required alignment of the allocation.
         * @return Pointer to the allocated memory, or nullptr if allocation fails.
         */
        [[nodiscard]]
        virtual std::byte* allocate(std::size_t count, std::size_t alignment) noexcept = 0;
        /**
         * @brief Deallocates a previously allocated memory block.
         *
         * @param src Pointer to the memory block to release.
         */
        virtual void deallocate(std::byte* src) noexcept = 0;

        /**
         * @brief Resets the arena to its initial state.
         *
         * Clears allocation metadata and marks the entire capacity
         * as a single free block.
         */
        void reset() noexcept;

        /**
         * @brief Returns the total capacity of the arena.
         *
         * @return Arena capacity in bytes.
         */
        [[nodiscard]]
        std::size_t capacity() const noexcept;
        /**
         * @brief Returns the total size of currently allocated blocks.
         *
         * @return Allocated memory size in bytes.
         */
        [[nodiscard]]
        std::size_t size() const noexcept;
        /**
         * @brief Returns the size of the largest available free block.
         *
         * @return Largest free block size in bytes, or zero if no free blocks exist.
         */
        [[nodiscard]]
        std::size_t largestFree() const noexcept;
        /**
         * @brief Checks the consistency of the arena's internal block metadata.
         *
         * Verifies block coverage, alignment, allocation accounting,
         * free-block indexing, and the absence of adjacent free blocks.
         *
         * @return True if all checked invariants hold, false otherwise.
         */
        [[nodiscard]]
        bool checkInvariant() const noexcept;

        ArenaBase& operator=(const ArenaBase&) = delete;
        ArenaBase& operator=(ArenaBase&&) = delete;
    protected:
        /**
         * @brief Reserves an aligned block within the arena.
         *
         * Updates the internal block metadata without directly returning
         * a pointer to the memory region.
         *
         * @param count Number of bytes to reserve.
         * @param alignment Required alignment; defaults to kAlignment.
         * @return Offset of the reserved block, or kSizeMax on failure.
         */
        [[nodiscard]]
        std::size_t reserve(std::size_t count, std::size_t alignment = kAlignment) noexcept;

        /**
         * @brief Marks a reserved block as free.
         *
         * Updates allocation accounting and merges adjacent free blocks.
         *
         * @param offset Offset of the block to release.
         */
        void free(std::size_t offset) noexcept;
        /**
         * @brief Sets the base address of the arena's memory region.
         *
         * @param address Base address of the memory region.
         */
        void setAddress(std::uintptr_t address) noexcept;
    private:
        std::uintptr_t m_base;
        std::size_t m_capacity;
        std::size_t m_size;

        mutable std::mutex m_mutex;

        std::map<std::size_t, Block> m_blocks;
        std::set<std::pair<std::size_t, std::size_t>> m_free;

        /**
         * @brief Merges adjacent free blocks around the specified block.
         *
         * @param it Iterator to the block being coalesced.
         */
        void coalesce(const std::map<std::size_t, Block>::iterator& it);
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_MEMORY_BASE_HPP