//
// Created by muham on 28.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_MEM_HPP
#define CORTEXMIND_FRAMEWORK_MEMORY_MEM_HPP

#include <CortexMind/framework/Memory/base.hpp>

namespace cortex::_fw {
    /**
     * @brief Provides a memory arena with tracked allocation management.
     *
     * TrackedMem owns a contiguous memory buffer and uses ArenaBase
     * to manage allocations within its capacity.
     */
    class TrackedMem : public ArenaBase {
    public:
        explicit TrackedMem(std::size_t size);
        ~TrackedMem() override;

        /**
         * @brief Allocates a memory region from the arena.
         *
         * @param count The number of bytes to allocate.
         * @param alignment The required alignment of the allocation.
         * @return A pointer to the allocated memory region.
         */
        [[nodiscard]]
        std::byte *allocate(std::size_t count, std::size_t alignment) noexcept override;
        /**
         * @brief Deallocates a previously allocated memory region.
         *
         * @param src A pointer to the memory region to deallocate.
         */
        void deallocate(std::byte *src) noexcept override;
    private:
        std::byte* m_buffer;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_MEMORY_MEM_HPP