//
// Created by muham on 5.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_FORGE_CUH
#define CORTEXMIND_FRAMEWORK_MEMORY_FORGE_CUH

#include <CortexMind/framework/Memory/base.hpp>

namespace cortex::_fw {
    /**
     * @brief Manages a memory arena allocated on a CUDA device.
     *
     * ForgeChunk inherits allocation tracking and memory management
     * functionality from ArenaBase while storing its buffer in
     * CUDA device memory.
     */
    class ForgeChunk : public ArenaBase {
    public:
        explicit ForgeChunk(std::size_t size);
        ~ForgeChunk() override;

        /**
         * @brief Allocates a memory region from the CUDA arena.
         *
         * @param count The number of bytes to allocate.
         * @param alignment The required alignment of the allocation.
         * @return A pointer to the allocated device memory region.
         */
        [[nodiscard]]
        std::byte *allocate(std::size_t count, std::size_t alignment) noexcept override;
        /**
         * @brief Deallocates a previously allocated memory region.
         *
         * @param src A pointer to the device memory region to deallocate.
         */
        void deallocate(std::byte *src) noexcept override;
    private:
        std::byte *m_buffer;
    };
} //namespace cortex::_fw


#endif //CORTEXMIND_FRAMEWORK_MEMORY_FORGE_CUH