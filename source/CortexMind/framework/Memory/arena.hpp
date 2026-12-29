//
// Created by muham on 28.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_ARENA_HPP
#define CORTEXMIND_FRAMEWORK_MEMORY_ARENA_HPP

#include <cstddef>

namespace cortex::_fw {
    /**
     * @brief Represents a memory block managed by an arena.
     *
     * Stores the block's size and whether it is currently allocated.
     */
    struct Block {
        std::size_t size;
        bool used;

        Block(std::size_t size, bool used);
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_MEMORY_ARENA_HPP