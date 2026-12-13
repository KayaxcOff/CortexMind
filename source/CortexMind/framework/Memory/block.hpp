//
// Created by muham on 13.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_BLOCK_HPP
#define CORTEXMIND_FRAMEWORK_MEMORY_BLOCK_HPP

#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <utility>

namespace cortex::_fw {
    /**
     * @brief Best-fit block bookkeeping over an abstract address range.
     *
     * The pool never touches the memory it manages: it only hands out offsets.
     * That makes it usable for host memory (TrackedMem) and device memory
     * (ForgeChunk), where the host must not dereference the buffer.
     *
     * Every block size and offset is a multiple of kGranule. Free blocks are
     * indexed by (size, offset): best-fit in O(log n). Adjacent free blocks
     * are merged on deallocate. Thread-safe.
     */
    class BlockPool {
    public:
        static constexpr std::size_t kGranule = 32;
        static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

        enum class FreeResult { Ok, Invalid, Double };

        [[nodiscard]]
        static constexpr bool valid_capacity(const std::size_t bytes) noexcept {
            return bytes != 0 && bytes <= std::numeric_limits<std::size_t>::max() - (kGranule - 1);
        }
        /// Caller must check valid_capacity() first.
        [[nodiscard]]
        static constexpr std::size_t round_up(const std::size_t bytes) noexcept {
            return (bytes + kGranule - 1) & ~(kGranule - 1);
        }

        /// @param capacity non-zero multiple of kGranule.
        /// @param base     address of offset 0; kGranule-aligned. Used only for
        ///                 alignment arithmetic, never dereferenced.
        BlockPool(std::size_t capacity, std::uintptr_t base);
        BlockPool(const BlockPool&) = delete;
        BlockPool(BlockPool&&) = delete;
        BlockPool& operator=(const BlockPool&) = delete;
        BlockPool& operator=(BlockPool&&) = delete;

        [[nodiscard]]
        std::size_t allocate(std::size_t count, std::size_t alignment) noexcept;
        [[nodiscard]]
        FreeResult deallocate(std::size_t offset) noexcept;
        void reset() noexcept;

        [[nodiscard]] std::size_t capacity() const noexcept;
        [[nodiscard]] std::size_t size() const noexcept;
        [[nodiscard]] std::size_t largest_free() const noexcept;
        [[nodiscard]] bool check_invariants() const noexcept;

    private:
        struct Block {
            std::size_t size;
            bool used;
            Block(const std::size_t s, const bool u) noexcept : size(s), used(u) {}
        };
        using BlockMap = std::map<std::size_t, Block>;

        std::uintptr_t m_base;
        std::size_t m_capacity;
        std::size_t m_size;

        mutable std::mutex m_mutex;

        BlockMap m_blocks;
        std::set<std::pair<std::size_t, std::size_t>> m_free;

        void release(const BlockMap::iterator& it);
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_MEMORY_BLOCK_HPP