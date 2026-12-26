//
// Created by muham on 28.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_MEM_HPP
#define CORTEXMIND_FRAMEWORK_MEMORY_MEM_HPP

#include <CortexMind/framework/Memory/base.hpp>

namespace cortex::_fw {
    class TrackedMem : public ArenaBase {
    public:
        explicit TrackedMem(std::size_t size);
        ~TrackedMem() override;

        [[nodiscard]]
        std::byte *allocate(std::size_t count, std::size_t alignment) noexcept override;
        void deallocate(std::byte *src) noexcept override;
    private:
        std::byte* m_buffer;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_MEMORY_MEM_HPP