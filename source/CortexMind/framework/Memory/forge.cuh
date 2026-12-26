//
// Created by muham on 5.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_FORGE_CUH
#define CORTEXMIND_FRAMEWORK_MEMORY_FORGE_CUH

#include <CortexMind/framework/Memory/base.hpp>

namespace cortex::_fw {
    class ForgeChunk : public ArenaBase {
    public:
        explicit ForgeChunk(std::size_t size);
        ~ForgeChunk() override;

        [[nodiscard]]
        std::byte *allocate(std::size_t count, std::size_t alignment) noexcept override;
        void deallocate(std::byte *src) noexcept override;
    private:
        std::byte *m_buffer;
    };
} //namespace cortex::_fw


#endif //CORTEXMIND_FRAMEWORK_MEMORY_FORGE_CUH