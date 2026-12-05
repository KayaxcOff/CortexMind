//
// Created by muham on 5.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_TEMP_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_TEMP_CUH

#include <CortexMind/framework/Engine/CUDA/stream.cuh>
#include <cstddef>

namespace cortex::_fw::nv {
    class temp {
    public:
        temp();
        temp(const temp&) = delete;
        temp(temp&&) = delete;
        ~temp();

        [[nodiscard]]
        std::byte* offset(std::size_t bytes);
        [[nodiscard]]
        cudaStream_t getStream() const noexcept;

        void reset() noexcept;

        temp& operator=(const temp&) = delete;
        temp& operator=(temp&&) = delete;
    private:
        std::byte* m_value;
        stream m_stream;
        std::size_t m_offset;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_TEMP_CUH