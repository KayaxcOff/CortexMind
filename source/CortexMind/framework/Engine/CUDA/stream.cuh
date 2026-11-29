//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_STREAM_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_STREAM_CUH

#include <driver_types.h>

namespace cortex::_fw::nv {
    class stream {
    public:
        stream();
        stream(const stream&) = delete;
        stream(stream&& other) noexcept;
        ~stream();

        operator cudaStream_t() const noexcept {
            return this->m_value;
        }

        void synchronize() const noexcept;

        stream& operator=(stream&) = delete;
        stream& operator=(stream&& other) noexcept;
    private:
        cudaStream_t m_value;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_STREAM_CUH