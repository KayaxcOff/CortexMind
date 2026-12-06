//
// Created by muham on 27.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_HANDLE_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_HANDLE_CUH

#include <CortexMind/framework/Engine/CUDA/stream.cuh>
#include <cublas_v2.h>

namespace cortex::_fw::nv {
    class handle {
    public:
        handle();
        handle(const cudaStream_t& s);
        handle(const handle&) = delete;
        handle(handle&& other) noexcept;
        ~handle();

        operator cublasHandle_t() const noexcept {
            return this->m_value;
        };

        handle& operator=(const handle&) = delete;
        handle& operator=(handle&& other) noexcept;
    private:
        cublasHandle_t m_value;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_HANDLE_CUH