//
// Created by muham on 27.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_ERROR_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_ERROR_CUH

#include <cuda_runtime.h>
#include <string>

namespace cortex::_fw::nv {
    /**
     * @brief Represents an error status returned by the CUDA Runtime API.
     */
    class error {
    public:
        error(cudaError_t err);
        ~error();

        /**
         * @brief Returns the underlying CUDA error code.
         *
         * @return Stored CUDA error code.
         */
        [[nodiscard]]
        cudaError_t code() const noexcept;
        /**
         * @brief Checks whether the CUDA operation completed successfully.
         *
         * @return True if the error code is cudaSuccess, otherwise false.
         */
        [[nodiscard]]
        bool isSuccess() const noexcept;
        /**
         * @brief Returns the CUDA error description.
         *
         * @return Human-readable error description provided by CUDA.
         */
        [[nodiscard]]
        std::string ToString() const;
    private:
        cudaError_t m_value;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_ERROR_CUH