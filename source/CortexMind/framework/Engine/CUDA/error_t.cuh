//
// Created by muham on 31.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_ERROR_T_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_ERROR_T_CUH

#include <cuda_runtime.h>
#include <string>

namespace cortex::_fw::nv {
    /**
 * @brief Wraps a CUDA runtime error code.
 *
 * Provides access to the stored CUDA error and its textual
 * representation.
 */
    struct error_t {
        explicit error_t(cudaError_t err);

        /**
        * @brief Returns the stored CUDA error code.
        *
        * @return The wrapped CUDA error code.
        */
        [[nodiscard]]
        cudaError_t type() const noexcept;
        /**
        * @brief Returns the textual description of the stored CUDA error.
        *
        * @return A string describing the CUDA error.
        */
        [[nodiscard]]
        std::string ToString() const;
    private:
        cudaError_t m_value;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_ERROR_T_CUH