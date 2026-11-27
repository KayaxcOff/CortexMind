//
// Created by muham on 26.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_STATUS_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_STATUS_CUH

#include <cublas_v2.h>
#include <string>

namespace cortex::_fw::nv {
    /**
     * @brief Represents the result status of a cuBLAS operation.
     */
    class status {
    public:
        status(cublasStatus_t status);
        ~status();

        /**
         * @brief Returns the underlying cuBLAS status code.
         *
         * @return Stored cuBLAS status code.
         */
        [[nodiscard]]
        cublasStatus_t code() const noexcept;
        /**
         * @brief Checks whether the operation completed successfully.
         *
         * @return True if the status is CUBLAS_STATUS_SUCCESS, otherwise false.
         */
        [[nodiscard]]
        bool isSuccess() const noexcept;
        /**
         * @brief Returns a string representation of the status.
         *
         * @return "success" if the operation succeeded, otherwise "failed".
         */
        [[nodiscard]]
        std::string ToString() const;
    private:
        cublasStatus_t m_value;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_STATUS_CUH