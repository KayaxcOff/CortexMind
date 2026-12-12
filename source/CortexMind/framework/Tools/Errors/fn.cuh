//
// Created by muham on 5.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FN_CUH
#define CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FN_CUH

#include <cublas_v2.h>
#include <source_location>
#include <string>

namespace cortex::_fw::errors {
    void error_fn_cuda(cudaError_t err, const std::string& msg, const std::source_location& sloc = std::source_location::current());
    void error_fn_cuBLAS(cublasStatus_t err, const std::string& msg, const std::source_location& sloc = std::source_location::current());
} //namespace cortex::_fw::errors

#define CXM_CUDA_EXIT_IF(cond, msg) \
    ::cortex::_fw::errors::error_fn_cuda((cond), (msg))

#define CXM_CUBLAS_EXIT_IF(cond, msg) \
    ::cortex::_fw::errors::error_fn_cuBLAS((cond), (msg))
#endif //CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FN_CUH