//
// Created by muham on 30.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_EXCEPT_HELPER_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_EXCEPT_HELPER_HPP

#include <CortexMind/framework/Tools/Except/level.hpp>
#if CXM_IS_CUDA_AVAILABLE
    #include <cuda_runtime.h>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <source_location>
#include <string>

namespace cortex::_fw {
    void ErrorFn(const std::string& msg, Level level, const std::source_location& sloc = std::source_location::current());
    #if CXM_IS_CUDA_AVAILABLE
        void ErrorFn(cudaError_t err, const std::source_location& sloc = std::source_location::current());
    #endif //#if CXM_IS_CUDA_AVAILABLE
} //namespace cortex::_fw

#define CXM_EXIT_IF(cond, msg)                                                \
    do {                                                                      \
        if ((cond)) [[unlikely]] {                                            \
            ::cortex::_fw::ErrorFn((msg), (cortex::_fw::Level::kERROR));      \
        }                                                                     \
    } while (0)

#define CXM_WARN_IF(cond, msg)                                              \
    do {                                                                    \
        if ((cond)) [[unlikely]] {                                          \
            ::cortex::_fw::ErrorFn((msg), (cortex::_fw::Level::kWARNING));  \
        }                                                                   \
    } while (0)

#if CXM_IS_CUDA_AVAILABLE
#define CXM_CUDA_EXIT_IF(err) \
    ::cortex::_fw::ErrorFn((err))
#else //#if CXM_IS_CUDA_AVAILABLE
#define CXM_CUDA_EXIT_IF(err) \
    void()
#endif //#if CXM_IS_CUDA_AVAILABLE #else

#endif //CORTEXMIND_FRAMEWORK_TOOLS_EXCEPT_HELPER_HPP