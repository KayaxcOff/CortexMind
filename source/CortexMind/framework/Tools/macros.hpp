//
// Created by muham on 13.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_MACROS_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_MACROS_HPP

#if CXM_IS_CUDA_AVAILABLE
    #include <cuda_runtime.h>
#endif //#if CXM_IS_CUDA_AVAILABLE

#define cxm_finline __forceinline

#define CXM_MAJOR_ 2
#define CXM_MINOR_ 0
#define CXM_PATCH_ 0

#define MAX_DIMS 5

#if CXM_IS_CUDA_AVAILABLE
    #define CXM_DH __device__ __host__
    #define CXM_GLOBAL __global__
#else //#if CXM_IS_CUDA_AVAILABLE
    #define CXM_DH
    #define CXM_GLOBAL
#endif //#if CXM_IS_CUDA_AVAILABLE #else

#endif //CORTEXMIND_FRAMEWORK_TOOLS_MACROS_HPP