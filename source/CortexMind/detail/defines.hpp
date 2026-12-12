//
// Created by muham on 12.12.2026.
//

#ifndef CORTEXMIND_DETAIL_DEFINES_HPP
#define CORTEXMIND_DETAIL_DEFINES_HPP

#if CXM_IS_CUDA_AVAILABLE
    #include <cuda_runtime.h>
    #define CXM_HOST_DEVICE_FN __host__ __device__
    #define CXM_DEVICE __device__
    #define CXM_GLOBAL __global__
    #define CXM_SHARED __shared__
#endif //#if CXM_IS_CUDA_AVAILABLE

#define CXM_FINLINE __forceinline__

#define MAX_DIMS 5

#endif //CORTEXMIND_DETAIL_DEFINES_HPP