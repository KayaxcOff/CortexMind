//
// Created by muham on 27.12.2026.
//

#include "CortexMind/framework/Engine/Dispatch/reduce.hpp"
#include <CortexMind/framework/Engine/AVX2/reduce.hpp>
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Engine/CUDA/reduce.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE

using namespace cortex::_fw;

void TensorReduce::Sum(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "DType mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Device mismatch");

    CXM_EXIT_IF(x1.empty(), "Input tensor attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor attribute is empty");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "DType is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Device is unknown");

    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "DType is unknown");
    CXM_EXIT_IF(x3.device() == DeviceType::kUNK, "Device is unknown");

    const auto dev = x1.device();

    if (dev == DeviceType::kHOST) {
        avx2::reduce::sum(x1, x3);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::reduce::sum(x1, x3);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void TensorReduce::Mean(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "DType mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Device mismatch");

    CXM_EXIT_IF(x1.empty(), "Input tensor attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor attribute is empty");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "DType is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Device is unknown");

    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "DType is unknown");
    CXM_EXIT_IF(x3.device() == DeviceType::kUNK, "Device is unknown");

    const auto dev = x1.device();

    if (dev == DeviceType::kHOST) {
        avx2::reduce::mean(x1, x3);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::reduce::mean(x1, x3);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}