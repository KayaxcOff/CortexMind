//
// Created by muham on 2.01.2027.
//

#include "CortexMind/framework/Engine/Disp/element_wise.hpp"
#include <CortexMind/framework/Engine/AVX2/wise.hpp>
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Engine/CUDA/element_wise.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <CortexMind/framework/Tools/Except/helper.hpp>

using namespace cortex::_fw;

void ElementWise::log(const TensorAttribute &x1, TensorAttribute& x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor's attribute is empty");

    CXM_EXIT_IF(x1.device() != x3.device(), "Input tensor's device does not match output tensor's device");
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input tensor's dtype does not match output tensor's dtype");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Input tensor's dtype is unknown");
    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "Output tensor's dtype is unknown");

    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Input tensor's device is unknown");
    CXM_EXIT_IF(x3.device() == DeviceType::kUNK, "Output tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32, "Input tensor's dtype is int32 and int can't use int math");
    CXM_EXIT_IF(x3.dtype() == DType::kI32, "Output tensor's dtype is int32 and int32 cant use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::wise::log(x1, x3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::ElementWise::log(x1, x3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
        }
        default:
            break;
    }
}

void ElementWise::exp(const TensorAttribute &x1, TensorAttribute& x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor's attribute is empty");

    CXM_EXIT_IF(x1.device() != x3.device(), "Input tensor's device does not match output tensor's device");
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input tensor's dtype does not match output tensor's dtype");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Input tensor's dtype is unknown");
    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "Output tensor's dtype is unknown");

    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Input tensor's device is unknown");
    CXM_EXIT_IF(x3.device() == DeviceType::kUNK, "Output tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32, "Input tensor's dtype is int32 and int can't use int math");
    CXM_EXIT_IF(x3.dtype() == DType::kI32, "Output tensor's dtype is int32 and int32 cant use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::wise::exp(x1, x3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::ElementWise::exp(x1, x3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
        }
        default:
            break;
    }
}

void ElementWise::erf(const TensorAttribute &x1, TensorAttribute& x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor's attribute is empty");

    CXM_EXIT_IF(x1.device() != x3.device(), "Input tensor's device does not match output tensor's device");
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input tensor's dtype does not match output tensor's dtype");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Input tensor's dtype is unknown");
    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "Output tensor's dtype is unknown");

    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Input tensor's device is unknown");
    CXM_EXIT_IF(x3.device() == DeviceType::kUNK, "Output tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32, "Input tensor's dtype is int32 and int can't use int math");
    CXM_EXIT_IF(x3.dtype() == DType::kI32, "Output tensor's dtype is int32 and int32 cant use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::wise::erf(x1, x3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::ElementWise::erf(x1, x3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
        }
        default:
            break;
    }
}