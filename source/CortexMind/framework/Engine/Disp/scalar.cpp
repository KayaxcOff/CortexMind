//
// Created by muham on 2.01.2027.
//

#include "CortexMind/framework/Engine/Disp/scalar.hpp"
#include <CortexMind/framework/Engine/AVX2/scalar.hpp>
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Engine/CUDA/scalar.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <CortexMind/framework/Tools/Except/helper.hpp>

using namespace cortex::_fw;

void Scalar::add(const TensorAttribute &x1, const float x2, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input and output tensors dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Input and output tensors dtypes mismatch");

    CXM_EXIT_IF(x1.getShape() != x3.getShape(), "Input and output tensor's shapes mismatch");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Input tensor's dtype is unknown");
    CXM_EXIT_IF(x1.dtype() == DType::kI32, "Input tensor's dtype is int32 and int32 can't use in math");

    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "Output tensor's dtype is unknown");
    CXM_EXIT_IF(x3.dtype() == DType::kI32, "Output tensor's dtype is int32 and int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::add(x1, x2, x3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::add(x1, x2, x3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Scalar::sub(const TensorAttribute &x1, const float x2, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input and output tensors dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Input and output tensors dtypes mismatch");

    CXM_EXIT_IF(x1.getShape() != x3.getShape(), "Input and output tensor's shapes mismatch");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Input tensor's dtype is unknown");
    CXM_EXIT_IF(x1.dtype() == DType::kI32, "Input tensor's dtype is int32 and int32 can't use in math");

    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "Output tensor's dtype is unknown");
    CXM_EXIT_IF(x3.dtype() == DType::kI32, "Output tensor's dtype is int32 and int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::sub(x1, x2, x3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::sub(x1, x2, x3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Scalar::mul(const TensorAttribute &x1, const float x2, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input and output tensors dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Input and output tensors dtypes mismatch");

    CXM_EXIT_IF(x1.getShape() != x3.getShape(), "Input and output tensor's shapes mismatch");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Input tensor's dtype is unknown");
    CXM_EXIT_IF(x1.dtype() == DType::kI32, "Input tensor's dtype is int32 and int32 can't use in math");

    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "Output tensor's dtype is unknown");
    CXM_EXIT_IF(x3.dtype() == DType::kI32, "Output tensor's dtype is int32 and int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::mul(x1, x2, x3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::mul(x1, x2, x3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Scalar::div(const TensorAttribute &x1, const float x2, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input and output tensors dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Input and output tensors dtypes mismatch");

    CXM_EXIT_IF(x1.getShape() != x3.getShape(), "Input and output tensor's shapes mismatch");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Input tensor's dtype is unknown");
    CXM_EXIT_IF(x1.dtype() == DType::kI32, "Input tensor's dtype is int32 and int32 can't use in math");

    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "Output tensor's dtype is unknown");
    CXM_EXIT_IF(x3.dtype() == DType::kI32, "Output tensor's dtype is int32 and int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::div(x1, x2, x3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::div(x1, x2, x3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Scalar::add(TensorAttribute &x1, const float x2) noexcept {
    CXM_EXIT_IF(x1.empty(), "Tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Tensor's dtype is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32, "Tensor's dtype is int32 and int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::add(x1, x2);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::add(x1, x2);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Scalar::sub(TensorAttribute &x1, const float x2) noexcept {
    CXM_EXIT_IF(x1.empty(), "Tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Tensor's dtype is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32, "Tensor's dtype is int32 and int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::sub(x1, x2);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::sub(x1, x2);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Scalar::mul(TensorAttribute &x1, const float x2) noexcept {
    CXM_EXIT_IF(x1.empty(), "Tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Tensor's dtype is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32, "Tensor's dtype is int32 and int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::mul(x1, x2);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::mul(x1, x2);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Scalar::div(TensorAttribute &x1, const float x2) noexcept {
    CXM_EXIT_IF(x1.empty(), "Tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Tensor's dtype is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32, "Tensor's dtype is int32 and int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::div(x1, x2);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::div(x1, x2);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}