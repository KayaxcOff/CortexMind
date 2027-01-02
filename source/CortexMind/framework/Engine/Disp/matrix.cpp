//
// Created by muham on 2.01.2027.
//

#include "CortexMind/framework/Engine/Disp/matrix.hpp"
#include <CortexMind/framework/Engine/AVX2/matrix.hpp>
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Engine/CUDA/matrix.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <CortexMind/framework/Tools/Except/helper.hpp>

using namespace cortex::_fw;

void Matrix::add(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x2.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() != x3.dtype() || x2.dtype() != x3.dtype(), "Input and output tensor's dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device() || x2.device() != x3.device(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK || x2.dtype() == DType::kUNK, "Input tensor's dtype is unknown");
    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "Output tensor's dtype is unknown");

    CXM_EXIT_IF(x1.device() == DeviceType::kUNK || x2.device() == DeviceType::kUNK, "Input tensor's device is unknown");
    CXM_EXIT_IF(x3.device() == DeviceType::kUNK, "Output tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32 || x2.dtype() == DType::kI32, "Input tensor's dtype is int32 but int32 can't use in math");
    CXM_EXIT_IF(x3.dtype() == DType::kI32, "Output tensor's dtype is int32 but int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::add(x1, x2, x3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::add(x1, x2, x3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Matrix::sub(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x2.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() != x3.dtype() || x2.dtype() != x3.dtype(), "Input and output tensor's dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device() || x2.device() != x3.device(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK || x2.dtype() == DType::kUNK, "Input tensor's dtype is unknown");
    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "Output tensor's dtype is unknown");

    CXM_EXIT_IF(x1.device() == DeviceType::kUNK || x2.device() == DeviceType::kUNK, "Input tensor's device is unknown");
    CXM_EXIT_IF(x3.device() == DeviceType::kUNK, "Output tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32 || x2.dtype() == DType::kI32, "Input tensor's dtype is int32 but int32 can't use in math");
    CXM_EXIT_IF(x3.dtype() == DType::kI32, "Output tensor's dtype is int32 but int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::sub(x1, x2, x3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::sub(x1, x2, x3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Matrix::mul(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x2.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() != x3.dtype() || x2.dtype() != x3.dtype(), "Input and output tensor's dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device() || x2.device() != x3.device(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK || x2.dtype() == DType::kUNK, "Input tensor's dtype is unknown");
    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "Output tensor's dtype is unknown");

    CXM_EXIT_IF(x1.device() == DeviceType::kUNK || x2.device() == DeviceType::kUNK, "Input tensor's device is unknown");
    CXM_EXIT_IF(x3.device() == DeviceType::kUNK, "Output tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32 || x2.dtype() == DType::kI32, "Input tensor's dtype is int32 but int32 can't use in math");
    CXM_EXIT_IF(x3.dtype() == DType::kI32, "Output tensor's dtype is int32 but int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::mul(x1, x2, x3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::mul(x1, x2, x3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Matrix::div(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x2.empty(), "Input tensor's attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() != x3.dtype() || x2.dtype() != x3.dtype(), "Input and output tensor's dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device() || x2.device() != x3.device(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK || x2.dtype() == DType::kUNK, "Input tensor's dtype is unknown");
    CXM_EXIT_IF(x3.dtype() == DType::kUNK, "Output tensor's dtype is unknown");

    CXM_EXIT_IF(x1.device() == DeviceType::kUNK || x2.device() == DeviceType::kUNK, "Input tensor's device is unknown");
    CXM_EXIT_IF(x3.device() == DeviceType::kUNK, "Output tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32 || x2.dtype() == DType::kI32, "Input tensor's dtype is int32 but int32 can't use in math");
    CXM_EXIT_IF(x3.dtype() == DType::kI32, "Output tensor's dtype is int32 but int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::div(x1, x2, x3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::div(x1, x2, x3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Matrix::add(TensorAttribute &x1, const TensorAttribute &x2) noexcept {
    CXM_EXIT_IF(x1.empty(), "Tensor's attribute is empty");
    CXM_EXIT_IF(x2.empty(), "Input tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() != x2.dtype(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK || x2.dtype() == DType::kUNK, "Input and output tensor's dtype is unknown");

    CXM_EXIT_IF(x1.device() != x2.device(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.device() == DeviceType::kUNK || x2.device() == DeviceType::kUNK, "Input tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32 || x2.dtype() == DType::kI32, "Input and output tensor's dtype is int32 but int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::add(x1, x2);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::add(x1, x2);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Matrix::sub(TensorAttribute &x1, const TensorAttribute &x2) noexcept {
    CXM_EXIT_IF(x1.empty(), "Tensor's attribute is empty");
    CXM_EXIT_IF(x2.empty(), "Input tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() != x2.dtype(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK || x2.dtype() == DType::kUNK, "Input and output tensor's dtype is unknown");

    CXM_EXIT_IF(x1.device() != x2.device(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.device() == DeviceType::kUNK || x2.device() == DeviceType::kUNK, "Input tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32 || x2.dtype() == DType::kI32, "Input and output tensor's dtype is int32 but int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::sub(x1, x2);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::sub(x1, x2);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Matrix::mul(TensorAttribute &x1, const TensorAttribute &x2) noexcept {
    CXM_EXIT_IF(x1.empty(), "Tensor's attribute is empty");
    CXM_EXIT_IF(x2.empty(), "Input tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() != x2.dtype(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK || x2.dtype() == DType::kUNK, "Input and output tensor's dtype is unknown");

    CXM_EXIT_IF(x1.device() != x2.device(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.device() == DeviceType::kUNK || x2.device() == DeviceType::kUNK, "Input tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32 || x2.dtype() == DType::kI32, "Input and output tensor's dtype is int32 but int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::mul(x1, x2);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::mul(x1, x2);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}

void Matrix::div(TensorAttribute &x1, const TensorAttribute &x2) noexcept {
    CXM_EXIT_IF(x1.empty(), "Tensor's attribute is empty");
    CXM_EXIT_IF(x2.empty(), "Input tensor's attribute is empty");

    CXM_EXIT_IF(x1.dtype() != x2.dtype(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK || x2.dtype() == DType::kUNK, "Input and output tensor's dtype is unknown");

    CXM_EXIT_IF(x1.device() != x2.device(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.device() == DeviceType::kUNK || x2.device() == DeviceType::kUNK, "Input tensor's device is unknown");

    CXM_EXIT_IF(x1.dtype() == DType::kI32 || x2.dtype() == DType::kI32, "Input and output tensor's dtype is int32 but int32 can't use in math");

    switch (x1.device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::div(x1, x2);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::div(x1, x2);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }
}