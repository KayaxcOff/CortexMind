//
// Created by muham on 6.12.2026.
//

#include "CortexMind/framework/Engine/Math/scalar.hpp"
#include <CortexMind/framework/Engine/AVX2/scalar.hpp>
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Engine/CUDA/scalar.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <CortexMind/framework/Tools/Errors/fn.hpp>

using namespace cortex::_fw;

void Scalar::add(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor is empty");

    CXM_EXIT_IF(x1.size() != x3.size(), "Input and output tensor's sizes mismatch");
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input and output tensor's dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.getShape() != x3.getShape(), "Input and output tensor's shapes mismatch");

    const auto dev = x1.device();

    if (dev == DeviceType::kHOST) {
        avx2::ScalarOp::add(x1, value, x3);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::add(x1, value, x3);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void Scalar::sub(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor is empty");

    CXM_EXIT_IF(x1.size() != x3.size(), "Input and output tensor's sizes mismatch");
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input and output tensor's dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.getShape() != x3.getShape(), "Input and output tensor's shapes mismatch");

    const auto dev = x1.device();

    if (dev == DeviceType::kHOST) {
        avx2::ScalarOp::sub(x1, value, x3);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::sub(x1, value, x3);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void Scalar::mul(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor is empty");

    CXM_EXIT_IF(x1.size() != x3.size(), "Input and output tensor's sizes mismatch");
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input and output tensor's dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.getShape() != x3.getShape(), "Input and output tensor's shapes mismatch");

    const auto dev = x1.device();

    if (dev == DeviceType::kHOST) {
        avx2::ScalarOp::mul(x1, value, x3);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::mul(x1, value, x3);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void Scalar::div(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor is empty");

    CXM_EXIT_IF(x1.size() != x3.size(), "Input and output tensor's sizes mismatch");
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input and output tensor's dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Input and output tensor's dtypes mismatch");

    CXM_EXIT_IF(x1.getShape() != x3.getShape(), "Input and output tensor's shapes mismatch");

    const auto dev = x1.device();

    if (dev == DeviceType::kHOST) {
        avx2::ScalarOp::div(x1, value, x3);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::div(x1, value, x3);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void Scalar::add(TensorAttribute &x1, const float value) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor is empty");

    const auto dev = x1.device();

    if (dev == DeviceType::kHOST) {
        avx2::ScalarOp::add(x1, value);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::add(x1, value);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void Scalar::sub(TensorAttribute &x1, const float value) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor is empty");

    const auto dev = x1.device();

    if (dev == DeviceType::kHOST) {
        avx2::ScalarOp::sub(x1, value);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::sub(x1, value);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void Scalar::mul(TensorAttribute &x1, const float value) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor is empty");

    const auto dev = x1.device();

    if (dev == DeviceType::kHOST) {
        avx2::ScalarOp::mul(x1, value);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::mul(x1, value);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void Scalar::div(TensorAttribute &x1, const float value) noexcept {
    CXM_EXIT_IF(x1.empty(), "Input tensor is empty");

    const auto dev = x1.device();

    if (dev == DeviceType::kHOST) {
        avx2::ScalarOp::div(x1, value);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::div(x1, value);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}