//
// Created by muham on 23.12.2026.
//

#include "CortexMind/framework/Engine/Dispatch/scalar.hpp"
#include <CortexMind/framework/Engine/AVX2/scalar.hpp>
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Engine/CUDA/scalar.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <CortexMind/framework/Tools/Except/helper.hpp>

using namespace cortex::_fw;

void TensorScalar::Add(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "DType mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Device mismatch");

    CXM_EXIT_IF(x1.empty(), "Input tensor attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor attribute is empty");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "DType is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Device is unknown");

    const auto device = x1.device();

    if (device == DeviceType::kHOST) {
        avx2::ScalarOp::add(x1, value, x3);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::add(x1, value, x3);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void TensorScalar::Sub(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "DType mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Device mismatch");

    CXM_EXIT_IF(x1.empty(), "Input tensor attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor attribute is empty");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "DType is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Device is unknown");

    const auto device = x1.device();

    if (device == DeviceType::kHOST) {
        avx2::ScalarOp::sub(x1, value, x3);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::sub(x1, value, x3);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void TensorScalar::Mul(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "DType mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Device mismatch");

    CXM_EXIT_IF(x1.empty(), "Input tensor attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor attribute is empty");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "DType is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Device is unknown");

    const auto device = x1.device();

    if (device == DeviceType::kHOST) {
        avx2::ScalarOp::mul(x1, value, x3);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::mul(x1, value, x3);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void TensorScalar::Div(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "DType mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Device mismatch");

    CXM_EXIT_IF(x1.empty(), "Input tensor attribute is empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor attribute is empty");

    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "DType is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Device is unknown");

    const auto device = x1.device();

    if (device == DeviceType::kHOST) {
        avx2::ScalarOp::div(x1, value, x3);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::div(x1, value, x3);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void TensorScalar::Add(TensorAttribute &x1, const float value) noexcept {
    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Tensor's type is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Device is unknown");

    CXM_EXIT_IF(x1.empty(), "Input tensor attribute is empty");

    const auto device = x1.device();

    if (device == DeviceType::kHOST) {
        avx2::ScalarOp::add(x1, value);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::add(x1, value);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void TensorScalar::Sub(TensorAttribute &x1, const float value) noexcept {
    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Tensor's type is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Device is unknown");

    CXM_EXIT_IF(x1.empty(), "Input tensor attribute is empty");

    const auto device = x1.device();

    if (device == DeviceType::kHOST) {
        avx2::ScalarOp::sub(x1, value);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::sub(x1, value);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void TensorScalar::Mul(TensorAttribute &x1, const float value) noexcept {
    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Tensor's type is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Device is unknown");

    CXM_EXIT_IF(x1.empty(), "Input tensor attribute is empty");

    const auto device = x1.device();

    if (device == DeviceType::kHOST) {
        avx2::ScalarOp::mul(x1, value);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::mul(x1, value);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}

void TensorScalar::Div(TensorAttribute &x1, const float value) noexcept {
    CXM_EXIT_IF(x1.dtype() == DType::kUNK, "Tensor's type is unknown");
    CXM_EXIT_IF(x1.device() == DeviceType::kUNK, "Device is unknown");

    CXM_EXIT_IF(x1.empty(), "Input tensor attribute is empty");

    const auto device = x1.device();

    if (device == DeviceType::kHOST) {
        avx2::ScalarOp::div(x1, value);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            nv::Scalar::div(x1, value);
        #endif //#if CXM_IS_CUDA_AVAILABLE
    }
}