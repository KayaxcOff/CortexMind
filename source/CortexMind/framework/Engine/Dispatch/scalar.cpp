//
// Created by muham on 13.12.2026.
//

#include "CortexMind/framework/Engine/Dispatch/scalar.hpp"
#include <CortexMind/framework/Engine/AVX2/scalar.hpp>
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Engine/CUDA/scalar.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <CortexMind/framework/Tools/Errors/fn.hpp>

using namespace cortex::_fw;

void ScalarDispatch::add(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.device() != DeviceType::kUNK, "Device can't be unknown");
    CXM_EXIT_IF(x3.device() != DeviceType::kUNK, "Device can't be unknown");

    CXM_EXIT_IF(x1.empty(), "Input tensor attributes are empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor attributes are empty");

    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input and output tensors dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Input and output tensors devices mismatch");

    CXM_EXIT_IF(x1.getShape() != x3.getShape(), "Input tensor shapes mismatch");

    const auto dev = x1.device();

    switch (dev) {
        case DeviceType::kHOST:
            avx2::ScalarOp::add(x1, value, x3);
            break;
        case DeviceType::kCUDA:
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::add(x1, value, x3);
                break;
            #endif //#if CXM_IS_CUDA_AVAILABLE
        default:
            break;
    }
}

void ScalarDispatch::sub(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.device() != DeviceType::kUNK, "Device can't be unknown");
    CXM_EXIT_IF(x3.device() != DeviceType::kUNK, "Device can't be unknown");

    CXM_EXIT_IF(x1.empty(), "Input tensor attributes are empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor attributes are empty");

    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input and output tensors dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Input and output tensors devices mismatch");

    CXM_EXIT_IF(x1.getShape() != x3.getShape(), "Input tensor shapes mismatch");

    const auto dev = x1.device();

    switch (dev) {
        case DeviceType::kHOST:
            avx2::ScalarOp::sub(x1, value, x3);
            break;
        case DeviceType::kCUDA:
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::sub(x1, value, x3);
                break;
            #endif //#if CXM_IS_CUDA_AVAILABLE
        default:
            break;
    }
}

void ScalarDispatch::mul(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.device() != DeviceType::kUNK, "Device can't be unknown");
    CXM_EXIT_IF(x3.device() != DeviceType::kUNK, "Device can't be unknown");

    CXM_EXIT_IF(x1.empty(), "Input tensor attributes are empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor attributes are empty");

    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input and output tensors dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Input and output tensors devices mismatch");

    CXM_EXIT_IF(x1.getShape() != x3.getShape(), "Input tensor shapes mismatch");

    const auto dev = x1.device();

    switch (dev) {
        case DeviceType::kHOST:
            avx2::ScalarOp::mul(x1, value, x3);
            break;
        case DeviceType::kCUDA:
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::div(x1, value, x3);
                break;
            #endif //#if CXM_IS_CUDA_AVAILABLE
        default:
            break;
    }
}

void ScalarDispatch::div(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    CXM_EXIT_IF(x1.device() != DeviceType::kUNK, "Device can't be unknown");
    CXM_EXIT_IF(x3.device() != DeviceType::kUNK, "Device can't be unknown");

    CXM_EXIT_IF(x1.empty(), "Input tensor attributes are empty");
    CXM_EXIT_IF(x3.empty(), "Output tensor attributes are empty");

    CXM_EXIT_IF(x1.dtype() != x3.dtype(), "Input and output tensors dtypes mismatch");
    CXM_EXIT_IF(x1.device() != x3.device(), "Input and output tensors devices mismatch");

    CXM_EXIT_IF(x1.getShape() != x3.getShape(), "Input tensor shapes mismatch");

    const auto dev = x1.device();

    switch (dev) {
        case DeviceType::kHOST:
            avx2::ScalarOp::div(x1, value, x3);
            break;
        case DeviceType::kCUDA:
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::div(x1, value, x3);
                break;
            #endif //#if CXM_IS_CUDA_AVAILABLE
        default:
            break;
    }
}

void ScalarDispatch::add(TensorAttribute &x1, const float value) noexcept {
    CXM_EXIT_IF(x1.device() != DeviceType::kUNK, "Device can't be unknown");
    CXM_EXIT_IF(x1.empty(), "Input tensor attributes are empty");

    const auto dev = x1.device();

    switch (dev) {
        case DeviceType::kHOST:
            avx2::ScalarOp::add(x1, value);
            break;
        case DeviceType::kCUDA:
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::add(x1, value);
                break;
            #endif //#if CXM_IS_CUDA_AVAILABLE
        default:
            break;
    }
}

void ScalarDispatch::sub(TensorAttribute &x1, const float value) noexcept {
    CXM_EXIT_IF(x1.device() != DeviceType::kUNK, "Device can't be unknown");
    CXM_EXIT_IF(x1.empty(), "Input tensor attributes are empty");

    const auto dev = x1.device();

    switch (dev) {
        case DeviceType::kHOST:
            avx2::ScalarOp::sub(x1, value);
            break;
        case DeviceType::kCUDA:
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::sub(x1, value);
                break;
            #endif //#if CXM_IS_CUDA_AVAILABLE
        default:
            break;
    }
}

void ScalarDispatch::mul(TensorAttribute &x1, const float value) noexcept {
    CXM_EXIT_IF(x1.device() != DeviceType::kUNK, "Device can't be unknown");
    CXM_EXIT_IF(x1.empty(), "Input tensor attributes are empty");

    const auto dev = x1.device();

    switch (dev) {
        case DeviceType::kHOST:
            avx2::ScalarOp::mul(x1, value);
            break;
        case DeviceType::kCUDA:
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::mul(x1, value);
                break;
            #endif //#if CXM_IS_CUDA_AVAILABLE
        default:
            break;
    }
}

void ScalarDispatch::div(TensorAttribute &x1, const float value) noexcept {
    CXM_EXIT_IF(x1.device() != DeviceType::kUNK, "Device can't be unknown");
    CXM_EXIT_IF(x1.empty(), "Input tensor attributes are empty");

    const auto dev = x1.device();

    switch (dev) {
        case DeviceType::kHOST:
            avx2::ScalarOp::div(x1, value);
            break;
        case DeviceType::kCUDA:
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::div(x1, value);
                break;
            #endif //#if CXM_IS_CUDA_AVAILABLE
        default:
            break;
    }
}