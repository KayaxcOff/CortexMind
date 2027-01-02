//
// Created by muham on 14.12.2026.
//

#include "CortexMind/framework/Tensor/tensor.hpp"
#include <CortexMind/framework/Engine/AVX2/matrix.hpp>
#include <CortexMind/framework/Engine/AVX2/scalar.hpp>
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Engine/CUDA/matrix.cuh>
    #include <CortexMind/framework/Engine/CUDA/scalar.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <CortexMind/framework/Engine/Disp/matrix.hpp>
#include <CortexMind/framework/Tools/Except/helper.hpp>
#include <CortexMind/framework/Tools/recursive.hpp>
#include <tlx/utility.hpp>

using namespace cortex::_fw;
using namespace cortex;

namespace cortex {
    std::ostream &operator<<(std::ostream &os, const Tensor& t) {
        CXM_EXIT_IF(t.empty(), "Tensor is empty");

        const auto attr = t.attr();
        if (t.rank() == 0) {
            return os;
        }
        TensorRecursivePrint(os, attr, 0, 0);

        return os;
    }
    /*
    Tensor operator+(const float value, const Tensor& t) {
        return t + value;
    }
    Tensor operator-(const float value, const Tensor& t) {
        return value + t.neg();
    }
    Tensor operator*(const float value, const Tensor& t) {
        return t * value;
    }
    Tensor operator/(const float value, const Tensor& t) {
        return value * t.rcp();
    }
    */
} //namespace cortex

Tensor Tensor::operator+(const Tensor &other) const {
    CXM_EXIT_IF(other.empty(), "Tensor is empty");
    CXM_EXIT_IF(dtype() != other.dtype(), "Tensors dtype mismatch");
    CXM_EXIT_IF(device() != other.device(), "Tensors device mismatch");

    Tensor output(shape(), dtype(), device(), isRequired());

    const auto attr1 = attr();
    const auto attr2 = other.attr();
    auto attr3 = output.attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::add(attr1, attr2, attr3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::add(attr1, attr2, attr3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    if (output.isRequired()) {}

    return output;
}

Tensor Tensor::operator-(const Tensor &other) const {
    CXM_EXIT_IF(other.empty(), "Tensor is empty");
    CXM_EXIT_IF(dtype() != other.dtype(), "Tensors dtype mismatch");
    CXM_EXIT_IF(device() != other.device(), "Tensors device mismatch");

    Tensor output(shape(), dtype(), device(), isRequired());

    const auto attr1 = attr();
    const auto attr2 = other.attr();
    auto attr3 = output.attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::sub(attr1, attr2, attr3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::sub(attr1, attr2, attr3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    if (output.isRequired()) {}

    return output;
}

Tensor Tensor::operator*(const Tensor &other) const {
    CXM_EXIT_IF(other.empty(), "Tensor is empty");
    CXM_EXIT_IF(dtype() != other.dtype(), "Tensors dtype mismatch");
    CXM_EXIT_IF(device() != other.device(), "Tensors device mismatch");

    Tensor output(shape(), dtype(), device(), isRequired());

    const auto attr1 = attr();
    const auto attr2 = other.attr();
    auto attr3 = output.attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::mul(attr1, attr2, attr3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::mul(attr1, attr2, attr3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    if (output.isRequired()) {}

    return output;
}

Tensor Tensor::operator/(const Tensor &other) const {
    CXM_EXIT_IF(other.empty(), "Tensor is empty");
    CXM_EXIT_IF(dtype() != other.dtype(), "Tensors dtype mismatch");
    CXM_EXIT_IF(device() != other.device(), "Tensors device mismatch");

    Tensor output(shape(), dtype(), device(), isRequired());

    const auto attr1 = attr();
    const auto attr2 = other.attr();
    auto attr3 = output.attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::div(attr1, attr2, attr3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::div(attr1, attr2, attr3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    if (output.isRequired()) {}

    return output;
}

Tensor &Tensor::operator+=(const Tensor &other) noexcept {
    CXM_EXIT_IF(empty() || other.empty(), "Tensor is empty");
    CXM_EXIT_IF(dtype() != other.dtype(), "Tensors dtype mismatch");
    CXM_EXIT_IF(device() != other.device(), "Tensors device mismatch");

    auto attr1 = attr();
    const auto attr2 = other.attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::add(attr1, attr2);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::add(attr1, attr2);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    return *this;
}

Tensor &Tensor::operator-=(const Tensor &other) noexcept {
    CXM_EXIT_IF(empty() || other.empty(), "Tensor is empty");
    CXM_EXIT_IF(dtype() != other.dtype(), "Tensors dtype mismatch");
    CXM_EXIT_IF(device() != other.device(), "Tensors device mismatch");

    auto attr1 = attr();
    const auto attr2 = other.attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::sub(attr1, attr2);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::sub(attr1, attr2);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    return *this;
}

Tensor &Tensor::operator*=(const Tensor &other) noexcept {
    CXM_EXIT_IF(empty() || other.empty(), "Tensor is empty");
    CXM_EXIT_IF(dtype() != other.dtype(), "Tensors dtype mismatch");
    CXM_EXIT_IF(device() != other.device(), "Tensors device mismatch");

    auto attr1 = attr();
    const auto attr2 = other.attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::mul(attr1, attr2);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::mul(attr1, attr2);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    return *this;
}

Tensor &Tensor::operator/=(const Tensor &other) noexcept {
    CXM_EXIT_IF(empty() || other.empty(), "Tensor is empty");
    CXM_EXIT_IF(dtype() != other.dtype(), "Tensors dtype mismatch");
    CXM_EXIT_IF(device() != other.device(), "Tensors device mismatch");

    auto attr1 = attr();
    const auto attr2 = other.attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::matrix_t::div(attr1, attr2);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Matrix::div(attr1, attr2);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    return *this;
}

Tensor Tensor::operator+(const float value) const {
    Tensor output(shape(), dtype(), device(), isRequired());

    const auto attr1 = attr();
    auto attr3 = output.attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::add(attr1, value, attr3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::add(attr1, value, attr3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    return output;
}

Tensor Tensor::operator-(const float value) const {
    Tensor output(shape(), dtype(), device(), isRequired());

    const auto attr1 = attr();
    auto attr3 = output.attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::sub(attr1, value, attr3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::sub(attr1, value, attr3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    return output;
}

Tensor Tensor::operator*(const float value) const {
    Tensor output(shape(), dtype(), device(), isRequired());

    const auto attr1 = attr();
    auto attr3 = output.attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::mul(attr1, value, attr3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::mul(attr1, value, attr3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    return output;
}

Tensor Tensor::operator/(const float value) const {
    Tensor output(shape(), dtype(), device(), isRequired());

    const auto attr1 = attr();
    auto attr3 = output.attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::div(attr1, value, attr3);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::div(attr1, value, attr3);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    return output;
}

Tensor &Tensor::operator+=(const float value) noexcept {
    auto attr1 = attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::add(attr1, value);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::add(attr1, value);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    return *this;
}

Tensor &Tensor::operator-=(const float value) noexcept {
    auto attr1 = attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::sub(attr1, value);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::sub(attr1, value);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    return *this;
}

Tensor &Tensor::operator*=(const float value) noexcept {
    auto attr1 = attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::mul(attr1, value);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::mul(attr1, value);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    return *this;
}

Tensor &Tensor::operator/=(const float value) noexcept {
    auto attr1 = attr();

    switch (device()) {
        case DeviceType::kHOST: {
            avx2::ScalarOp::div(attr1, value);
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                nv::Scalar::div(attr1, value);
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        default:
            break;
    }

    return *this;
}

Tensor &Tensor::operator=(const Tensor &other) {
    if (this != &other) {
        this->storage_ = other.storage_;
        this->flow_ = other.flow_;
        this->m_shape = other.m_shape;
        this->m_type = other.m_type;
        this->m_require = other.m_require;

        if (isRequired()) {
            this->gradient_ = other.gradient_;
        }
    }
    return *this;
}

Tensor &Tensor::operator=(Tensor &&other) noexcept {
    if (this != &other) {
        this->storage_ = tlx::exchange(other.storage_, nullptr);
        this->flow_ = tlx::exchange(other.flow_, nullptr);
        this->m_shape = tlx::exchange(other.m_shape, TensorShape());
        this->m_type = tlx::exchange(other.m_type, TensorType());
        this->m_require = tlx::exchange(other.m_require, false);

        if (isRequired()) {
            this->gradient_ = tlx::exchange(other.gradient_, nullptr);
        }
    }
    return *this;
}