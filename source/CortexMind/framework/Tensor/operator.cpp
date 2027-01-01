//
// Created by muham on 14.12.2026.
//

#include "CortexMind/framework/Tensor/tensor.hpp"
#include <CortexMind/framework/Engine/Dispatch/scalar.hpp>
#include <CortexMind/framework/Types/visit.hpp>
#include <tlx/concepts.hpp>
#include <tlx/utility.hpp>

using namespace cortex::_fw;
using namespace cortex;

namespace {
    template<typename T>
    void TensorRecursive(std::ostream& os, const T* data, const tlx::vec<std::int64_t, MAX_DIMS>& shape, const tlx::vec<std::int64_t, MAX_DIMS>& stride, const std::size_t ndim, const std::size_t dim, const std::int64_t offset) {
        os << "[";

        for (std::size_t i = 0; i < shape[dim]; ++i) {
            if (i > 0) {
                os << ",";
            }

            if (dim == 0 && i > 0) {
                os << "\n ";
            }

            const auto currOffset = offset + i * stride[dim];

            if (dim + 1 == ndim) {
                os << data[currOffset];
            } else {
                TensorRecursive(os, data, shape, stride, ndim, dim + 1, currOffset);
            }
        }

        os << "]";
    }
} //unnamed namespace

namespace cortex {
    std::ostream &operator<<(std::ostream &os, const Tensor& t) {
        const auto attr = t.attr();
        visit_dtype(t.dtype(), [&]<tlx::ttype_like T> {
            if (t.rank() == 0) {
                os << attr.as<T>()[0];
                return;
            }

            TensorRecursive(
                os,
                attr.as<T>(),
                attr.getShape(),
                attr.getStride(),
                t.rank(),
                0,
                0
            );
        });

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

Tensor Tensor::operator+(const float value) const {
    Tensor output(shape(), dtype(), device(), isRequired());

    const auto attr1 = attr();
    auto attr3 = output.attr();

    TensorScalar::Add(attr1, value, attr3);

    return output;
}

Tensor Tensor::operator-(const float value) const {
    Tensor output(shape(), dtype(), device(), isRequired());

    const auto attr1 = attr();
    auto attr3 = output.attr();

    TensorScalar::Sub(attr1, value, attr3);

    return output;
}

Tensor Tensor::operator*(const float value) const {
    Tensor output(shape(), dtype(), device(), isRequired());

    const auto attr1 = attr();
    auto attr3 = output.attr();

    TensorScalar::Mul(attr1, value, attr3);

    return output;
}

Tensor Tensor::operator/(const float value) const {
    Tensor output(shape(), dtype(), device(), isRequired());

    const auto attr1 = attr();
    auto attr3 = output.attr();

    TensorScalar::Div(attr1, value, attr3);

    return output;
}

Tensor &Tensor::operator+=(const float value) noexcept {
    auto attr1 = attr();

    TensorScalar::Add(attr1, value);

    return *this;
}

Tensor &Tensor::operator-=(const float value) noexcept {
    auto attr1 = attr();

    TensorScalar::Sub(attr1, value);

    return *this;
}

Tensor &Tensor::operator*=(const float value) noexcept {
    auto attr1 = attr();

    TensorScalar::Mul(attr1, value);

    return *this;
}

Tensor &Tensor::operator/=(const float value) noexcept {
    auto attr1 = attr();

    TensorScalar::Div(attr1, value);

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