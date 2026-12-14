//
// Created by muham on 14.12.2026.
//

#include "CortexMind/framework/Tensor/tensor.hpp"
#include <CortexMind/framework/Types/visit.hpp>
#include <tlx/concepts.hpp>
#include <tlx/utility.hpp>

using namespace cortex::_fw;
using namespace cortex;

namespace cortex {
    std::ostream &operator<<(std::ostream &os, const Tensor& t) {
        visit_dtype(t.dtype(), [&]<tlx::tmtype_like T>{
            
        });
        return os;
    }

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
} //namespace cortex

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