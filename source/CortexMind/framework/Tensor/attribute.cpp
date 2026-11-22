//
// Created by muham on 21.11.2026.
//

#include "CortexMind/framework/Tensor/attribute.hpp"
#include <tlx/utility.hpp>

using namespace cortex::_fw;

TensorAttribute::TensorAttribute(std::byte *data, TensorShape shape, const DType dtype, const DeviceType device) : m_shape(tlx::move(shape)) {
    this->m_data = data;
    this->m_dtype = dtype;
    this->m_device = device;
}

TensorAttribute::~TensorAttribute() = default;

std::size_t TensorAttribute::size() const noexcept {
    if (this->m_shape.getShape().empty()) {
        return 0;
    }
    std::size_t output = 1;
    for (const auto& item : this->m_shape.getShape()) {
        output *= item;
    }
    return output;
}

std::size_t TensorAttribute::ndim() const noexcept {
    return this->m_shape.getShape().size();
}

bool TensorAttribute::empty() const noexcept {
    return size() == 0;
}

DType TensorAttribute::dtype() const noexcept {
    return this->m_dtype;
}

DeviceType TensorAttribute::device() const noexcept {
    return this->m_device;
}

const tlx::vec<std::int64_t, 5> &TensorAttribute::getShape() const noexcept {
    return this->m_shape.getShape();
}

const tlx::vec<std::int64_t, 5> &TensorAttribute::getStride() const noexcept {
    return this->m_shape.getStride();
}