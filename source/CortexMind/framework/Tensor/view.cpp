//
// Created by muham on 14.11.2026.
//

#include "CortexMind/framework/Tensor/view.hpp"
#include <tlx/utility.hpp>

using namespace cortex::_fw;

TensorView::TensorView(std::byte *data, tlx::vec<std::int64_t, 5> shape, tlx::vec<std::int64_t, 5> stride, const DType dtype) : m_shape(tlx::move(shape)), m_stride(tlx::move(stride)) {
    this->m_data = data;
    this->m_dtype = dtype;
}

TensorView::~TensorView() = default;

std::byte *TensorView::data() noexcept {
    return this->m_data;
}

const std::byte *TensorView::data() const noexcept {
    return this->m_data;
}

std::size_t TensorView::size() const noexcept {
    std::size_t output = 1;
    for (const auto& item : this->m_shape) {
        output *= item;
    }
    return output;
}

bool TensorView::empty() const noexcept {
    return size() == 0;
}

DType TensorView::dtype() const noexcept {
    return this->m_dtype;
}

tlx::vec<std::int64_t, 5> &TensorView::getShape() noexcept {
    return this->m_shape;
}

const tlx::vec<std::int64_t, 5> &TensorView::getShape() const noexcept {
    return this->m_shape;
}

tlx::vec<std::int64_t, 5> &TensorView::getStride() noexcept {
    return this->m_stride;
}

const tlx::vec<std::int64_t, 5> &TensorView::getStride() const noexcept {
    return this->m_stride;
}