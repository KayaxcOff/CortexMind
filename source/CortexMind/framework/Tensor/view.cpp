//
// Created by muham on 14.11.2026.
//

#include "CortexMind/framework/Tensor/view.hpp"
#include <tlx/utility.hpp>

using namespace cortex::_fw;

TensorView::TensorView(std::byte *data, const std::size_t size, tlx::vec<std::int64_t, 4> shape, tlx::vec<std::int64_t, 4> stride, const DType dtype) : m_shape(tlx::move(shape)), m_stride(tlx::move(stride)) {
    this->m_data = data;
    this->m_size = size;
    this->m_dtype = dtype;
}

TensorView::~TensorView() = default;

std::byte *TensorView::data() noexcept {
    return this->m_data;
}

const std::byte *TensorView::data() const noexcept {
    return this->m_data;
}

bool TensorView::empty() const noexcept {
    return this->m_size == 0;
}

std::size_t TensorView::size() const noexcept {
    return this->m_size;
}

DType TensorView::dtype() const noexcept {
    return this->m_dtype;
}

std::vector<std::int64_t> TensorView::getShape() const noexcept {
    return {this->m_shape.begin(), this->m_shape.end()};
}

std::vector<std::int64_t> TensorView::getStride() const noexcept {
    return {this->m_stride.begin(), this->m_stride.end()};
}