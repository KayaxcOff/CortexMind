//
// Created by muham on 18.11.2026.
//

#include "CortexMind/framework/Shape/shape.hpp"
#include <CortexMind/framework/Tools/Except/helper.hpp>

using namespace cortex::_fw;

namespace {
    [[nodiscard]]
    tlx::vec<std::int64_t, MAX_DIMS> compute_stride(const tlx::vec<std::int64_t, MAX_DIMS>& shape) {
        const std::size_t ndim = shape.size();

        tlx::vec<std::int64_t, MAX_DIMS> output(ndim);

        if (ndim == 0) {
            return output;
        }

        output[ndim - 1] = 1;

        for (std::size_t i = ndim - 1; i > 0; --i) {
            output[i - 1] = output[i] * shape[i];
        }

        return output;
    }

    [[nodiscard]]
    std::size_t numel(const tlx::vec<std::int64_t, MAX_DIMS>& shape) noexcept {
        std::size_t output = 1;

        for (const auto& item : shape) {
            output *= item;
        }
        return output;
    }
} //unnamed namespace

TensorShape::TensorShape() {
    this->m_offset = 0;
}

TensorShape::TensorShape(tlx::vec<std::int64_t, 5> shape) : m_shape(tlx::move(shape)), m_stride(compute_stride(this->m_shape)) {
    this->m_offset = 0;
}

TensorShape::TensorShape(const std::span<const std::int64_t> shape) : m_shape(shape.data(), shape.size()), m_stride(compute_stride(this->m_shape)) {
    this->m_offset = 0;
}

TensorShape::TensorShape(const TensorShape &) = default;

TensorShape::TensorShape(TensorShape &&) noexcept = default;

TensorShape::~TensorShape() = default;

void TensorShape::Init() noexcept {
    this->m_stride = compute_stride(this->m_shape);
}

bool TensorShape::isContiguous() const noexcept {
    std::int64_t expected = 1;
    for (std::size_t i = this->m_shape.size(); i-- > 0;) {
        if (this->m_shape[i] != 1 && this->m_stride[i] != expected) {
            return false;
        }
        expected *= this->m_shape[i];
    }
    return true;
}

const tlx::vec<std::int64_t, 5> &TensorShape::getShape() const noexcept {
    return this->m_shape;
}

const tlx::vec<std::int64_t, 5> &TensorShape::getStride() const noexcept {
    return this->m_stride;
}

std::int64_t TensorShape::getOffset() const noexcept {
    return this->m_offset;
}

TensorShape TensorShape::transpose(const std::size_t a, const std::size_t b) const noexcept {
    TensorShape output = *this;
    const auto s = output.m_shape[a];  output.m_shape[a]  = output.m_shape[b];  output.m_shape[b]  = s;
    const auto d = output.m_stride[a]; output.m_stride[a] = output.m_stride[b]; output.m_stride[b] = d;
    return output;
}

TensorShape TensorShape::slice(const std::size_t dim, const std::int64_t start, const std::int64_t end) const noexcept {
    TensorShape output = *this;
    output.m_offset += start * this->m_stride[dim];
    output.m_shape[dim] = end - start;
    return output;
}

TensorShape TensorShape::reshape(tlx::vec<std::int64_t, 5> shape) const noexcept {
    CXM_EXIT_IF(numel(this->m_shape) != numel(shape), "Element count with new shape is different");

    TensorShape output;

    output.m_shape = tlx::move(shape);
    output.m_stride = compute_stride(output.m_shape);
    output.m_offset = this->m_offset;
    return output;
}