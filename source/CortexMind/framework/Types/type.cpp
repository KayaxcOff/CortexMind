//
// Created by muham on 13.11.2026.
//

#include "CortexMind/framework/Types/type.hpp"
#include <CortexMind/framework/Types/as_string.hpp>

using namespace cortex::_fw;

TensorType::TensorType() {
    this->m_type = DType::UNK;
}

TensorType::TensorType(const DType type) {
    this->m_type = type;
}

TensorType::TensorType(const TensorType &) = default;

TensorType::TensorType(TensorType &&) noexcept = default;

TensorType::~TensorType() = default;

DType TensorType::dtype() const noexcept {
    return this->m_type;
}

std::string TensorType::ToString() const noexcept {
    return static_cast<std::string>(as_string(this->m_type));
}