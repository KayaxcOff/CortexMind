//
// Created by muham on 13.11.2026.
//

#include "CortexMind/framework/Types/type.hpp"
#include <CortexMind/framework/Types/as_string.hpp>

using namespace cortex::_fw;

TensorType::TensorType() {
    this->m_value = DType::kUNK;
}

TensorType::TensorType(const DType type) {
    this->m_value = type;
}

TensorType::TensorType(const TensorType &) = default;

TensorType::TensorType(TensorType &&) noexcept = default;

TensorType::~TensorType() = default;

DType TensorType::type() const noexcept {
    return this->m_value;
}

std::string TensorType::ToString() const {
    const auto output = as_string(this->m_value);
    return output.str();
}