//
// Created by muham on 16.12.2026.
//

#include "CortexMind/framework/Tensor/item.hpp"
#include <CortexMind/framework/Tensor/tensor.hpp>
#include <CortexMind/framework/Types/visit.hpp>

using namespace cortex::_fw;
using namespace cortex;

TensorItem::TensorItem(const Tensor &tensor) : m_value(tensor.attr()) {}

float TensorItem::operator()() const noexcept {
    float output;
    visit_dtype(this->m_value.dtype(), [&]<tlx::tmtype_like T>{
        if (this->m_value.device() != DeviceType::kHOST) {
            output = static_cast<float>(this->m_value.as<T>()[0]);
        }
    });
    return output;
}