//
// Created by muham on 21.11.2026.
//

#include "CortexMind/framework/Memory/device.hpp"
#include <CortexMind/framework/Memory/as_string.hpp>

using namespace cortex::_fw;

TensorDevice::TensorDevice() {
    this->m_value = DeviceType::kUNK;
}

TensorDevice::TensorDevice(const DeviceType device) {
    this->m_value = device;
}

TensorDevice::TensorDevice(const TensorDevice &) = default;

TensorDevice::TensorDevice(TensorDevice &&) noexcept = default;

TensorDevice::~TensorDevice() = default;

DeviceType TensorDevice::type() const noexcept {
    return this->m_value;
}

std::string TensorDevice::ToString() const {
    const auto output = as_string(this->m_value);
    return output.str();
}