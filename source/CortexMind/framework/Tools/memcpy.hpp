//
// Created by muham on 2.01.2027.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_MEMCPY_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_MEMCPY_HPP

#include <CortexMind/framework/Memory/device_type.hpp>
#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw {
    void memcpy(const TensorAttribute& x1, TensorAttribute& x3, std::size_t size, DeviceType device) noexcept;
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TOOLS_MEMCPY_HPP