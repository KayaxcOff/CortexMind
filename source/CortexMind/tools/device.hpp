//
// Created by muham on 6.12.2026.
//

#ifndef CORTEXMIND_TOOLS_DEVICE_HPP
#define CORTEXMIND_TOOLS_DEVICE_HPP

#include <CortexMind/framework/Memory/device_type.hpp>

namespace cortex {
    constexpr auto host = _fw::DeviceType::kHOST;
    constexpr auto cuda = _fw::DeviceType::kCUDA;
} //namespace cortex

#endif //CORTEXMIND_TOOLS_DEVICE_HPP