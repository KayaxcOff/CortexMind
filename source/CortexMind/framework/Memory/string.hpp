//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_AS_STRING_HPP
#define CORTEXMIND_AS_STRING_HPP

#include <CortexMind/framework/Memory/device_type.hpp>
#include <string>

namespace cortex::_fw {
    /**
     * @brief Converts a device type into its string representation.
     *
     * @param item Device type to convert.
     * @return String representation of the device type.
     */
    [[nodiscard]]
    std::string asString(DeviceType item);
} //namespace cortex::_fw

#endif //CORTEXMIND_AS_STRING_HPP