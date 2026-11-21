//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_DEVICE_TYPE_HPP
#define CORTEXMIND_FRAMEWORK_MEMORY_DEVICE_TYPE_HPP

#include <cstdint>

namespace cortex::_fw {
    /**
     * @brief Specifies the device type used for tensor operations.
     */
    enum class DeviceType : std::uint8_t {
        kUNK,  ///< Unknown or unspecified device.
        kHOST, ///< Host CPU device.
        kCUDA  ///< NVIDIA CUDA device.
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_MEMORY_DEVICE_TYPE_HPP