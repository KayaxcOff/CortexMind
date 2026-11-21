//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_DEVICE_HPP
#define CORTEXMIND_FRAMEWORK_MEMORY_DEVICE_HPP

#include <CortexMind/framework/Memory/device_type.hpp>
#include <string>

namespace cortex::_fw {
    /**
     * @brief Represents the device associated with a tensor.
     */
    class TensorDevice {
    public:
        TensorDevice();
        explicit TensorDevice(DeviceType device);
        TensorDevice(const TensorDevice&);
        TensorDevice(TensorDevice&&) noexcept;
        ~TensorDevice();

        /**
         * @brief Returns the device type.
         *
         * @return The current device type.
         */
        [[nodiscard]]
        DeviceType type() const noexcept;
        /**
         * @brief Returns the device type as a string.
         *
         * @return String representation of the device type.
         */
        [[nodiscard]]
        std::string ToString() const;

        TensorDevice& operator=(const TensorDevice&);
        TensorDevice& operator=(TensorDevice&&) noexcept;
    private:
        DeviceType m_value;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_MEMORY_DEVICE_HPP