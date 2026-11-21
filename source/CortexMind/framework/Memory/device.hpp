//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_DEVICE_HPP
#define CORTEXMIND_FRAMEWORK_MEMORY_DEVICE_HPP

#include <CortexMind/framework/Memory/device_type.hpp>
#include <string>

namespace cortex::_fw {
    class TensorDevice {
    public:
        TensorDevice();
        explicit TensorDevice(DeviceType device);
        TensorDevice(const TensorDevice&);
        TensorDevice(TensorDevice&&) noexcept;
        ~TensorDevice();

        [[nodiscard]]
        DeviceType type() const noexcept;
        [[nodiscard]]
        std::string ToString() const;

        TensorDevice& operator=(const TensorDevice&);
        TensorDevice& operator=(TensorDevice&&) noexcept;
    private:
        DeviceType m_value;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_MEMORY_DEVICE_HPP