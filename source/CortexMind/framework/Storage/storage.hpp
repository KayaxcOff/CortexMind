//
// Created by muham on 2.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_STORAGE_STORAGE_HPP
#define CORTEXMIND_FRAMEWORK_STORAGE_STORAGE_HPP

#include <CortexMind/framework/Memory/device.hpp>
#include <cstddef>

namespace cortex::_fw {
    class TensorStorage {
    public:
        TensorStorage();
        TensorStorage(std::size_t size, DeviceType dev);
        TensorStorage(const std::byte* _data, std::size_t size, DeviceType dev);
        TensorStorage(const TensorStorage&) = delete;
        TensorStorage(TensorStorage&& other) noexcept;
        ~TensorStorage();

        [[nodiscard]]
        std::byte* data() noexcept;
        [[nodiscard]]
        const std::byte* data() const noexcept;

        [[nodiscard]]
        std::size_t size() const noexcept;

        [[nodiscard]]
        bool isEmpty() const noexcept;
        [[nodiscard]]
        bool isValid() const noexcept;

        [[nodiscard]]
        DeviceType device() const noexcept;

        [[nodiscard]]
        TensorStorage clone() const noexcept;

        TensorStorage& operator=(const TensorStorage&) = delete;
        TensorStorage& operator=(TensorStorage&& other) noexcept;
    private:
        std::byte* m_data;
        std::size_t m_size;
        TensorDevice m_device;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_STORAGE_STORAGE_HPP