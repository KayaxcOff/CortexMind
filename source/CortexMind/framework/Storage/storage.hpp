//
// Created by muham on 2.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_STORAGE_STORAGE_HPP
#define CORTEXMIND_FRAMEWORK_STORAGE_STORAGE_HPP

#include <CortexMind/framework/Memory/device.hpp>
#include <cstddef>

namespace cortex::_fw {
    /**
     * @brief Manages the ownership and lifetime of tensor memory.
     *
     * TensorStorage owns a memory allocation on either the host or a
     * supported device. It provides access to the allocated memory,
     * tracks its size and device, and supports cloning and move semantics.
     *
     * Copy operations are disabled to prevent accidental duplication
     * of ownership. Use clone() to create an independent storage allocation.
     */
    class TensorStorage {
    public:
        /**
         * @brief Constructs an empty storage object.
         */
        TensorStorage();
        /**
         * @brief Allocates storage on the specified device.
         *
         * @param size Number of bytes to allocate.
         * @param dev Target device for the allocation.
         */
        TensorStorage(std::size_t size, DeviceType dev);
        /**
         * @brief Allocates storage and copies data from an existing allocation.
         *
         * The source data is copied to the newly allocated storage
         * using the appropriate memory transfer operation.
         *
         * @param _data Pointer to the source data.
         * @param size Number of bytes to allocate and copy.
         * @param dev Device associated with the source and destination storage.
         */
        TensorStorage(const std::byte* _data, std::size_t size, DeviceType dev);
        TensorStorage(const TensorStorage&) = delete;
        TensorStorage(TensorStorage&& other) noexcept;
        ~TensorStorage();

        /**
         * @brief Returns a mutable pointer to the allocated memory.
         *
         * @return Pointer to the storage data.
         */
        [[nodiscard]]
        std::byte* data() noexcept;
        /**
         * @brief Returns a read-only pointer to the allocated memory.
         *
         * @return Constant pointer to the storage data.
         */
        [[nodiscard]]
        const std::byte* data() const noexcept;

        /**
         * @brief Returns the storage size in bytes.
         *
         * @return Number of allocated bytes.
         */
        [[nodiscard]]
        std::size_t size() const noexcept;

        /**
         * @brief Checks whether the storage has zero size.
         *
         * @return True if the storage size is zero, false otherwise.
         */
        [[nodiscard]]
        bool isEmpty() const noexcept;
        /**
         * @brief Checks whether the storage has a valid data pointer.
         *
         * @return True if the data pointer is not null, false otherwise.
         */
        [[nodiscard]]
        bool isValid() const noexcept;

        /**
         * @brief Returns the device associated with the storage.
         *
         * @return Device type of the storage.
         */
        [[nodiscard]]
        DeviceType device() const noexcept;

        /**
         * @brief Creates an independent copy of the storage.
         *
         * Allocates a new storage region on the same device and copies
         * the contents of the current allocation into it.
         *
         * @return A new storage object containing a copy of the data.
         */
        [[nodiscard]]
        TensorStorage clone() const noexcept;

        TensorStorage& operator=(const TensorStorage&) = delete;
        TensorStorage& operator=(TensorStorage&& other) noexcept;
    private:
        std::byte* m_data;
        std::size_t m_size;
        TensorDevice m_device;

        /**
         * @brief Transfers ownership of resources from another storage object.
         *
         * @param other Source storage object.
         */
        void move(TensorStorage&& other) noexcept;
        /**
         * @brief Releases the owned allocation and resets the storage state.
         */
        void release();
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_STORAGE_STORAGE_HPP