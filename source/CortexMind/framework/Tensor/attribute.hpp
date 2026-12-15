//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TENSOR_ATTRIBUTE_HPP
#define CORTEXMIND_FRAMEWORK_TENSOR_ATTRIBUTE_HPP

#include <CortexMind/framework/Memory/device_type.hpp>
#include <CortexMind/framework/Shape/shape.hpp>
#include <CortexMind/framework/Tools/Errors/fn.hpp>
#include <CortexMind/framework/Types/string.hpp>
#include <CortexMind/framework/Types/dtype.hpp>
#include <CortexMind/framework/Types/traits.hpp>
#include <tlx/concepts.hpp>

namespace cortex::_fw {
    /**
     * @brief Stores tensor metadata and provides access to its underlying data.
     *
     * Represents a tensor view by maintaining its data pointer, shape,
     * strides, storage offset, data type, and device information.
     */
    class TensorAttribute {
    public:
        TensorAttribute(std::byte* data, TensorShape shape, DType dtype, DeviceType device);
        ~TensorAttribute();

        /**
         * @brief Returns a typed pointer to the tensor data.
         *
         * Checks whether the requested type matches the tensor data type
         * before returning the pointer adjusted by the storage offset.
         *
         * @tparam T Requested element type.
         * @return Pointer to the tensor data.
         */
        template<tlx::ttype_like T>
        [[nodiscard]]
        T* as() noexcept {
            if (ttype_of<T> != dtype()) [[unlikely]] {
                CXM_EXIT("Tensor's type is " + asString(dtype()) + " but requested type is " + asString(ttype_of<T>));
            }
            return reinterpret_cast<T*>(this->m_data) + this->m_shape.getOffset();
        }
        /**
         * @brief Returns a const typed pointer to the tensor data.
         *
         * Checks whether the requested type matches the tensor data type
         * before returning the pointer adjusted by the storage offset.
         *
         * @tparam T Requested element type.
         * @return Const pointer to the tensor data.
         */
        template<tlx::ttype_like T>
        [[nodiscard]]
        const T* as() const noexcept {
            if (ttype_of<T> != dtype()) [[unlikely]] {
                CXM_EXIT("Tensor's type is " + asString(dtype()) + " but requested type is " + asString(ttype_of<T>));
            }
            return reinterpret_cast<const T*>(this->m_data) + this->m_shape.getOffset();
        }

        /**
         * @brief Returns the total number of elements in the tensor.
         *
         * @return Number of elements across all dimensions.
         */
        [[nodiscard]]
        std::size_t size() const noexcept;
        /**
         * @brief Returns the number of dimensions in the tensor.
         *
         * @return Tensor dimensionality.
         */
        [[nodiscard]]
        std::size_t ndim() const noexcept;

        /**
         * @brief Checks whether the tensor contains no elements.
         *
         * @return True if the tensor has zero elements, otherwise false.
         */
        [[nodiscard]]
        bool empty() const noexcept;

        /**
         * @brief Returns the tensor data type.
         *
         * @return Tensor data type.
         */
        [[nodiscard]]
        DType dtype() const noexcept;
        /**
         * @brief Returns the device associated with the tensor.
         *
         * @return Tensor device type.
         */
        [[nodiscard]]
        DeviceType device() const noexcept;

        /**
         * @brief Returns the tensor dimensions.
         *
         * @return Reference to the shape vector.
         */
        [[nodiscard]]
        const tlx::vec<std::int64_t, 5>& getShape() const noexcept;
        /**
         * @brief Returns the tensor strides.
         *
         * @return Reference to the stride vector.
         */
        [[nodiscard]]
        const tlx::vec<std::int64_t, 5>& getStride() const noexcept;
    private:
        std::byte* m_data;
        TensorShape m_shape;
        DType m_dtype;
        DeviceType m_device;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TENSOR_ATTRIBUTE_HPP