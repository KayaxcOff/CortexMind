//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TENSOR_ATTRIBUTE_HPP
#define CORTEXMIND_FRAMEWORK_TENSOR_ATTRIBUTE_HPP

#include <CortexMind/framework/Memory/device_type.hpp>
#include <CortexMind/framework/Shape/shape.hpp>
#include <CortexMind/framework/Tools/Errors/functions.hpp>
#include <CortexMind/framework/Types/dtype.hpp>
#include <CortexMind/framework/Types/traits.hpp>
#include <tlx/concepts.hpp>

namespace cortex::_fw {
    class TensorAttribute {
    public:
        TensorAttribute(std::byte* data, TensorShape  shape, DType dtype, DeviceType device);
        ~TensorAttribute();

        template<tlx::tmtype_like T>
        [[nodiscard]]
        T* as() noexcept {
            errors::exitIf(ttype_of<T> != this->m_dtype, errors::DTYPE_MISMATCH);
            return reinterpret_cast<T*>(this->m_data) + this->m_shape.getOffset();
        }
        template<tlx::tmtype_like T>
        [[nodiscard]]
        const T* as() const noexcept {
            errors::exitIf(ttype_of<T> != this->m_dtype, errors::DTYPE_MISMATCH);
            return reinterpret_cast<const T*>(this->m_data) + this->m_shape.getOffset();
        }

        [[nodiscard]]
        std::size_t size() const noexcept;
        [[nodiscard]]
        std::size_t ndim() const noexcept;

        [[nodiscard]]
        bool empty() const noexcept;

        [[nodiscard]]
        DType dtype() const noexcept;
        [[nodiscard]]
        DeviceType device() const noexcept;

        [[nodiscard]]
        const tlx::vec<std::int64_t, 5>& getShape() const noexcept;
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