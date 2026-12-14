//
// Created by muham on 14.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TENSOR_ITERATOR_HPP
#define CORTEXMIND_FRAMEWORK_TENSOR_ITERATOR_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw {
    template<tlx::tmtype_like T>
    class TensorIterator {
    public:
        explicit TensorIterator(const TensorAttribute &attribute) : m_attribute(attribute) {};

        T* begin() noexcept {
            return this->m_attribute.as<T>();
        }
        T* end() noexcept {
            return this->m_attribute.as<T>() + this->m_attribute.size();
        }

        const T* begin() const noexcept {
            return this->m_attribute.as<T>();
        }
        const T* end() const noexcept {
            return this->m_attribute.as<T>() + this->m_attribute.size();
        }

        const T* cbegin() const noexcept {
            return this->m_attribute.as<T>();
        }
        const T* cend() const noexcept {
            return this->m_attribute.as<T>() + this->m_attribute.size();
        }
    private:
        TensorAttribute m_attribute;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TENSOR_ITERATOR_HPP