//
// Created by muham on 16.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TENSOR_ITEM_HPP
#define CORTEXMIND_FRAMEWORK_TENSOR_ITEM_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex {
    class Tensor;

    namespace _fw {
        class TensorItem {
        public:
            explicit TensorItem(const Tensor& tensor);

            float operator()() const noexcept;
        private:
            TensorAttribute m_value;
        };
    } //namespace _fw
} //namespace cortex

#endif //CORTEXMIND_FRAMEWORK_TENSOR_ITEM_HPP