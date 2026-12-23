//
// Created by muham on 23.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_DISPATCH_SCALAR_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_DISPATCH_SCALAR_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw {
    struct TensorScalar {
        static void Add(const TensorAttribute& x1, float value, TensorAttribute& x3) noexcept;
        static void Sub(const TensorAttribute& x1, float value, TensorAttribute& x3) noexcept;
        static void Mul(const TensorAttribute& x1, float value, TensorAttribute& x3) noexcept;
        static void Div(const TensorAttribute& x1, float value, TensorAttribute& x3) noexcept;

        static void Add(TensorAttribute& x1, float value) noexcept;
        static void Sub(TensorAttribute& x1, float value) noexcept;
        static void Mul(TensorAttribute& x1, float value) noexcept;
        static void Div(TensorAttribute& x1, float value) noexcept;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_ENGINE_DISPATCH_SCALAR_HPP