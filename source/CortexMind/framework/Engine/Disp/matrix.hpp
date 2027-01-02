//
// Created by muham on 2.01.2027.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_DISP_MATRIX_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_DISP_MATRIX_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw {
    struct Matrix {
        static void add(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void sub(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void mul(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void div(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;

        static void add(TensorAttribute& x1, const TensorAttribute& x2) noexcept;
        static void sub(TensorAttribute& x1, const TensorAttribute& x2) noexcept;
        static void mul(TensorAttribute& x1, const TensorAttribute& x2) noexcept;
        static void div(TensorAttribute& x1, const TensorAttribute& x2) noexcept;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_ENGINE_DISP_MATRIX_HPP