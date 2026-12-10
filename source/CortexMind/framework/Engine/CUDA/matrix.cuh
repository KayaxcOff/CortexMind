//
// Created by muham on 10.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_MATRIX_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_MATRIX_CUH

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::nv {
    struct Matrix {
        static void add(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void sub(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void mul(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void div(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;

        static void max(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void min(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;

        static void matmul(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;

        static void add(TensorAttribute& x1, const TensorAttribute& x2) noexcept;
        static void sub(TensorAttribute& x1, const TensorAttribute& x2) noexcept;
        static void mul(TensorAttribute& x1, const TensorAttribute& x2) noexcept;
        static void div(TensorAttribute& x1, const TensorAttribute& x2) noexcept;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_MATRIX_CUH