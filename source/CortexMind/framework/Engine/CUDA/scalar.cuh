//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_SCALAR_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_SCALAR_CUH

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::nv {
    struct Scalar {
        static void add(const TensorAttribute& x1, float value, TensorAttribute& x3) noexcept;
        static void sub(const TensorAttribute& x1, float value, TensorAttribute& x3) noexcept;
        static void mul(const TensorAttribute& x1, float value, TensorAttribute& x3) noexcept;
        static void div(const TensorAttribute& x1, float value, TensorAttribute& x3) noexcept;

        static void add(TensorAttribute& x1, float value) noexcept;
        static void sub(TensorAttribute& x1, float value) noexcept;
        static void mul(TensorAttribute& x1, float value) noexcept;
        static void div(TensorAttribute& x1, float value) noexcept;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_SCALAR_CUH