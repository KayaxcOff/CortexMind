//
// Created by muham on 15.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_WISE_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_WISE_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::avx2 {
    struct wise {
        static void square(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void pow(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void pow(const TensorAttribute& x1, float x2, TensorAttribute& x3) noexcept;
        static void sqrt(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void rsqrt(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void log(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void exp(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void erf(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void sin(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void cos(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void abs(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void neg(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void rcp(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void sign(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_WISE_HPP