//
// Created by muham on 15.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_WISE_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_WISE_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::avx2 {
    /**
     * @brief Provides element-wise mathematical operations for tensors using AVX2 kernels.
     *
     * This structure exposes high-level mathematical operations that are
     * dispatched to the corresponding AVX2 kernel implementations.
     * The operations write their results into an output tensor.
     */
    struct wise {
        /**
         * @brief Computes the square of each element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the squared elements.
         */
        static void square(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Raises each element of a tensor to the corresponding power.
         *
         * @param x1 Base tensor.
         * @param x2 Exponent tensor.
         * @param x3 Output tensor containing the exponentiation results.
         */
        static void pow(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        /**
         * @brief Raises each element of a tensor to a scalar power.
         *
         * @param x1 Base tensor.
         * @param x2 Scalar exponent.
         * @param x3 Output tensor containing the exponentiation results.
         */
        static void pow(const TensorAttribute& x1, float x2, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the square root of each element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the square roots.
         */
        static void sqrt(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the reciprocal square root of each element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the reciprocal square roots.
         */
        static void rsqrt(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the natural logarithm of each element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the logarithms.
         */
        static void log(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the exponential of each element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the exponential results.
         */
        static void exp(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the error function (erf) of each element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the error function results.
         */
        static void erf(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the sine of each element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the sine values.
         */
        static void sin(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the cosine of each element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the cosine values.
         */
        static void cos(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the absolute value of each element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the absolute values.
         */
        static void abs(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Negates each element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the negated values.
         */
        static void neg(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the reciprocal of each element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the reciprocal values.
         */
        static void rcp(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the sign of each element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the sign values.
         */
        static void sign(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_WISE_HPP