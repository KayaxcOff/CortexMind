//
// Created by muham on 22.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_SCALAR_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_SCALAR_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::avx2 {
    /**
     * @brief Provides element-wise arithmetic operations between a tensor and a scalar.
     *
     * Each operation applies the same scalar value to every element of the input tensor.
     * The structure provides both out-of-place operations, which write results to a
     * separate output tensor, and in-place operations, which modify the input tensor.
     */
    struct ScalarOp {
        /**
         * @brief Adds a scalar value to each tensor element.
         *
         * @param x1 Input tensor.
         * @param value Scalar value to add.
         * @param x3 Output tensor containing the addition results.
         */
        static void add(const TensorAttribute& x1, float value, TensorAttribute& x3) noexcept;
        /**
         * @brief Subtracts a scalar value from each tensor element.
         *
         * @param x1 Input tensor.
         * @param value Scalar value to subtract.
         * @param x3 Output tensor containing the subtraction results.
         */
        static void sub(const TensorAttribute& x1, float value, TensorAttribute& x3) noexcept;
        /**
         * @brief Multiplies each tensor element by a scalar value.
         *
         * @param x1 Input tensor.
         * @param value Scalar multiplier.
         * @param x3 Output tensor containing the multiplication results.
         */
        static void mul(const TensorAttribute& x1, float value, TensorAttribute& x3) noexcept;
        /**
         * @brief Divides each tensor element by a scalar value.
         *
         * @param x1 Input tensor.
         * @param value Scalar divisor.
         * @param x3 Output tensor containing the division results.
         */
        static void div(const TensorAttribute& x1, float value, TensorAttribute& x3) noexcept;

        /**
         * @brief Adds a scalar value to each tensor element in-place.
         *
         * @param x1 Tensor to modify.
         * @param value Scalar value to add.
         */
        static void add(TensorAttribute& x1, float value) noexcept;
        /**
         * @brief Subtracts a scalar value from each tensor element in-place.
         *
         * @param x1 Tensor to modify.
         * @param value Scalar value to subtract.
         */
        static void sub(TensorAttribute& x1, float value) noexcept;
        /**
         * @brief Multiplies each tensor element by a scalar value in-place.
         *
         * @param x1 Tensor to modify.
         * @param value Scalar multiplier.
         */
        static void mul(TensorAttribute& x1, float value) noexcept;
        /**
         * @brief Divides each tensor element by a scalar value in-place.
         *
         * @param x1 Tensor to modify.
         * @param value Scalar divisor.
         */
        static void div(TensorAttribute& x1, float value) noexcept;
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_SCALAR_HPP