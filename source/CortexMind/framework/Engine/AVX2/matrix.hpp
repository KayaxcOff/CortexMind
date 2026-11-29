//
// Created by muham on 22.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MATRIX_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MATRIX_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::avx2 {
    /**
     * @brief Provides element-wise tensor operations and matrix multiplication using AVX2.
     *
     * Element-wise operations apply arithmetic or comparison-like selection
     * operations to corresponding elements of two tensors.
     * Matrix multiplication computes the product of two matrices using
     * AVX2 vector instructions and fused multiply-add operations.
     */
    struct matrix_t {
        /**
         * @brief Adds corresponding elements of two tensors.
         *
         * @param x1 First input tensor.
         * @param x2 Second input tensor.
         * @param x3 Output tensor containing the addition results.
         */
        static void add(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        /**
         * @brief Subtracts corresponding elements of the second tensor from the first.
         *
         * @param x1 First input tensor.
         * @param x2 Second input tensor.
         * @param x3 Output tensor containing the subtraction results.
         */
        static void sub(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        /**
         * @brief Multiplies corresponding elements of two tensors.
         *
         * @param x1 First input tensor.
         * @param x2 Second input tensor.
         * @param x3 Output tensor containing the multiplication results.
         */
        static void mul(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        /**
         * @brief Divides corresponding elements of the first tensor by the second.
         *
         * @param x1 Numerator tensor.
         * @param x2 Denominator tensor.
         * @param x3 Output tensor containing the division results.
         */
        static void div(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;

        /**
         * @brief Selects the maximum of each pair of corresponding elements.
         *
         * @param x1 First input tensor.
         * @param x2 Second input tensor.
         * @param x3 Output tensor containing the element-wise maximum values.
         */
        static void max(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        /**
         * @brief Selects the minimum of each pair of corresponding elements.
         *
         * @param x1 First input tensor.
         * @param x2 Second input tensor.
         * @param x3 Output tensor containing the element-wise minimum values.
         */
        static void min(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;

        /**
         * @brief Computes the matrix product of two input matrices.
         *
         * Uses a blocked matrix multiplication algorithm with AVX2 vector
         * operations and fused multiply-add instructions.
         *
         * @param x1 Left-hand input matrix.
         * @param x2 Right-hand input matrix.
         * @param x3 Output matrix containing the product.
         */
        static void matmul(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;

        /**
         * @brief Adds corresponding elements of two tensors in-place.
         *
         * The result is stored directly in the first tensor.
         *
         * @param x1 Tensor to modify.
         * @param x2 Second input tensor.
         */
        static void add(TensorAttribute& x1, const TensorAttribute& x2) noexcept;
        /**
         * @brief Subtracts corresponding elements of the second tensor in-place.
         *
         * The result is stored directly in the first tensor.
         *
         * @param x1 Tensor to modify.
         * @param x2 Tensor whose elements are subtracted from the first tensor.
         */
        static void sub(TensorAttribute& x1, const TensorAttribute& x2) noexcept;
        /**
         * @brief Multiplies corresponding elements of two tensors in-place.
         *
         * The result is stored directly in the first tensor.
         *
         * @param x1 Tensor to modify.
         * @param x2 Second input tensor.
         */
        static void mul(TensorAttribute& x1, const TensorAttribute& x2) noexcept;
        /**
         * @brief Divides corresponding elements of the first tensor by the second in-place.
         *
         * The result is stored directly in the first tensor.
         *
         * @param x1 Tensor to modify and use as the numerator.
         * @param x2 Denominator tensor.
         */
        static void div(TensorAttribute& x1, const TensorAttribute& x2) noexcept;
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MATRIX_HPP