//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_BROADCAST_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_BROADCAST_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::avx2 {
    /**
     * @brief Provides element-wise arithmetic operations with broadcasting support.
     *
     * Operations use TensorAttribute metadata to determine input shapes,
     * strides, data types, and output layout. Broadcasting-compatible
     * dimensions are expanded logically without requiring input data copies.
     */
    struct Broadcast {
        /**
         * @brief Adds two tensors element-wise using broadcasting.
         *
         * @param x1 First input tensor.
         * @param x2 Second input tensor.
         * @param x3 Output tensor.
         */
        static void add(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        /**
         * @brief Subtracts the second tensor from the first element-wise using broadcasting.
         *
         * @param x1 First input tensor.
         * @param x2 Second input tensor.
         * @param x3 Output tensor.
         */
        static void sub(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        /**
         * @brief Multiplies two tensors element-wise using broadcasting.
         *
         * @param x1 First input tensor.
         * @param x2 Second input tensor.
         * @param x3 Output tensor.
         */
        static void mul(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        /**
         * @brief Divides the first tensor by the second element-wise using broadcasting.
         *
         * @param x1 Numerator tensor.
         * @param x2 Denominator tensor.
         * @param x3 Output tensor.
         */
        static void div(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_BROADCAST_HPP