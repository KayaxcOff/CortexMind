//
// Created by muham on 22.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_REDUCE_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_REDUCE_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::avx2 {
    /**
     * @brief Provides tensor reduction operations using AVX2 instructions.
     *
     * Reduction operations combine tensor elements into one or more values.
     * Methods without dimension parameters reduce the entire input tensor
     * to a single value, while methods with outer, dim, and inner parameters
     * reduce along a specified dimension.
     */
    struct reduce {
        /**
         * @brief Computes the sum of all elements in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the total sum.
         */
        static void sum(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the sum along a specified tensor dimension.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the reduction results.
         * @param outer Number of groups preceding the reduction dimension.
         * @param dim Length of the dimension being reduced.
         * @param inner Number of elements following the reduction dimension.
         */
        static void sum(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        /**
         * @brief Computes the arithmetic mean of all elements in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the mean value.
         */
        static void mean(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the arithmetic mean along a specified tensor dimension.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the reduction results.
         * @param outer Number of groups preceding the reduction dimension.
         * @param dim Length of the dimension being reduced.
         * @param inner Number of elements following the reduction dimension.
         */
        static void mean(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        /**
         * @brief Computes the population variance of all elements in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the variance.
         */
        static void variance(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the population variance along a specified tensor dimension.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the variance values.
         * @param outer Number of groups preceding the reduction dimension.
         * @param dim Length of the dimension being reduced.
         * @param inner Number of elements following the reduction dimension.
         */
        static void variance(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        /**
         * @brief Computes the population standard deviation of all elements in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the standard deviation.
         */
        static void stdv(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the population standard deviation along a specified tensor dimension.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the standard deviation values.
         * @param outer Number of groups preceding the reduction dimension.
         * @param dim Length of the dimension being reduced.
         * @param inner Number of elements following the reduction dimension.
         */
        static void stdv(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        /**
         * @brief Finds the maximum element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the maximum value.
         */
        static void max(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the maximum values along a specified tensor dimension.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the maximum values.
         * @param outer Number of groups preceding the reduction dimension.
         * @param dim Length of the dimension being reduced.
         * @param inner Number of elements following the reduction dimension.
         */
        static void max(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        /**
         * @brief Finds the minimum element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the minimum value.
         */
        static void min(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the minimum values along a specified tensor dimension.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the minimum values.
         * @param outer Number of groups preceding the reduction dimension.
         * @param dim Length of the dimension being reduced.
         * @param inner Number of elements following the reduction dimension.
         */
        static void min(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        /**
         * @brief Computes the L1 norm (sum of absolute values) of all tensor elements.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the L1 norm.
         */
        static void norm1(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the L1 norm along a specified tensor dimension.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the L1 norm values.
         * @param outer Number of groups preceding the reduction dimension.
         * @param dim Length of the dimension being reduced.
         * @param inner Number of elements following the reduction dimension.
         */
        static void norm1(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        /**
         * @brief Computes the L2 norm (Euclidean norm) of all tensor elements.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the L2 norm.
         */
        static void norm2(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Computes the L2 norm along a specified tensor dimension.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the L2 norm values.
         * @param outer Number of groups preceding the reduction dimension.
         * @param dim Length of the dimension being reduced.
         * @param inner Number of elements following the reduction dimension.
         */
        static void norm2(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        /**
         * @brief Finds the index of the maximum element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the index as a 32-bit signed integer.
         */
        static void argmax(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        /**
         * @brief Finds the index of the minimum element in a tensor.
         *
         * @param x1 Input tensor.
         * @param x3 Output tensor containing the index as a 32-bit signed integer.
         */
        static void argmin(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_REDUCE_HPP