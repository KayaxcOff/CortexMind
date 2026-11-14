//
// Created by muham on 12.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_PARTIAL_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_PARTIAL_HPP

#include <CortexMind/framework/Engine/AVX2/types.hpp>
#include <tlx/float.hpp>

namespace cortex::_fw::avx2 {
    /**
     * @brief Provides partial loading and storing operations for AVX2 vectors.
     */
    struct partial {
        /**
         * @brief Loads up to eight single-precision floating-point values into a vector.
         * @param src Pointer to the source data.
         * @param n Number of elements to load.
         * @return A vector containing the loaded values, with remaining elements set to zero.
         */
        [[nodiscard]]
        static vec8f load(const float* src, std::size_t n);

        /**
         * @brief Loads up to eight bfloat16 values into a vector, converting them to single precision.
         * @param src Pointer to the source data.
         * @param n Number of elements to load.
         * @return A vector containing the converted values, with remaining elements set to zero.
         */
        [[nodiscard]]
        static vec8f load(const tlx::bfloat16* src, std::size_t n);

        /**
         * @brief Loads up to eight half-precision values into a vector, converting them to single precision.
         * @param src Pointer to the source data.
         * @param n Number of elements to load.
         * @return A vector containing the converted values, with remaining elements set to zero.
         */
        [[nodiscard]]
        static vec8f load(const tlx::half* src, std::size_t n);

        /**
         * @brief Stores up to eight single-precision floating-point values into memory.
         * @param dst Pointer to the destination buffer.
         * @param src Source vector.
         * @param n Number of elements to store.
         */
        static void store(float* dst, const vec8f& src, std::size_t n);

        /**
         * @brief Stores up to eight values into memory, converting them to bfloat16.
         * @param dst Pointer to the destination buffer.
         * @param src Source vector.
         * @param n Number of elements to store.
         */
        static void store(tlx::bfloat16* dst, const vec8f& src, std::size_t n);

        /**
         * @brief Stores up to eight values into memory, converting them to half precision.
         * @param dst Pointer to the destination buffer.
         * @param src Source vector.
         * @param n Number of elements to store.
         */
        static void store(tlx::half* dst, const vec8f& src, std::size_t n);
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_PARTIAL_HPP