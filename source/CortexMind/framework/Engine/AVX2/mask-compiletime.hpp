//
// Created by muham on 13.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MASK_COMPILETIME_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MASK_COMPILETIME_HPP

#include <CortexMind/detail/defines.hpp>
#include <CortexMind/framework/Engine/AVX2/partial.hpp>
#include <CortexMind/framework/Tools/mask.hpp>

namespace cortex::_fw::avx2 {
    /**
     * @brief Provides compile-time sized masked memory operations for AVX2 vectors.
     * @tparam n Number of active elements, ranging from 1 to 8.
     */
    template<std::size_t n>
    struct mask {
        /**
         * @brief Ensures that the mask size is within the supported range.
         */
        static_assert(n >= 1 && n <= 8, "Mask size N must be in range [1, 8]");

        /**
         * @brief Loads masked single-precision floating-point values from memory.
         * @param src Pointer to the source data.
         * @return A vector containing the loaded values.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8f load(const float* src) {
            return _mm256_maskload_ps(src, CXM_MASK8(n));
        }

        /**
         * @brief Loads bfloat16 values and converts them to single precision.
         * @param src Pointer to the source data.
         * @return A vector containing the converted values.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8f load(const tlx::bfloat16* src) {
            return partial::load(src, n);
        }

        /**
         * @brief Loads half-precision values and converts them to single precision.
         * @param src Pointer to the source data.
         * @return A vector containing the converted values.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8f load(const tlx::half* src) {
            return partial::load(src, n);
        }

        /**
         * @brief Stores masked single-precision floating-point values into memory.
         * @param dst Pointer to the destination buffer.
         * @param src Source vector.
         */
        CXM_FINLINE
        static void store(float* dst, const vec8f src) {
            _mm256_maskstore_ps(dst, CXM_MASK8(n), src);
        }

        /**
         * @brief Stores vector values into memory, converting them to bfloat16.
         * @param dst Pointer to the destination buffer.
         * @param src Source vector.
         */
        CXM_FINLINE
        static void store(tlx::bfloat16* src, const vec8f dst) {
            partial::store(src, dst, n);
        }

        /**
         * @brief Stores vector values into memory, converting them to half precision.
         * @param dst Pointer to the destination buffer.
         * @param src Source vector.
         */
        CXM_FINLINE
        static void store(tlx::half* dst, const vec8f src) {
            partial::store(dst, src, n);
        }
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MASK_COMPILETIME_HPP