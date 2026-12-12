//
// Created by muham on 7.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_CMP_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_CMP_HPP

#include <CortexMind/detail/defines.hpp>
#include <CortexMind/framework/Engine/AVX2/types.hpp>

namespace cortex::_fw::avx2 {
    /**
     * @brief Provides AVX2 comparison operations for packed single-precision floating-point values.
     */
    struct cmp {
        /**
         * @brief Compares two vectors using the greater-than operator.
         * @param x1 First input vector.
         * @param x2 Second input vector.
         * @return A mask vector containing the comparison results.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8i gt(const vec8f x1, const vec8f x2) {
            return _mm256_castps_si256(_mm256_cmp_ps(x1, x2, _CMP_GT_OQ));
        }

        /**
         * @brief Compares two vectors using the less-than operator.
         * @param x1 First input vector.
         * @param x2 Second input vector.
         * @return A mask vector containing the comparison results.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8i lt(const vec8f x1, const vec8f x2) {
            return _mm256_castps_si256(_mm256_cmp_ps(x1, x2, _CMP_LT_OQ));
        }

        /**
         * @brief Compares two vectors for equality.
         * @param x1 First input vector.
         * @param x2 Second input vector.
         * @return A mask vector containing the comparison results.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8i eq(const vec8f x1, const vec8f x2) {
            return _mm256_castps_si256(_mm256_cmp_ps(x1, x2, _CMP_EQ_OQ));
        }

        /**
         * @brief Compares two vectors using the greater-than-or-equal operator.
         * @param x1 First input vector.
         * @param x2 Second input vector.
         * @return A mask vector containing the comparison results.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8i ge(const vec8f x1, const vec8f x2) {
            return _mm256_castps_si256(_mm256_cmp_ps(x1, x2, _CMP_GE_OQ));
        }

        /**
         * @brief Compares two vectors using the less-than-or-equal operator.
         * @param x1 First input vector.
         * @param x2 Second input vector.
         * @return A mask vector containing the comparison results.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8i le(const vec8f x1, const vec8f x2) {
            return _mm256_castps_si256(_mm256_cmp_ps(x1, x2, _CMP_LE_OQ));
        }

        /**
         * @brief Compares two vectors for inequality.
         * @param x1 First input vector.
         * @param x2 Second input vector.
         * @return A mask vector containing the comparison results.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8i neq(const vec8f x1, const vec8f x2) {
            return _mm256_castps_si256(_mm256_cmp_ps(x1, x2, _CMP_NEQ_OQ));
        }

        /**
         * @brief Extracts the sign bits of a comparison mask into an integer.
         * @param x Input mask vector.
         * @return An 8-bit integer mask representing the comparison results.
         */
        [[nodiscard]]
        CXM_FINLINE
        static int mask(const vec8f x) {
            return _mm256_movemask_ps(x);
        }

        /**
         * @brief Checks whether at least one element satisfies the comparison.
         * @param x Input mask vector.
         * @return True if at least one mask bit is set; otherwise false.
         */
        [[nodiscard]]
        CXM_FINLINE
        static bool any(const vec8f x) {
            return mask(x) != 0;
        }

        /**
         * @brief Checks whether all elements satisfy the comparison.
         * @param x Input mask vector.
         * @return True if all eight mask bits are set; otherwise false.
         */
        [[nodiscard]]
        CXM_FINLINE
        static bool all(const vec8f x) {
            return mask(x) == 0xFF;
        }
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_CMP_HPP