//
// Created by muham on 10.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_HORIZONTAL_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_HORIZONTAL_HPP

#include <CortexMind/detail/defines.hpp>
#include <CortexMind/framework/Engine/AVX2/cmp.hpp>
#include <CortexMind/framework/Engine/AVX2/types.hpp>
#include <bit>
#include <cstdint>
#include <cmath>

namespace cortex::_fw::avx2 {
    /**
     * @brief Provides horizontal reduction operations on AVX2 vectors.
     */
    struct horizontal {
        /**
         * @brief Calculates the sum of all eight vector elements.
         * @param x Input vector.
         * @return The sum of all elements.
         */
        [[nodiscard]]
        CXM_FINLINE
        static float sum(const vec8f& x) {
            const vec4f r0 = _mm256_extractf128_ps(x, 1);
            const vec4f r1 = _mm256_castps256_ps128(x);
            vec4f sum = _mm_add_ps(r0, r1);
            sum = _mm_hadd_ps(sum, sum);
            sum = _mm_hadd_ps(sum, sum);
            return _mm_cvtss_f32(sum);
        }

        /**
         * @brief Calculates the arithmetic mean of all eight vector elements.
         * @param x Input vector.
         * @return The average of all elements.
         */
        [[nodiscard]]
        CXM_FINLINE
        static float mean(const vec8f& x) {
            return sum(x) / 8.f;
        }

        /**
         * @brief Finds the maximum value among all eight vector elements.
         * @param Xx Input vector.
         * @return The maximum element.
         */
        [[nodiscard]]
        CXM_FINLINE
        static float max(const vec8f Xx) {
            const vec4f r0 = _mm256_extractf128_ps(Xx, 1);
            const vec4f r1 = _mm256_castps256_ps128(Xx);
            vec4f max = _mm_max_ps(r0, r1);
            max = _mm_max_ps(max, _mm_movehl_ps(max, max));
            max = _mm_max_ss(max, _mm_shuffle_ps(max, max, 1));
            return _mm_cvtss_f32(max);
        }

        /**
         * @brief Finds the minimum value among all eight vector elements.
         * @param Xx Input vector.
         * @return The minimum element.
         */
        [[nodiscard]]
        CXM_FINLINE
        static float min(const vec8f Xx) {
            const vec4f r0 = _mm256_extractf128_ps(Xx, 1);
            const vec4f r1 = _mm256_castps256_ps128(Xx);
            vec4f min = _mm_min_ps(r1, r0);
            min = _mm_min_ps(min, _mm_movehl_ps(min, min));
            min = _mm_min_ss(min, _mm_shuffle_ps(min, min, 1));
            return _mm_cvtss_f32(min);
        }

        /**
         * @brief Calculates the L1 norm (sum of absolute values) of the vector.
         * @param Xx Input vector.
         * @return The L1 norm.
         */
        [[nodiscard]]
        CXM_FINLINE
        static float norm1(const vec8f Xx) {
            const vec8f abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), Xx);
            return sum(abs);
        }

        /**
         * @brief Calculates the L2 norm (Euclidean norm) of the vector.
         * @param Xx Input vector.
         * @return The L2 norm.
         */
        [[nodiscard]]
        CXM_FINLINE
        static float norm2(const vec8f Xx) {
            return std::sqrt(sum(_mm256_mul_ps(Xx, Xx)));
        }

        /**
         * @brief Finds the index of the maximum element in the vector.
         * @param Xx Input vector.
         * @return The index of the first maximum element, ranging from 0 to 7.
         */
        [[nodiscard]]
        CXM_FINLINE
        static std::int32_t argmax(const vec8f Xx) {
            const float m = max(Xx);
            const vec8f eqmask = _mm256_castsi256_ps(cmp::eq(Xx, _mm256_set1_ps(m)));
            const std::int32_t bits = cmp::mask(eqmask);
            return std::countr_zero(static_cast<std::uint32_t>(bits));
        }

        /**
         * @brief Finds the index of the minimum element in the vector.
         * @param Xx Input vector.
         * @return The index of the first minimum element, ranging from 0 to 7.
         */
        [[nodiscard]]
        CXM_FINLINE
        static std::int32_t argmin(const vec8f Xx) {
            const float m = min(Xx);
            const vec8f eqmask = _mm256_castsi256_ps(cmp::eq(Xx, _mm256_set1_ps(m)));
            const std::int32_t bits = cmp::mask(eqmask);
            return std::countr_zero(static_cast<std::uint32_t>(bits));
        }
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_HORIZONTAL_HPP