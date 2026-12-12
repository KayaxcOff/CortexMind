//
// Created by muham on 7.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_FMA_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_FMA_HPP

#include <CortexMind/detail/defines.hpp>
#include <CortexMind/framework/Engine/AVX2/types.hpp>

namespace cortex::_fw::avx2 {
    /**
     * @brief Provides AVX2 fused multiply-add operations.
     */
    struct fma {
        /**
         * @brief Performs a fused multiplication followed by addition (x1 * x2 + x3).
         * @param x1 First input vector.
         * @param x2 Second input vector.
         * @param x3 Third input vector.
         * @return The resulting vector.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8f add(const vec8f& x1, const vec8f& x2, const vec8f& x3) {
            return _mm256_fmadd_ps(x1, x2, x3);
        }

        /**
         * @brief Performs a fused multiplication followed by subtraction (x1 * x2 - x3).
         * @param x1 First input vector.
         * @param x2 Second input vector.
         * @param x3 Third input vector.
         * @return The resulting vector.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8f sub(const vec8f& x1, const vec8f& x2, const vec8f& x3) {
            return _mm256_fmsub_ps(x1, x2, x3);
        }

        /**
         * @brief Performs a fused negated multiplication followed by addition (-(x1 * x2) + x3).
         * @param x1 First input vector.
         * @param x2 Second input vector.
         * @param x3 Third input vector.
         * @return The resulting vector.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8f nadd(const vec8f& x1, const vec8f& x2, const vec8f& x3) {
            return _mm256_fnmadd_ps(x1, x2, x3);
        }

        /**
         * @brief Performs a fused negated multiplication followed by subtraction (-(x1 * x2) - x3).
         * @param x1 First input vector.
         * @param x2 Second input vector.
         * @param x3 Third input vector.
         * @return The resulting vector.
         */
        [[nodiscard]]
        CXM_FINLINE
        static vec8f nsub(const vec8f& x1, const vec8f& x2, const vec8f& x3) {
            return _mm256_fnmsub_ps(x1, x2, x3);
        }
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_FMA_HPP