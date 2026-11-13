//
// Created by muham on 7.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_CMP_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_CMP_HPP

#include <CortexMind/framework/Engine/AVX2/types.hpp>
#include <CortexMind/framework/Tools/macros.hpp>

namespace cortex::_fw::avx2 {
    struct cmp {
        [[nodiscard]]
        static __WA_INLINE__ vec8f gt(const vec8f Xx, const vec8f Xy) {
            return _mm256_cmp_ps(Xx, Xy, _CMP_GT_OQ);
        }
        [[nodiscard]]
        static __WA_INLINE__ vec8f lt(const vec8f Xx, const vec8f Xy) {
            return _mm256_cmp_ps(Xx, Xy, _CMP_LT_OQ);
        }
        [[nodiscard]]
        static __WA_INLINE__ vec8f eq(const vec8f Xx, const vec8f Xy) {
            return _mm256_cmp_ps(Xx, Xy, _CMP_EQ_OQ);
        }
        [[nodiscard]]
        static __WA_INLINE__ vec8f ge(const vec8f Xx, const vec8f Xy) {
            return _mm256_cmp_ps(Xx, Xy, _CMP_GE_OQ);
        }
        [[nodiscard]]
        static __WA_INLINE__ vec8f le(const vec8f Xx, const vec8f Xy) {
            return _mm256_cmp_ps(Xx, Xy, _CMP_LE_OQ);
        }
        [[nodiscard]]
        static __WA_INLINE__ vec8f neq(const vec8f Xx, const vec8f Xy) {
            return _mm256_cmp_ps(Xx, Xy, _CMP_NEQ_OQ);
        }
        [[nodiscard]]
        static __WA_INLINE__ int mask(const vec8f Xx) {
            return _mm256_movemask_ps(Xx);
        }
        [[nodiscard]]
        static __WA_INLINE__ bool any(const vec8f Xx) {
            return mask(Xx) != 0;
        }
        [[nodiscard]]
        static __WA_INLINE__ bool all(const vec8f Xx) {
            return mask(Xx) == 0xFF;
        }
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_CMP_HPP