//
// Created by muham on 10.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_HORIZONTAL_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_HORIZONTAL_HPP

#include <CortexMind/framework/Engine/AVX2/cmp.hpp>
#include <CortexMind/framework/Engine/AVX2/types.hpp>
#include <CortexMind/framework/Tools/macros.hpp>
#include <bit>
#include <cstdint>
#include <cmath>

namespace cortex::_fw::avx2 {
    struct horizontal {
        [[nodiscard]]
        static __WA_INLINE__ float sum(const vec8f& x) {
            const vec4f r0 = _mm256_extractf128_ps(x, 1);
            const vec4f r1 = _mm256_castps256_ps128(x);
            vec4f sum = _mm_add_ps(r0, r1);
            sum = _mm_hadd_ps(sum, sum);
            sum = _mm_hadd_ps(sum, sum);
            return _mm_cvtss_f32(sum);
        }
        [[nodiscard]]
        static __WA_INLINE__ float mean(const vec8f& x) {
            return sum(x) / 8.f;
        }
        [[nodiscard]]
        static __WA_INLINE__ float max(const vec8f Xx) {
            const vec4f r0 = _mm256_extractf128_ps(Xx, 1);
            const vec4f r1 = _mm256_castps256_ps128(Xx);
            vec4f max = _mm_max_ps(r0, r1);
            max = _mm_max_ps(max, _mm_movehl_ps(max, max));
            max = _mm_max_ss(max, _mm_shuffle_ps(max, max, 1));
            return _mm_cvtss_f32(max);
        }
        [[nodiscard]]
        static __WA_INLINE__ float min(const vec8f Xx) {
            const vec4f r0 = _mm256_extractf128_ps(Xx, 1);
            const vec4f r1 = _mm256_castps256_ps128(Xx);
            vec4f min = _mm_min_ps(r1, r0);
            min = _mm_min_ps(min, _mm_movehl_ps(min, min));
            min = _mm_min_ss(min, _mm_shuffle_ps(min, min, 1));
            return _mm_cvtss_f32(min);
        }
        [[nodiscard]]
        static __WA_INLINE__ float norm1(const vec8f Xx) {
            const vec8f abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), Xx);
            return sum(abs);
        }
        [[nodiscard]]
        static __WA_INLINE__ float norm2(const vec8f Xx) {
            return std::sqrt(sum(_mm256_mul_ps(Xx, Xx)));
        }
        [[nodiscard]]
        static __WA_INLINE__ std::int32_t argmax(const vec8f Xx) {
            const float m = max(Xx);
            const vec8f eqmask = cmp::eq(Xx, _mm256_set1_ps(m));
            const std::int32_t bits = cmp::mask(eqmask);
            return std::countr_zero(static_cast<std::uint32_t>(bits));
        }
        [[nodiscard]]
        static __WA_INLINE__ std::int32_t argmin(const vec8f Xx) {
            const float m = min(Xx);
            const vec8f eqmask = cmp::eq(Xx, _mm256_set1_ps(m));
            const std::int32_t bits = cmp::mask(eqmask);
            return std::countr_zero(static_cast<std::uint32_t>(bits));
        }
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_HORIZONTAL_HPP