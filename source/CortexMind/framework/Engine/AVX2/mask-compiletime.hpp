//
// Created by muham on 13.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MASK_COMPILETIME_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MASK_COMPILETIME_HPP

#include <CortexMind/framework/Engine/AVX2/partial.hpp>
#include <CortexMind/framework/Tools/macros.hpp>
#include <CortexMind/framework/Tools/mask.hpp>

namespace cortex::_fw::avx2 {
    template<std::size_t n>
    struct mask {
        static_assert(n >= 1 && n <= 8, "Mask size N must be in range [1, 8]");
        [[nodiscard]]
        static __WA_INLINE__ vec8f load(const float* src) {
            return _mm256_maskload_ps(src, CXM_MASK8(n));
        }
        [[nodiscard]]
        static __WA_INLINE__ vec8f load(const tlx::bfloat16* src) {
            return partial::load(src, n);
        }
        [[nodiscard]]
        static __WA_INLINE__ vec8f load(const tlx::half* src) {
            return partial::load(src, n);
        }

        static __WA_INLINE__ void store(float* dst, const vec8f src) {
            _mm256_maskstore_ps(dst, CXM_MASK8(n), src);
        }
        static __WA_INLINE__ void store(tlx::bfloat16* src, const vec8f dst) {
            partial::store(src, dst, n);
        }
        static __WA_INLINE__ void store(tlx::half* dst, const vec8f src) {
            partial::store(dst, src, n);
        }
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MASK_COMPILETIME_HPP