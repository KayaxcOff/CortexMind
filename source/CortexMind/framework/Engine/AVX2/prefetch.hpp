//
// Created by muham on 10.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_PREFETCH_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_PREFETCH_HPP

#include <CortexMind/framework/Tools/macros.hpp>
#include <immintrin.h>

namespace cortex::_fw::avx2 {
    /**
     * @brief Provides AVX2 memory prefetch operations with different cache hints.
     */
    struct prefetch {
        /**
         * @brief Prefetches data with a non-temporal access hint.
         * @param Xx Pointer to the memory address to prefetch.
         */
        static __WA_INLINE__ void nta(const void* __restrict Xx) {
            _mm_prefetch(static_cast<const char*>(Xx), _MM_HINT_NTA);
        }

        /**
         * @brief Prefetches data into the first-level cache.
         * @param Xx Pointer to the memory address to prefetch.
         */
        static __WA_INLINE__ void t0(const void* __restrict Xx) {
            _mm_prefetch(static_cast<const char*>(Xx), _MM_HINT_T0);
        }

        /**
         * @brief Prefetches data into the second-level cache.
         * @param Xx Pointer to the memory address to prefetch.
         */
        static __WA_INLINE__ void t1(const void* __restrict Xx) {
            _mm_prefetch(static_cast<const char*>(Xx), _MM_HINT_T1);
        }

        /**
         * @brief Prefetches data into the third-level cache or higher.
         * @param Xx Pointer to the memory address to prefetch.
         */
        static __WA_INLINE__ void t2(const void* __restrict Xx) {
            _mm_prefetch(static_cast<const char*>(Xx), _MM_HINT_T2);
        }

        /**
         * @brief Prefetches data with an extended non-temporal access hint.
         * @param Xx Pointer to the memory address to prefetch.
         */
        static __WA_INLINE__ void enta(const void* __restrict Xx) {
            _mm_prefetch(static_cast<const char*>(Xx), _MM_HINT_ENTA);
        }
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_PREFETCH_HPP