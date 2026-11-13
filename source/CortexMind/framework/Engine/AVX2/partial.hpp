//
// Created by muham on 12.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_PARTIAL_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_PARTIAL_HPP

#include <CortexMind/framework/Engine/AVX2/types.hpp>
#include <tlx/float.hpp>

namespace cortex::_fw::avx2 {
    struct partial {
        [[nodiscard]]
        static vec8f load(const float* src, std::size_t n);
        [[nodiscard]]
        static vec8f load(const tlx::bfloat16* src, std::size_t n);
        [[nodiscard]]
        static vec8f load(const tlx::half* src, std::size_t n);

        static void store(float* dst, const vec8f& src, std::size_t n);
        static void store(tlx::bfloat16* dst, const vec8f& src, std::size_t n);
        static void store(tlx::half* dst, const vec8f& src, std::size_t n);
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_PARTIAL_HPP