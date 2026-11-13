//
// Created by muham on 12.11.2026.
//

#include "CortexMind/framework/Engine/AVX2/partial.hpp"
#include <CortexMind/framework/Engine/AVX2/functions.hpp>

using namespace cortex::_fw::avx2;

vec8f partial::load(const float *src, const std::size_t n) {
    vec8f output = zero();
    for (std::size_t i = 0; i < n; ++i) {
        reinterpret_cast<float*>(&output)[i] = src[i];
    }
    return output;
}

vec8f partial::load(const tlx::bfloat16 *src, const std::size_t n) {
    vec8f output = zero();
    for (std::size_t i = 0; i < n; ++i) {
        reinterpret_cast<float*>(&output)[i] = static_cast<float>(src[i]);
    }
    return output;
}

vec8f partial::load(const tlx::half *src, const std::size_t n) {
    vec8f output = zero();
    for (std::size_t i = 0; i < n; ++i) {
        reinterpret_cast<float*>(&output)[i] = static_cast<float>(src[i]);
    }
    return output;
}

void partial::store(float *dst, const vec8f &src, const std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = reinterpret_cast<const float*>(&src)[i];
    }
}

void partial::store(tlx::bfloat16 *dst, const vec8f &src, const std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = reinterpret_cast<const float*>(&src)[i];
    }
}

void partial::store(tlx::half *dst, const vec8f &src, const std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = reinterpret_cast<const float*>(&src)[i];
    }
}
