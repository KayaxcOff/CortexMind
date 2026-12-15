//
// Created by muham on 15.12.2026.
//

#include "CortexMind/framework/Engine/AVX2/cast.hpp"
#include <CortexMind/framework/Engine/AVX2/functions.hpp>

using namespace cortex::_fw::avx2;

void rein::operator()(float *dst, const tlx::bfloat16 *src, const std::size_t size) const noexcept {
    std::size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        vec8f r0 = loadu(src + i);
        storeu(dst + i, r0);
    }
    for (; i < size; i++) {
        dst[i] = static_cast<float>(src[i]);
    }
}

void rein::operator()(float *dst, const tlx::half *src, const std::size_t size) const noexcept {
    std::size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        vec8f r0 = loadu(src + i);
        storeu(dst + i, r0);
    }
    for (; i < size; i++) {
        dst[i] = static_cast<float>(src[i]);
    }
}

void rein::operator()(float *dst, const std::int32_t *src, const std::size_t size) const noexcept {
    std::size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        vec8f r0 = loadu(src + i);
        storeu(dst + i, r0);
    }
    for (; i < size; i++) {
        dst[i] = static_cast<float>(src[i]);
    }
}

void rein::operator()(tlx::bfloat16 *dst, const float *src, const std::size_t size) const noexcept {
    std::size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        vec8f r0 = loadu(src + i);
        storeu(dst + i, r0);
    }
    for (; i < size; i++) {
        dst[i] = src[i];
    }
}

void rein::operator()(tlx::half *dst, const float *src, const std::size_t size) const noexcept {
    std::size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        vec8f r0 = loadu(src + i);
        storeu(dst + i, r0);
    }
    for (; i < size; i++) {
        dst[i] = src[i];
    }
}

void rein::operator()(std::int32_t *dst, const float *src, const std::size_t size) const noexcept {
    std::size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        vec8f r0 = loadu(src + i);
        storeu(dst + i, r0);
    }
    for (; i < size; i++) {
        dst[i] = static_cast<int>(src[i]);
    }
}