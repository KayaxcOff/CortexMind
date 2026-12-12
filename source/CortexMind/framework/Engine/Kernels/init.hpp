//
// Created by muham on 12.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_INIT_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_INIT_HPP

#include <CortexMind/framework/Engine/AVX2/functions.hpp>
#include <tlx/concepts.hpp>
#include <tlx/random.hpp>

namespace cortex::_fw::kernels {
    template<tlx::ttype_like T>
    void Init(T* __restrict x, const std::int32_t seed, const std::size_t N) {
        tlx::philox4x32 rng(seed);

        std::size_t i = 0;
        for (; i + 8 <= N; i += 8) {
            avx2::vec8f value = avx2::set1(rng.next<T>());
            avx2::storeu(x + i, value);
        }
        for (; i < N; i++) {
            x[i] = rng.next<T>();
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_INIT_HPP