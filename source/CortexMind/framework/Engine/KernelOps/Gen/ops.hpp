//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_OPS_GEN_OPS_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_OPS_GEN_OPS_HPP

#include <CortexMind/framework/Engine/AVX2/functions.hpp>
#include <CortexMind/framework/Engine/KernelOps/Virtual/base.hpp>
#include <cmath>

namespace cortex::_fw::ops {
    struct Square : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::square(x1);
        }
        float operator()(const float x1) const {
            return x1 * x1;
        }
    };

    struct Sqrt : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::sqrt(x1);
        }
        float operator()(const float x1) const {
            return std::sqrt(x1);
        }
    };
} //namespace cortex::_fw::ops

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_OPS_GEN_OPS_HPP