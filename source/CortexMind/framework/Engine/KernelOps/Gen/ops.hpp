//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_OPS_GEN_OPS_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_OPS_GEN_OPS_HPP

#include <CortexMind/framework/Engine/AVX2/cmp.hpp>
#include <CortexMind/framework/Engine/AVX2/functions.hpp>
#include <CortexMind/framework/Engine/KernelOps/Virtual/base.hpp>
#include <tlx/math.hpp>
#include <cmath>

namespace cortex::_fw::ops {
    struct Add : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::add(x1, x2);
        }
        float operator()(const float x1, const float x2) const {
            return x1 + x2;
        }
    };

    struct Sub : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::sub(x1, x2);
        }
        float operator()(const float x1, const float x2) const {
            return x1 - x2;
        }
    };

    struct Mul : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::mul(x1, x2);
        }
        float operator()(const float x1, const float x2) const {
            return x1 * x2;
        }
    };

    struct Div : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::div(x1, x2);
        }
        float operator()(const float x1, const float x2) const {
            return x1 / x2;
        }
    };

    struct Max : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::max(x1, x2);
        }
        float operator()(const float x1, const float x2) const {
            return x1 > x2 ? x1 : x2;
        }
    };

    struct Min : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::min(x1, x2);
        }
        float operator()(const float x1, const float x2) const {
            return x1 > x2 ? x2 : x1;
        }
    };

    struct Square : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::square(x1);
        }
        float operator()(const float x1) const {
            return x1 * x1;
        }
    };

    struct Pow : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::pow(x1, x2);
        }
        float operator()(const float x1, const float x2) const {
            return std::pow(x1, x2);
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

    struct RSqrt : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::rsqrt(x1);
        }
        float operator()(const float x1) const {
            return 1.f / std::sqrt(x1);
        }
    };

    struct Log : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::log(x1);
        }
        float operator()(const float x1) const {
            return std::log(x1);
        }
    };

    struct Exp : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::exp(x1);
        }
        float operator()(const float x1) const {
            return std::exp(x1);
        }
    };

    struct Erf : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::erf(x1);
        }
        float operator()(const float x1) const {
            return std::erf(x1);
        }
    };

    struct Sin : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::sin(x1);
        }
        float operator()(const float x1) const {
            return std::sin(x1);
        }
    };

    struct Cos : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::cos(x1);
        }
        float operator()(const float x1) const {
            return std::cos(x1);
        }
    };

    struct Abs : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::abs(x1);
        }
        float operator()(const float x1) const {
            return std::abs(x1);
        }
    };

    struct Neg : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::neg(x1);
        }
        float operator()(const float x1) const {
            return -x1;
        }
    };

    struct Rcp : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::rcp(x1);
        }
        float operator()(const float x1) const {
            return 1.f / x1;
        }
    };

    struct Sign : OpBase {
        avx2::vec8f operator()(const avx2::vec8f& x1) const {
            return avx2::sign(x1);
        }
        float operator()(const float x1) const {
            return tlx::sign(x1);
        }
    };

    struct Gt : OpBase {
        avx2::vec8i operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::cmp::gt(x1, x2);
        }
        int operator()(const float x1, const float x2) const {
            return x1 > x2 ? 1 : 0;
        }
    };

    struct Lt : OpBase {
        avx2::vec8i operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::cmp::lt(x1, x2);
        }
        int operator()(const float x1, const float x2) const {
            return x1 > x2 ? 0 : 1;
        }
    };

    struct Ge : OpBase {
        avx2::vec8i operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::cmp::gt(x1, x2);
        }
        int operator()(const float x1, const float x2) const {
            return x1 >= x2 ? 1 : 0;
        }
    };

    struct Le : OpBase {
        avx2::vec8i operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::cmp::le(x1, x2);
        }
        int operator()(const float x1, const float x2) const {
            return x1 >= x2 ? 0 : 1;
        }
    };

    struct Eq : OpBase {
        avx2::vec8i operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::cmp::eq(x1, x2);
        }
        int operator()(const float x1, const float x2) const {
            return x1 == x2 ? 1 : 0;
        }
    };

    struct Neq : OpBase {
        avx2::vec8i operator()(const avx2::vec8f& x1, const avx2::vec8f& x2) const {
            return avx2::cmp::neq(x1, x2);
        }
        int operator()(const float x1, const float x2) const {
            return x1 != x2 ? 1 : 0;
        }
    };
} //namespace cortex::_fw::ops

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_OPS_GEN_OPS_HPP