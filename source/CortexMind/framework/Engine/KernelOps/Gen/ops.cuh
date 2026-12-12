//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNEL_OPS_GEN_OPS_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNEL_OPS_GEN_OPS_CUH

#include <CortexMind/detail/defines.hpp>
#include <CortexMind/framework/Engine/KernelOps/Virtual/base.cuh>
#include <tlx/float.hpp>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace cortex::_fw::ops {
    struct Add : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x1, const float4 x2) const noexcept {
            return make_float4(x1.x + x2.x, x1.y + x2.y, x1.z + x2.z, x1.w + x2.w);
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x1, const __nv_bfloat162& x2) const noexcept {
            return __hadd2(x1, x2);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x1, const __nv_half2& x2) const noexcept {
            return __hadd2(x1, x2);
        }
        CXM_DEVICE
        float operator()(const float x1, const float x2) const noexcept {
            return x1 + x2;
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x1, const tlx::bfloat16 x2) const noexcept {
            return x1 + x2;
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x1, const tlx::half& x2) const noexcept {
            return x1 + x2;
        }
    };

    struct Sub : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x1, const float4 x2) const noexcept {
            return make_float4(x1.x - x2.x, x1.y - x2.y, x1.z - x2.z, x1.w - x2.w);
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x1, const __nv_bfloat162& x2) const noexcept {
            return __hsub2(x1, x2);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x1, const __nv_half2& x2) const noexcept {
            return __hsub2(x1, x2);
        }
        CXM_DEVICE
        float operator()(const float x1, const float x2) const noexcept {
            return x1 - x2;
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x1, const tlx::bfloat16 x2) const noexcept {
            return x1 - x2;
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x1, const tlx::half& x2) const noexcept {
            return x1 - x2;
        }
    };

    struct Mul : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x1, const float4 x2) const noexcept {
            return make_float4(x1.x * x2.x, x1.y * x2.y, x1.z * x2.z, x1.w * x2.w);
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x1, const __nv_bfloat162& x2) const noexcept {
            return __hmul2(x1, x2);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x1, const __nv_half2& x2) const noexcept {
            return __hmul2(x1, x2);
        }
        CXM_DEVICE
        float operator()(const float x1, const float x2) const noexcept {
            return x1 * x2;
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x1, const tlx::bfloat16 x2) const noexcept {
            return x1 * x2;
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x1, const tlx::half& x2) const noexcept {
            return x1 * x2;
        }
    };

    struct Div : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x1, const float4 x2) const noexcept {
            return make_float4(x1.x / x2.x, x1.y / x2.y, x1.z / x2.z, x1.w / x2.w);
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x1, const __nv_bfloat162& x2) const noexcept {
            return __h2div(x1, x2);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x1, const __nv_half2& x2) const noexcept {
            return __h2div(x1, x2);
        }
        CXM_DEVICE
        float operator()(const float x1, const float x2) const noexcept {
            return x1 / x2;
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x1, const tlx::bfloat16 x2) const noexcept {
            return x1 / x2;
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x1, const tlx::half& x2) const noexcept {
            return x1 / x2;
        }
    };

    struct Max : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x1, const float4 x2) const noexcept {
            return make_float4(
                x1.x > x2.x ? x1.x : x2.x,
                x1.y > x2.y ? x1.y : x2.y,
                x1.z > x2.z ? x1.z : x2.z,
                x1.w > x2.w ? x1.w : x2.w
            );
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x1, const __nv_bfloat162& x2) const noexcept {
            return __hmax2(x1, x2);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x1, const __nv_half2& x2) const noexcept {
            return __hmax2(x1, x2);
        }
        CXM_DEVICE
        float operator()(const float x1, const float x2) const noexcept {
            return x1 > x2 ? x1 : x2;
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x1, const tlx::bfloat16 x2) const noexcept {
            return x1 > x2 ? x1 : x2;
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x1, const tlx::half x2) const noexcept {
            return x1 > x2 ? x1 : x2;
        }
    };

    struct Min : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x1, const float4 x2) const noexcept {
            return make_float4(
                x1.x > x2.x ? x2.x : x1.x,
                x1.y > x2.y ? x2.y : x1.y,
                x1.z > x2.z ? x2.z : x1.z,
                x1.w > x2.w ? x2.w : x1.w
            );
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x1, const __nv_bfloat162& x2) const noexcept {
            return __hmin2(x1, x2);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x1, const __nv_half2& x2) const noexcept {
            return __hmin2(x1, x2);
        }
        CXM_DEVICE
        float operator()(const float x1, const float x2) const noexcept {
            return x1 > x2 ? x2 : x1;
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x1, const tlx::bfloat16 x2) const noexcept {
            return x1 > x2 ? x2 : x1;
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x1, const tlx::half x2) const noexcept {
            return x1 > x2 ? x2 : x1;
        }
    };

    struct Square : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x) const noexcept {
            return make_float4(x.x * x.x, x.y * x.y, x.z * x.z, x.w * x.w);
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            return __hmul2(x, x);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            return __hmul2(x, x);
        }
        CXM_DEVICE
        float operator()(const float x) const noexcept {
            return x * x;
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            return x * x;
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x) const noexcept {
            return x * x;
        }
    };

    struct Pow : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x1, const float4 x2) const noexcept {
            return make_float4(powf(x1.x, x2.x), powf(x1.y, x2.y), powf(x1.z, x2.z), powf(x1.w, x2.w));
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x1, const __nv_bfloat162& x2) const noexcept {
            return make_bfloat162(powf(x1.x, x2.x), powf(x1.y, x2.y));
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x1, const __nv_half2& x2) const noexcept {
            return make_half2(powf(x1.x, x2.x), powf(x1.y, x2.y));
        }
        CXM_DEVICE
        float operator()(const float x1, const float x2) const noexcept {
            return powf(x1, x2);
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x1, const tlx::bfloat16 x2) const noexcept {
            return powf(static_cast<float>(x1), static_cast<float>(x2));
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x1, const tlx::half x2) const noexcept {
            return powf(static_cast<float>(x1), static_cast<float>(x2));
        }
    };

    struct Sqrt : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x) const noexcept {
            return make_float4(sqrtf(x.x), sqrtf(x.y), sqrtf(x.z), sqrtf(x.w));
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            return h2sqrt(x);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            return h2sqrt(x);
        }
        CXM_DEVICE
        float operator()(const float x) const noexcept {
            return sqrtf(x);
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            return hsqrt(static_cast<__nv_bfloat16>(x));
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x) const noexcept {
            return hsqrt(static_cast<__nv_half>(x));
        }
    };

    struct RSqrt : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x) const noexcept {
            return make_float4(rsqrtf(x.x), rsqrtf(x.y), rsqrtf(x.z), rsqrtf(x.w));
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            return h2rsqrt(x);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            return h2rsqrt(x);
        }
        CXM_DEVICE
        float operator()(const float x) const noexcept {
            return rsqrtf(x);
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            return hrsqrt(static_cast<__nv_bfloat16>(x));
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x) const noexcept {
            return hrsqrt(static_cast<__nv_half>(x));
        }
    };

    struct Log : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x) const noexcept {
            return make_float4(logf(x.x), logf(x.y), logf(x.z), logf(x.w));
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            return h2log(x);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            return h2log(x);
        }
        CXM_DEVICE
        float operator()(const float x) const noexcept {
            return logf(x);
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            return hlog(static_cast<__nv_bfloat16>(x));
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x) const noexcept {
            return hlog(static_cast<__nv_half>(x));
        }
    };

    struct Exp : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x) const noexcept {
            return make_float4(expf(x.x), expf(x.y), expf(x.z), expf(x.w));
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            return h2exp(x);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            return h2exp(x);
        }
        CXM_DEVICE
        float operator()(const float x) const noexcept {
            return expf(x);
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            return hexp(static_cast<__nv_bfloat16>(x));
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x) const noexcept {
            return hexp(static_cast<__nv_half>(x));
        }
    };

    struct Erf : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x) const noexcept {
            return make_float4(erff(x.x), erff(x.y), erff(x.z), erff(x.w));
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            return make_bfloat162(erff(x.x), erff(x.y));
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            return make_half2(erff(x.x), erff(x.y));
        }
        CXM_DEVICE
        float operator()(const float x) const noexcept {
            return erff(x);
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            return erff(static_cast<float>(x));
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x) const noexcept {
            return erff(static_cast<float>(x));
        }
    };

    struct Sin : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x) const noexcept {
            return make_float4(sinf(x.x), sinf(x.y), sinf(x.z), sinf(x.w));
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            return h2sin(x);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            return h2sin(x);
        }
        CXM_DEVICE
        float operator()(const float x) const noexcept {
            return sinf(x);
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            return hsin(static_cast<__nv_bfloat16>(x));
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x) const noexcept {
            return hsin(static_cast<__nv_half>(x));
        }
    };

    struct Cos : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x) const noexcept {
            return make_float4(cosf(x.x), cosf(x.y), cosf(x.z), cosf(x.w));
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            return h2cos(x);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            return h2cos(x);
        }
        CXM_DEVICE
        float operator()(const float x) const noexcept {
            return cosf(x);
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            return hcos(static_cast<__nv_bfloat16>(x));
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x) const noexcept {
            return hcos(static_cast<__nv_half>(x));
        }
    };

    struct Abs : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x) const noexcept {
            return make_float4(abs(x.x), abs(x.y), abs(x.z), abs(x.w));
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            return __habs2(x);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            return __habs2(x);
        }
        CXM_DEVICE
        float operator()(const float x) const noexcept {
            return abs(x);
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            return __habs(static_cast<__nv_bfloat16>(x));
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x) const noexcept {
            return __habs(static_cast<__nv_half>(x));
        }
    };

    struct Neg : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x) const noexcept {
            return make_float4(-x.x, -x.y, -x.z, -x.w);
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            return __hneg2(x);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            return __hneg2(x);
        }
        CXM_DEVICE
        float operator()(const float x) const noexcept {
            return -x;
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            return tlx::bfloat16(-1.f) * x;
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x) const noexcept {
            return tlx::half(-1.f) * x;
        }
    };

    struct Rcp : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x) const noexcept {
            return make_float4(1.f / x.x, 1.f / x.y, 1.f / x.z, 1.f / x.w);
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            return h2rcp(x);
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            return h2rcp(x);
        }
        CXM_DEVICE
        float operator()(const float x) const noexcept {
            return 1.f / x;
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            return 1.f / static_cast<float>(x);
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x) const noexcept {
            return 1.f / static_cast<float>(x);
        }
    };

    struct Sign : OpBase {
        CXM_DEVICE
        float4 operator()(const float4 x) const noexcept {
            return make_float4(
                x.x > 0.f ? 1.f : (x.x < 0.f ? -1.f : 0.f),
                x.y > 0.f ? 1.f : (x.y < 0.f ? -1.f : 0.f),
                x.z > 0.f ? 1.f : (x.z < 0.f ? -1.f : 0.f),
                x.w > 0.f ? 1.f : (x.w < 0.f ? -1.f : 0.f)
            );
        }
        CXM_DEVICE
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            const auto fx = static_cast<float>(x.x);
            const auto fy = static_cast<float>(x.y);
            return make_bfloat162(
                fx > 0.f ? 1.f : (fx < 0.f ? -1.f : 0.f),
                fy > 0.f ? 1.f : (fy < 0.f ? -1.f : 0.f)
            );
        }
        CXM_DEVICE
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            const float fx = __low2float(x);
            const float fy = __high2float(x);
            return make_half2(
                fx > 0.f ? 1.f : (fx < 0.f ? -1.f : 0.f),
                fy > 0.f ? 1.f : (fy < 0.f ? -1.f : 0.f)
            );
        }
        CXM_DEVICE
        float operator()(const float x) const noexcept {
            return x > 0.f ? 1.f : (x < 0.f ? -1.f : 0.f);
        }
        CXM_DEVICE
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            const auto fx = static_cast<float>(x);
            return fx > 0.f ? 1.f : (fx < 0.f ? -1.f : 0.f);
        }
        CXM_DEVICE
        tlx::half operator()(const tlx::half x) const noexcept {
            const auto fx = static_cast<float>(x);
            return fx > 0.f ? 1.f : (fx < 0.f ? -1.f : 0.f);
        }
    };

    struct Sum : OpBase {
        using acc = float;

        acc value = 0.f;

        CXM_DEVICE
        void operator()(const float4 x) noexcept {
            this->value += (x.x + x.y + x.z + x.w);
        }
        CXM_DEVICE
        void operator()(const __nv_bfloat162& x) noexcept {
            this->value += static_cast<float>(x.x + x.y);
        }
        CXM_DEVICE
        void operator()(const __nv_half2& x) noexcept {
            this->value += static_cast<float>(x.x + x.y);
        }

        CXM_DEVICE
        void operator()(const float x) noexcept {
            this->value += x;
        }
        CXM_DEVICE
        void operator()(const tlx::bfloat16 x) noexcept {
            this->value += static_cast<float>(x);
        }
        CXM_DEVICE
        void operator()(const tlx::half x) noexcept {
            this->value += static_cast<float>(x);
        }

        [[nodiscard]]
        CXM_DEVICE
        acc get() const noexcept {
            return this->value;
        }
    };

    struct Gt : OpBase {
        CXM_DEVICE
        int operator()(const float x, const float y) const noexcept {
            return x > y ? 1 : 0;
        }
        CXM_DEVICE
        int operator()(const tlx::bfloat16 x, const tlx::bfloat16 y) const noexcept {
            return x > y ? 1 : 0;
        }
        CXM_DEVICE
        int operator()(const tlx::half x, const tlx::half y) const noexcept {
            return x > y ? 1 : 0;
        }
    };

    struct Lt : OpBase {
        CXM_DEVICE
        int operator()(const float x, const float y) const noexcept {
            return x < y ? 1 : 0;
        }
        CXM_DEVICE
        int operator()(const tlx::bfloat16 x, const tlx::bfloat16 y) const noexcept {
            return x < y ? 1 : 0;
        }
        CXM_DEVICE
        int operator()(const tlx::half x, const tlx::half y) const noexcept {
            return x < y ? 1 : 0;
        }
    };

    struct Ge : OpBase {
        CXM_DEVICE
        int operator()(const float x, const float y) const noexcept {
            return x >= y ? 1 : 0;
        }
        CXM_DEVICE
        int operator()(const tlx::bfloat16 x, const tlx::bfloat16 y) const noexcept {
            return x >= y ? 1 : 0;
        }
        CXM_DEVICE
        int operator()(const tlx::half x, const tlx::half y) const noexcept {
            return x >= y ? 1 : 0;
        }
    };

    struct Le : OpBase {
        CXM_DEVICE
        int operator()(const float x, const float y) const noexcept {
            return x <= y ? 1 : 0;
        }
        CXM_DEVICE
        int operator()(const tlx::bfloat16 x, const tlx::bfloat16 y) const noexcept {
            return x <= y ? 1 : 0;
        }
        CXM_DEVICE
        int operator()(const tlx::half x, const tlx::half y) const noexcept {
            return x <= y ? 1 : 0;
        }
    };

    struct Eq : OpBase {
        CXM_DEVICE
        int operator()(const float x, const float y) const noexcept {
            return x == y ? 1 : 0;
        }
        CXM_DEVICE
        int operator()(const tlx::bfloat16 x, const tlx::bfloat16 y) const noexcept {
            return x == y ? 1 : 0;
        }
        CXM_DEVICE
        int operator()(const tlx::half x, const tlx::half y) const noexcept {
            return x == y ? 1 : 0;
        }
    };

    struct Neq : OpBase {
        CXM_DEVICE
        int operator()(const float x, const float y) const noexcept {
            return x != y ? 1 : 0;
        }
        CXM_DEVICE
        int operator()(const tlx::bfloat16 x, const tlx::bfloat16 y) const noexcept {
            return x != y ? 1 : 0;
        }
        CXM_DEVICE
        int operator()(const tlx::half x, const tlx::half y) const noexcept {
            return x != y ? 1 : 0;
        }
    };
} //namespace cortex::_fw::ops

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNEL_OPS_GEN_OPS_CUH