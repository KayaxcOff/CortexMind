//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNEL_OPS_GEN_OPS_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNEL_OPS_GEN_OPS_CUH

#include <CortexMind/framework/Engine/KernelOps/Virtual/base.cuh>
#include <tlx/float.hpp>
#include <cuda_fp16.h>

namespace cortex::_fw::ops {
    struct Add : OpBase {
        CXM_DH
        float4 operator()(const float4 x1, const float4 x2) const noexcept {
            return make_float4(x1.x + x2.x, x1.y + x2.y, x1.z + x2.z, x1.w + x2.w);
        }
        CXM_DH
        __nv_bfloat162 operator()(const __nv_bfloat162& x1, const __nv_bfloat162& x2) const noexcept {
            return __hadd2(x1, x2);
        }
        CXM_DH
        __nv_half2 operator()(const __nv_half2& x1, const __nv_half2& x2) const noexcept {
            return __hadd2(x1, x2);
        }
        CXM_DH
        float operator()(const float x1, const float x2) const noexcept {
            return x1 + x2;
        }
        CXM_DH
        tlx::bfloat16 operator()(const tlx::bfloat16 x1, const tlx::bfloat16 x2) const noexcept {
            return x1 + x2;
        }
        CXM_DH
        tlx::half operator()(const tlx::half x1, const tlx::half& x2) const noexcept {
            return x1 + x2;
        }
    };

    struct Sub : OpBase {
        CXM_DH
        float4 operator()(const float4 x1, const float4 x2) const noexcept {
            return make_float4(x1.x - x2.x, x1.y - x2.y, x1.z - x2.z, x1.w - x2.w);
        }
        CXM_DH
        __nv_bfloat162 operator()(const __nv_bfloat162& x1, const __nv_bfloat162& x2) const noexcept {
            return __hsub2(x1, x2);
        }
        CXM_DH
        __nv_half2 operator()(const __nv_half2& x1, const __nv_half2& x2) const noexcept {
            return __hsub2(x1, x2);
        }
        CXM_DH
        float operator()(const float x1, const float x2) const noexcept {
            return x1 - x2;
        }
        CXM_DH
        tlx::bfloat16 operator()(const tlx::bfloat16 x1, const tlx::bfloat16 x2) const noexcept {
            return x1 - x2;
        }
        CXM_DH
        tlx::half operator()(const tlx::half x1, const tlx::half& x2) const noexcept {
            return x1 - x2;
        }
    };

    struct Mul : OpBase {
        CXM_DH
        float4 operator()(const float4 x1, const float4 x2) const noexcept {
            return make_float4(x1.x * x2.x, x1.y * x2.y, x1.z * x2.z, x1.w * x2.w);
        }
        CXM_DH
        __nv_bfloat162 operator()(const __nv_bfloat162& x1, const __nv_bfloat162& x2) const noexcept {
            return __hmul2(x1, x2);
        }
        CXM_DH
        __nv_half2 operator()(const __nv_half2& x1, const __nv_half2& x2) const noexcept {
            return __hmul2(x1, x2);
        }
        CXM_DH
        float operator()(const float x1, const float x2) const noexcept {
            return x1 * x2;
        }
        CXM_DH
        tlx::bfloat16 operator()(const tlx::bfloat16 x1, const tlx::bfloat16 x2) const noexcept {
            return x1 * x2;
        }
        CXM_DH
        tlx::half operator()(const tlx::half x1, const tlx::half& x2) const noexcept {
            return x1 * x2;
        }
    };

    struct Div : OpBase {
        CXM_DH
        float4 operator()(const float4 x1, const float4 x2) const noexcept {
            return make_float4(x1.x / x2.x, x1.y / x2.y, x1.z / x2.z, x1.w / x2.w);
        }
        CXM_DH
        __nv_bfloat162 operator()(const __nv_bfloat162& x1, const __nv_bfloat162& x2) const noexcept {
            return __h2div(x1, x2);
        }
        CXM_DH
        __nv_half2 operator()(const __nv_half2& x1, const __nv_half2& x2) const noexcept {
            return __h2div(x1, x2);
        }
        CXM_DH
        float operator()(const float x1, const float x2) const noexcept {
            return x1 / x2;
        }
        CXM_DH
        tlx::bfloat16 operator()(const tlx::bfloat16 x1, const tlx::bfloat16 x2) const noexcept {
            return x1 / x2;
        }
        CXM_DH
        tlx::half operator()(const tlx::half x1, const tlx::half& x2) const noexcept {
            return x1 / x2;
        }
    };

    struct Square : OpBase {
        CXM_DH
        float4 operator()(const float4 x) const noexcept {
            return make_float4(x.x * x.x, x.y * x.y, x.z * x.z, x.w * x.w);
        }
        CXM_DH
        __nv_bfloat162 operator()(const __nv_bfloat162& x) const noexcept {
            return __hmul2(x, x);
        }
        CXM_DH
        __nv_half2 operator()(const __nv_half2& x) const noexcept {
            return __hmul2(x, x);
        }
        CXM_DH
        float operator()(const float x) const noexcept {
            return x * x;
        }
        CXM_DH
        tlx::bfloat16 operator()(const tlx::bfloat16 x) const noexcept {
            return x * x;
        }
        CXM_DH
        tlx::half operator()(const tlx::half x) const noexcept {
            return x * x;
        }
    };
} //namespace cortex::_fw::ops

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNEL_OPS_GEN_OPS_CUH