//
// Created by muham on 28.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_REINTERPRET_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_REINTERPRET_CUH

#include <CortexMind/detail/defines.hpp>
#include <tlx/float.hpp>
#include <cuda_fp16.h>

namespace cortex::_fw::nv {
    struct reinterpret {
        CXM_DEVICE
        float4* operator()(float* src) const noexcept {
            return reinterpret_cast<float4*>(src);
        }
        CXM_DEVICE
        const float4* operator()(const float* src) const noexcept {
            return reinterpret_cast<const float4*>(src);
        }

        CXM_DEVICE
        __nv_bfloat162* operator()(tlx::bfloat16* src) const noexcept {
            return reinterpret_cast<__nv_bfloat162*>(src);
        }
        CXM_DEVICE
        const __nv_bfloat162* operator()(const tlx::bfloat16* src) const noexcept {
            return reinterpret_cast<const __nv_bfloat162*>(src);
        }

        CXM_DEVICE
        __nv_half2* operator()(tlx::half* src) const noexcept {
            return reinterpret_cast<__nv_half2*>(src);
        }
        CXM_DEVICE
        const __nv_half2* operator()(const tlx::half* src) const noexcept {
            return reinterpret_cast<const __nv_half2*>(src);
        }
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_REINTERPRET_CUH