//
// Created by muham on 19.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_CAST_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_CAST_CUH

#include <CortexMind/detail/defines.hpp>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace cortex::_fw::kernels {
    template<typename To, typename From>
    CXM_DEVICE
    CXM_FINLINE
    To convert(From value) {
        return static_cast<To>(value);
    }

    template<>
    CXM_DEVICE
    CXM_FINLINE
    __nv_bfloat16 convert<__nv_bfloat16, tlx::half>(const tlx::half value) {
        return __float2bfloat16_rn(static_cast<float>(value));
    }

    template<>
    CXM_DEVICE
    CXM_FINLINE
    __half convert<__half, float>(const float value) {
        return __float2half_rn(value);
    }

    template<>
    CXM_DEVICE
    CXM_FINLINE
    __nv_bfloat16 convert<__nv_bfloat16, float>(const float value) {
        return __float2bfloat16_rn(value);
    }

    template<>
    CXM_DEVICE
    CXM_FINLINE
    __half convert<__half, std::int32_t>(const std::int32_t value) {
        return __int2half_rn(value);
    }

    template<>
    CXM_DEVICE
    CXM_FINLINE
    __nv_bfloat16 convert<__nv_bfloat16, std::int32_t>(const std::int32_t value) {
        return __int2bfloat16_rn(value);
    }

    template<>
    CXM_DEVICE
    CXM_FINLINE
    __nv_bfloat16 convert<__nv_bfloat16, __half>(const __half value) {
        return __float2bfloat16_rn(__half2float(value));
    }

    template<>
    CXM_DEVICE
    CXM_FINLINE
    __half convert<__half, __nv_bfloat16>(const __nv_bfloat16 value) {
        return __float2half_rn(__bfloat162float(value));
    }

    template<>
    CXM_DEVICE
    CXM_FINLINE
    float convert<float, __half>(const __half value) {
        return __half2float(value);
    }

    template<>
    CXM_DEVICE
    CXM_FINLINE
    float convert<float, __nv_bfloat16>(const __nv_bfloat16 value) {
        return __bfloat162float(value);
    }

    template<>
    CXM_DEVICE
    CXM_FINLINE
    std::int32_t convert<std::int32_t, __half>(const __half value) {
        return __half2int_rz(value);
    }

    template<>
    CXM_DEVICE
    CXM_FINLINE
    std::int32_t convert<std::int32_t, __nv_bfloat16>(const __nv_bfloat16 value) {
        return __bfloat162int_rz(value);
    }

    template<>
    CXM_DEVICE
    CXM_FINLINE
    std::int32_t convert<std::int32_t, float>(const float value) {
        return __float2int_rz(value);
    }

    template<typename Dst, typename Src>
    CXM_GLOBAL
    void cast(Dst* dst, const Src* src, const std::size_t size) {
        const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

        const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;

        for (std::size_t i = index; i < size; i += stride) {
            dst[i] = convert<Dst>(src[i]);
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_CAST_CUH