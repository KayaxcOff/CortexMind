//
// Created by muham on 28.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_TRAITS_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_TRAITS_CUH

#include <tlx/concepts.hpp>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace cortex::_fw::nv {
    template<tlx::ttype_like T>
    struct DevTraits;

    template<>
    struct DevTraits<float> {
        using vec = float4;
        using type = float;
    };

    template<>
    struct DevTraits<tlx::bfloat16> {
        using vec = __nv_bfloat162;
        using type = tlx::bfloat16;
    };

    template<>
    struct DevTraits<tlx::half> {
        using vec = __nv_half2;
        using type = tlx::half;
    };

    template<>
    struct DevTraits<std::int32_t> {
        using vec = int4;
        using type = std::int32_t;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_TRAITS_CUH