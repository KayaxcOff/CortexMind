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
        using vector_type = float4;
        using scalar_type = float;
        static constexpr std::size_t size = 4;
    };

    template<>
    struct DevTraits<tlx::bfloat16> {
        using vector_type = __nv_bfloat162;
        using scalar_type = tlx::bfloat16;
        static constexpr std::size_t size = 2;
    };

    template<>
    struct DevTraits<tlx::half> {
        using vector_type = __nv_half2;
        using scalar_type = tlx::half;
        static constexpr std::size_t size = 2;
    };

    template<>
    struct DevTraits<std::int32_t> {
        using vector_type = int4;
        using scalar_type = std::int32_t;
        static constexpr std::size_t size = 4;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_TRAITS_CUH