//
// Created by muham on 19.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_CAST_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_CAST_CUH

#include <tlx/float.hpp>
#include <cstdint>

namespace cortex::_fw::nv {
    struct cast {
        void operator()(float* dst, const tlx::bfloat16* src, std::size_t size) const noexcept;
        void operator()(float* dst, const tlx::half* src, std::size_t size) const noexcept;
        void operator()(float* dst, const std::int32_t* src, std::size_t size) const noexcept;
        void operator()(float* dst, const float* src, std::size_t size) const noexcept;

        void operator()(tlx::bfloat16* dst, const float* src, std::size_t size) const noexcept;
        void operator()(tlx::bfloat16* dst, const tlx::half* src, std::size_t size) const noexcept;
        void operator()(tlx::bfloat16* dst, const std::int32_t* src, std::size_t size) const noexcept;
        void operator()(tlx::bfloat16* dst, const tlx::bfloat16* src, std::size_t size) const noexcept;

        void operator()(tlx::half* dst, const float* src, std::size_t size) const noexcept;
        void operator()(tlx::half* dst, const tlx::bfloat16* src, std::size_t size) const noexcept;
        void operator()(tlx::half* dst, const std::int32_t* src, std::size_t size) const noexcept;
        void operator()(tlx::half* dst, const tlx::half* src, std::size_t size) const noexcept;

        void operator()(std::int32_t* dst, const float* src, std::size_t size) const noexcept;
        void operator()(std::int32_t* dst, const tlx::bfloat16* src, std::size_t size) const noexcept;
        void operator()(std::int32_t* dst, const tlx::half* src, std::size_t size) const noexcept;
        void operator()(std::int32_t* dst, const std::int32_t* src, std::size_t size) const noexcept;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_CAST_CUH