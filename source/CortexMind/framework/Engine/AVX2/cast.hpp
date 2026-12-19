//
// Created by muham on 15.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_CAST_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_CAST_HPP

#include <tlx/float.hpp>

namespace cortex::_fw::avx2 {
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
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_CAST_HPP