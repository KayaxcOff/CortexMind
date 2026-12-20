//
// Created by muham on 20.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_SET_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_SET_CUH

#include <tlx/concepts.hpp>
#include <tlx/float.hpp>

namespace cortex::_fw::nv {
    void set(float* __restrict__ dst, float value, std::size_t N) noexcept;
    void set(tlx::bfloat16* __restrict__ dst, float value, std::size_t N) noexcept;
    void set(tlx::half* __restrict__ dst, float value, std::size_t N) noexcept;
    void set(std::int32_t* __restrict__ dst, float value, std::size_t N) noexcept;
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_SET_CUH