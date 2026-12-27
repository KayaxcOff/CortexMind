//
// Created by muham on 20.12.2026.
//

#include "CortexMind/framework/Engine/CUDA/set.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
    template <typename T>
    __device__ __forceinline__
    T convert(float value) noexcept {
        return static_cast<T>(value);
    }

    template <>
    __device__ __forceinline__
    float convert<float>(const float value) noexcept {
        return value;
    }

    template <>
    __device__ __forceinline__
    __nv_bfloat16 convert<__nv_bfloat16>(const float value) noexcept {
        return __float2bfloat16(value);
    }

    template <>
    __device__ __forceinline__
    __half convert<__half>(const float value) noexcept {
        return __float2half(value);
    }

    template <>
    __device__ __forceinline__
    std::int32_t convert<std::int32_t>(const float value) noexcept {
        return __float2int_rz(value);
    }

    template <typename T>
    __global__ void set_kernel(T* __restrict__ dst, const float value, const std::size_t N) {
        const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

        const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;

        const T converted = convert<T>(value);

        for (std::size_t i = tid; i < N; i += stride) {
            dst[i] = converted;
        }
    }

    constexpr unsigned int kBlockSize = 256;
    constexpr unsigned int kMaxBlocks = 65535;

    unsigned int get_num_blocks(const std::size_t N) noexcept {
        const std::size_t num_blocks = (N + kBlockSize - 1) / kBlockSize;

        return static_cast<unsigned int>(num_blocks < kMaxBlocks ? num_blocks : kMaxBlocks);
    }

    template <typename T>
    void set_impl(T* __restrict__ dst, const float value, const std::size_t N) noexcept {
        if (N == 0) {
            return;
        }

        const unsigned int num_blocks = get_num_blocks(N);

        set_kernel<T><<<num_blocks, kBlockSize>>>(dst, value, N);
    }
} //unnamed namespace

void cortex::_fw::nv::set(float* dst, const float value, const std::size_t N) noexcept {
    set_impl(dst, value, N);
}

void cortex::_fw::nv::set(tlx::bfloat16* dst, const float value, const std::size_t N) noexcept {
    auto* __restrict__ ptr = reinterpret_cast<__nv_bfloat16*>(dst);

    set_impl(ptr, value, N);
}

void cortex::_fw::nv::set(tlx::half* dst, const float value, const std::size_t N) noexcept {
    auto* __restrict__ ptr = reinterpret_cast<__half*>(dst);

    set_impl(ptr, value, N);
}

void cortex::_fw::nv::set(std::int32_t* dst, const float value, const std::size_t N) noexcept {
    set_impl(dst, value, N);
}