//
// Created by muham on 28.11.2026.
//

#include "CortexMind/framework/Memory/transform.cuh"
#include <cuda_runtime.h>

using namespace cortex::_fw;

namespace {
    constexpr auto kH2D = cudaMemcpyHostToDevice;
    constexpr auto kD2D = cudaMemcpyDeviceToHost;
    constexpr auto kD2H = cudaMemcpyDeviceToDevice;
} //unnamed namespace

void transform::upload(void *dst, const void *src, const std::size_t size) noexcept {
    cudaMemcpy(dst, src, size, kH2D);
}

void transform::download(void *dst, const void *src, const std::size_t size) noexcept {
    cudaMemcpy(dst, src, size, kD2H);
}

void transform::copy_h2h(void *dst, const void *src, const std::size_t size) noexcept {
    std::memcpy(dst, src, size);
}

void transform::copy_d2d(void *dst, const void *src, const std::size_t size) noexcept {
    cudaMemcpy(dst, src, size, kD2D);
}