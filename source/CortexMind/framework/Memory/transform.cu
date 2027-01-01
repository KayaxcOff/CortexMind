//
// Created by muham on 28.11.2026.
//

#include "CortexMind/framework/Memory/transform.cuh"
#include <CortexMind/framework/Tools/Except/helper.hpp>
#include <cuda_runtime.h>

namespace cortex::_fw::nv {
    constexpr auto HOST_TO_DEVICE = cudaMemcpyHostToDevice;
    constexpr auto DEVICE_TO_HOST = cudaMemcpyDeviceToHost;
    constexpr auto DEVICE_TO_DEVICE = cudaMemcpyDeviceToDevice;

    void memcpy(void *dst, const void *src, const std::size_t size, const cudaMemcpyKind kind) noexcept {
        CXM_CUDA_EXIT_IF(cudaMemcpy(dst, src, size, kind));
    }
} //namespace cortex::_fw::nv

using namespace cortex::_fw;

void transform::upload(void *dst, const void *src, const std::size_t size) noexcept {
    nv::memcpy(dst, src, size, nv::HOST_TO_DEVICE);
}

void transform::download(void *dst, const void *src, const std::size_t size) noexcept {
    nv::memcpy(dst, src, size, nv::DEVICE_TO_HOST);
}

void transform::copy_h2h(void *dst, const void *src, const std::size_t size) noexcept {
    std::memcpy(dst, src, size);
}

void transform::copy_d2d(void *dst, const void *src, const std::size_t size) noexcept {
    nv::memcpy(dst, src, size, nv::DEVICE_TO_DEVICE);
}