//
// Created by muham on 5.12.2026.
//

#include "CortexMind/framework/Storage/storage.hpp"
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Memory/forge.cuh>
    #include <CortexMind/framework/Memory/transform.cuh>
#else //#if CXM_IS_CUDA_AVAILABLE
    #include <cstring>
#endif //#if CXM_IS_CUDA_AVAILABLE #else
#include <CortexMind/framework/Memory/mem.hpp>
#include <CortexMind/framework/Tools/Except/helper.hpp>
#include <tlx/utility.hpp>
#include <utility>

using namespace cortex::_fw;

namespace {
    constexpr std::size_t kMemorySize = 2ULL * 1024 * 1024 * 1024;
    constexpr std::size_t kAlignment = 32;

    inline TrackedMem mem(kMemorySize);
    #if CXM_IS_CUDA_AVAILABLE
        inline ForgeChunk forge(kMemorySize);
    #endif //#if CXM_IS_CUDA_AVAILABLE
} //unnamed namespace

TensorStorage::TensorStorage() {
    this->m_data = nullptr;
    this->m_size = 0;
}

TensorStorage::TensorStorage(const std::size_t size, const DeviceType dev) : m_device(dev) {
    CXM_EXIT_IF(size == 0, "Storage's size is zero");
    CXM_EXIT_IF(dev == DeviceType::kUNK, "Device must be known");

    this->m_size = size;

    if (dev == DeviceType::kHOST) {
        this->m_data = mem.allocate(size, kAlignment);
    } else {
        #if CXM_IS_CUDA_AVAILABLE
            this->m_data = forge.allocate(size, kAlignment);
        #else //#if CXM_IS_CUDA_AVAILABLE
            CXM_EXIT_IF(true, "Device can't be CUDA")
        #endif //#if CXM_IS_CUDA_AVAILABLE #else
    }
}

TensorStorage::TensorStorage(const std::byte *_data, const std::size_t size, const DeviceType dev) : m_device(dev) {
    CXM_EXIT_IF(size == 0, "Storage's size is zero");
    CXM_EXIT_IF(dev == DeviceType::kUNK, "Device must be known");

    this->m_size = size;

    #if CXM_IS_CUDA_AVAILABLE
        if (dev == DeviceType::kHOST) {
            this->m_data = mem.allocate(size, kAlignment);
            transform::copy_h2h(this->m_data, _data, size);
        } else {
            this->m_data = forge.allocate(size, kAlignment);
            transform::copy_d2d(this->m_data, _data, size);
        }
    #else //#if CXM_IS_CUDA_AVAILABLE
        if (dev == DeviceType::kHOST) {
            this->m_data = mem.allocate(size);
            std::memcpy(this->m_data, _data, size);
        } else {
            CXM_EXIT_IF(true, "Device can't be CUDA")
        }
    #endif //#if CXM_IS_CUDA_AVAILABLE
}

TensorStorage::TensorStorage(TensorStorage &&other) noexcept {
    this->m_data = nullptr;
    this->m_size = 0;

    if (this != &other) {
        move(std::move(other));
    }
}

TensorStorage::~TensorStorage() {
    release();
}

std::byte *TensorStorage::data() noexcept {
    return this->m_data;
}

const std::byte *TensorStorage::data() const noexcept {
    return this->m_data;
}

std::size_t TensorStorage::size() const noexcept {
    return this->m_size;
}

bool TensorStorage::isEmpty() const noexcept {
    return this->m_size == 0;
}

bool TensorStorage::isValid() const noexcept {
    return this->m_data != nullptr;
}

DeviceType TensorStorage::device() const noexcept {
    return this->m_device.type();
}

TensorStorage TensorStorage::clone() const noexcept {
    return {data(), size(), device()};
}

void TensorStorage::move(TensorStorage &&other) noexcept {
    this->m_data = tlx::exchange(other.m_data, nullptr);
    this->m_device = tlx::exchange(other.m_device, TensorDevice());
    this->m_size = tlx::exchange(other.m_size, 0);
}

void TensorStorage::release() {
    if (this->m_data != nullptr) {
        if (device() == DeviceType::kHOST) {
            mem.deallocate(this->m_data);
            this->m_data = nullptr;
        } else {
            #if CXM_IS_CUDA_AVAILABLE
                forge.deallocate(this->m_data);
                this->m_data = nullptr;
            #endif //#if CXM_IS_CUDA_AVAILABLE
        }
    }
    this->m_size = 0;
    this->m_device = TensorDevice();
}