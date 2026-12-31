//
// Created by muham on 27.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/handle.cuh"
#include <CortexMind/framework/Tools/Except/helper.hpp>

using namespace cortex::_fw::nv;

handle::handle() : m_value(nullptr) {
    cublasCreate_v2(&this->m_value);
}

handle::handle(const cudaStream_t &s) : m_value(nullptr) {
    cublasCreate_v2(&this->m_value);
    cublasSetPointerMode_v2(this->m_value, CUBLAS_POINTER_MODE_DEVICE);

    if (s != nullptr) {
        cublasSetStream_v2(this->m_value, s);
    }
}

handle::handle(handle &&other) noexcept {
    if (this != &other) {
        this->m_value = other.m_value;
        other.m_value = nullptr;
    }
}

handle::~handle() {
    cublasDestroy_v2(this->m_value);
}