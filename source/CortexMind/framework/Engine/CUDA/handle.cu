//
// Created by muham on 27.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/handle.cuh"
#include <CortexMind/framework/Tools/Errors/fn.cuh>

using namespace cortex::_fw::nv;

handle::handle() : m_value(nullptr) {
    CXM_CUBLAS_EXIT_IF(cublasCreate_v2(&this->m_value), "Creating cuBLAS handle has failed");
}

handle::handle(const cudaStream_t &s) : m_value(nullptr) {
    CXM_CUBLAS_EXIT_IF(cublasCreate_v2(&this->m_value), "Creating cuBLAS handle has failed");
    CXM_CUBLAS_EXIT_IF(cublasSetPointerMode_v2(this->m_value, CUBLAS_POINTER_MODE_DEVICE), "Setting pointer mode failed");

    if (s != nullptr) {
        CXM_CUBLAS_EXIT_IF(cublasSetStream_v2(this->m_value, s), "Setting stream failed");
    }
}

handle::handle(handle &&other) noexcept {
    if (this != &other) {
        this->m_value = other.m_value;
        other.m_value = nullptr;
    }
}

handle::~handle() {
    CXM_CUBLAS_EXIT_IF(cublasDestroy_v2(this->m_value), "Destroying cuBLAS handle has failed");
}