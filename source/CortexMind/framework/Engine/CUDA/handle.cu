//
// Created by muham on 27.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/handle.cuh"
#include <CortexMind/framework/Tools/Errors/functions.cuh>

using namespace cortex::_fw::nv;

handle::handle() : m_value(nullptr) {
    errors::exitIf(cublasCreate_v2(&this->m_value), "Creating cuBLAS handle has failed");
}

handle::handle(handle &&other) noexcept {
    if (this != &other) {
        this->m_value = other.m_value;
        other.m_value = nullptr;
    }
}

handle::~handle() {
    errors::exitIf(cublasDestroy_v2(this->m_value), "Destroying cuBLAS handle has failed");
}