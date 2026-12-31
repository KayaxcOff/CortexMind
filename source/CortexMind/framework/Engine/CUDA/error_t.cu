//
// Created by muham on 31.12.2026.
//

#include "CortexMind/framework/Engine/CUDA/error_t.cuh"

using namespace cortex::_fw::nv;

error_t::error_t(const cudaError_t err) {
    this->m_value = err;
}

cudaError_t error_t::type() const noexcept {
    return this->m_value;
}

std::string error_t::ToString() const {
    return cudaGetErrorString(this->m_value);
}