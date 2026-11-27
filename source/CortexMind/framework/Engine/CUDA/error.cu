//
// Created by muham on 27.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/error.cuh"

using namespace cortex::_fw::nv;

error::error(const cudaError_t err) : m_value(err) {}

error::~error() = default;

cudaError_t error::code() const noexcept {
    return this->m_value;
}

bool error::isSuccess() const noexcept {
    return this->m_value == cudaSuccess;
}

std::string error::ToString() const {
    return cudaGetErrorString(this->m_value);
}