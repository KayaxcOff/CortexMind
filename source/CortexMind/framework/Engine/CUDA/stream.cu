//
// Created by muham on 29.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/stream.cuh"
#include <CortexMind/framework/Tools/Errors/fn.cuh>
#include <tlx/utility.hpp>

using namespace cortex::_fw::nv;

stream::stream() : m_value(nullptr) {
    CXM_CUDA_EXIT_IF(cudaStreamCreate(&this->m_value), "Creating stream has failed");
}

stream::stream(stream &&other) noexcept {
    this->m_value = tlx::exchange(other.m_value, nullptr);
}

stream::~stream() {
    CXM_CUDA_EXIT_IF(cudaStreamDestroy(this->m_value), "Destroying stream has failed");
}

void stream::synchronize() const noexcept {
    CXM_CUDA_EXIT_IF(cudaStreamSynchronize(this->m_value), "Synchronizing stream has failed");
}