//
// Created by muham on 29.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/stream.cuh"
#include <CortexMind/framework/Tools/Errors/functions.cuh>
#include <tlx/utility.hpp>

using namespace cortex::_fw::nv;

stream::stream() : m_value(nullptr) {
    errors::exitIf(cudaStreamCreate(&this->m_value));
}

stream::stream(stream &&other) noexcept {
    this->m_value = tlx::exchange(other.m_value, nullptr);
}

stream::~stream() {
    errors::exitIf(cudaStreamDestroy(this->m_value));
}

void stream::synchronize() const noexcept {
    errors::exitIf(cudaStreamSynchronize(this->m_value));
}