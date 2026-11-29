//
// Created by muham on 27.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/handle.cuh"
#include <CortexMind/framework/Engine/CUDA/stream.cuh>
#include <tlx/utility.hpp>

using namespace cortex::_fw::nv;

handle &handle::operator=(handle &&other) noexcept {
    if (this != &other) {
        this->m_value = tlx::exchange(other.m_value, nullptr);
    }
    return *this;
}

stream &stream::operator=(stream &&other) noexcept {
    if (this != &other) {
        this->m_value = tlx::exchange(other.m_value, nullptr);
    }
    return *this;
}