//
// Created by muham on 13.11.2026.
//

#include "CortexMind/framework/Engine/AVX2/mask-runtime.hpp"

using namespace cortex::_fw::avx2;

mask::mask(const std::size_t size) {
    this->m_size = size;
}

mask::~mask() = default;

std::size_t mask::size() const noexcept {
    return this->m_size;
}