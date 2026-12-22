//
// Created by muham on 22.12.2026.
//

#include "CortexMind/framework/Net/layer.hpp"

using namespace cortex::_fw;
using namespace cortex;

LayerBase::LayerBase(const char *name, const LayerMode mode) : m_name(name, std::strlen(name)) {
    this->m_mode = mode;
}

LayerBase::~LayerBase() = default;

void LayerBase::TrainMode() noexcept {
    this->m_mode = LayerMode::kTRAIN;
}

void LayerBase::EvalMode() noexcept {
    this->m_mode = LayerMode::kEVAL;
}

LayerMode LayerBase::mode() const noexcept {
    return this->m_mode;
}

std::string LayerBase::ToString() const {
    return this->m_name.str();
}