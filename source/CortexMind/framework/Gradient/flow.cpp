//
// Created by muham on 29.11.2026.
//

#include "CortexMind/framework/Gradient/flow.hpp"

using namespace cortex::_fw::meta;

GradientFlow::GradientFlow(const char *name) : m_name(name, std::strlen(name)) {}

GradientFlow::~GradientFlow() = default;

std::string GradientFlow::ToString() const {
    return this->m_name.str();
}