//
// Created by muham on 29.12.2026.
//

#include "CortexMind/framework/Tools/Errors/level.hpp"
#include <CortexMind/framework/Tools/Errors/string.hpp>

using namespace cortex::_fw;

Level::Level(const LogLevel level) {
    this->m_level = level;
}

Level::~Level() = default;

LogLevel Level::type() const noexcept {
    return this->m_level;
}

std::string Level::ToString() const noexcept {
    return asString(this->m_level);
}