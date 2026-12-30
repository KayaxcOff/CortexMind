//
// Created by muham on 30.12.2026.
//

#include "CortexMind/framework/Tools/Except/log_level.hpp"
#include <CortexMind/framework/Tools/Except/string.hpp>

using namespace cortex::_fw;

LogLevel::LogLevel(const Level level) {
    this->m_value = level;
}

LogLevel::~LogLevel() = default;

Level LogLevel::type() const noexcept {
    return this->m_value;
}

std::string LogLevel::ToString() const noexcept {
    return String(this->m_value);
}