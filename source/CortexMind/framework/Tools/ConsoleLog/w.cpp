//
// Created by muham on 21.11.2026.
//

#include "CortexMind/framework/Tools/ConsoleLog/w.hpp"
#include <CortexMind/framework/Tools/ConsoleLog/ansi.hpp>
#include <iostream>

using namespace cortex::_fw::errors;
using namespace cortex::_fw;

WLog::WLog(const LogLevel level) : m_os(std::cout) {
    this->m_os << ansi(level);
}

WLog::~WLog() {
    this->m_os << ansi(LogLevel::kRESET);
}