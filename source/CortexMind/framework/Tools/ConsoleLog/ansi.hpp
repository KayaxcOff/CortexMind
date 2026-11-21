//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_CONSOLE_LOG_ANSI_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_CONSOLE_LOG_ANSI_HPP

#include <CortexMind/framework/Tools/Errors/level.hpp>
#include <tlx/string.hpp>

namespace cortex::_fw {
    [[nodiscard]]
    tlx::vstring ansi(errors::LogLevel level);
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TOOLS_CONSOLE_LOG_ANSI_HPP