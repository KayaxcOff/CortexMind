//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FUNCTIONS_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FUNCTIONS_HPP

#include <CortexMind/framework/Tools/Errors/level.hpp>
#include <CortexMind/framework/Tools/Errors/type.hpp>
#include <source_location>

namespace cortex::_fw::errors {
    void exitIf(bool condition, const char* message, LogLevel level = LogLevel::kERROR, const std::source_location& loc = std::source_location::current());
    void exitIf(bool condition, ErrType err, LogLevel level = LogLevel::kERROR, const std::source_location& loc = std::source_location::current());
} //namespace cortex::_fw::errors

#endif //CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FUNCTIONS_HPP