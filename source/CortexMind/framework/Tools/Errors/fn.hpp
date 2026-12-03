//
// Created by muham on 3.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FN_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FN_HPP

#include <CortexMind/framework/Tools/Errors/level.hpp>
#include <tlx/string.hpp>
#include <source_location>

namespace cortex::_fw::errors {
    void error_fn(bool cond, tlx::vstring msg, LogLevel level, const std::source_location& sloc = std::source_location::current());
} //namespace cortex::_fw::errors

#endif //CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FN_HPP