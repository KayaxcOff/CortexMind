//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_AS_STRING_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_AS_STRING_HPP

#include <CortexMind/framework/Tools/Errors/level.hpp>
#include <CortexMind/framework/Tools/Errors/type.hpp>
#include <tlx/string.hpp>

namespace cortex::_fw::errors {
    [[nodiscard]]
    tlx::vstring as_string(LogLevel item);
    [[nodiscard]]
    tlx::vstring as_string(ErrType item);
} //namespace cortex::_fw::errors

#endif //CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_AS_STRING_HPP