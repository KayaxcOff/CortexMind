//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_AS_STRING_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_AS_STRING_HPP

#include <CortexMind/framework/Tools/Errors/level.hpp>
#include <CortexMind/framework/Tools/Errors/type.hpp>
#include <string>

namespace cortex::_fw::errors {
    [[nodiscard]]
    std::string asString(LogLevel item);
    [[nodiscard]]
    std::string asString(ErrType item);
} //namespace cortex::_fw::errors

#endif //CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_AS_STRING_HPP