//
// Created by muham on 3.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FN_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FN_HPP

#include <CortexMind/framework/Tools/Errors/level.hpp>
#include <source_location>
#include <string>

namespace cortex::_fw {
    void ErrorFunction(const std::string& msg, LogLevel level, const std::source_location& sloc = std::source_location::current()) noexcept;
} //namespace cortex::_fw::errors

#define CXM_EXIT_IF(cond, msg)                                                                           \
    do {                                                                                                 \
        if(cond) [[unlikely]] {                                                                          \
            ::cortex::_fw::ErrorFunction((msg), (::cortex::_fw::errors::LogLevel::kERROR));   \
        }                                                                                                \
    } while (0)

#define CXM_WARN_IF(cond, msg) \
    do {                                                                                                 \
        if(cond) [[unlikely]] {                                                                          \
            ::cortex::_fw::ErrorFunction((msg), (::cortex::_fw::errors::LogLevel::kWARNING)); \
        }                                                                                                \
    } while (0)

#endif //CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FN_HPP