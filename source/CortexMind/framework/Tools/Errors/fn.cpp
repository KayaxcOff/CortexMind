//
// Created by muham on 3.12.2026.
//

#include "CortexMind/framework/Tools/Errors/fn.hpp"
#include <CortexMind/framework/Tools/ConsoleLog/w.hpp>
#include <CortexMind/framework/Tools/Errors/string.hpp>
#include <string_view>

using namespace cortex::_fw::errors;

void cortex::_fw::errors::error_fn(const bool cond, const std::string& msg, const LogLevel level, const std::source_location &sloc) {
    if (cond) {
        WLog(level) << "[" << asString(level) << "] : " << msg << "\n" <<
        "[" << sloc.file_name() << "] | " << sloc.line() << std::endl;
        if (level == LogLevel::kERROR) {
            std::abort();
        }
    }
}
