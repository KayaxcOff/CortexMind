//
// Created by muham on 21.11.2026.
//

#include "CortexMind/framework/Tools/Errors/functions.hpp"
#include <CortexMind/framework/Tools/ConsoleLog/terminal.hpp>
#include <CortexMind/framework/Tools/ConsoleLog/w.hpp>
#include <CortexMind/framework/Tools/Errors/as_string.hpp>

using namespace cortex::_fw::errors;
using namespace cortex::_fw;

void errors::exitIf(const bool condition, const char *message, const LogLevel level, const std::source_location &loc) {
    if (condition) {
        Terminal t;
        t.Init();
        WLog(level) <<
        "[" << as_string(level) << "]" <<
        message <<
        '\n' <<
        "[" << loc.file_name() << "]" << " | " << loc.line() << std::endl;
        if (level == LogLevel::kERROR) {
            std::abort();
        }
    }
}

void errors::exitIf(const bool condition, const ErrType err, const LogLevel level, const std::source_location &loc) {
    if (condition) {
        Terminal t;
        t.Init();
        WLog(level) <<
        "[" << as_string(level) << "]" <<
        as_string(err) <<
        '\n' <<
        "[" << loc.file_name() << "]" << " | " << loc.line() << std::endl;
        if (level == LogLevel::kERROR) {
            std::abort();
        }
    }
}