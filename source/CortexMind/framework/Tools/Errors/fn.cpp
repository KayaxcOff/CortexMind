//
// Created by muham on 3.12.2026.
//

#include "CortexMind/framework/Tools/Errors/fn.hpp"
#include <CortexMind/framework/Tools/ConsoleLog/w.hpp>
#include <CortexMind/framework/Tools/Errors/level.hpp>
#include <CortexMind/framework/Tools/Errors/string.hpp>

using namespace cortex::_fw::errors;

void cortex::_fw::ErrorFunction(const std::string &msg, const LogLevel level, const std::source_location &sloc) noexcept {
    const Level l(level);
    WLog(l.type()) << "[" << l.ToString() << "] | " << msg << "\n"
    << "[" << sloc.file_name() << "] : " << sloc.line();
    if (l.type() == LogLevel::kERROR) {
        std::exit(1);
    }
}