//
// Created by muham on 3.12.2026.
//

#include "CortexMind/framework/Tools/Errors/fn.hpp"
#include <CortexMind/framework/Tools/ConsoleLog/w.hpp>
#include <CortexMind/framework/Tools/Errors/string.hpp>
#include <string_view>

using namespace cortex::_fw::errors;

namespace {
    [[nodiscard]]
    std::string_view trimFile(const char *name) {
        std::string_view path = name;

        constexpr std::string_view target = "CortexMind/";

        const auto pos = path.find(target);

        if (pos != std::string_view::npos) {
            return path.substr(pos);
        }

        return path.data();
    }
} //unnamed namespace

void cortex::_fw::errors::error_fn(const bool cond, const char* msg, const LogLevel level, const std::source_location &sloc) {
    if (cond) {
        WLog(level) << "[" << as_string(level) << "] : " << msg << "\n" <<
        "[" << trimFile(sloc.file_name()) << "] | " << sloc.line() << std::endl;
        if (level == LogLevel::kERROR) {
            std::abort();
        }
    }
}
