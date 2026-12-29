//
// Created by muham on 21.11.2026.
//

#include "CortexMind/framework/Tools/Errors/string.hpp"

using namespace cortex::_fw;

std::string cortex::_fw::asString(const LogLevel item) {
    switch (item) {
        case LogLevel::kERROR:
            return "ERROR";
        case LogLevel::kWARNING:
            return "WARNING";
        case LogLevel::kDEFAULT:
            return "DEFAULT";
        case LogLevel::kRESET:
            return "RESET";
        default:
            return "UNKNOWN";
    }
}