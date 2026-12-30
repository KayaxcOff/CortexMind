//
// Created by muham on 30.12.2026.
//

#include "CortexMind/framework/Tools/Except/string.hpp"

using namespace cortex::_fw;

std::string cortex::_fw::String(const Level item) {
    switch (item) {
        case Level::kUNK:
            return "UNKNOWN";
        case Level::kERROR:
            return "ERROR";
        case Level::kWARNING:
            return "WARNING";
        case Level::kRESET:
            return "RESET";
        case Level::kDEFAULT:
            return "DEFAULT";
        default:
            return "";
    }
}