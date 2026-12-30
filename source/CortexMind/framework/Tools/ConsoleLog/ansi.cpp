//
// Created by muham on 21.11.2026.
//

#include "CortexMind/framework/Tools/ConsoleLog/ansi.hpp"

using namespace cortex::_fw;

namespace {
    constexpr char kRed[]       = "\033[31m";
    constexpr char kYellow[]    = "\033[33m";
    constexpr char kReset[]     = "\033[0m";
    constexpr char kDefault[]   = "\033[39m";
} //unnamed namespace

tlx::vstring cortex::_fw::ansi(const Level level) {
    switch (level) {
        case Level::kERROR:
            return kRed;
        case Level::kWARNING:
            return kYellow;
        case Level::kRESET:
            return kReset;
        case Level::kDEFAULT:
        default:
            return kDefault;
    }
}