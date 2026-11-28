//
// Created by muham on 27.11.2026.
//

#include "CortexMind/framework/Tools/Errors/functions.cuh"
#include <iostream>

using namespace cortex::_fw::errors;

void cortex::_fw::errors::exitIf(const nv::error &err, const std::source_location &loc) {
    if (!err.isSuccess()) {
        if (!err.isSuccess()) {
            std::cerr << "[STATUS] :" << "ERROR" << std::endl;
            std::cerr << err.ToString() << std::endl;
            std::cerr << "[" << loc.file_name() << "] :" << loc.line() << std::endl;
            std::abort();
        }
    }
}

void cortex::_fw::errors::exitIf(const nv::status& err, const tlx::vstring msg, const std::source_location &loc) {
    if (!err.isSuccess()) {
        std::cerr << "[STATUS] :" << err.ToString() << std::endl;
        std::cerr << msg << std::endl;
        std::cerr << "[" << loc.file_name() << "] :" << loc.line() << std::endl;
        std::abort();
    }
}
