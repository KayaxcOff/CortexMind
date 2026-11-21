//
// Created by muham on 21.11.2026.
//

#include "CortexMind/framework/Tools/Errors/as_string.hpp"

using namespace cortex::_fw::errors;

tlx::vstring cortex::_fw::errors::as_string(const LogLevel item) {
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

tlx::vstring cortex::_fw::errors::as_string(const ErrType item) {
    switch (item) {
        case SHAPE_MISMATCH:
            return "shape mismatch";
        case DTYPE_MISMATCH:
            return "dtype mismatch";
        case DEVICE_MISMATCH:
            return "device mismatch";
        case ELEMENT_COUNT_MISMATCH:
            return "element count mismatch";
        case NOT_CONTIGUOUS:
            return "not contiguous";
        case SAME_MEMORY_ADDRESS:
            return "memory address mismatch";
        case INVALID_POINTER:
            return "invalid pointer";
        default:
            return "unknown error";
    }
}