//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_TYPE_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_TYPE_HPP

#include <cstdint>

namespace cortex::_fw::errors {
    enum ErrType : std::uint16_t {
        SHAPE_MISMATCH,
        DTYPE_MISMATCH,
        ELEMENT_COUNT_MISMATCH,
        DEVICE_MISMATCH,
        NOT_CONTIGUOUS,
        SAME_MEMORY_ADDRESS,
        INVALID_POINTER,
    };
} //namespace cortex::_fw::errors

#endif //CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_TYPE_HPP