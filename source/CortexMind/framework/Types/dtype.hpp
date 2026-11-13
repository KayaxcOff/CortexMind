//
// Created by muham on 13.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TYPES_DTYPE_HPP
#define CORTEXMIND_FRAMEWORK_TYPES_DTYPE_HPP

#include <cstdint>

namespace cortex::_fw {
    enum class DType : std::uint8_t {
        UNK,
        FP32,
        BF16,
        FP16,
        I32
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TYPES_DTYPE_HPP