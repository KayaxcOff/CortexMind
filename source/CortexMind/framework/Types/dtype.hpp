//
// Created by muham on 13.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TYPES_DTYPE_HPP
#define CORTEXMIND_FRAMEWORK_TYPES_DTYPE_HPP

#include <cstdint>

namespace cortex::_fw {
    /**
     * @brief Specifies the data type of tensor elements.
     */
    enum class DType : std::uint8_t {
        kUNK,  ///< Unknown or unspecified data type.
        kFP32, ///< 32-bit floating-point type.
        kBF16, ///< 16-bit brain floating-point type.
        kFP16, ///< 16-bit floating-point type.
        kI32   ///< 32-bit signed integer type.
    };
} //namespace cortex::_fw


#endif //CORTEXMIND_FRAMEWORK_TYPES_DTYPE_HPP