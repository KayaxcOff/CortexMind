//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_LEVEL_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_LEVEL_HPP

#include <cstdint>

namespace cortex::_fw::errors {
    enum class Level : std::uint8_t {
        ERROR,
        WARNING
    };
} //namespace cortex::_fw::errors

#endif //CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_LEVEL_HPP