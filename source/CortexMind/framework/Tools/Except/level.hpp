//
// Created by muham on 30.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_EXCEPT_LEVEL_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_EXCEPT_LEVEL_HPP

#include <cstdint>

namespace cortex::_fw {
    enum class Level : std::uint8_t {
        kUNK,
        kERROR,
        kWARNING,
        kRESET,
        kDEFAULT
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TOOLS_EXCEPT_LEVEL_HPP