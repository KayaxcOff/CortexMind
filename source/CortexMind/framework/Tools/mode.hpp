//
// Created by muham on 6.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_MODE_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_MODE_HPP

#include <cstdint>

namespace cortex::_fw {
    enum class LayerMode : std::uint8_t {
        kTRAIN,
        kEVAL
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TOOLS_MODE_HPP