//
// Created by muham on 13.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TYPES_AS_STRING_HPP
#define CORTEXMIND_FRAMEWORK_TYPES_AS_STRING_HPP

#include <CortexMind/framework/Types/dtype.hpp>
#include <tlx/string.hpp>

namespace cortex::_fw {
    [[nodiscard]]
    tlx::vstring as_string(DType item);
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TYPES_AS_STRING_HPP