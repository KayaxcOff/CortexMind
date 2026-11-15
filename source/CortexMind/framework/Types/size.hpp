//
// Created by muham on 15.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TYPES_SIZE_HPP
#define CORTEXMIND_FRAMEWORK_TYPES_SIZE_HPP

#include <CortexMind/framework/Types/dtype.hpp>
#include <cstddef>

namespace cortex::_fw {
    [[nodiscard]]
    std::size_t sizeOf(DType item);
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TYPES_SIZE_HPP