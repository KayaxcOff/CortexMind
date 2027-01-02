//
// Created by muham on 2.01.2027.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_RECURSIVE_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_RECURSIVE_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>
#include <ostream>

namespace cortex::_fw {
    void TensorRecursivePrint(std::ostream& os, const TensorAttribute& attr, std::int64_t offset, std::int64_t dim) noexcept;
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TOOLS_RECURSIVE_HPP