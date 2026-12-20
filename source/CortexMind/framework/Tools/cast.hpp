//
// Created by muham on 20.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_CAST_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_CAST_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw {
    struct convert {
        void operator()(const TensorAttribute& x1, TensorAttribute& x3);
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TOOLS_CAST_HPP