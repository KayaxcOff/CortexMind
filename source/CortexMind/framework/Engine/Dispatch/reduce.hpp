//
// Created by muham on 27.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_DISPATCH_REDUCE_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_DISPATCH_REDUCE_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw {
    struct TensorReduce {
        static void Sum(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void Mean(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_ENGINE_DISPATCH_REDUCE_HPP