//
// Created by muham on 20.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_SET_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_SET_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw {
    class TensorInit {
    public:
        static void Value(TensorAttribute& x3, float value) noexcept;
        static void Random(TensorAttribute& x3, std::uint64_t seed) noexcept;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TOOLS_SET_HPP