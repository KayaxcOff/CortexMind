//
// Created by muham on 2.01.2027.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_DISP_ELEMENT_WISE_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_DISP_ELEMENT_WISE_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw {
    struct ElementWise {
        static void log(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void exp(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void erf(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_ENGINE_DISP_ELEMENT_WISE_HPP