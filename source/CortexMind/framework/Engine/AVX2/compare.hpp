//
// Created by muham on 6.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_COMPARE_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_COMPARE_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::avx2 {
    struct compare {
        static void gt(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3);
        static void lt(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3);
        static void eq(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3);
        static void ge(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3);
        static void le(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3);
        static void neq(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3);
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_COMPARE_HPP