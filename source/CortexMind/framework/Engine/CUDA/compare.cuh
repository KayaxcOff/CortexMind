//
// Created by muham on 12.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_COMPARE_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_COMPARE_CUH

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::nv {
    struct Compare {
        static void gt(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void lt(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void ge(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void le(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void eq(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void neq(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_COMPARE_CUH