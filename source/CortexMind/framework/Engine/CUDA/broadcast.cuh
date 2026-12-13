//
// Created by muham on 13.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_BROADCAST_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_BROADCAST_CUH

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::nv {
    struct Broadcast {
        static void add(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void sub(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void mul(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
        static void div(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_BROADCAST_CUH