//
// Created by muham on 5.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_CUDA_REDUCE_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_CUDA_REDUCE_CUH

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::nv {
    struct reduce {
        static void sum(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void sum(const TensorAttribute& x1, TensorAttribute& x3, std::size_t inner, std::size_t dim, std::size_t outer) noexcept;
        static void mean(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void variance(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void stdv(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void norm1(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void norm2(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void max(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void min(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void argmax(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void argmin(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
    };
} //namespace cortex::_fw::nv

#endif //CORTEXMIND_FRAMEWORK_ENGINE_CUDA_REDUCE_CUH