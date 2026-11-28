//
// Created by muham on 22.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_REDUCE_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_REDUCE_HPP

#include <CortexMind/framework/Tensor/attribute.hpp>

namespace cortex::_fw::avx2 {
    struct reduce {
        static void sum(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void sum(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        static void mean(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void mean(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        static void variance(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void variance(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        static void stdv(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void stdv(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        static void max(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void max(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        static void min(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void min(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        static void norm1(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void norm1(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        static void norm2(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void norm2(const TensorAttribute& x1, TensorAttribute& x3, std::size_t outer, std::size_t dim, std::size_t inner) noexcept;
        static void argmax(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
        static void argmin(const TensorAttribute& x1, TensorAttribute& x3) noexcept;
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_REDUCE_HPP