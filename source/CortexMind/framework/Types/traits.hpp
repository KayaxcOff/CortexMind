//
// Created by muham on 20.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TYPES_TRAITS_HPP
#define CORTEXMIND_FRAMEWORK_TYPES_TRAITS_HPP

#include <CortexMind/framework/Types/dtype.hpp>
#include <tlx/concepts.hpp>

namespace cortex::_fw {
    template<tlx::tmtype_like>
    struct TypeTraits;

    template<>
    struct TypeTraits<float> {
        static constexpr auto type = DType::FP32;
    };
    template<>
    struct TypeTraits<tlx::bfloat16> {
        static constexpr auto type = DType::BF16;
    };
    template<>
    struct TypeTraits<tlx::half> {
        static constexpr auto type = DType::FP16;
    };

    template<tlx::tmtype_like T>
    constexpr auto ttype_of = TypeTraits<T>::type;

    template<DType>
    struct RTypeTraits;

    template<>
    struct RTypeTraits<DType::FP32> {
        using type = float;
    };
    template<>
    struct RTypeTraits<DType::BF16> {
        using type = tlx::bfloat16;
    };
    template<>
    struct RTypeTraits<DType::FP16> {
        using type = tlx::half;
    };
    template<>
    struct RTypeTraits<DType::I32> {
        using type = std::int32_t;
    };

    template<DType T>
    using rtype_of = RTypeTraits<T>::type;
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TYPES_TRAITS_HPP