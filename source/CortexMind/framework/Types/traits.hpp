//
// Created by muham on 20.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TYPES_TRAITS_HPP
#define CORTEXMIND_FRAMEWORK_TYPES_TRAITS_HPP

#include <CortexMind/framework/Types/dtype.hpp>
#include <tlx/concepts.hpp>

namespace cortex::_fw {
    /**
     * @brief Maps a C++ element type to its corresponding DType.
     *
     * @tparam T Supported tensor element type.
     */
    template<tlx::ttype_like T>
    struct TypeTraits;

    template<>
    struct TypeTraits<float> {
        static constexpr auto type = DType::kFP32;
    };
    template<>
    struct TypeTraits<tlx::bfloat16> {
        static constexpr auto type = DType::kBF16;
    };
    template<>
    struct TypeTraits<tlx::half> {
        static constexpr auto type = DType::kFP16;
    };
    template<>
    struct TypeTraits<std::int32_t> {
        static constexpr auto type = DType::kI32;
    };

    /**
     * @brief Resolves the DType associated with a C++ type.
     *
     * @tparam T Supported tensor element type.
     */
    template<tlx::ttype_like T>
    constexpr auto ttype_of = TypeTraits<T>::type;

    /**
     * @brief Maps a DType to its corresponding C++ element type.
     *
     * @tparam T Data type identifier.
     */
    template<DType T>
    struct RTypeTraits;

    template<>
    struct RTypeTraits<DType::kFP32> {
        using type = float;
    };
    template<>
    struct RTypeTraits<DType::kBF16> {
        using type = tlx::bfloat16;
    };
    template<>
    struct RTypeTraits<DType::kFP16> {
        using type = tlx::half;
    };
    template<>
    struct RTypeTraits<DType::kI32> {
        using type = std::int32_t;
    };

    /**
     * @brief Resolves the C++ element type associated with a DType.
     *
     * @tparam T Data type identifier.
     */
    template<DType T>
    using rtype_of = RTypeTraits<T>::type;
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TYPES_TRAITS_HPP