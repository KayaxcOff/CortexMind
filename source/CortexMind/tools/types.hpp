//
// Created by muham on 6.12.2026.
//

#ifndef CORTEXMIND_TOOLS_TYPES_HPP
#define CORTEXMIND_TOOLS_TYPES_HPP

#include <CortexMind/framework/Types/dtype.hpp>

namespace cortex {
    constexpr auto f32  = _fw::DType::kFP32;
    constexpr auto bf16 = _fw::DType::kBF16;
    constexpr auto f16  = _fw::DType::kFP16;
    constexpr auto i32  = _fw::DType::kI32;
} //namespace cortex

#endif //CORTEXMIND_TOOLS_TYPES_HPP