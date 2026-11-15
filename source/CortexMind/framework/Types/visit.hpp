//
// Created by muham on 15.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TYPES_VISIT_HPP
#define CORTEXMIND_FRAMEWORK_TYPES_VISIT_HPP

#include <CortexMind/framework/Types/dtype.hpp>
#include <tlx/float.hpp>
#include <tlx/utility.hpp>

namespace cortex::_fw {
    template<typename T>
    decltype(auto) visit_dtype(const DType type, T&& t) {
        switch (type) {
            case DType::FP32: {
                return tlx::forward<T>(t).template operator()<float>();
            }
            case DType::BF16: {
                return tlx::forward<T>(t).template operator()<tlx::bfloat16>();
            }
            case DType::FP16: {
                return tlx::forward<T>(t).template operator()<tlx::half>();
            }
            case DType::UNK:
            default:
                std::exit(1);
        }
    }
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TYPES_VISIT_HPP