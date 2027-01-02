//
// Created by muham on 2.01.2027.
//

#ifndef CORTEXMIND_FRAMEWORK_TYPES_VISIT_I32_HPP
#define CORTEXMIND_FRAMEWORK_TYPES_VISIT_I32_HPP

#include <CortexMind/framework/Tools/Except/helper.hpp>
#include <CortexMind/framework/Types/dtype.hpp>
#include <tlx/float.hpp>
#include <tlx/utility.hpp>
#include <cstdint>

namespace cortex::_fw {
    template<typename T>
    decltype(auto) visit(const DType type, T&& t) {
        switch (type) {
            case DType::kFP32: {
                return tlx::forward<T>(t).template operator()<float>();
            }
            case DType::kBF16: {
                return tlx::forward<T>(t).template operator()<tlx::bfloat16>();
            }
            case DType::kFP16: {
                return tlx::forward<T>(t).template operator()<tlx::half>();
            }
            case DType::kI32: {
                return tlx::forward<T>(t).template operator()<std::int32_t>();
            }
            case DType::kUNK: {
                ErrorFn("DType can't be unknown", Level::kERROR);
            }
            default:
                break;
        }
    }
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TYPES_VISIT_I32_HPP