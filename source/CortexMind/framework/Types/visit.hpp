//
// Created by muham on 15.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TYPES_VISIT_HPP
#define CORTEXMIND_FRAMEWORK_TYPES_VISIT_HPP

#include <CortexMind/framework/Tools/Except/helper.hpp>
#include <CortexMind/framework/Types/dtype.hpp>
#include <tlx/float.hpp>
#include <tlx/utility.hpp>

namespace cortex::_fw {
    /**
     * @brief Dispatches a callable according to the specified data type.
     *
     * Invokes the callable with the corresponding C++ element type
     * as a template argument.
     *
     * @tparam T Callable type.
     * @param type Data type used for dispatch.
     * @param t Callable to invoke.
     * @return Result of the invoked callable.
     */
    template<typename T>
    decltype(auto) visit_dtype(const DType type, T&& t) {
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
            case DType::kUNK:
            default:
                CXM_EXIT_IF(true, "unknown DType");
        }
    }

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

#endif //CORTEXMIND_FRAMEWORK_TYPES_VISIT_HPP