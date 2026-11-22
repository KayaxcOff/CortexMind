//
// Created by muham on 13.11.2026.
//

#include "CortexMind/framework/Types/as_string.hpp"

namespace cortex::_fw {
    tlx::vstring as_string(const DType item) {
        switch (item) {
            case DType::kFP32:
                return "float32";
            case DType::kBF16:
                return "bfloat16";
            case DType::kFP16:
                return "float16";
            case DType::kI32:
                return "int";
            case DType::kUNK:
            default:
                return "unknown";
        }
    }
} //namespace cortex::_fw