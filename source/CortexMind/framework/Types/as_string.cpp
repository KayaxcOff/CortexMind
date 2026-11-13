//
// Created by muham on 13.11.2026.
//

#include "CortexMind/framework/Types/as_string.hpp"

namespace cortex::_fw {
    tlx::vstring as_string(const DType item) {
        switch (item) {
            case DType::FP32:
                return "float32";
            case DType::BF16:
                return "bfloat16";
            case DType::FP16:
                return "float16";
            case DType::I32:
                return "int";
            case DType::UNK:
            default:
                return "unknown";
        }
    }
} //namespace cortex::_fw