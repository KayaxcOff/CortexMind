//
// Created by muham on 13.11.2026.
//

#include "CortexMind/framework/Types/string.hpp"

using namespace cortex::_fw;

std::string cortex::_fw::asString(const DType item) {
    switch (item) {
        case DType::kFP32:
            return "float32";
        case DType::kBF16:
            return "bfloat16";
        case DType::kFP16:
            return "float16";
        case DType::kI32:
            return "int32";
        case DType::kUNK:
        default:
            return "unknown";
    }
};