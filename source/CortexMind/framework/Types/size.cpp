//
// Created by muham on 15.11.2026.
//

#include "CortexMind/framework/Types/size.hpp"
#include <tlx/float.hpp>

using namespace cortex::_fw;

std::size_t cortex::_fw::sizeOf(const DType item) {
    switch (item) {
        case DType::kFP32:
            return sizeof(float);
        case DType::kBF16:
            return sizeof(tlx::bfloat16);
        case DType::kFP16:
            return sizeof(tlx::half);
        case DType::kI32:
            return sizeof(std::int32_t);
        case DType::kUNK:
        default:
            return 0;
    }
}