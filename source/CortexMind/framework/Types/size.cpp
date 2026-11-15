//
// Created by muham on 15.11.2026.
//

#include "CortexMind/framework/Types/size.hpp"
#include <tlx/float.hpp>

using namespace cortex::_fw;

std::size_t cortex::_fw::sizeOf(const DType item) {
    switch (item) {
        case DType::FP32:
            return sizeof(float);
        case DType::BF16:
            return sizeof(tlx::bfloat16);
        case DType::FP16:
            return sizeof(tlx::half);
        case DType::I32:
            return sizeof(std::int32_t);
        case DType::UNK:
        default:
            return 0;
    }
}