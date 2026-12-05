//
// Created by muham on 21.11.2026.
//

#include "CortexMind/framework/Memory/string.hpp"

using namespace cortex::_fw;

std::string cortex::_fw::asString(const DeviceType item) {
    switch (item) {
        case DeviceType::kHOST:
            return "host";
        case DeviceType::kCUDA:
            return "cuda";
        case DeviceType::kUNK:
        default:
            return "unknown";
    }
}