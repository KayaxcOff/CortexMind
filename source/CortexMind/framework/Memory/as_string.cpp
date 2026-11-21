//
// Created by muham on 21.11.2026.
//

#include "CortexMind/framework/Memory/as_string.hpp"

using namespace cortex::_fw;

tlx::vstring cortex::_fw::as_string(const DeviceType item) {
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