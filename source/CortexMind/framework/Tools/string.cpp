//
// Created by muham on 6.12.2026.
//

#include "CortexMind/framework/Tools/string.hpp"

using namespace cortex::_fw;

std::string cortex::_fw::asString(const LayerMode item) {
    switch (item) {
        case LayerMode::kTRAIN:
            return "train";
        case LayerMode::kEVAL:
            return "eval";
        default:
            return "unknown";
    }
}