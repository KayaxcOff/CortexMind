//
// Created by muham on 6.12.2026.
//

#include "CortexMind/framework/Storage/storage.hpp"
#include <tlx/utility.hpp>
#include <utility>

using namespace cortex::_fw;

TensorStorage &TensorStorage::operator=(TensorStorage &&other) noexcept {
    if (this != &other) {
        release();
        move(std::move(other));
    }
    return *this;
}