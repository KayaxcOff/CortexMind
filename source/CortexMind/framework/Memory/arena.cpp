//
// Created by muham on 26.12.2026.
//

#include "CortexMind/framework/Memory/arena.hpp"

using namespace cortex::_fw;

Block::Block(const std::size_t size, const bool used) {
    this->size = size;
    this->used = used;
}