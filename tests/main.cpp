//
// Created by muham on 12.12.2026.
//

#include <CortexMind/cortexmind.hpp>
#include <iostream>

#include "CortexMind/framework/Tensor/tensor.hpp"

using namespace cortex;

int main() {
    const Tensor x1({3, 2, 2}, bf16);
    x1.fill(1.5f);
    std::cout << x1.sum() << std::endl;

    return 0;
}
/*
[18.000000]
*/