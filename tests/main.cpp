//
// Created by muham on 12.12.2026.
//

#include <CortexMind/cortexmind.hpp>
#include <iostream>

#include "CortexMind/framework/Tensor/tensor.hpp"

using namespace cortex;

int main() {
    const Tensor x1({3, 2, 2}, bf16);

    std::cout << x1.sum() << std::endl;

    return 0;
}
/*
[[[1.500000,1.500000],[1.500000,1.500000]],
 [[1.500000,1.500000],[1.500000,1.500000]],
 [[1.500000,1.500000],[1.500000,1.500000]]]
*/