//
// Created by muham on 12.12.2026.
//


#include <CortexMind/cortexmind.hpp>
#include <iostream>

#include "CortexMind/framework/Tensor/tensor.hpp"

using namespace cortex;

int main() {
    Tensor x1({2, 3});

    x1.rand();

    std::cout << "X1:\n" << x1 << std::endl;

    x1 = x1.asdevice(cuda);

    constexpr float kValue = 2.f;

    auto x2 = x1 + kValue;

    std::cout << "X2:\n" << x2.asdevice(host) << std::endl;

    return 0;
}
/*
X1:
[[0.561906,0.0508477,0.322145],
 [0.759039,0.601298,0.858861]]
X2:
[[0.561906,0.0508477,0.322145],
 [0.759039,0.601298,0.858861]]
*/