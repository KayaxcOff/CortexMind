//
// Created by muham on 12.12.2026.
//

#include "CortexMind/framework/Tensor/tensor.hpp"

#include <CortexMind/cortexmind.hpp>
#include <iostream>

using namespace cortex;

int main() {
    const Tensor x1({3, 2}, f16);
    const Tensor x2({3, 2}, f16);
    const Tensor x3({3, 2}, f16);

    x1.rand(2.f);
    x2.rand(3.f);
    x3.rand(2.f);

    std::cout << "Tensor 1:\n" << x1 << std::endl;
    std::cout << "Tensor 2:\n" << x2 << std::endl;
    std::cout << "Tensor 3:\n" << x3 << std::endl;

    const auto x4 = x1.asdevice(cuda) + x2.asdevice(cuda) - x3.asdevice(cuda);

    std::cout << "Result:\n" << x4.asdevice(host) << std::endl;

    return 0;
}
/*
D:\software\c++\CortexMind\cmake-build-debug-visual-studio\tests\CortexMindTest.exe --gtest_color=no
Testing started at 18:24 ...
Tensor 1:
[[0.161499,0.186523],
 [0.204590,0.022980],
 [0.010498,0.737793]]
Tensor 2:
[[0.967773,0.601074],
 [0.640137,0.853027],
 [0.406006,0.994629]]
Result:
[[1.128906,0.787598],
 [0.844727,0.875977],
 [0.416504,1.732422]]
Process finished with exit code 0
*/