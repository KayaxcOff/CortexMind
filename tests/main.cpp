//
// Created by muham on 12.12.2026.
//

#include "CortexMind/framework/Tensor/tensor.hpp"

#include <CortexMind/cortexmind.hpp>
#include <iostream>

using namespace cortex;

int main() {
    const Tensor x1({3, 2}, bf16);

    x1.rand();
    std::cout << "Tensor:\n" << x1 << std::endl;

    std::cout << "Sin (CPU):\n" << x1.sin() << std::endl;
    std::cout << "Cos (CPU):\n" << x1.cos() << std::endl;

    std::cout << "Sin (GPU):\n" << x1.asdevice(cuda).sin().asdevice(host) << std::endl;
    std::cout << "Cos (GPU):\n" << x1.asdevice(cuda).cos().asdevice(host) << std::endl;

    return 0;
}
/*
D:\software\c++\CortexMind\cmake-build-debug-visual-studio\tests\CortexMindTest.exe --gtest_color=no
Testing started at 19:19 ...
Tensor:
[[0.562500,0.050781],
 [0.322266,0.757812],
 [0.601562,0.859375]]
Sin (CPU):
[[0.535156,0.050781],
 [0.316406,0.687500],
 [0.566406,0.757812]]
Cos (CPU):
[[0.847656,1.000000],
 [0.949219,0.726562],
 [0.824219,0.652344]]
Sin (GPU):
[[0.535156,0.050781],
 [0.316406,0.687500],
 [0.566406,0.757812]]
Cos (GPU):
[[0.847656,1.000000],
 [0.949219,0.726562],
 [0.824219,0.652344]]
Process finished with exit code 0
*/