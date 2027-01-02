//
// Created by muham on 12.12.2026.
//

#include "CortexMind/framework/Tensor/tensor.hpp"

#include <CortexMind/cortexmind.hpp>
#include <iostream>

using namespace cortex;

int main() {
    const Tensor x1({5, 4}, bf16);

    x1.rand();

    std::cout << "Tensor:\n" << x1 << std::endl;
    std::cout << "Erf (CPU):\n" << x1.erf() << std::endl;
    std::cout << "Erf (GPU):\n" << x1.asdevice(cuda).erf().asdevice(host) << std::endl;

    return 0;
}
/*
D:\software\c++\CortexMind\cmake-build-debug-visual-studio\tests\CortexMindTest.exe --gtest_color=no
Testing started at 10:24 ...
Tensor:
[[0.562500,0.050781,0.322266,0.757812],
 [0.601562,0.859375,0.147461,0.691406],
 [0.045410,0.691406,0.730469,0.734375],
 [0.425781,0.703125,0.617188,0.738281],
 [0.878906,0.937500,0.703125,0.294922]]
Exp (CPU):
[[1.757812,1.054688,1.382812,2.140625],
 [1.828125,2.359375,1.156250,2.000000],
 [1.046875,2.000000,2.078125,2.078125],
 [1.531250,2.015625,1.851562,2.093750],
 [2.406250,2.546875,2.015625,1.343750]]
Exp (GPU):
[[1.757812,1.054688,1.382812,2.140625],
 [1.828125,2.359375,1.156250,2.000000],
 [1.046875,2.000000,2.078125,2.078125],
 [1.531250,2.015625,1.851562,2.093750],
 [2.406250,2.546875,2.015625,1.343750]]
Process finished with exit code 0
*/