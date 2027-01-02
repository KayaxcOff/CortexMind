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
Testing started at 14:46 ...
Tensor:
[[0.562500,0.050781,0.322266,0.757812],
 [0.601562,0.859375,0.147461,0.691406],
 [0.045410,0.691406,0.730469,0.734375],
 [0.425781,0.703125,0.617188,0.738281],
 [0.878906,0.937500,0.703125,0.294922]]
Erf (CPU):
[[0.574219,0.057373,0.351562,0.714844],
 [0.605469,0.777344,0.165039,0.671875],
 [0.051270,0.671875,0.699219,0.699219],
 [0.453125,0.679688,0.617188,0.703125],
 [0.785156,0.816406,0.679688,0.324219]]
Erf (GPU):
[[0.574219,0.057373,0.351562,0.714844],
 [0.605469,0.777344,0.165039,0.671875],
 [0.051270,0.671875,0.699219,0.699219],
 [0.453125,0.679688,0.617188,0.703125],
 [0.785156,0.816406,0.679688,0.324219]]
Process finished with exit code 0
*/