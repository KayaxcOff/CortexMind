//
// Created by muham on 29.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/element_wise.cuh"
#include <CortexMind/framework/Engine/CUDA/grid.cuh>
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.cuh>
#include <CortexMind/framework/Engine/Kernels/unary.cuh>
#include <CortexMind/framework/Types/size.hpp>
#include <CortexMind/framework/Types/visit.hpp>
#include <tlx/concepts.hpp>

using namespace cortex::_fw::nv;

void ElementWise::square(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Unary<T, ops::Square><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}