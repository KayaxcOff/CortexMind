//
// Created by muham on 29.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/element_wise.cuh"
#include <CortexMind/framework/Engine/CUDA/grid.cuh>
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.cuh>
#include <CortexMind/framework/Engine/Kernels/scalar.cuh>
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

void ElementWise::pow(const TensorAttribute &x1, float value, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Scalar<T, ops::Pow><<<grid, kBlockSize>>>(x1.as<T>(), value, x3.as<T>(), x1.size());
    });
}

void ElementWise::sqrt(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Unary<T, ops::Sqrt><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void ElementWise::rsqrt(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Unary<T, ops::RSqrt><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void ElementWise::log(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Unary<T, ops::Log><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void ElementWise::exp(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Unary<T, ops::Exp><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void ElementWise::erf(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Unary<T, ops::Erf><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void ElementWise::sin(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Unary<T, ops::Sin><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void ElementWise::cos(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Unary<T, ops::Cos><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void ElementWise::abs(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Unary<T, ops::Abs><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void ElementWise::neg(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Unary<T, ops::Neg><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void ElementWise::rcp(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Unary<T, ops::Rcp><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void ElementWise::sign(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Unary<T, ops::Sign><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}