//
// Created by muham on 29.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/scalar.cuh"
#include <CortexMind/framework/Engine/CUDA/grid.cuh>
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.cuh>
#include <CortexMind/framework/Engine/Kernels/scalar.cuh>
#include <CortexMind/framework/Types/size.hpp>
#include <CortexMind/framework/Types/visit.hpp>
#include <tlx/concepts.hpp>

using namespace cortex::_fw::nv;

void Scalar::add(const TensorAttribute &x1, float value, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Scalar<T, ops::Add><<<grid, kBlockSize>>>(x1.as<T>(), static_cast<T>(value), x3.as<T>(), x1.size());
    });
}

void Scalar::sub(const TensorAttribute &x1, float value, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Scalar<T, ops::Sub><<<grid, kBlockSize>>>(x1.as<T>(), static_cast<T>(value), x3.as<T>(), x1.size());
    });
}

void Scalar::mul(const TensorAttribute &x1, float value, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Scalar<T, ops::Mul><<<grid, kBlockSize>>>(x1.as<T>(), static_cast<T>(value), x3.as<T>(), x1.size());
    });
}

void Scalar::div(const TensorAttribute &x1, float value, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Scalar<T, ops::Div><<<grid, kBlockSize>>>(x1.as<T>(), static_cast<T>(value), x3.as<T>(), x1.size());
    });
}

void Scalar::add(TensorAttribute &x1, float value) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Scalar<T, ops::Add><<<grid, kBlockSize>>>(x1.as<T>(), static_cast<T>(value), x1.size());
    });
}

void Scalar::sub(TensorAttribute &x1, float value) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Scalar<T, ops::Sub><<<grid, kBlockSize>>>(x1.as<T>(), static_cast<T>(value), x1.size());
    });
}

void Scalar::mul(TensorAttribute &x1, float value) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Scalar<T, ops::Mul><<<grid, kBlockSize>>>(x1.as<T>(), static_cast<T>(value), x1.size());
    });
}

void Scalar::div(TensorAttribute &x1, float value) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Scalar<T, ops::Div><<<grid, kBlockSize>>>(x1.as<T>(), static_cast<T>(value), x1.size());
    });
}
