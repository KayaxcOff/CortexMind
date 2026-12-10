//
// Created by muham on 10.12.2026.
//

#include "CortexMind/framework/Engine/CUDA/matrix.cuh"
#include <CortexMind/framework/Engine/CUDA/grid.cuh>
#include <CortexMind/framework/Engine/CUDA/handle.cuh>
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.cuh>
#include <CortexMind/framework/Engine/Kernels/binary.cuh>
#include <CortexMind/framework/Types/size.hpp>
#include <CortexMind/framework/Types/visit.hpp>

using namespace cortex::_fw::nv;

namespace {
    handle h;
} //unnamed namespace

void Matrix::add(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Binary<T, ops::Add><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void Matrix::sub(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Binary<T, ops::Sub><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void Matrix::mul(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Binary<T, ops::Mul><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void Matrix::div(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Binary<T, ops::Div><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void Matrix::max(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {

}

void Matrix::min(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {

}

void Matrix::matmul(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {

}

void Matrix::add(TensorAttribute &x1, const TensorAttribute &x2) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Binary<T, ops::Add><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x1.size());
    });
}

void Matrix::sub(TensorAttribute &x1, const TensorAttribute &x2) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Binary<T, ops::Sub><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x1.size());
    });
}

void Matrix::mul(TensorAttribute &x1, const TensorAttribute &x2) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Binary<T, ops::Mul><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x1.size());
    });
}

void Matrix::div(TensorAttribute &x1, const TensorAttribute &x2) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Binary<T, ops::Div><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x1.size());
    });
}