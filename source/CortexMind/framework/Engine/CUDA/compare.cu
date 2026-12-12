//
// Created by muham on 12.12.2026.
//

#include "CortexMind/framework/Engine/CUDA/compare.cuh"
#include <CortexMind/framework/Engine/CUDA/grid.cuh>
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.cuh>
#include <CortexMind/framework/Engine/Kernels/compare.cuh>
#include <CortexMind/framework/Types/size.hpp>
#include <CortexMind/framework/Types/visit.hpp>

using namespace cortex::_fw::nv;

void Compare::gt(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Compare<T, ops::Gt><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x3.as<std::int32_t>(), x1.size());
    });
}

void Compare::lt(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Compare<T, ops::Lt><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x3.as<std::int32_t>(), x1.size());
    });
}

void Compare::ge(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Compare<T, ops::Ge><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x3.as<std::int32_t>(), x1.size());
    });
}

void Compare::le(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Compare<T, ops::Le><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x3.as<std::int32_t>(), x1.size());
    });
}

void Compare::eq(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Compare<T, ops::Eq><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x3.as<std::int32_t>(), x1.size());
    });
}

void Compare::neq(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Compare<T, ops::Neq><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x3.as<std::int32_t>(), x1.size());
    });
}
