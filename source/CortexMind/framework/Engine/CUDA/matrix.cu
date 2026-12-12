//
// Created by muham on 10.12.2026.
//

#include "CortexMind/framework/Engine/CUDA/matrix.cuh"
#include <CortexMind/framework/Engine/CUDA/grid.cuh>
#include <CortexMind/framework/Engine/CUDA/handle.cuh>
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.cuh>
#include <CortexMind/framework/Engine/Kernels/binary.cuh>
#include <CortexMind/framework/Tools/Errors/fn.cuh>
#include <CortexMind/framework/Types/size.hpp>
#include <CortexMind/framework/Types/visit.hpp>

using namespace cortex::_fw::nv;

namespace {
    handle h;

    constexpr float kBeta = 1.f;
    constexpr float kAlpha = 0.f;

    template<typename T>
    struct BlasTraits;

    template<>
    struct BlasTraits<float> {
        static constexpr auto type = CUDA_R_32F;
        static constexpr auto compute_t = CUBLAS_COMPUTE_32F;
    };

    template<>
    struct BlasTraits<tlx::bfloat16> {
        static constexpr auto type = CUDA_R_16BF;
        static constexpr auto compute_t = CUBLAS_COMPUTE_16F;
    };

    template<>
    struct BlasTraits<tlx::half> {
        static constexpr auto type = CUDA_R_16F;
        static constexpr auto compute_t = CUBLAS_COMPUTE_16F;
    };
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
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Binary<T, ops::Max><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void Matrix::min(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Binary<T, ops::Min><<<grid, kBlockSize>>>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void Matrix::matmul(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T> {
        auto status = cublasGemmEx(
            h,
            CUBLAS_OP_N,
            CUBLAS_OP_N,

            x2.getShape()[1],
            x1.getShape()[0],
            x1.getShape()[1],

            &kAlpha,

            x2.as<T>(),
            BlasTraits<T>::type,
            x2.getShape()[1],

            x1.as<T>(),
            BlasTraits<T>::type,
            x1.getShape()[1],

            &kBeta,

            x3.as<T>(),
            BlasTraits<T>::type,
            x3.getShape()[1],

            BlasTraits<T>::compute_t,
            CUBLAS_GEMM_DEFAULT
        );

        CXM_CUBLAS_EXIT_IF(status, "matmul has failed");
    });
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