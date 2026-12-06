//
// Created by muham on 5.12.2026.
//

#include "CortexMind/framework/Engine/CUDA/reduce.cuh"
#include <CortexMind/framework/Engine/CUDA/grid.cuh>
#include <CortexMind/framework/Engine/CUDA/handle.cuh>
#include <CortexMind/framework/Engine/CUDA/scalar.cuh>
#include <CortexMind/framework/Engine/CUDA/temp.cuh>
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.cuh>
#include <CortexMind/framework/Engine/Kernels/reduce.cuh>
#include <CortexMind/framework/Engine/Kernels/unary.cuh>
#include <CortexMind/framework/Tools/Errors/fn.cuh>
#include <CortexMind/framework/Types/size.hpp>
#include <CortexMind/framework/Types/visit.hpp>
#include <cub/cub.cuh>
#include <cuda/stream>

using namespace cortex::_fw::nv;

namespace {
    temp t;
    handle h(t.getStream());

    constexpr int kIncx = 1;

    template <typename T>
    struct DiffSquareOp {
        const T* d_mean;

        __device__ __forceinline__
        T operator()(const T& x) const {
            T diff = x - (*this->d_mean);
            return diff * diff;
        }
    };
} //unnamed namespace

void reduce::sum(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t bytes = 0;

        auto err = cub::DeviceReduce::Sum(nullptr, bytes, x1.as<T>(), x3.as<T>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));

        t.reset();

        err = cub::DeviceReduce::Sum(t.offset(bytes), bytes, x1.as<T>(), x3.as<T>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
    });
}

void reduce::sum(const TensorAttribute &x1, TensorAttribute &x3, const std::size_t inner, const std::size_t dim, const std::size_t outer) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::ttype_like T>{
        int grid = grid_size(x1.size(), sizeOf(x1.dtype()));

        kernels::Sum<T><<<grid, kBlockSize>>>(x1.as<T>(), x3.as<T>(), inner, dim, outer);
    });
}

void reduce::mean(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    sum(x1, x3);
    Scalar::div(x3, static_cast<float>(x1.size()));
}

void reduce::variance(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    mean(x1, x3);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T> {
        t.reset();
        T* d_mean = static_cast<T*>(t.offset(sizeof(T)));

        auto copy_err = cudaMemcpyAsync(
            d_mean,
            x3.as<T>(),
            sizeof(T),
            cudaMemcpyDeviceToDevice,
            t.getStream()
        );
        CXM_CUDA_EXIT_IF(copy_err, cudaGetErrorString(copy_err));
        auto env = cuda::std::execution::env{cuda::stream_ref{t.getStream()}};
        auto err = cub::DeviceReduce::TransformReduce(
            x1.as<T>(),
            x3.as<T>(),
            x1.size(),
            ops::Add{},
            DiffSquareOp<T>{d_mean},
            T{0},
            env
        );

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
    });
    Scalar::div(x3, static_cast<float>(x1.size()));
}

void reduce::stdv(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    variance(x1, x3);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Sqrt><<<1, 1, 0, t.getStream()>>>(x3.as<T>(), x3.as<T>(), x3.size());
    });
}

void reduce::norm1(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        cublasStatus_t err = CUBLAS_STATUS_SUCCESS;

        if constexpr (std::is_same_v<T, float>) {
            err = cublasSasum_v2(h, static_cast<int>(x1.size()), x1.as<float>(), kIncx, x3.as<float>());
        } else {
            auto env = cuda::std::execution::env{cuda::stream_ref{t.getStream()}};
            auto cuda_err = cub::DeviceReduce::TransformReduce(
                x1.as<T>(), x3.as<T>(), x1.size(), ops::Add{}, ops::Abs{}, T{0}, env
            );
            CXM_CUDA_EXIT_IF(cuda_err, cudaGetErrorString(cuda_err));
            return;
        }

        CXM_CUBLAS_EXIT_IF(err, "norm1 has failed");
    });
}

void reduce::norm2(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        cublasStatus_t err = CUBLAS_STATUS_SUCCESS;

        if constexpr (std::is_same_v<T, float>) {
            err = cublasSnrm2_v2(h, static_cast<int>(x1.size()), x1.as<float>(), kIncx, x3.as<float>());
        } else {
            auto env = cuda::std::execution::env{cuda::stream_ref{t.getStream()}};
            auto cuda_err = cub::DeviceReduce::TransformReduce(
                x1.as<T>(), x3.as<T>(), x1.size(), ops::Add{}, ops::Square{}, T{0}, env
            );
            CXM_CUDA_EXIT_IF(cuda_err, cudaGetErrorString(cuda_err));
            kernels::Unary<T, ops::Sqrt><<<1, 1, 0, t.getStream()>>>(x3.as<T>(), x3.as<T>(), x3.size());
            return;
        }

        CXM_CUBLAS_EXIT_IF(err, "norm2 has failed");
    });
}

void reduce::max(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t bytes = 0;

        auto err = cub::DeviceReduce::Max(nullptr, bytes, x1.as<T>(), x3.as<T>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));

        t.reset();

        err = cub::DeviceReduce::Max(t.offset(bytes), bytes, x1.as<T>(), x3.as<T>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
    });
}

void reduce::min(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t bytes = 0;

        auto err = cub::DeviceReduce::Min(nullptr, bytes, x1.as<T>(), x3.as<T>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));

        t.reset();

        err = cub::DeviceReduce::Min(t.offset(bytes), bytes, x1.as<T>(), x3.as<T>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
    });
}

void reduce::argmax(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t bytes = 0;

        auto err = cub::DeviceReduce::ArgMax(nullptr, bytes, x1.as<T>(), x3.as<std::int32_t>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));

        t.reset();

        err = cub::DeviceReduce::ArgMax(t.offset(bytes), bytes, x1.as<T>(), x3.as<std::int32_t>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
    });
}

void reduce::argmin(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t bytes = 0;

        auto err = cub::DeviceReduce::ArgMin(nullptr, bytes, x1.as<T>(), x3.as<std::int32_t>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));

        t.reset();

        err = cub::DeviceReduce::ArgMin(t.offset(bytes), bytes, x1.as<T>(), x3.as<std::int32_t>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
    });
}