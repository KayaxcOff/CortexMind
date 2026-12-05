//
// Created by muham on 5.12.2026.
//

#include "CortexMind/framework/Engine/CUDA/reduce.cuh"
#include <CortexMind/framework/Engine/CUDA/scalar.cuh>
#include <CortexMind/framework/Engine/CUDA/temp.cuh>
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.cuh>
#include <CortexMind/framework/Tools/Errors/fn.cuh>
#include <CortexMind/framework/Types/visit.hpp>
#include <cub/cub.cuh>
#include <cuda/stream>

using namespace cortex::_fw::nv;

namespace {
    temp t;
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

void reduce::mean(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    sum(x1, x3);
    Scalar::div(x3, static_cast<float>(x1.size()));
}

void reduce::variance(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    mean(x1, x3);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T> {
        auto env = cuda::std::execution::env{cuda::stream_ref{t.getStream()}};

        auto err = cub::DeviceReduce::TransformReduce(
            x1.as<T>(),
            x3.as<T>(),
            x1.size(),
            ops::Add{},
            ops::Square{},
            T{0},
            env
        );

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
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