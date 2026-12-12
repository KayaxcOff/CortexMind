//
// Created by muham on 5.12.2026.
//

#include "CortexMind/framework/Engine/CUDA/reduce.cuh"
#include <CortexMind/detail/defines.hpp>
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
#include <cuda/std/limits>

namespace cuda::std {
    template<>
    class numeric_limits<tlx::half> {
    public:
        static constexpr bool is_specialized = true;

        static constexpr int digits = 11;
        static constexpr int digits10 = 3;
        static constexpr int max_digits10 = 5;

        static constexpr int min_exponent = -13;
        static constexpr int min_exponent10 = -4;
        static constexpr int max_exponent = 16;
        static constexpr int max_exponent10 = 4;

        static constexpr bool is_signed = true;
        static constexpr bool is_integer = false;
        static constexpr bool is_exact = false;
        static constexpr bool has_infinity = true;
        static constexpr bool has_quiet_NaN = true;
        static constexpr bool has_signaling_NaN = true;
        static constexpr bool is_iec559 = true;
        static constexpr bool is_bounded = true;
        static constexpr bool is_modulo = false;

        __host__ __device__
        static tlx::half min() noexcept {
            return tlx::half{0x1p-14f};
        }

        __host__ __device__
        static tlx::half max() noexcept {
            return tlx::half{65504.0f};
        }

        __host__ __device__
        static tlx::half lowest() noexcept {
            return tlx::half{-65504.0f};
        }
    };

    template<>
    class numeric_limits<tlx::bfloat16> {
    public:
        static constexpr bool is_specialized = true;

        static constexpr int digits = 8;
        static constexpr int digits10 = 2;
        static constexpr int max_digits10 = 4;

        static constexpr int min_exponent = -125;
        static constexpr int min_exponent10 = -37;
        static constexpr int max_exponent = 128;
        static constexpr int max_exponent10 = 38;

        static constexpr bool is_signed = true;
        static constexpr bool is_integer = false;
        static constexpr bool is_exact = false;
        static constexpr bool has_infinity = true;
        static constexpr bool has_quiet_NaN = true;
        static constexpr bool has_signaling_NaN = true;
        static constexpr bool is_iec559 = true;
        static constexpr bool is_bounded = true;
        static constexpr bool is_modulo = false;

        __host__ __device__
        static tlx::bfloat16 min() noexcept {
            return tlx::bfloat16{0x1p-126f};
        }

        __host__ __device__
        static tlx::bfloat16 max() noexcept {
            return tlx::bfloat16{3.38953139e38f};
        }

        __host__ __device__
        static tlx::bfloat16 lowest() noexcept {
            return tlx::bfloat16{-3.38953139e38f};
        }
    };

} // namespace cuda::std

using namespace cortex::_fw::nv;

namespace {
    temp t;
    handle h(t.getStream());
} //unnamed namespace

void reduce::sum(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t bytes = 0;

        auto err = cub::DeviceReduce::Sum(nullptr, bytes, x1.as<T>(), x3.as<T>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));

        t.reset();

        err = cub::DeviceReduce::Sum(reinterpret_cast<void *>(t.offset(bytes)), bytes, x1.as<T>(), x3.as<T>(), x1.size(), t.getStream());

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

}

void reduce::stdv(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    variance(x1, x3);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Sqrt><<<1, 1, 0, t.getStream()>>>(x3.as<T>(), x3.as<T>(), x3.size());
    });
}

void reduce::norm1(const TensorAttribute &x1, TensorAttribute &x3) noexcept {

}

void reduce::norm2(const TensorAttribute &x1, TensorAttribute &x3) noexcept {

}

void reduce::max(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t bytes = 0;

        auto err = cub::DeviceReduce::Max(nullptr, bytes, x1.as<T>(), x3.as<T>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));

        t.reset();

        err = cub::DeviceReduce::Max(reinterpret_cast<void *>(t.offset(bytes)), bytes, x1.as<T>(), x3.as<T>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
    });
}

void reduce::min(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t bytes = 0;

        auto err = cub::DeviceReduce::Min(nullptr, bytes, x1.as<T>(), x3.as<T>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));

        t.reset();

        err = cub::DeviceReduce::Min(reinterpret_cast<void *>(t.offset(bytes)), bytes, x1.as<T>(), x3.as<T>(), x1.size(), t.getStream());

        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
    });
}

void reduce::argmax(const TensorAttribute &x1, TensorAttribute &x3) noexcept {

}

void reduce::argmin(const TensorAttribute &x1, TensorAttribute &x3) noexcept {

}