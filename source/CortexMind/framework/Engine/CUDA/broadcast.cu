//
// Created by muham on 13.12.2026.
//

#include "CortexMind/framework/Engine/CUDA/broadcast.cuh"
#include <CortexMind/framework/Engine/CUDA/grid.cuh>
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.cuh>
#include <CortexMind/framework/Engine/Kernels/broadcast.cuh>
#include <CortexMind/framework/Tools/Errors/fn.cuh>
#include <CortexMind/framework/Types/visit.hpp>
#include <array>
#include <climits>

using namespace cortex::_fw;
using namespace cortex::_fw::nv;

namespace {
    std::int64_t numel_of(const BroadcastPlan<3>& p) {
        std::int64_t output = 1;
        for (std::size_t i = 0; i < p.ndim; ++i) {
            output *= p.shape[i];
        }
        return output;
    }

    std::int64_t max_offset(const BroadcastPlan<3>& p, const std::size_t k) {
        std::int64_t output = 0;
        for (std::size_t i = 0; i < p.ndim; ++i) {
            output += (p.shape[i] - 1) * p.stride[k][i];
        }
        return output;
    }

    template<typename T, typename OpType>
    void run(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) {
        const auto sa = expand_strides(x1.getShape(), x1.getStride(), x3.getShape());
        const auto sb = expand_strides(x2.getShape(), x2.getStride(), x3.getShape());
        const auto plan = make_plan<3>(x3.getShape(), std::array{sa, sb, x3.getStride()});

        const std::int64_t n = numel_of(plan);
        if (n == 0) {
            return;
        }

        const bool narrow = n <= INT_MAX && max_offset(plan, 0) <= INT_MAX && max_offset(plan, 1) <= INT_MAX && max_offset(plan, 2) <= INT_MAX;

        const auto un = static_cast<std::size_t>(n);
        const int grid = grid_size(un, 1);

        if (narrow) {
            kernels::BinaryBroadcast<T, OpType, int><<<grid, kBlockSize>>>(plan, x1.as<T>(), x2.as<T>(), x3.as<T>(), un);
        } else {
            kernels::BinaryBroadcast<T, OpType, std::int64_t><<<grid, kBlockSize>>>(plan, x1.as<T>(), x2.as<T>(), x3.as<T>(), un);
        }
        const auto err = cudaGetLastError();
        CXM_CUDA_EXIT_IF(err, cudaGetErrorString(err));
    }

    template<typename OpType>
    void dispatch(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) {
        visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T> {
            run<T, OpType>(x1, x2, x3);
        });
    }
} //unnamed namespace

void Broadcast::add(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept {
    dispatch<ops::Add>(x1, x2, x3);
}
void Broadcast::sub(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept {
    dispatch<ops::Sub>(x1, x2, x3);
}
void Broadcast::mul(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept {
    dispatch<ops::Mul>(x1, x2, x3);
}
void Broadcast::div(const TensorAttribute& x1, const TensorAttribute& x2, TensorAttribute& x3) noexcept {
    dispatch<ops::Div>(x1, x2, x3);
}