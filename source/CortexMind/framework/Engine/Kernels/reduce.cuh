//
// Created by muham on 6.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_REDUCE_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_REDUCE_CUH

#include <CortexMind/detail/defines.hpp>
#include <CortexMind/framework/Engine/CUDA/loops.cuh>
#include <CortexMind/framework/Engine/CUDA/reinterpret.cuh>
#include <CortexMind/framework/Engine/CUDA/traits.cuh>
#include <CortexMind/framework/Engine/KernelOps/Virtual/base.cuh>
#include <tlx/concepts.hpp>

namespace cortex::_fw::kernels {
    template<tlx::tmtype_like T, tlx::extend<ops::OpBase> OpType>
    CXM_GLOBAL
    void Reduce(const T* __restrict__ x1, T* __restrict__ x3, const std::size_t N) {
        using Traits = nv::DevTraits<T>;
        using Vec = Traits::vector_type;

        CXM_SHARED float partial[256];

        constexpr std::size_t vec_size = Traits::size;

        const std::size_t vector_count = N / vec_size;
        const std::size_t tail_start = vector_count * vec_size;

        OpType op;
        nv::reinterpret r;

        const Vec* x1v = r(x1);

        CXM_VEC_FOR(i, vector_count) {
            op(x1v[i]);
        }

        CUDA_TAIL_FOR(i, tail_start, N) {
            op(x1[i]);
        }

        partial[threadIdx.x] = op.get();

        __syncthreads();

        for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                partial[threadIdx.x] += partial[threadIdx.x + stride];
            }

            __syncthreads();
        }

        if (threadIdx.x == 0) {
            x3[0] = static_cast<T>(partial[0]);
        }
    }

    template<tlx::ttype_like T>
    CXM_GLOBAL
    void Sum(const T* __restrict__ x1, T* __restrict__ x3, const std::size_t outer, const std::size_t dim, const std::size_t inner) {
        CXM_VEC_FOR(idx, outer * inner) {
            const std::size_t o = idx / inner;
            const std::size_t i = idx % inner;

            const std::size_t base = o * dim * inner + i;

            T sum{};

            for (std::size_t d = 0; d < dim; ++d) {
                sum += x1[base + d * inner];
            }

            x3[idx] = sum;
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_REDUCE_CUH