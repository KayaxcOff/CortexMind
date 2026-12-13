//
// Created by muham on 13.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_BROADCAST_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_BROADCAST_CUH

#include <CortexMind/detail/defines.hpp>
#include <CortexMind/framework/Engine/KernelOps/Virtual/base.cuh>
#include <CortexMind/framework/Tools/broadcast.hpp>
#include <tlx/concepts.hpp>
#include <cstddef>
#include <device_launch_parameters.h>
#include <type_traits>

namespace cortex::_fw::kernels {
    static_assert(std::is_trivially_copyable_v<BroadcastPlan<3>>, "BroadcastPlan must be passable as a kernel argument");

    template<tlx::tmtype_like T, tlx::extend<ops::OpBase> OpType, typename Idx>
    CXM_GLOBAL
    void BinaryBroadcast(const BroadcastPlan<3> plan, const T* a, const T* b, T* out, const std::size_t n) {
        const OpType op{};
        const int nd = static_cast<int>(plan.ndim);
        const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < n; i += step) {
            Idx rem = static_cast<Idx>(i);
            Idx oa = 0, ob = 0, oo = 0;

            #pragma unroll
            for (int d = MAX_DIMS - 1; d >= 0; --d) {
                if (d < nd) {
                    const Idx s = static_cast<Idx>(plan.shape[d]);
                    const Idx c = rem % s;
                    rem /= s;
                    oa += c * static_cast<Idx>(plan.stride[0][d]);
                    ob += c * static_cast<Idx>(plan.stride[1][d]);
                    oo += c * static_cast<Idx>(plan.stride[2][d]);
                }
            }
            out[oo] = op(a[oa], b[ob]);
        }
    }
} //namespace cortex::_fw::kernels

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_BROADCAST_CUH