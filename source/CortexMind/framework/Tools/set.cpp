//
// Created by muham on 20.12.2026.
//

#include "CortexMind/framework/Tools/set.hpp"
#include <CortexMind/framework/Engine/AVX2/functions.hpp>
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Engine/CUDA/set.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <CortexMind/framework/Types/visit.hpp>
#include <tlx/concepts.hpp>

using namespace cortex::_fw;

namespace {
    template<tlx::tmtype_like T>
    void set(T* __restrict x, float value, const std::size_t N) {
        std::size_t i = 0;
        avx2::vec8f r1 = avx2::set1(value);
        for (; i + 8 <= N; i += 8) {
            avx2::storeu(x + i, r1);
        }
        for (; i < N; ++i) {
            x[i] = static_cast<T>(value);
        }
    }
} //unnamed namespace

void TensorSet::Init(TensorAttribute &x3, float value) noexcept {
    visit_dtype(x3.dtype(), [&]<tlx::tmtype_like T>{
        if (x3.device() == DeviceType::kHOST) {
            set(x3.as<T>(), value, x3.size());
        } else {
            #if CXM_IS_CUDA_AVAILABLE
                nv::set(x3.as<T>(), value, x3.size());
            #endif //#if CXM_IS_CUDA_AVAILABLE
        }
    });
}
