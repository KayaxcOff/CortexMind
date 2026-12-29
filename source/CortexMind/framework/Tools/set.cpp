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
#include <tlx/random.hpp>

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

    template<tlx::tmtype_like T>
    void random(T* __restrict x, const std::uint64_t seed, const std::size_t N) {
        std::size_t i = 0;
        const tlx::WyHash64 wy(seed);
        for (; i + 8 <= N; i += 8) {
            avx2::vec8f r1 = avx2::set(
                wy.uniform<float>(i + 0),
                wy.uniform<float>(i + 1),
                wy.uniform<float>(i + 2),
                wy.uniform<float>(i + 3),
                wy.uniform<float>(i + 4),
                wy.uniform<float>(i + 5),
                wy.uniform<float>(i + 6),
                wy.uniform<float>(i + 7)
            );
            avx2::storeu(x + i, r1);
        }
        for (; i < N; ++i) {
            x[i] = static_cast<T>(static_cast<float>(wy.uniform<T>(i)));
        }
    }
} //unnamed namespace

void TensorInit::Value(TensorAttribute &x3, float value) noexcept {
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

void TensorInit::Random(TensorAttribute &x3, std::uint64_t seed) noexcept {
    visit_dtype(x3.dtype(), [&]<tlx::tmtype_like T>{
        if (x3.device() == DeviceType::kHOST) {
            random(x3.as<T>(), seed, x3.size());
        }
    });
}