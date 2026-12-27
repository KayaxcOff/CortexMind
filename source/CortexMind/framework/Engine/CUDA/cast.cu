//
// Created by muham on 19.12.2026.
//

#include "CortexMind/framework/Engine/CUDA/cast.cuh"
#include <CortexMind/framework/Engine/Kernels/cast.cuh>

using namespace cortex::_fw::nv;
using namespace cortex::_fw;

namespace {
    template<typename Dst, typename Src>
    void launch(Dst* dst, const Src* src, const std::size_t size) {
        if (size == 0) {
            return;
        }

        constexpr unsigned int threads = 256;

        const auto blocks = static_cast<unsigned int>((size + threads - 1) / threads);

        kernels::cast<Dst, Src><<<blocks, threads>>>(dst, src, size);
    }
} //unnamed namespace

void cast::operator()(float *dst, const tlx::bfloat16 *src, const std::size_t size) const noexcept {
    launch(dst, reinterpret_cast<const __nv_bfloat16*>(src), size);
}

void cast::operator()(float *dst, const tlx::half *src, const std::size_t size) const  noexcept {
    launch(dst, reinterpret_cast<const __nv_half*>(src), size);
}

void cast::operator()(float *dst, const std::int32_t *src, const std::size_t size) const  noexcept {
    launch(dst, src, size);
}

void cast::operator()(float *dst, const float *src, std::size_t size) const noexcept {

}

void cast::operator()(tlx::bfloat16 *dst, const float *src, const std::size_t size) const  noexcept {
    launch(reinterpret_cast<__nv_bfloat16*>(dst), src, size);
}

void cast::operator()(tlx::bfloat16 *dst, const tlx::half *src, const std::size_t size) const noexcept {
    launch(reinterpret_cast<__nv_bfloat16*>(dst), src, size);
}

void cast::operator()(tlx::bfloat16 *dst, const std::int32_t *src, const std::size_t size) const  noexcept {
    launch(reinterpret_cast<__nv_bfloat16*>(dst), src, size);
}

void cast::operator()(tlx::bfloat16 *dst, const tlx::bfloat16 *src, std::size_t size) const noexcept {

}

void cast::operator()(tlx::half *dst, const float *src, const std::size_t size) const  noexcept {
    launch(reinterpret_cast<__half*>(dst), src, size);
}

void cast::operator()(tlx::half *dst, const tlx::bfloat16 *src, const std::size_t size) const noexcept {
    launch(reinterpret_cast<__nv_half*>(dst), reinterpret_cast<const __nv_bfloat16*>(src), size);
}

void cast::operator()(tlx::half *dst, const std::int32_t *src, const std::size_t size) const noexcept {
    launch(reinterpret_cast<__half*>(dst), src, size);
}

void cast::operator()(tlx::half *dst, const tlx::half *src, std::size_t size) const noexcept {

}

void cast::operator()(std::int32_t *dst, const float *src, const std::size_t size) const noexcept {
    launch(dst, src, size);
}

void cast::operator()(std::int32_t *dst, const tlx::bfloat16 *src, const std::size_t size) const noexcept {
    launch(dst, reinterpret_cast<const __nv_bfloat16*>(src), size);
}

void cast::operator()(std::int32_t *dst, const tlx::half *src, const std::size_t size) const noexcept {
    launch(dst, reinterpret_cast<const __nv_half*>(src), size);
}

void cast::operator()(std::int32_t *dst, const std::int32_t *src, std::size_t size) const noexcept {

}