//
// Created by muham on 22.11.2026.
//

#include "CortexMind/framework/Engine/AVX2/matrix.hpp"
#include <CortexMind/framework/Engine/AVX2/fma.hpp>
#include <CortexMind/framework/Engine/AVX2/mask-runtime.hpp>
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.hpp>
#include <CortexMind/framework/Engine/Kernels/binary.hpp>
#include <CortexMind/framework/Types/visit.hpp>
#include <tlx/concepts.hpp>
#include <xutility>

using namespace cortex::_fw::avx2;

void matrix_t::add(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Binary<T, ops::Add>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void matrix_t::sub(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Binary<T, ops::Sub>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void matrix_t::mul(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Binary<T, ops::Mul>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void matrix_t::div(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Binary<T, ops::Div>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void matrix_t::max(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Binary<T, ops::Max>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void matrix_t::min(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Binary<T, ops::Min>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void matrix_t::matmul(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        const auto xN = static_cast<std::size_t>(x1.getShape()[0]);
        const auto yN = static_cast<std::size_t>(x1.getShape()[1]);
        const auto zN = static_cast<std::size_t>(x2.getShape()[0]);

        std::fill_n(x3.as<T>(), xN * zN, 0.f);

        constexpr std::size_t NC = 256;

        for (std::size_t jc = 0; jc < zN; jc += NC) {
            constexpr std::size_t KC = 256;
            const std::size_t jc_end = std::min(jc + NC, zN);

            for (std::size_t kc = 0; kc < yN; kc += KC) {
                constexpr std::size_t MC = 96;
                const std::size_t kc_end = std::min(kc + KC, yN);

                for (std::size_t ic = 0; ic < xN; ic += MC) {
                    constexpr std::size_t MR = 8;
                    const std::size_t ic_end = std::min(ic + MC, xN);

                    for (std::size_t i = ic; i < ic_end; i += MR) {
                        constexpr std::size_t NR = 8;
                        const std::size_t ib = std::min(MR, ic_end - i);

                        for (std::size_t j = jc; j < jc_end; j += NR) {
                            const std::size_t jb = std::min(NR, jc_end - j);

                            vec8f acc[MR];
                            for (std::size_t r = 0; r < ib; ++r) {
                                acc[r] = zero();
                            }

                            if (ib == MR && jb == NR) {
                                for (std::size_t k = kc; k < kc_end; ++k) {
                                    const vec8f b_vec = avx2::loadu(x2.as<T>() + k * zN + j);

                                    acc[0] = fma::add(avx2::set1(x1.as<T>()[(i + 0) * yN + k]), b_vec, acc[0]);
                                    acc[1] = fma::add(avx2::set1(x1.as<T>()[(i + 1) * yN + k]), b_vec, acc[1]);
                                    acc[2] = fma::add(avx2::set1(x1.as<T>()[(i + 2) * yN + k]), b_vec, acc[2]);
                                    acc[3] = fma::add(avx2::set1(x1.as<T>()[(i + 3) * yN + k]), b_vec, acc[3]);
                                    acc[4] = fma::add(avx2::set1(x1.as<T>()[(i + 4) * yN + k]), b_vec, acc[4]);
                                    acc[5] = fma::add(avx2::set1(x1.as<T>()[(i + 5) * yN + k]), b_vec, acc[5]);
                                    acc[6] = fma::add(avx2::set1(x1.as<T>()[(i + 6) * yN + k]), b_vec, acc[6]);
                                    acc[7] = fma::add(avx2::set1(x1.as<T>()[(i + 7) * yN + k]), b_vec, acc[7]);
                                }

                                for (std::size_t r = 0; r < MR; ++r) {
                                    const vec8f prev = avx2::loadu(x3.as<T>() + (i + r) * zN + j);
                                    avx2::storeu(x3.as<T>() + (i + r) * zN + j, avx2::add(prev, acc[r]));
                                }
                            } else {
                                mask m(jb);
                                for (std::size_t k = kc; k < kc_end; ++k) {
                                    const vec8f b_vec = (jb == NR) ? avx2::loadu(x2.as<T>() + k * zN + j) : m.load(x2.as<T>() + k * zN + j);

                                    for (std::size_t r = 0; r < ib; ++r) {
                                        acc[r] = fma::add(avx2::set1(x1.as<T>()[(i + r) * yN + k]), b_vec, acc[r]);
                                    }
                                }

                                for (std::size_t r = 0; r < ib; ++r) {
                                    if (jb == NR) {
                                        const vec8f prev = avx2::loadu(x3.as<T>() + (i + r) * zN + j);
                                        avx2::storeu(x3.as<T>() + (i + r) * zN + j, avx2::add(prev, acc[r]));
                                    } else {
                                        const vec8f prev = m.load(x3.as<T>() + (i + r) * zN + j);
                                        m.store(x3.as<T>() + (i + r) * zN + j, avx2::add(prev, acc[r]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

void matrix_t::add(TensorAttribute &x1, const TensorAttribute &x2) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Binary<T, ops::Add>(x1.as<T>(), x2.as<T>(), x1.size());
    });
}

void matrix_t::sub(TensorAttribute &x1, const TensorAttribute &x2) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Binary<T, ops::Sub>(x1.as<T>(), x2.as<T>(), x1.size());
    });
}

void matrix_t::mul(TensorAttribute &x1, const TensorAttribute &x2) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Binary<T, ops::Mul>(x1.as<T>(), x2.as<T>(), x1.size());
    });
}

void matrix_t::div(TensorAttribute &x1, const TensorAttribute &x2) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Binary<T, ops::Div>(x1.as<T>(), x2.as<T>(), x1.size());
    });
}