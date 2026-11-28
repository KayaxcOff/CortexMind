//
// Created by muham on 22.11.2026.
//

#include "CortexMind/framework/Engine/AVX2/reduce.hpp"
#include <CortexMind/framework/Engine/AVX2/fma.hpp>
#include <CortexMind/framework/Engine/AVX2/functions.hpp>
#include <CortexMind/framework/Engine/AVX2/horizontal.hpp>
#include <CortexMind/framework/Types/visit.hpp>
#include <tlx/concepts.hpp>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <utility>

using namespace cortex::_fw::avx2;

namespace {
    template <class T>
    std::pair<float, std::int32_t> reduce_lanes_max(const T* in, std::size_t n, vec8f best_val, const vec8i best_idx) noexcept {
        const float best_f = horizontal::max(best_val);
        alignas(32) std::int32_t idx_arr[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(idx_arr), best_idx);

        std::int32_t best_i = std::numeric_limits<std::int32_t>::max();
        const int eq_bits = cmp::mask(cmp::eq(best_val, set1(best_f)));
        for (int lane = 0; lane < 8; ++lane) {
            if (((eq_bits >> lane) & 1) != 0) {
                const std::int32_t cand_i = idx_arr[lane];
                if (cand_i < best_i) {
                    best_i = cand_i;
                }
            }
        }
        if (best_i == std::numeric_limits<std::int32_t>::max()) {
            best_i = 0;
        }

        const std::size_t tail_start = (n / 8) * 8;
        float cur_best = best_f;
        for (std::size_t k = tail_start; k < n; ++k) {
            const auto v = static_cast<float>(in[k]);
            if (v > cur_best) {
                cur_best = v;
                best_i = static_cast<std::int32_t>(k);
            }
        }

        return {cur_best, best_i};
    }

    template <class T>
    std::pair<float, std::int32_t> reduce_lanes_min(const T* in, std::size_t n, vec8f best_val, const vec8i best_idx) noexcept {
        const float best_f = horizontal::min(best_val);
        alignas(32) std::int32_t idx_arr[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(idx_arr), best_idx);

        std::int32_t best_i = std::numeric_limits<std::int32_t>::max();
        const int eq_bits = cmp::mask(cmp::eq(best_val, set1(best_f)));
        for (int lane = 0; lane < 8; ++lane) {
            if (((eq_bits >> lane) & 1) != 0) {
                const std::int32_t cand_i = idx_arr[lane];
                if (cand_i < best_i) {
                    best_i = cand_i;
                }
            }
        }
        if (best_i == std::numeric_limits<std::int32_t>::max()) {
            best_i = 0;
        }

        const std::size_t tail_start = (n / 8) * 8;
        float cur_best = best_f;
        for (std::size_t k = tail_start; k < n; ++k) {
            const auto v = static_cast<float>(in[k]);
            if (v < cur_best) {
                cur_best = v;
                best_i = static_cast<std::int32_t>(k);
            }
        }

        return {cur_best, best_i};
    }
} // namespace

void reduce::sum(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t i = 0;
        const std::size_t n = x1.size();

        auto in = x1.as<T>();

        vec8f acc0 = zero();
        vec8f acc1 = zero();
        vec8f acc2 = zero();
        vec8f acc3 = zero();

        for (; i + 32 <= n; i += 32) {
            const vec8f r0 = avx2::loadu(in + i);
            const vec8f r1 = avx2::loadu(in + i + 8);
            const vec8f r2 = avx2::loadu(in + i + 16);
            const vec8f r3 = avx2::loadu(in + i + 24);

            acc0 = add(acc0, r0);
            acc1 = add(acc1, r1);
            acc2 = add(acc2, r2);
            acc3 = add(acc3, r3);
        }

        for (; i + 8 <= n; i += 8) {
            const vec8f r0 = avx2::loadu(in + i);
            acc0 = add(acc0, r0);
        }

        acc0 = add(add(acc0, acc1), add(acc2, acc3));
        float total = horizontal::sum(acc0);

        for (; i < n; ++i) {
            total += static_cast<float>(in[i]);
        }

        x3.as<T>()[0] = static_cast<T>(total);
    });
}

void reduce::mean(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    sum(x1, x3);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        x3.as<T>()[0] = static_cast<float>(x3.as<T>()[0]) / static_cast<float>(x1.size());
    });
}

void reduce::variance(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    mean(x1, x3);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        const auto m = static_cast<float>(x3.as<T>()[0]);
        const vec8f vm = set1(m);
        const std::size_t n = x1.size();
        const auto* in = x1.as<T>();

        std::size_t i = 0;
        vec8f acc0 = zero();
        vec8f acc1 = zero();
        vec8f acc2 = zero();
        vec8f acc3 = zero();

        for (; i + 32 <= n; i += 32) {
            const vec8f r0 = avx2::loadu(in + i);
            const vec8f r1 = avx2::loadu(in + i + 8);
            const vec8f r2 = avx2::loadu(in + i + 16);
            const vec8f r3 = avx2::loadu(in + i + 24);

            const vec8f d0 = sub(r0, vm);
            const vec8f d1 = sub(r1, vm);
            const vec8f d2 = sub(r2, vm);
            const vec8f d3 = sub(r3, vm);

            acc0 = fma::add(d0, d0, acc0);
            acc1 = fma::add(d1, d1, acc1);
            acc2 = fma::add(d2, d2, acc2);
            acc3 = fma::add(d3, d3, acc3);
        }

        for (; i + 8 <= n; i += 8) {
            const vec8f r0 = avx2::loadu(in + i);
            const vec8f d0 = sub(r0, vm);
            acc0 = fma::add(d0, d0, acc0);
        }

        acc0 = add(add(acc0, acc1), add(acc2, acc3));
        float sum = horizontal::sum(acc0);

        for (; i < n; ++i) {
            const float diff = static_cast<float>(in[i]) - m;
            sum += diff * diff;
        }

        x3.as<T>()[0] = static_cast<T>(sum / static_cast<float>(n));
    });
}

void reduce::stdv(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    variance(x1, x3);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        x3.as<T>()[0] = std::sqrt(static_cast<float>(x3.as<T>()[0]));
    });
}

void reduce::max(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t i = 0;
        vec8f acc = avx2::set1(static_cast<T>(std::numeric_limits<float>::lowest()));

        for (; i + 8 <= x1.size(); i += 8) {
            const vec8f r0 = avx2::loadu(x1.as<T>() + i);
            acc = avx2::max(acc, r0);
        }
        float max = horizontal::max(acc);
        for (; i < x1.size(); ++i) {
            max = std::max(max, static_cast<float>(x1.as<T>()[i]));
        }
        x3.as<T>()[0] = max;
    });
}

void reduce::min(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t i = 0;
        vec8f acc = avx2::set1(static_cast<T>(std::numeric_limits<float>::max()));

        for (; i + 8 <= x1.size(); i += 8) {
            const vec8f r0 = avx2::loadu(x1.as<T>() + i);
            acc = avx2::min(acc, r0);
        }
        float min = horizontal::min(acc);
        for (; i < x1.size(); ++i) {
            min = std::min(min, static_cast<float>(x1.as<T>()[i]));
        }
        x3.as<T>()[0] = min;
    });
}

void reduce::norm1(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t i = 0;
        vec8f acc = zero();

        for (; i + 8 <= x1.size(); i += 8) {
            const vec8f r0 = avx2::loadu(x1.as<T>() + i);
            const vec8f r1 = avx2::abs(r0);
            acc = add(acc, r1);
        }
        float norm = horizontal::sum(acc);
        for (; i < x1.size(); ++i) {
            norm += std::abs(static_cast<float>(x1.as<T>()[i]));
        }
        x3.as<T>()[0] = static_cast<T>(norm);
    });
}

void reduce::norm2(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t i = 0;
        vec8f acc = zero();
        for (; i + 8 <= x1.size(); i += 8) {
            const vec8f r0 = avx2::loadu(x1.as<T>() + i);
            acc = fma::add(r0, r0, acc);
        }
        float norm = horizontal::sum(acc);
        for (; i < x1.size(); ++i) {
            norm += static_cast<float>(x1.as<T>()[i] * x1.as<T>()[i]);
        }
        x3.as<T>()[0] = static_cast<T>(std::sqrt(norm));
    });
}

void reduce::argmax(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        const std::size_t n = x1.size();
        const T* in = x1.as<T>();

        vec8f best_val = set1(-std::numeric_limits<float>::infinity());
        vec8i best_idx = _mm256_setzero_si256();

        alignas(32) float lane_best[8];
        alignas(32) std::int32_t lane_idx[8];
        _mm256_store_ps(lane_best, best_val);
        _mm256_store_si256(reinterpret_cast<vec8i*>(lane_idx), best_idx);

        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const vec8f r0 = avx2::loadu(in + i);
            const int m = cmp::mask(cmp::gt(r0, best_val));

            if (m != 0) {
                alignas(32) float cur_vals[8];
                _mm256_store_ps(cur_vals, r0);

                auto mask = static_cast<unsigned>(m);
                while (mask != 0) {
                    const int lane = std::countr_zero(mask);
                    lane_best[lane] = cur_vals[lane];
                    lane_idx[lane] = static_cast<std::int32_t>(i + static_cast<std::size_t>(lane));
                    mask &= (mask - 1);
                }

                best_val = _mm256_load_ps(lane_best);
                best_idx = _mm256_load_si256(reinterpret_cast<const vec8i*>(lane_idx));
            }
        }

        const auto [_, idx] = reduce_lanes_max(in, n, best_val, best_idx);
        x3.as<std::int32_t>()[0] = idx;
    });
}

void reduce::argmin(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        const std::size_t n = x1.size();
        const T* in = x1.as<T>();

        vec8f best_val = set1(std::numeric_limits<float>::infinity());
        vec8i best_idx = _mm256_setzero_si256();

        alignas(32) float lane_best[8];
        alignas(32) std::int32_t lane_idx[8];
        _mm256_store_ps(lane_best, best_val);
        _mm256_store_si256(reinterpret_cast<vec8i*>(lane_idx), best_idx);

        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const vec8f r0 = avx2::loadu(in + i);
            const int m = cmp::mask(cmp::lt(r0, best_val));

            if (m != 0) {
                alignas(32) float cur_vals[8];
                _mm256_store_ps(cur_vals, r0);

                auto mask = static_cast<unsigned>(m);
                while (mask != 0) {
                    const int lane = std::countr_zero(mask);
                    lane_best[lane] = cur_vals[lane];
                    lane_idx[lane] = static_cast<std::int32_t>(i + static_cast<std::size_t>(lane));
                    mask &= (mask - 1);
                }

                best_val = _mm256_load_ps(lane_best);
                best_idx = _mm256_load_si256(reinterpret_cast<const vec8i*>(lane_idx));
            }
        }

        const auto [_, idx] = reduce_lanes_min(in, n, best_val, best_idx);
        x3.as<std::int32_t>()[0] = idx;
    });
}