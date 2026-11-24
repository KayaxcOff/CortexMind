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

using namespace cortex::_fw::avx2;

void reduce::sum(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t i = 0;
        vec8f acc = zero();
        for (; i + 8 <= x1.size(); i += 8) {
            const vec8f r0 = avx2::loadu(x1.as<T>() + i);
            acc = add(acc, r0);
        }
        float sum = horizontal::sum(acc);
        for (; i < x1.size(); ++i) {
            sum += static_cast<float>(x1.as<T>()[i]);
        }
        x3.as<T>()[0] = sum;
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
        const T m = x3.as<T>()[0];
        const vec8f vm = set1(m);

        std::size_t i = 0;
        vec8f acc = zero();
        for (; i + 8 <= x1.size(); i += 8) {
            const vec8f r0 = avx2::loadu(x1.as<T>() + i);
            const vec8f diff = add(r0, vm);
            acc = fma::add(diff, diff, acc);
        }
        float sum = horizontal::sum(acc);
        for (; i < x1.size(); ++i) {
            const auto diff = static_cast<float>(x3.as<T>()[i] - m);
            sum += diff * diff;
        }
        x3.as<T>()[0] = sum / static_cast<float>(x1.size());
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
        vec8f acc = set1(std::numeric_limits<T>::lowest());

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
        vec8f acc = set1(std::numeric_limits<T>::max());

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
            const vec8f r0 = avx2::load(x1.as<T>() + i);
            const vec8f r1 = avx2::abs(r0);
            acc = add(acc, r1);
        }
        float norm = horizontal::sum(acc);
        for (; i < x1.size(); ++i) {
            norm += std::abs(static_cast<float>(x3.as<T>()[i]));
        }
        x3.as<T>()[0] = static_cast<T>(norm);
    });
}

void reduce::norm2(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t i = 0;
        vec8f acc = zero();
        for (; i + 8 <= x1.size(); i += 8) {
            const vec8f r0 = avx2::load(x1.as<T>() + i);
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
        std::size_t i = 0;
        T best_v = x1.as<T>()[0];
        int bextIdx = 0;

        for (; i + 8 <= x1.size(); i += 8) {
            const vec8f r0 = avx2::load(x1.as<T>() + i);
            const int laneIdx = horizontal::argmax(r0);

            const T candidate = x1.as<T>()[i + laneIdx];

            if (candidate > best_v) {
                best_v = candidate;
                bextIdx = static_cast<std::int32_t>(i + laneIdx);
            }
        }
        for (; i < x1.size(); ++i) {
            if (x1.as<T>()[i] > best_v) {
                best_v = x1.as<T>()[i];
                bextIdx = static_cast<std::int32_t>(i);
            }
        }
        x3.as<T>()[0] = bextIdx;
    });
}

void reduce::argmin(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t i = 0;
        T best_v = x1.as<T>()[0];
        int bextIdx = 0;

        for (; i + 8 <= x1.size(); i += 8) {
            const vec8f r0 = avx2::load(x1.as<T>() + i);
            const int laneIdx = horizontal::argmin(r0);

            const T candidate = x1.as<T>()[i + laneIdx];

            if (candidate < best_v) {
                best_v = candidate;
                bextIdx = static_cast<std::int32_t>(i + laneIdx);
            }
        }
        for (; i < x1.size(); ++i) {
            if (x1.as<T>()[i] < best_v) {
                best_v = x1.as<T>()[i];
                bextIdx = static_cast<std::int32_t>(i);
            }
        }
        x3.as<T>()[0] = bextIdx;
    });
}