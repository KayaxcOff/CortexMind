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

void reduce::sum(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        std::size_t i = 0;
        const std::size_t n = x1.size();

        vec8f acc0 = zero();
        vec8f acc1 = zero();
        vec8f acc2 = zero();
        vec8f acc3 = zero();

        for (; i + 32 <= n; i += 32) {
            const vec8f r0 = avx2::loadu(x1.as<T>() + i);
            const vec8f r1 = avx2::loadu(x1.as<T>() + i + 8);
            const vec8f r2 = avx2::loadu(x1.as<T>() + i + 16);
            const vec8f r3 = avx2::loadu(x1.as<T>() + i + 24);

            acc0 = add(acc0, r0);
            acc1 = add(acc1, r1);
            acc2 = add(acc2, r2);
            acc3 = add(acc3, r3);
        }

        for (; i + 8 <= n; i += 8) {
            const vec8f r0 = avx2::loadu(x1.as<T>() + i);
            acc0 = add(acc0, r0);
        }

        acc0 = add(add(acc0, acc1), add(acc2, acc3));
        float total = horizontal::sum(acc0);

        for (; i < n; ++i) {
            total += static_cast<float>(x1.as<T>()[i]);
        }

        x3.as<T>()[0] = static_cast<T>(total);
    });
}

void reduce::sum(const TensorAttribute &x1, TensorAttribute &x3, const std::size_t outer, const std::size_t dim, const std::size_t inner) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        if (inner == 1) {
            for (std::size_t i = 0; i < outer; ++i) {
                const T* in = x1.as<T>() + i * dim;

                std::size_t j = 0;
                vec8f acc0 = zero();
                vec8f acc1 = zero();
                vec8f acc2 = zero();
                vec8f acc3 = zero();

                for (; j + 32 <= dim; j += 32) {
                    acc0 = avx2::add(acc0, avx2::loadu(in + j));
                    acc1 = avx2::add(acc1, avx2::loadu(in + j + 8));
                    acc2 = avx2::add(acc2, avx2::loadu(in + j + 16));
                    acc3 = avx2::add(acc3, avx2::loadu(in + j + 24));
                }

                for (; j + 8 <= dim; j += 8) {
                    const vec8f r0 = avx2::loadu(in + j);
                    acc0 = add(acc0, r0);
                }

                acc0 = add(add(acc0, acc1), add(acc2, acc3));

                float total = horizontal::sum(acc0);

                for (; j < dim; ++j) {
                    total += static_cast<float>(in[j]);
                }

                x3.as<T>()[i] = static_cast<T>(total);
            }
            return;
        }

        for (std::size_t i = 0; i < outer; ++i) {
            const T* base = x1.as<T>() + i * dim * inner;
            T* out = x3.as<T>() + i * inner;

            std::size_t j = 0;
            for (; j + 8 <= inner; j += 8) {
                vec8f acc = zero();

                for (std::size_t k = 0; k < dim; ++k) {
                    const vec8f v = avx2::loadu(base + k * inner + j);

                    acc = add(acc, v);
                }

                alignas(32) float values[8];
                storeu(values, acc);

                for (int l = 0; l < 8; ++l) {
                    out[j + l] = static_cast<T>(values[l]);
                }
            }

            for (; j < inner; ++j) {
                float total = 0.0f;

                for (std::size_t k = 0; k < dim; ++k) {
                    total += static_cast<float>(base[k * inner + j]);
                }

                out[j] = static_cast<T>(total);
            }
        }
    });
}

void reduce::mean(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    sum(x1, x3);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        x3.as<T>()[0] = static_cast<float>(x3.as<T>()[0]) / static_cast<float>(x1.size());
    });
}

void reduce::mean(const TensorAttribute &x1, TensorAttribute &x3, const std::size_t outer, const std::size_t dim, const std::size_t inner) noexcept {
    sum(x1, x3, outer, dim, inner);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T> {
        for (std::size_t i = 0; i < outer; ++i) {
            for (std::size_t j = 0; j < inner; ++j) {
                const std::size_t idx = i * inner + j;
                x3.as<T>()[idx] = static_cast<T>(static_cast<float>(x3.as<T>()[idx]) / static_cast<float>(dim));
            }
        }
    });
}

void reduce::variance(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    mean(x1, x3);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        const auto m = static_cast<float>(x3.as<T>()[0]);
        const vec8f vm = set1(m);
        const std::size_t n = x1.size();

        std::size_t i = 0;
        vec8f acc0 = zero();
        vec8f acc1 = zero();
        vec8f acc2 = zero();
        vec8f acc3 = zero();

        for (; i + 32 <= n; i += 32) {
            const vec8f r0 = avx2::loadu(x1.as<T>() + i);
            const vec8f r1 = avx2::loadu(x1.as<T>() + i + 8);
            const vec8f r2 = avx2::loadu(x1.as<T>() + i + 16);
            const vec8f r3 = avx2::loadu(x1.as<T>() + i + 24);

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
            const vec8f r0 = avx2::loadu(x1.as<T>() + i);
            const vec8f d0 = sub(r0, vm);
            acc0 = fma::add(d0, d0, acc0);
        }

        acc0 = add(add(acc0, acc1), add(acc2, acc3));
        float sum = horizontal::sum(acc0);

        for (; i < n; ++i) {
            const float diff = static_cast<float>(x1.as<T>()[i]) - m;
            sum += diff * diff;
        }

        x3.as<T>()[0] = static_cast<T>(sum / static_cast<float>(n));
    });
}

void reduce::variance(const TensorAttribute &x1, TensorAttribute &x3, const std::size_t outer, const std::size_t dim, const std::size_t inner) noexcept {
    mean(x1, x3, outer, dim, inner);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T> {
        const T* in = x1.as<T>();
        T* out = x3.as<T>();

        if (inner == 1) {
            for (std::size_t i = 0; i < outer; ++i) {
                const T* row = in + i * dim;
                const auto mean_value = static_cast<float>(out[i]);

                float sum = 0.0f;
                std::size_t j = 0;

                for (; j + 8 <= dim; j += 8) {
                    const vec8f value = avx2::loadu(row + j);
                    const vec8f difference = sub(value, set1(mean_value));

                    sum += horizontal::sum(mul(difference, difference));
                }

                for (; j < dim; ++j) {
                    const float difference = static_cast<float>(row[j]) - mean_value;

                    sum += difference * difference;
                }

                out[i] = static_cast<T>(sum / static_cast<float>(dim));
            }
            return;
        }

        for (std::size_t i = 0; i < outer; ++i) {
            const T* base = in + i * dim * inner;
            T* output_row = out + i * inner;

            std::size_t j = 0;

            for (; j + 8 <= inner; j += 8) {
                vec8f acc = zero();
                const vec8f means = avx2::loadu(output_row + j);

                for (std::size_t k = 0; k < dim; ++k) {
                    const vec8f value = avx2::loadu(base + k * inner + j);
                    const vec8f difference = sub(value, means);

                    acc = add(acc, mul(difference, difference));
                }

                alignas(32) float values[8];
                storeu(values, acc);

                for (std::size_t l = 0; l < 8; ++l) {
                    output_row[j + l] = static_cast<T>(values[l] / static_cast<float>(dim));
                }
            }

            for (; j < inner; ++j) {
                const auto mean_value = static_cast<float>(output_row[j]);
                float sum = 0.0f;

                for (std::size_t k = 0; k < dim; ++k) {
                    const float difference = static_cast<float>(base[k * inner + j]) - mean_value;

                    sum += difference * difference;
                }

                output_row[j] = static_cast<T>(sum / static_cast<float>(dim));
            }
        }
    });
}

void reduce::stdv(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    variance(x1, x3);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        x3.as<T>()[0] = std::sqrt(static_cast<float>(x3.as<T>()[0]));
    });
}

void reduce::stdv(const TensorAttribute &x1, TensorAttribute &x3, const std::size_t outer, const std::size_t dim, const std::size_t inner) noexcept {
    variance(x1, x3, outer, dim, inner);
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T> {
        for (std::size_t i = 0; i < outer * inner; ++i) {
            const auto variance = static_cast<float>(x3.as<T>()[i]);
            x3.as<T>()[i] = static_cast<T>(std::sqrt(variance));
        }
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

void reduce::max(const TensorAttribute &x1, TensorAttribute &x3, const std::size_t outer, const std::size_t dim, const std::size_t inner) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T> {
        const T* in = x1.as<T>();
        T* out = x3.as<T>();

        if (inner == 1) {
            for (std::size_t i = 0; i < outer; ++i) {
                const T* row = in + i * dim;

                auto result = static_cast<T>(std::numeric_limits<float>::lowest());

                std::size_t j = 0;
                vec8f acc = avx2::set1(result);

                for (; j + 8 <= dim; j += 8) {
                    acc = avx2::max(acc, avx2::loadu(row + j));
                }

                result = horizontal::max(acc);

                for (; j < dim; ++j) {
                    result = std::max(static_cast<float>(result), static_cast<float>(row[j]));
                }

                out[i] = static_cast<T>(result);
            }
            return;
        }

        for (std::size_t i = 0; i < outer; ++i) {
            const T* base = in + i * dim * inner;
            T* output_row = out + i * inner;

            std::size_t j = 0;

            for (; j + 8 <= inner; j += 8) {
                vec8f acc = set1(static_cast<T>(std::numeric_limits<float>::lowest()));

                for (std::size_t k = 0; k < dim; ++k) {
                    acc = avx2::max(acc, avx2::loadu(base + k * inner + j));
                }

                alignas(32) float values[8];
                storeu(values, acc);

                for (std::size_t l = 0; l < 8; ++l) {
                    output_row[j + l] = static_cast<T>(values[l]);
                }
            }

            for (; j < inner; ++j) {
                auto result = static_cast<T>(std::numeric_limits<float>::lowest());

                for (std::size_t k = 0; k < dim; ++k) {
                    result = std::max(static_cast<float>(result), static_cast<float>(base[k * inner + j]));
                }

                output_row[j] = result;
            }
        }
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

void reduce::min(const TensorAttribute &x1, TensorAttribute &x3, const std::size_t outer, const std::size_t dim, const std::size_t inner) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T> {
        const T* in = x1.as<T>();
        T* out = x3.as<T>();

        if (inner == 1) {
            for (std::size_t i = 0; i < outer; ++i) {
                const T* row = in + i * dim;

                auto result = static_cast<T>(std::numeric_limits<float>::max());

                std::size_t j = 0;
                vec8f acc = avx2::set1(result);

                for (; j + 8 <= dim; j += 8) {
                    acc = avx2::min(acc, avx2::loadu(row + j));
                }

                result = horizontal::min(acc);

                for (; j < dim; ++j) {
                    result = std::min(static_cast<float>(result), static_cast<float>(row[j]));
                }

                out[i] = static_cast<T>(result);
            }
            return;
        }

        for (std::size_t i = 0; i < outer; ++i) {
            const T* base = in + i * dim * inner;
            T* output_row = out + i * inner;

            std::size_t j = 0;

            for (; j + 8 <= inner; j += 8) {
                vec8f acc = set1(static_cast<float>(std::numeric_limits<T>::max()));

                for (std::size_t k = 0; k < dim; ++k) {
                    acc = avx2::min(acc, avx2::loadu(base + k * inner + j));
                }

                alignas(32) float values[8];
                storeu(values, acc);

                for (std::size_t l = 0; l < 8; ++l) {
                    output_row[j + l] = static_cast<T>(values[l]);
                }
            }

            for (; j < inner; ++j) {
                auto result = static_cast<T>(std::numeric_limits<float>::max());

                for (std::size_t k = 0; k < dim; ++k) {
                    result = std::min(static_cast<float>(result), static_cast<float>(base[k * inner + j]));
                }

                output_row[j] = result;
            }
        }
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

void reduce::norm1(const TensorAttribute &x1, TensorAttribute &x3, const std::size_t outer, const std::size_t dim, const std::size_t inner) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T> {
        const T* in = x1.as<T>();
        T* out = x3.as<T>();

        if (inner == 1) {
            for (std::size_t i = 0; i < outer; ++i) {
                const T* row = in + i * dim;
                std::size_t j = 0;

                vec8f acc0 = zero();
                vec8f acc1 = zero();
                vec8f acc2 = zero();
                vec8f acc3 = zero();

                for (; j + 32 <= dim; j += 32) {
                    acc0 = add(acc0, avx2::abs(avx2::loadu(row + j)));
                    acc1 = add(acc1, avx2::abs(avx2::loadu(row + j + 8)));
                    acc2 = add(acc2, avx2::abs(avx2::loadu(row + j + 16)));
                    acc3 = add(acc3, avx2::abs(avx2::loadu(row + j + 24)));
                }

                for (; j + 8 <= dim; j += 8) {
                    acc0 = add(acc0, avx2::abs(avx2::loadu(row + j)));
                }

                acc0 = add(add(acc0, acc1), add(acc2, acc3));
                float total = horizontal::sum(acc0);

                for (; j < dim; ++j) {
                    total += std::abs(static_cast<float>(row[j]));
                }

                out[i] = static_cast<T>(total);
            }
            return;
        }

        for (std::size_t i = 0; i < outer; ++i) {
            const T* base = in + i * dim * inner;
            T* output_row = out + i * inner;

            std::size_t j = 0;
            for (; j + 8 <= inner; j += 8) {
                vec8f acc = zero();

                for (std::size_t k = 0; k < dim; ++k) {
                    const vec8f value = avx2::loadu(base + k * inner + j);
                    acc = add(acc, avx2::abs(value));
                }

                alignas(32) float values[8];
                storeu(values, acc);

                for (std::size_t l = 0; l < 8; ++l) {
                    output_row[j + l] = static_cast<T>(values[l]);
                }
            }

            for (; j < inner; ++j) {
                float total = 0.0f;

                for (std::size_t k = 0; k < dim; ++k) {
                    total += std::abs(static_cast<float>(base[k * inner + j]));
                }

                output_row[j] = static_cast<T>(total);
            }
        }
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

void reduce::norm2(const TensorAttribute &x1, TensorAttribute &x3, const std::size_t outer, const std::size_t dim, const std::size_t inner) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T> {
        const T* in = x1.as<T>();
        T* out = x3.as<T>();

        if (inner == 1) {
            for (std::size_t i = 0; i < outer; ++i) {
                const T* row = in + i * dim;
                std::size_t j = 0;

                vec8f acc0 = zero();
                vec8f acc1 = zero();
                vec8f acc2 = zero();
                vec8f acc3 = zero();

                for (; j + 32 <= dim; j += 32) {
                    const vec8f v0 = avx2::loadu(row + j);
                    const vec8f v1 = avx2::loadu(row + j + 8);
                    const vec8f v2 = avx2::loadu(row + j + 16);
                    const vec8f v3 = avx2::loadu(row + j + 24);

                    acc0 = fma::add(v0, v0, acc0);
                    acc1 = fma::add(v1, v1, acc1);
                    acc2 = fma::add(v2, v2, acc2);
                    acc3 = fma::add(v3, v3, acc3);
                }

                for (; j + 8 <= dim; j += 8) {
                    const vec8f value = avx2::loadu(row + j);
                    acc0 = fma::add(value, value, acc0);
                }

                acc0 = add(add(acc0, acc1), add(acc2, acc3));
                float total = horizontal::sum(acc0);

                for (; j < dim; ++j) {
                    const auto value = static_cast<float>(row[j]);
                    total += value * value;
                }

                out[i] = static_cast<T>(std::sqrt(total));
            }
            return;
        }

        for (std::size_t i = 0; i < outer; ++i) {
            const T* base = in + i * dim * inner;
            T* output_row = out + i * inner;

            std::size_t j = 0;
            for (; j + 8 <= inner; j += 8) {
                vec8f acc = zero();

                for (std::size_t k = 0; k < dim; ++k) {
                    const vec8f value = avx2::loadu(base + k * inner + j);
                    acc = fma::add(value, value, acc);
                }

                alignas(32) float values[8];
                storeu(values, acc);

                for (std::size_t l = 0; l < 8; ++l) {
                    output_row[j + l] = static_cast<T>(std::sqrt(values[l]));
                }
            }

            for (; j < inner; ++j) {
                float total = 0.0f;

                for (std::size_t k = 0; k < dim; ++k) {
                    const auto value = static_cast<float>(base[k * inner + j]);
                    total += value * value;
                }

                output_row[j] = static_cast<T>(std::sqrt(total));
            }
        }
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
        x3.as<std::int32_t>()[0] = bextIdx;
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
        x3.as<std::int32_t>()[0] = bextIdx;
    });
}