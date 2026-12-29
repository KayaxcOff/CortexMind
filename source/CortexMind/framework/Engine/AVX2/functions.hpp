//
// Created by muham on 1.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_FUNCTIONS_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_FUNCTIONS_HPP

#include <CortexMind/framework/Engine/AVX2/cmp.hpp>
#include <CortexMind/framework/Engine/AVX2/fma.hpp>
#include <CortexMind/framework/Engine/AVX2/types.hpp>
#include <tlx/float.hpp>

namespace cortex::_fw::avx2 {
    /**
     * @brief Loads eight aligned single-precision floating-point values.
     * @param src Pointer to the aligned source data.
     * @return A vector containing the loaded values.
     */
    [[nodiscard]]
    inline vec8f load(const float* src) {
        return _mm256_load_ps(src);
    }

    /**
     * @brief Loads eight aligned 32-bit integers and converts them to single precision.
     * @param src Pointer to the aligned source data.
     * @return A vector containing the converted values.
     */
    [[nodiscard]]
    inline vec8f load(const std::int32_t* src) {
        const __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src));
        return _mm256_cvtepi32_ps(v);
    }

    /**
     * @brief Loads eight bfloat16 values and converts them to single precision.
     * @param src Pointer to the source data.
     * @return A vector containing the converted values.
     */
    [[nodiscard]]
    inline vec8f load(const tlx::bfloat16* src) {
        const auto* raw = reinterpret_cast<const std::uint16_t*>(src);
        const vec4i bits16  = _mm_load_si128(reinterpret_cast<const vec4i*>(raw));
        const vec8i widened = _mm256_cvtepu16_epi32(bits16);
        const vec8i shifted = _mm256_slli_epi32(widened, 16);
        return _mm256_castsi256_ps(shifted);
    }

    /**
     * @brief Loads eight half-precision values and converts them to single precision.
     * @param src Pointer to the source data.
     * @return A vector containing the converted values.
     */
    [[nodiscard]]
    inline vec8f load(const tlx::half* src) {
        const auto* raw = reinterpret_cast<const std::uint16_t*>(src);
        const vec4i bits16 = _mm_loadu_si128(reinterpret_cast<const vec4i*>(raw));
        return _mm256_cvtph_ps(bits16);
    }

    /**
     * @brief Stores eight single-precision floating-point values into aligned memory.
     * @param dst Pointer to the aligned destination buffer.
     * @param src Source vector.
     */
    inline void store(float* dst, const vec8f& src) {
        _mm256_store_ps(dst, src);
    }

    /**
     * @brief Converts and stores eight single-precision values as bfloat16.
     * @param dst Pointer to the destination buffer.
     * @param src Source vector.
     */
    inline void store(tlx::bfloat16* dst, const vec8f& src) {
        auto* raw = reinterpret_cast<std::uint16_t*>(dst);
        const vec8i bias = _mm256_set1_epi32(0x7FFF);
        const vec8i one  = _mm256_set1_epi32(1);
        const vec8i bits = _mm256_castps_si256(src);
        const vec8i lsb  = _mm256_and_si256(_mm256_srli_epi32(bits, 16), one);
        const vec8i rounded = _mm256_add_epi32(bits, _mm256_add_epi32(bias, lsb));
        const vec8i shifted = _mm256_srli_epi32(rounded, 16);
        const vec4i lo = _mm256_castsi256_si128(shifted);
        const vec4i hi = _mm256_extracti128_si256(shifted, 1);
        _mm_store_si128(reinterpret_cast<vec4i*>(raw), _mm_packus_epi32(lo, hi));
    }

    /**
     * @brief Converts and stores eight single-precision values as half precision.
     * @param dst Pointer to the destination buffer.
     * @param src Source vector.
     */
    inline void store(tlx::half* dst, const vec8f& src) {
        auto* raw = reinterpret_cast<std::uint16_t*>(dst);
        const vec4i h = _mm256_cvtps_ph(src, _MM_FROUND_TO_NEAREST_INT);
        _mm_store_si128(reinterpret_cast<vec4i*>(raw), h);
    }

    /**
     * @brief Loads eight unaligned single-precision floating-point values.
     * @param src Pointer to the source data.
     * @return A vector containing the loaded values.
     */
    [[nodiscard]]
    inline vec8f loadu(const float* src) {
        return _mm256_loadu_ps(src);
    }

    /**
     * @brief Loads eight unaligned 32-bit integers and converts them to single precision.
     * @param src Pointer to the source data.
     * @return A vector containing the converted values.
     */
    [[nodiscard]]
    inline vec8f loadu(const std::int32_t* src){
        const vec8i v = _mm256_loadu_si256(reinterpret_cast<const vec8i*>(src));
        return _mm256_cvtepi32_ps(v);
    }

    /**
     * @brief Loads eight unaligned bfloat16 values and converts them to single precision.
     * @param src Pointer to the source data.
     * @return A vector containing the converted values.
     */
    [[nodiscard]]
    inline vec8f loadu(const tlx::bfloat16* src) {
        const auto* raw = reinterpret_cast<const std::uint16_t*>(src);
        const vec4i bits16  = _mm_loadu_si128(reinterpret_cast<const vec4i*>(raw));
        const vec8i widened = _mm256_cvtepu16_epi32(bits16);
        const vec8i shifted = _mm256_slli_epi32(widened, 16);
        return _mm256_castsi256_ps(shifted);
    }

    /**
     * @brief Loads eight unaligned half-precision values and converts them to single precision.
     * @param src Pointer to the source data.
     * @return A vector containing the converted values.
     */
    [[nodiscard]]
    inline vec8f loadu(const tlx::half* src) {
        const auto* raw = reinterpret_cast<const std::uint16_t*>(src);
        const vec4i bits16 = _mm_loadu_si128(reinterpret_cast<const vec4i*>(raw));
        return _mm256_cvtph_ps(bits16);
    }

    /**
     * @brief Stores eight single-precision floating-point values into unaligned memory.
     * @param dst Pointer to the destination buffer.
     * @param src Source vector.
     */
    inline void storeu(float* dst, const vec8f& src) {
        _mm256_storeu_ps(dst, src);
    }

    /**
     * @brief Converts and stores eight single-precision values as bfloat16 in unaligned memory.
     * @param dst Pointer to the destination buffer.
     * @param src Source vector.
     */
    inline void storeu(tlx::bfloat16* dst, const vec8f& src) {
        auto* raw = reinterpret_cast<std::uint16_t*>(dst);
        const vec8i bias = _mm256_set1_epi32(0x7FFF);
        const vec8i one  = _mm256_set1_epi32(1);
        const vec8i bits = _mm256_castps_si256(src);
        const vec8i lsb  = _mm256_and_si256(_mm256_srli_epi32(bits, 16), one);
        const vec8i rounded = _mm256_add_epi32(bits, _mm256_add_epi32(bias, lsb));
        const vec8i shifted = _mm256_srli_epi32(rounded, 16);
        const vec4i lo = _mm256_castsi256_si128(shifted);
        const vec4i hi = _mm256_extracti128_si256(shifted, 1);
        _mm_storeu_si128(reinterpret_cast<vec4i*>(raw), _mm_packus_epi32(lo, hi));
    }
    /**
     * @brief Converts and stores eight single-precision values as half precision in unaligned memory.
     * @param dst Pointer to the destination buffer.
     * @param src Source vector.
     */
    inline void storeu(tlx::half* dst, const vec8f& src) {
        auto* raw = reinterpret_cast<std::uint16_t*>(dst);
        const vec4i h = _mm256_cvtps_ph(src, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<vec4i*>(raw), h);
    }

    inline void storeu(std::int32_t* dst, const vec8i& src) {
        _mm256_storeu_si256(reinterpret_cast<vec8i*>(dst), src);
    }

    inline void storeu(std::int32_t* dst, const vec8f& src) {
        const vec8i data = _mm256_cvttps_epi32(src);
        _mm256_storeu_si256(reinterpret_cast<vec8i*>(dst), data);
    }

    /**
     * @brief Loads strided elements into a vector.
     *
     * Converts the selected elements to float and zero-fills
     * the remaining vector lanes.
     *
     * @tparam T Source element type.
     * @param src Pointer to the source data.
     * @param stride Distance between consecutive source elements.
     * @param n Number of elements to load.
     * @return Vector containing the loaded elements.
     */
    template<typename T>
    [[nodiscard]]
    vec8f loadn(const T* src, const std::int64_t stride, const std::size_t n) {
        alignas(32) float tmp[8] = {};
        for (std::size_t i = 0; i < n; ++i) {
            tmp[i] = static_cast<float>(src[static_cast<std::int64_t>(i) * stride]);
        }
        return loadu(tmp);
    }
    /**
     * @brief Stores vector elements into a destination array.
     *
     * Converts and stores the first n vector elements
     * using the destination element type.
     *
     * @tparam T Destination element type.
     * @param dst Pointer to the destination data.
     * @param src Source vector.
     * @param n Number of elements to store.
     */
    template<typename T>
    void storen(T* dst, const vec8f& src, const std::size_t n) {
        alignas(32) float tmp[8];
        storeu(tmp, src);
        for (std::size_t i = 0; i < n; ++i) {
            dst[i] = static_cast<T>(tmp[i]);
        }
    }

    /**
     * @brief Broadcasts a single-precision value across all vector elements.
     * @param value Value to broadcast.
     * @return A vector containing eight copies of the value.
     */
    [[nodiscard]]
    inline vec8f set1(const float value) {
        return _mm256_set1_ps(value);
    }

    [[nodiscard]]
    inline vec8f set(const float a0, const float a1, const float a2, const float a3, const float a4, const float a5, const float a6, const float a7) {
        return _mm256_setr_ps(a0, a1, a2, a3, a4, a5, a6, a7);
    }

    /**
     * @brief Converts and broadcasts a bfloat16 value across all vector elements.
     * @param value Value to convert and broadcast.
     * @return A vector containing eight copies of the converted value.
     */
    [[nodiscard]]
    inline vec8f set1(const tlx::bfloat16 value) {
        return _mm256_set1_ps(static_cast<float>(value));
    }

    /**
     * @brief Converts and broadcasts a half-precision value across all vector elements.
     * @param value Value to convert and broadcast.
     * @return A vector containing eight copies of the converted value.
     */
    [[nodiscard]]
    inline vec8f set1(const tlx::half value) {
        return _mm256_set1_ps(static_cast<float>(value));
    }

    /**
     * @brief Creates a vector with all elements initialized to zero.
     * @return A zero-initialized vector.
     */
    [[nodiscard]]
    inline vec8f zero() {
        return _mm256_setzero_ps();
    }

    /**
     * @brief Performs element-wise addition of two vectors.
     * @param x1 First input vector.
     * @param x2 Second input vector.
     * @return The resulting vector (x1 + x2).
     */
    [[nodiscard]]
    inline vec8f add(const vec8f& x1, const vec8f& x2) {
        return _mm256_add_ps(x1, x2);
    }

    /**
     * @brief Performs element-wise subtraction of two vectors.
     * @param x1 First input vector.
     * @param x2 Second input vector.
     * @return The resulting vector (x1 - x2).
     */
    [[nodiscard]]
    inline vec8f sub(const vec8f& x1, const vec8f& x2) {
        return _mm256_sub_ps(x1, x2);
    }

    /**
     * @brief Performs element-wise multiplication of two vectors.
     * @param x1 First input vector.
     * @param x2 Second input vector.
     * @return The resulting vector (x1 * x2).
     */
    [[nodiscard]]
    inline vec8f mul(const vec8f& x1, const vec8f& x2) {
        return _mm256_mul_ps(x1, x2);
    }

    /**
     * @brief Performs element-wise division of two vectors.
     * @param x1 Numerator vector.
     * @param x2 Denominator vector.
     * @return The resulting vector (x1 / x2).
     */
    [[nodiscard]]
    inline vec8f div(const vec8f& x1, const vec8f& x2) {
        return _mm256_div_ps(x1, x2);
    }

    /**
     * @brief Calculates the element-wise square of a vector.
     * @param x Input vector.
     * @return The resulting vector (x * x).
     */
    [[nodiscard]]
    inline vec8f square(const vec8f& x) {
        return mul(x, x);
    }

    /**
     * @brief Raises each vector element to the corresponding power.
     * @param x1 Base vector.
     * @param x2 Exponent vector.
     * @return The resulting vector (x1 ^ x2).
     */
    [[nodiscard]]
    inline vec8f pow(const vec8f& x1, const vec8f& x2) {
        return _mm256_pow_ps(x1, x2);
    }

    /**
     * @brief Calculates the element-wise square root.
     * @param x Input vector.
     * @return The square root of each element.
     */
    [[nodiscard]]
    inline vec8f sqrt(const vec8f& x) {
        return _mm256_sqrt_ps(x);
    }

    /**
     * @brief Calculates the approximate element-wise reciprocal square root.
     * @param x Input vector.
     * @return The approximate reciprocal square root of each element.
     */
    [[nodiscard]]
    inline vec8f rsqrt(const vec8f& x) {
        return _mm256_rsqrt_ps(x);
    }

    /**
     * @brief Calculates the element-wise natural logarithm.
     * @param x Input vector.
     * @return The natural logarithm of each element.
     */
    [[nodiscard]]
    inline vec8f log(const vec8f& x) {
        return _mm256_log_ps(x);
    }

    /**
     * @brief Calculates the element-wise exponential function.
     * @param x Input vector.
     * @return The exponential of each element (e^x).
     */
    [[nodiscard]]
    inline vec8f exp(const vec8f& x) {
        return _mm256_exp_ps(x);
    }

    /**
     * @brief Calculates the element-wise sine.
     * @param x Input vector in radians.
     * @return The sine of each element.
     */
    [[nodiscard]]
    inline vec8f sin(const vec8f& x) {
        return _mm256_sin_ps(x);
    }

    /**
     * @brief Calculates the element-wise cosine.
     * @param x Input vector in radians.
     * @return The cosine of each element.
     */
    [[nodiscard]]
    inline vec8f cos(const vec8f& x) {
        return _mm256_cos_ps(x);
    }

    /**
     * @brief Calculates the element-wise error function.
     * @param x Input vector.
     * @return The error function evaluated for each element.
     */
    [[nodiscard]]
    inline vec8f erf(const vec8f& x) {
        return _mm256_erf_ps(x);
    }

    /**
     * @brief Calculates the absolute value of each vector element.
     * @param x Input vector.
     * @return A vector containing the absolute values.
     */
    [[nodiscard]]
    inline vec8f abs(const vec8f& x) {
        return _mm256_andnot_ps(set1(-0.0f), x);
    }

    /**
     * @brief Negates each vector element.
     * @param x Input vector.
     * @return The negated vector (-x).
     */
    [[nodiscard]]
    inline vec8f neg(const vec8f& x) {
        return _mm256_xor_ps(x, set1(-0.0f));
    }

    /**
     * @brief Calculates the approximate element-wise reciprocal.
     * @param x Input vector.
     * @return The approximate reciprocal of each element.
     */
    [[nodiscard]]
    inline vec8f rcp(const vec8f& x) {
        return _mm256_rcp_ps(x);
    }

    /**
     * @brief Performs element-wise linear interpolation.
     * @param x1 Starting values.
     * @param x2 Ending values.
     * @param x3 Interpolation factors.
     * @return The interpolated values (x1 + x3 * (x2 - x1)).
     */
    [[nodiscard]]
    inline vec8f lerp(const vec8f& x1, const vec8f& x2, const vec8f& x3) {
        return fma::add(x3, sub(x2, x1), x1);
    }

    /**
     * @brief Gathers single-precision values from memory using vector indices.
     * @param src Pointer to the source data.
     * @param idx Vector containing the element indices.
     * @return A vector containing the gathered values.
     */
    [[nodiscard]]
    inline vec8f gather(const float* src, const vec8i idx) {
        return _mm256_i32gather_ps(src, idx, sizeof(float));
    }

    /**
     * @brief Rearranges elements from two vectors using a compile-time shuffle mask.
     * @tparam imm Immediate shuffle control mask.
     * @param x1 First input vector.
     * @param x2 Second input vector.
     * @return A vector containing the shuffled elements.
     */
    template<std::int32_t imm>
    [[nodiscard]]
    vec8f shuffle(const vec8f& x1, const vec8f& x2) {
        return _mm256_shuffle_ps(x1, x2, imm);
    }

    /**
     * @brief Calculates an approximate reciprocal using one Newton-Raphson refinement step.
     * @param Xx Input vector.
     * @return The refined reciprocal approximation.
     */
    [[nodiscard]]
    inline vec8f nr(const vec8f Xx) {
        const vec8f r0 = rcp(Xx);
        return mul(r0, fma::nadd(Xx, r0, set1(2.0f)));
    }

    /**
     * @brief Selects elements from two vectors using a sign-bit mask.
     * @param x1 First input vector.
     * @param x2 Second input vector.
     * @param x3 Selection mask vector.
     * @return A vector containing the selected elements.
     */
    [[nodiscard]]
    inline vec8f blendv(const vec8f& x1, const vec8f x2, const vec8f x3) {
        return _mm256_blendv_ps(x1, x2, x3);
    }

    /**
     * @brief Calculates the element-wise maximum of two vectors.
     * @param x1 First input vector.
     * @param x2 Second input vector.
     * @return The maximum values.
     */
    [[nodiscard]]
    inline vec8f max(const vec8f& x1, const vec8f& x2) {
        return _mm256_max_ps(x1, x2);
    }

    /**
     * @brief Calculates the element-wise minimum of two vectors.
     * @param x1 First input vector.
     * @param x2 Second input vector.
     * @return The minimum values.
     */
    [[nodiscard]]
    inline vec8f min(const vec8f& x1, const vec8f& x2) {
        return _mm256_min_ps(x1, x2);
    }

    /**
     * @brief Clamps each element between the specified minimum and maximum values.
     * @param x1 Input vector.
     * @param x2 Minimum value vector.
     * @param x3 Maximum value vector.
     * @return The clamped vector.
     */
    [[nodiscard]]
    inline vec8f clamp(const vec8f& x1, const vec8f& x2, const vec8f& x3) {
        return min(max(x1, x2), x3);
    }

    /**
     * @brief Calculates the sign of each vector element.
     * @param x Input vector.
     * @return A vector containing -1, 0, or 1 for each element.
     */
    [[nodiscard]]
    inline vec8f sign(const vec8f& x) {
        const vec8f one = set1(1.0f);
        const vec8f minus_one = set1(-1.0f);

        const vec8f positive = _mm256_castsi256_ps(cmp::gt(x, zero()));
        const vec8f negative = _mm256_castsi256_ps(cmp::lt(x, zero()));

        return blendv(
            blendv(zero(), minus_one, negative),
            one,
            positive
        );
    }

    /**
     * @brief Applies the Rectified Linear Unit (ReLU) activation function.
     * @param x1 Input vector.
     * @return The resulting vector max(0, x1).
     */
    [[nodiscard]]
    inline vec8f relu(const vec8f& x1) {
        return max(zero(), x1);
    }

    /**
     * @brief Applies the hyperbolic tangent activation function.
     * @param x1 Input vector.
     * @return The resulting vector tanh(x1).
     */
    [[nodiscard]]
    inline vec8f tanh(const vec8f& x1) {
        return _mm256_tanh_ps(x1);
    }

    /**
     * @brief Applies the Leaky ReLU activation function.
     * @param x1 Input vector.
     * @param alpha Negative slope coefficient (default: 0.01).
     * @return The activated vector.
     */
    [[nodiscard]]
    inline vec8f leaky_relu(const vec8f& x1, const float alpha = 0.01f) {
        const vec8f mask = _mm256_castsi256_ps(cmp::gt(x1, zero()));
        const auto alp = set1(alpha);
        const vec8f neg_b = mul(alp, x1);
        return blendv(neg_b, x1, mask);
    }

    /**
     * @brief Applies the sigmoid activation function.
     * @param x1 Input vector.
     * @return The resulting vector 1 / (1 + e^(-x1)).
     */
    [[nodiscard]]
    inline vec8f sigmoid(const vec8f& x1) {
        const vec8f neg_x = neg(x1);
        const vec8f exp_neg = exp(neg_x);
        const auto r0 = set1(1.0f);
        const vec8f denom = add(r0, exp_neg);
        return div(r0, denom);
    }

    /**
     * @brief Applies a fast sigmoid approximation using reciprocal refinement.
     * @param x1 Input vector.
     * @return The approximate sigmoid values.
     */
    [[nodiscard]]
    inline vec8f sigmoid_fast(const vec8f& x1) {
        return nr(add(set1(1.0f), exp(neg(x1))));
    }

    /**
     * @brief Applies the Gaussian Error Linear Unit (GELU) activation function.
     * @param Xx Input vector.
     * @return The resulting vector 0.5 * x * (1 + erf(x / sqrt(2))).
     */
    [[nodiscard]]
    inline vec8f gelu(const vec8f Xx) {
        const auto inv_sqrt2 = set1(0.70710678118654752440f);
        const vec8f e = erf(mul(Xx, inv_sqrt2));
        const vec8f one_plus_e = add(set1(1.0f), e);
        return mul(mul(set1(0.5f), Xx), one_plus_e);
    }

    /**
     * @brief Applies the exact GELU activation function.
     * @param Xx Input vector.
     * @return The resulting vector 0.5 * x * (1 + erf(x / sqrt(2))).
     */
    [[nodiscard]]
    inline vec8f gelu_exact(const vec8f Xx) {
        const vec8f inv_sqrt2 = set1(0.7071067811865475f);
        const vec8f erf_input = mul(Xx, inv_sqrt2);
        const vec8f erf_val = erf(erf_input);
        const vec8f one_plus_erf = add(set1(1.0f), erf_val);
        return mul(mul(set1(0.5f), Xx), one_plus_erf);
    }

    /**
     * @brief Applies the tanh-based approximate GELU activation function.
     * @param Xx Input vector.
     * @return The approximate GELU values.
     */
    [[nodiscard]]
    inline vec8f gelu_fast(const vec8f Xx) {
        const vec8f c1 = set1(0.044715f);
        const vec8f c2 = set1(0.7978845608028654f);
        const vec8f x3 = mul(square(Xx), Xx);
        const vec8f inner = mul(c2, fma::add(c1, x3, Xx));
        const vec8f tanh_val = tanh(inner);
        return mul(set1(0.5f), mul(Xx, add(set1(1.0f), tanh_val)));
    }

    /**
     * @brief Applies the Swish activation function.
     * @param Xx Input vector.
     * @return The resulting vector x * sigmoid(x).
     */
    [[nodiscard]]
    inline vec8f swish(const vec8f Xx) {
        return mul(Xx, sigmoid(Xx));
    }

    /**
     * @brief Applies the fast Swish activation function.
     * @param Xx Input vector.
     * @return The approximate Swish values.
     */
    [[nodiscard]]
    inline vec8f swish_fast(const vec8f Xx) {
        return mul(Xx, sigmoid_fast(Xx));
    }

    /**
     * @brief Applies the Softplus activation function.
     * @param Xx Input vector.
     * @return The resulting vector log(1 + e^x).
     */
    [[nodiscard]]
    inline vec8f softplus(const vec8f Xx) {
        const vec8f neg_abs = neg(abs(Xx));
        const vec8f log_term = log(add(set1(1.0f), exp(neg_abs)));
        return add(max(zero(), Xx), log_term);
    }

    /**
     * @brief Applies the Exponential Linear Unit (ELU) activation function.
     * @param Xx Input vector.
     * @param alpha Scaling coefficient for negative inputs (default: 1.0).
     * @return The activated vector.
     */
    [[nodiscard]]
    inline vec8f elu(const vec8f Xx, const float alpha = 1.0f) {
        const vec8f mask = _mm256_castsi256_ps(cmp::gt(Xx, zero()));
        const vec8f neg_branch = mul(set1(alpha), sub(exp(Xx), set1(1.0f)));
        return blendv(neg_branch, Xx, mask);
    }

    /**
     * @brief Applies the Softsign activation function.
     * @param Xx Input vector.
     * @return The resulting vector x / (1 + |x|).
     */
    [[nodiscard]]
    inline vec8f softsign(const vec8f Xx) {
        return div(Xx, add(set1(1.0f), abs(Xx)));
    }
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_FUNCTIONS_HPP