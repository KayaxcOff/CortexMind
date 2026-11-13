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
    [[nodiscard]]
    inline vec8f load(const float* src) {
        return _mm256_load_ps(src);
    }
    [[nodiscard]]
    inline vec8f load(const tlx::bfloat16* src) {
        const auto* raw = reinterpret_cast<const std::uint16_t*>(src);
        const vec4i bits16  = _mm_loadu_si128(reinterpret_cast<const vec4i*>(raw));
        const vec8i widened = _mm256_cvtepu16_epi32(bits16);
        const vec8i shifted = _mm256_slli_epi32(widened, 16);
        return _mm256_castsi256_ps(shifted);
    }
    [[nodiscard]]
    inline vec8f load(const tlx::half* src) {
        const auto* raw = reinterpret_cast<const std::uint16_t*>(src);
        const vec4i bits16 = _mm_loadu_si128(reinterpret_cast<const vec4i*>(raw));
        return _mm256_cvtph_ps(bits16);
    }

    inline void store(float* dst, const vec8f& src) {
        _mm256_store_ps(dst, src);
    }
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
        _mm_storeu_si128(reinterpret_cast<vec4i*>(raw), _mm_packus_epi32(lo, hi));
    }
    inline void store(tlx::half* dst, const vec8f& src) {
        auto* raw = reinterpret_cast<std::uint16_t*>(dst);
        const vec4i h = _mm256_cvtps_ph(src, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<vec4i*>(raw), h);
    }

    [[nodiscard]]
    inline vec8f loadu(const float* src) {
        return _mm256_loadu_ps(src);
    }
    inline void storeu(float* dst, const vec8f& src) {
        _mm256_storeu_ps(dst, src);
    }

    [[nodiscard]]
    inline vec8f set1(const float value) {
        return _mm256_set1_ps(value);
    }
    [[nodiscard]]
    inline vec8f set1(const tlx::bfloat16 value) {
        return _mm256_set1_ps(static_cast<float>(value));
    }
    [[nodiscard]]
    inline vec8f set1(const tlx::half value) {
        return _mm256_set1_ps(static_cast<float>(value));
    }

    [[nodiscard]]
    inline vec8f zero() {
        return _mm256_setzero_ps();
    }

    [[nodiscard]]
    inline vec8f add(const vec8f& x1, const vec8f& x2) {
        return _mm256_add_ps(x1, x2);
    }
    [[nodiscard]]
    inline vec8f sub(const vec8f& x1, const vec8f& x2) {
        return _mm256_sub_ps(x1, x2);
    }
    [[nodiscard]]
    inline vec8f mul(const vec8f& x1, const vec8f& x2) {
        return _mm256_mul_ps(x1, x2);
    }
    [[nodiscard]]
    inline vec8f div(const vec8f& x1, const vec8f& x2) {
        return _mm256_div_ps(x1, x2);
    }

    [[nodiscard]]
    inline vec8f square(const vec8f& x) {
        return mul(x, x);
    }
    [[nodiscard]]
    inline vec8f pow(const vec8f& x1, const vec8f& x2) {
        return _mm256_pow_ps(x1, x2);
    }
    [[nodiscard]]
    inline vec8f sqrt(const vec8f& x) {
        return _mm256_sqrt_ps(x);
    }
    [[nodiscard]]
    inline vec8f rsqrt(const vec8f& x) {
        return _mm256_rsqrt_ps(x);
    }
    [[nodiscard]]
    inline vec8f log(const vec8f& x) {
        return _mm256_log_ps(x);
    }
    [[nodiscard]]
    inline vec8f exp(const vec8f& x) {
        return _mm256_exp_ps(x);
    }
    [[nodiscard]]
    inline vec8f sin(const vec8f& x) {
        return _mm256_sin_ps(x);
    }
    [[nodiscard]]
    inline vec8f cos(const vec8f& x) {
        return _mm256_cos_ps(x);
    }
    [[nodiscard]]
    inline vec8f erf(const vec8f& x) {
        return _mm256_erf_ps(x);
    }
    [[nodiscard]]
    inline vec8f abs(const vec8f& x) {
        return _mm256_andnot_ps(set1(-0.0f), x);
    }
    [[nodiscard]]
    inline vec8f neg(const vec8f& x) {
        return _mm256_xor_ps(x, set1(-0.0f));
    }
    [[nodiscard]]
    inline vec8f rcp(const vec8f& x) {
        return _mm256_rcp_ps(x);
    }
    [[nodiscard]]
    inline vec8f lerp(const vec8f& x1, const vec8f& x2, const vec8f& x3) {
        return fma::add(x3, sub(x2, x1), x1);
    }
    [[nodiscard]]
    inline vec8f gather(const float* src, const vec8i idx) {
        return _mm256_i32gather_ps(src, idx, sizeof(float));
    }
    template<std::int32_t imm>
    [[nodiscard]]
    vec8f shuffle(const vec8f& x1, const vec8f& x2) {
        return _mm256_shuffle_ps(x1, x2, imm);
    }
    [[nodiscard]]
    inline vec8f nr(const vec8f Xx) {
        const vec8f r0 = rcp(Xx);
        return mul(r0, fma::nadd(Xx, r0, set1(2.0f)));
    }

    [[nodiscard]]
    inline vec8f blendv(const vec8f& x1, const vec8f x2, const vec8f x3) {
        return _mm256_blendv_ps(x1, x2, x3);
    }
    [[nodiscard]]
    inline vec8f max(const vec8f& x1, const vec8f& x2) {
        return _mm256_max_ps(x1, x2);
    }
    [[nodiscard]]
    inline vec8f min(const vec8f& x1, const vec8f& x2) {
        return _mm256_min_ps(x1, x2);
    }
    [[nodiscard]]
    inline vec8f clamp(const vec8f& x1, const vec8f& x2, const vec8f& x3) {
        return min(max(x1, x2), x3);
    }

    [[nodiscard]]
    inline vec8f sign(const vec8f& x) {
        const vec8f one = set1(1.0f);
        const vec8f minus_one = set1(-1.0f);

        const vec8f positive = cmp::gt(x, zero());
        const vec8f negative = cmp::lt(x, zero());

        return blendv(
            blendv(zero(), minus_one, negative),
            one,
            positive
        );
    }

    [[nodiscard]]
    inline vec8f relu(const vec8f& x1) {
        return max(zero(), x1);
    }
    [[nodiscard]]
    inline vec8f tanh(const vec8f& x1) {
        return _mm256_tanh_ps(x1);
    }
    [[nodiscard]]
    inline vec8f leaky_relu(const vec8f& x1, const float alpha = 0.01f) {
        const vec8f mask = cmp::gt(x1, zero());
        const auto alp = set1(alpha);
        const vec8f neg_b = mul(alp, x1);
        return blendv(neg_b, x1, mask);
    }
    [[nodiscard]]
    inline vec8f sigmoid(const vec8f& x1) {
        const vec8f neg_x = neg(x1);
        const vec8f exp_neg = exp(neg_x);
        const auto r0 = set1(1.0f);
        const vec8f denom = add(r0, exp_neg);
        return div(r0, denom);
    }
    [[nodiscard]]
    inline vec8f sigmoid_fast(const vec8f& x1) {
        const vec8f neg_x = neg(x1);
        const auto r0 = set1(1.0f);
        return nr(add(set1(1.0f), exp(neg(x1))));
    }
    [[nodiscard]]
    inline vec8f gelu(const vec8f Xx) {
        const auto inv_sqrt2 = set1(0.70710678118654752440f);
        const vec8f e = erf(mul(Xx, inv_sqrt2));
        const vec8f one_plus_e = add(set1(1.0f), e);
        return mul(mul(set1(0.5f), Xx), one_plus_e);
    }
    [[nodiscard]]
    inline vec8f gelu_exact(const vec8f Xx) {
        const vec8f inv_sqrt2 = set1(0.7071067811865475f);
        const vec8f erf_input = mul(Xx, inv_sqrt2);
        const vec8f erf_val = erf(erf_input);
        const vec8f one_plus_erf = add(set1(1.0f), erf_val);
        return mul(mul(set1(0.5f), Xx), one_plus_erf);
    }
    [[nodiscard]]
    inline vec8f gelu_fast(const vec8f Xx) {
        const vec8f c1 = set1(0.044715f);
        const vec8f c2 = set1(0.7978845608028654f);
        const vec8f x3 = mul(square(Xx), Xx);
        const vec8f inner = mul(c2, fma::add(c1, x3, Xx));
        const vec8f tanh_val = tanh(inner);
        return mul(set1(0.5f), mul(Xx, add(set1(1.0f), tanh_val)));
    }
    [[nodiscard]]
    inline vec8f swish(const vec8f Xx) {
        return mul(Xx, sigmoid(Xx));
    }
    [[nodiscard]]
    inline vec8f swish_fast(const vec8f Xx) {
        return mul(Xx, sigmoid_fast(Xx));
    }
    [[nodiscard]]
    inline vec8f softplus(const vec8f Xx) {
        const vec8f neg_abs = neg(abs(Xx));
        const vec8f log_term = log(add(set1(1.0f), exp(neg_abs)));
        return add(max(zero(), Xx), log_term);
    }
    [[nodiscard]]
    inline vec8f elu(const vec8f Xx, const float alpha = 1.0f) {
        const vec8f mask = cmp::gt(Xx, zero());
        const vec8f neg_branch = mul(set1(alpha), sub(exp(Xx), set1(1.0f)));
        return blendv(neg_branch, Xx, mask);
    }
    [[nodiscard]]
    inline vec8f softsign(const vec8f Xx) {
        return div(Xx, add(set1(1.0f), abs(Xx)));
    }
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_FUNCTIONS_HPP