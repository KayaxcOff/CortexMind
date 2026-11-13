//
// Created by muham on 13.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MASK_RUNTIME_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MASK_RUNTIME_HPP

#include <CortexMind/framework/Engine/AVX2/partial.hpp>
#include <CortexMind/framework/Tools/mask.hpp>

namespace cortex::_fw::avx2 {
    struct mask {
        explicit mask(std::size_t size);
        ~mask();

        [[nodiscard]]
        std::size_t size() const noexcept;

        [[nodiscard]]
        __WA_INLINE__ vec8f load(const float* src) const {
            return _mm256_maskload_ps(src, CXM_MASK8(this->m_size));
        }
        [[nodiscard]]
        __WA_INLINE__ vec8f load(const tlx::bfloat16* src) const {
            return partial::load(src, this->m_size);
        }
        [[nodiscard]]
        __WA_INLINE__ vec8f load(const tlx::half* src) const {
            return partial::load(src, this->m_size);
        }

        __WA_INLINE__ void store(float* dst, const vec8f src) const {
            _mm256_maskstore_ps(dst, CXM_MASK8(this->m_size), src);
        }
        __WA_INLINE__ void store(tlx::bfloat16* dst, const vec8f src) const {
            partial::store(dst, src, this->m_size);
        }
        __WA_INLINE__ void store(tlx::half* dst, const vec8f src) const {
            partial::store(dst, src, this->m_size);
        }
    private:
        std::size_t m_size;
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MASK_RUNTIME_HPP