//
// Created by muham on 13.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MASK_RUNTIME_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MASK_RUNTIME_HPP

#include <CortexMind/framework/Engine/AVX2/partial.hpp>
#include <CortexMind/framework/Tools/mask.hpp>

namespace cortex::_fw::avx2 {
    /**
     * @brief Manages runtime-sized masked memory operations for AVX2 vectors.
     */
    struct mask {
        /**
         * @brief Constructs a mask with the specified number of active elements.
         * @param size Number of elements to process.
         */
        explicit mask(std::size_t size);

        /**
         * @brief Destroys the mask instance.
         */
        ~mask();

        /**
         * @brief Returns the number of active elements.
         * @return The current mask size.
         */
        [[nodiscard]]
        std::size_t size() const noexcept;

        /**
         * @brief Loads masked single-precision floating-point values from memory.
         * @param src Pointer to the source data.
         * @return A vector containing the loaded values.
         */
        [[nodiscard]]
        __WA_INLINE__ vec8f load(const float* src) const {
            return _mm256_maskload_ps(src, CXM_MASK8(this->m_size));
        }

        /**
         * @brief Loads masked bfloat16 values and converts them to single precision.
         * @param src Pointer to the source data.
         * @return A vector containing the converted values.
         */
        [[nodiscard]]
        __WA_INLINE__ vec8f load(const tlx::bfloat16* src) const {
            return partial::load(src, this->m_size);
        }

        /**
         * @brief Loads masked half-precision values and converts them to single precision.
         * @param src Pointer to the source data.
         * @return A vector containing the converted values.
         */
        [[nodiscard]]
        __WA_INLINE__ vec8f load(const tlx::half* src) const {
            return partial::load(src, this->m_size);
        }

        /**
         * @brief Stores masked single-precision floating-point values into memory.
         * @param dst Pointer to the destination buffer.
         * @param src Source vector.
         */
        __WA_INLINE__ void store(float* dst, const vec8f src) const {
            _mm256_maskstore_ps(dst, CXM_MASK8(this->m_size), src);
        }

        /**
         * @brief Stores vector values into memory, converting them to bfloat16.
         * @param dst Pointer to the destination buffer.
         * @param src Source vector.
         */
        __WA_INLINE__ void store(tlx::bfloat16* dst, const vec8f src) const {
            partial::store(dst, src, this->m_size);
        }

        /**
         * @brief Stores vector values into memory, converting them to half precision.
         * @param dst Pointer to the destination buffer.
         * @param src Source vector.
         */
        __WA_INLINE__ void store(tlx::half* dst, const vec8f src) const {
            partial::store(dst, src, this->m_size);
        }

    private:
        /**
         * @brief Number of active elements in the mask.
         */
        std::size_t m_size;
    };
} //namespace cortex::_fw::avx2

#endif //CORTEXMIND_FRAMEWORK_ENGINE_AVX2_MASK_RUNTIME_HPP