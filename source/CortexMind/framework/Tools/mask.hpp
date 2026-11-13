//
// Created by muham on 13.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_MASK_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_MASK_HPP

#include <CortexMind/framework/Engine/AVX2/types.hpp>
#include <CortexMind/framework/Tools/macros.hpp>
#include <cstdint>
#include <cwchar>

namespace cortex::_fw {
    [[nodiscard]]
    __WA_INLINE__ avx2::vec8i mask8(const std::size_t n) {
        alignas(32) static constexpr std::int32_t mask_table[9][8] = {
            {0,  0, 0, 0, 0, 0, 0, 0},
            {-1, 0, 0, 0, 0, 0, 0, 0},
            {-1,-1, 0, 0, 0, 0, 0, 0},
            {-1,-1,-1, 0, 0, 0, 0, 0},
            {-1,-1,-1,-1, 0, 0, 0, 0},
            {-1,-1,-1,-1,-1, 0, 0, 0},
            {-1,-1,-1,-1,-1,-1, 0, 0},
            {-1,-1,-1,-1,-1,-1,-1, 0},
            {-1,-1,-1,-1,-1,-1,-1,-1}
        };

        return _mm256_load_si256(reinterpret_cast<const avx2::vec8i*>(mask_table[n]));
    }
} //namespace cortex::_fw

#define CXM_MASK8(N) \
    ::cortex::_fw::mask8((N))

#endif //CORTEXMIND_FRAMEWORK_TOOLS_MASK_HPP