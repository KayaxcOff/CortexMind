//
// Created by muham on 28.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_MEMORY_TRANSFORM_CUH
#define CORTEXMIND_FRAMEWORK_MEMORY_TRANSFORM_CUH

#include <cstddef>

namespace cortex::_fw {
    struct transform {
        static void upload(void* dst, const void* src, std::size_t size) noexcept;
        static void download(void* dst, const void* src, std::size_t size) noexcept;
        static void copy_h2h(void* dst, const void* src, std::size_t size) noexcept;
        static void copy_d2d(void* dst, const void* src, std::size_t size) noexcept;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_MEMORY_TRANSFORM_CUH