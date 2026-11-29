//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNEL_OPS_VIRTUAL_BASE_HPP
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNEL_OPS_VIRTUAL_BASE_HPP

namespace cortex::_fw::ops {
    /**
     * @brief Base class for kernel operation structures.
     *
     * Provides a common polymorphic interface for kernel operations
     * through a virtual destructor.
     */
    struct OpBase {
        virtual ~OpBase() = default;
    };
} //namespace cortex::_fw::ops

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNEL_OPS_VIRTUAL_BASE_HPP