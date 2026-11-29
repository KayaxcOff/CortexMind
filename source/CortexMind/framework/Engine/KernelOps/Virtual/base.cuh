//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_OPS_VIRTUAL_BASE_CUH
#define CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_OPS_VIRTUAL_BASE_CUH

#include <CortexMind/framework/Tools/macros.hpp>

namespace cortex::_fw::ops {
    struct OpBase {
        CXM_DH
        virtual ~OpBase() = default;
    };
} //namespace cortex::_fw::ops

#endif //CORTEXMIND_FRAMEWORK_ENGINE_KERNELS_OPS_VIRTUAL_BASE_CUH