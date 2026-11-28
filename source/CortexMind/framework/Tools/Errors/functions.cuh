//
// Created by muham on 26.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FUNCTIONS_CUH
#define CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FUNCTIONS_CUH

#include <CortexMind/framework/Engine/CUDA/error.cuh>
#include <CortexMind/framework/Engine/CUDA/status.cuh>
#include <tlx/string.hpp>
#include <source_location>

namespace cortex::_fw::errors {
    void exitIf(const nv::error& err, const std::source_location& loc = std::source_location::current());
    void exitIf(const nv::status& err, tlx::vstring msg, const std::source_location& loc = std::source_location::current());
} //namespace cortex::_fw::errors

#endif //CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_FUNCTIONS_CUH