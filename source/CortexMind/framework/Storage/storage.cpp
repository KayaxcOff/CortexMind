//
// Created by muham on 5.12.2026.
//

#include "CortexMind/framework/Storage/storage.hpp"
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Memory/forge.cuh>
    #include <CortexMind/framework/Memory/transform.cuh>
#else
    #include <cstring>
#endif //#if CXM_IS_CUDA_AVAILABLE #else
#include <CortexMind/framework/Memory/mem.hpp>
#include <CortexMind/framework/Tools/Errors/fn.hpp>

using namespace cortex::_fw;

namespace {
    inline TrackedMem mem(1);
    #if CXM_IS_CUDA_AVAILABLE
        inline ForgeChunk forge(1);
    #endif //#if CXM_IS_CUDA_AVAILABLE
} //unnamed namespace