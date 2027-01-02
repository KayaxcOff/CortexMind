//
// Created by muham on 2.01.2027.
//

#include "CortexMind/framework/Tools/memcpy.hpp"
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Memory/transform.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <CortexMind/framework/Types/visit.hpp>

using namespace cortex::_fw;

void cortex::_fw::memcpy(const TensorAttribute &x1, TensorAttribute &x3, std::size_t size, const DeviceType device) noexcept {
    #if CXM_IS_CUDA_AVAILABLE
        visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
            if (device == DeviceType::kHOST) {
                transform::download(x3.as<T>(), x1.as<T>(), size);
            } else {
                transform::upload(x3.as<T>(), x1.as<T>(), size);
            }
        });
    #endif //#if CXM_IS_CUDA_AVAILABLE
}