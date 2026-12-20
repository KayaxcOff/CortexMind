//
// Created by muham on 20.12.2026.
//

#include "CortexMind/framework/Tools/cast.hpp"
#include <CortexMind/framework/Engine/AVX2/cast.hpp>
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Engine/CUDA/cast.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <CortexMind/framework/Types/visit.hpp>

using namespace cortex::_fw;

void convert::operator()(const TensorAttribute& x1, TensorAttribute& x3) {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T1>{
        visit_dtype(x3.dtype(), [&]<tlx::tmtype_like T3>{
            if (x1.device() == DeviceType::kHOST) {
                avx2::cast cast;
                cast(x3.as<T3>(), x1.as<T1>(), x1.size());
            } else {
                #if CXM_IS_CUDA_AVAILABLE
                    nv::cast cast;
                    cast(x3.as<T1>(), x1.as<T3>(), x1.size());
                #endif //#if CXM_IS_CUDA_AVAILABLE
            }
        });
    });
}