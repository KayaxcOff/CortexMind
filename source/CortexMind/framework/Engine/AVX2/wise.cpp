//
// Created by muham on 15.11.2026.
//

#include "CortexMind/framework/Engine/AVX2/wise.hpp"
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.hpp>
#include <CortexMind/framework/Engine/Kernels/unary.hpp>
#include <CortexMind/framework/Types/visit.hpp>

using namespace cortex::_fw::avx2;

void wise::square(const TensorAttribute &x1, TensorAttribute &x3) {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Square>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::sqrt(const TensorAttribute &x1, TensorAttribute &x3) {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Sqrt>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}