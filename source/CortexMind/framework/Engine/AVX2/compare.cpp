//
// Created by muham on 6.12.2026.
//

#include "CortexMind/framework/Engine/AVX2/compare.hpp"
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.hpp>
#include <CortexMind/framework/Engine/Kernels/compare.hpp>
#include <CortexMind/framework/Types/visit.hpp>

using namespace cortex::_fw::avx2;

void compare::gt(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) {
    visit_dtype(x1.dtype(), [&]<tlx::ttype_like T>{
        kernels::Compare<T, ops::Gt>(x1.as<T>(), x2.as<T>(), x3.as<std::int32_t>(), x1.size());
    });
}

void compare::lt(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) {
    visit_dtype(x1.dtype(), [&]<tlx::ttype_like T>{
        kernels::Compare<T, ops::Lt>(x1.as<T>(), x2.as<T>(), x3.as<std::int32_t>(), x1.size());
    });
}

void compare::ge(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) {
    visit_dtype(x1.dtype(), [&]<tlx::ttype_like T>{
        kernels::Compare<T, ops::Ge>(x1.as<T>(), x2.as<T>(), x3.as<std::int32_t>(), x1.size());
    });
}

void compare::le(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) {
    visit_dtype(x1.dtype(), [&]<tlx::ttype_like T>{
        kernels::Compare<T, ops::Le>(x1.as<T>(), x2.as<T>(), x3.as<std::int32_t>(), x1.size());
    });
}

void compare::eq(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) {
    visit_dtype(x1.dtype(), [&]<tlx::ttype_like T>{
        kernels::Compare<T, ops::Eq>(x1.as<T>(), x2.as<T>(), x3.as<std::int32_t>(), x1.size());
    });
}

void compare::neq(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) {
    visit_dtype(x1.dtype(), [&]<tlx::ttype_like T>{
        kernels::Compare<T, ops::Neq>(x1.as<T>(), x2.as<T>(), x3.as<std::int32_t>(), x1.size());
    });
}
