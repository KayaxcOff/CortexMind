//
// Created by muham on 15.11.2026.
//

#include "CortexMind/framework/Engine/AVX2/wise.hpp"
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.hpp>
#include <CortexMind/framework/Engine/Kernels/binary.hpp>
#include <CortexMind/framework/Engine/Kernels/scalar.hpp>
#include <CortexMind/framework/Engine/Kernels/unary.hpp>
#include <CortexMind/framework/Types/visit.hpp>

using namespace cortex::_fw::avx2;

void wise::square(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Square>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::pow(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Binary<T, ops::Pow>(x1.as<T>(), x2.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::pow(const TensorAttribute &x1, const float x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Scalar<T, ops::Pow>(x1.as<T>(), x2, x3.as<T>(), x1.size());
    });
}

void wise::sqrt(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Sqrt>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::rsqrt(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::RSqrt>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::log(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Log>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::exp(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Exp>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::erf(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Erf>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::sin(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Sin>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::cos(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Cos>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::abs(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Abs>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::neg(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Neg>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::rcp(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Rcp>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}

void wise::sign(const TensorAttribute &x1, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Unary<T, ops::Sign>(x1.as<T>(), x3.as<T>(), x1.size());
    });
}