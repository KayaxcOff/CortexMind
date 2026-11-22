//
// Created by muham on 22.11.2026.
//

#include "CortexMind/framework/Engine/AVX2/scalar.hpp"
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.hpp>
#include <CortexMind/framework/Engine/Kernels/scalar.hpp>
#include <CortexMind/framework/Types/visit.hpp>
#include <tlx/concepts.hpp>

using namespace cortex::_fw::avx2;

void ScalarOp::add(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Scalar<T, ops::Add>(x1.as<T>(), value, x3.as<T>(), x1.size());
    });
}

void ScalarOp::sub(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Scalar<T, ops::Sub>(x1.as<T>(), value, x3.as<T>(), x1.size());
    });
}

void ScalarOp::mul(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Scalar<T, ops::Mul>(x1.as<T>(), value, x3.as<T>(), x1.size());
    });
}

void ScalarOp::div(const TensorAttribute &x1, const float value, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Scalar<T, ops::Div>(x1.as<T>(), value, x3.as<T>(), x1.size());
    });
}

void ScalarOp::add(TensorAttribute &x1, const float value) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Scalar<T, ops::Add>(x1.as<T>(), value, x1.size());
    });
}

void ScalarOp::sub(TensorAttribute &x1, const float value) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Scalar<T, ops::Sub>(x1.as<T>(), value, x1.size());
    });
}

void ScalarOp::mul(TensorAttribute &x1, const float value) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Scalar<T, ops::Mul>(x1.as<T>(), value, x1.size());
    });
}

void ScalarOp::div(TensorAttribute &x1, const float value) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        kernels::Scalar<T, ops::Div>(x1.as<T>(), value, x1.size());
    });
}