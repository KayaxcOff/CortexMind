//
// Created by muham on 29.11.2026.
//

#include "CortexMind/framework/Engine/AVX2/broadcast.hpp"
#include <CortexMind/framework/Engine/KernelOps/Gen/ops.hpp>
#include <CortexMind/framework/Engine/Kernels/broadcast.hpp>
#include <CortexMind/framework/Types/visit.hpp>
#include <tlx/concepts.hpp>
#include <array>

using namespace cortex::_fw::avx2;

void Broadcast::add(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        const auto& out_shape = x3.getShape();
        const auto sa   = expand_strides(x1.getShape(), x1.getStride(), out_shape);
        const auto sb   = expand_strides(x2.getShape(), x2.getStride(), out_shape);
        const auto plan = make_plan<3>(out_shape, std::array{sa, sb, x3.getStride()});
        kernels::BinaryBroadcast<T, ops::Add>(plan, x1.as<T>(), x2.as<T>(), x3.as<T>());
    });
}

void Broadcast::sub(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        const auto& out_shape = x3.getShape();
        const auto sa   = expand_strides(x1.getShape(), x1.getStride(), out_shape);
        const auto sb   = expand_strides(x2.getShape(), x2.getStride(), out_shape);
        const auto plan = make_plan<3>(out_shape, std::array{sa, sb, x3.getStride()});
        kernels::BinaryBroadcast<T, ops::Sub>(plan, x1.as<T>(), x2.as<T>(), x3.as<T>());
    });
}

void Broadcast::mul(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        const auto& out_shape = x3.getShape();
        const auto sa   = expand_strides(x1.getShape(), x1.getStride(), out_shape);
        const auto sb   = expand_strides(x2.getShape(), x2.getStride(), out_shape);
        const auto plan = make_plan<3>(out_shape, std::array{sa, sb, x3.getStride()});
        kernels::BinaryBroadcast<T, ops::Mul>(plan, x1.as<T>(), x2.as<T>(), x3.as<T>());
    });
}

void Broadcast::div(const TensorAttribute &x1, const TensorAttribute &x2, TensorAttribute &x3) noexcept {
    visit_dtype(x1.dtype(), [&]<tlx::tmtype_like T>{
        const auto& out_shape = x3.getShape();
        const auto sa   = expand_strides(x1.getShape(), x1.getStride(), out_shape);
        const auto sb   = expand_strides(x2.getShape(), x2.getStride(), out_shape);
        const auto plan = make_plan<3>(out_shape, std::array{sa, sb, x3.getStride()});
        kernels::BinaryBroadcast<T, ops::Div>(plan, x1.as<T>(), x2.as<T>(), x3.as<T>());
    });
}
