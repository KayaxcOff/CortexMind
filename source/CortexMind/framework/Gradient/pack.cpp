//
// Created by muham on 1.12.2026.
//

#include "CortexMind/framework/Gradient/pack.hpp"
#include <tlx/utility.hpp>

using namespace cortex::_fw::meta;
using namespace cortex::_fw;

GradientPack::GradientPack(std::shared_ptr<TensorStorage> storage, std::shared_ptr<GradientFlow> flow, std::shared_ptr<Tensor> grad, const TensorShape &shape, const DType type, const bool requires_grad) {
    this->storage = tlx::move(storage);
    this->flow = tlx::move(flow);
    this->grad = tlx::move(grad);
    this->shape = shape;
    this->type = type;
    this->is_require = requires_grad;
}