//
// Created by muham on 6.12.2026.
//

#include "CortexMind/framework/Gradient/link.hpp"
#include <CortexMind/framework/Tensor/tensor.hpp>
#include <tlx/utility.hpp>

using namespace cortex::_fw::meta;
using namespace cortex;

void GradientLink::operator()(std::shared_ptr<GradientFlow> grad_fn, Tensor &t) const {
    t.flow_ = tlx::move(grad_fn);
}

GradientLink::GradientLink() = default;

GradientLink::~GradientLink() = default;