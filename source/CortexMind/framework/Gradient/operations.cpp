//
// Created by muham on 15.12.2026.
//

#include "CortexMind/framework/Gradient/operations.hpp"
#include <CortexMind/framework/Tensor/tensor.hpp>

using namespace cortex::_fw::meta;

TransposeBackward::TransposeBackward(const GradientPack &p) : GradientFlow("Transpose") {
    this->t = new Tensor(p);
}

TransposeBackward::~TransposeBackward() {
    delete this->t;
}

void TransposeBackward::backward(const Tensor &_grad) {
    if (this->t->isRequired()) {
        const Tensor grad_temp = _grad.transpose();
        this->t->backward(grad_temp);
    }
}

ReshapeBackward::ReshapeBackward(const GradientPack &p, const tlx::vec<std::int64_t, 5> &shape) : GradientFlow("ReshapeBackward") {
    this->t = new Tensor(p);

    this->m_shape = shape;
}

ReshapeBackward::~ReshapeBackward() {
    delete this->t;
}

void ReshapeBackward::backward(const Tensor &_grad) {
    if (this->t->isRequired()) {
        const Tensor grad_temp = _grad.reshape(this->m_shape);
        this->t->backward(grad_temp);
    }
}