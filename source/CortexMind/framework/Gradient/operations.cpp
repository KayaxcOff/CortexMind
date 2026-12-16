//
// Created by muham on 15.12.2026.
//

#include "CortexMind/framework/Gradient/operations.hpp"
#include <CortexMind/framework/Tensor/tensor.hpp>

using namespace cortex::_fw::meta;

Transpose::Transpose(const GradientPack &p) : GradientFlow("Transpose") {
    this->t = new Tensor(p);
}

Transpose::~Transpose() {
    delete this->t;
}

void Transpose::backward(const Tensor &_grad) {
    if (this->t->isRequired()) {
        const Tensor grad_temp = _grad.transpose();
        this->t->backward(grad_temp);
    }
}

Reshape::Reshape(const GradientPack &p, const tlx::vec<std::int64_t, 5> &shape) : GradientFlow("ReshapeBackward") {
    this->t = new Tensor(p);

    this->m_shape = shape;
}

Reshape::~Reshape() {
    delete this->t;
}

void Reshape::backward(const Tensor &_grad) {
    if (this->t->isRequired()) {
        const Tensor grad_temp = _grad.reshape(this->m_shape);
        this->t->backward(grad_temp);
    }
}