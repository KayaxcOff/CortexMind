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

Slice::Slice(const GradientPack &p, const std::size_t dim, const std::int64_t start, const std::int64_t end) : GradientFlow("SliceBackward") {
    this->t = new Tensor(p);

    this->m_start = start;
    this->m_end = end;

    this->m_dim = dim;
}

Slice::~Slice() {
    delete this->t;
}

void Slice::backward(const Tensor &_grad) {
    if (this->t->isRequired()) {
        const Tensor grad_temp = _grad.slice(this->m_dim, this->m_start, this->m_end);
        this->t->backward(grad_temp);
    }
}

Sum::Sum(const GradientPack &p) : GradientFlow("SumBackward") {
    this->t = new Tensor(p);
}

Sum::~Sum() {
    delete this->t;
}

void Sum::backward(const Tensor &_grad) {
    if (this->t->isRequired()) {
        Tensor grad_temp(this->t->shape(), this->t->dtype(), this->t->device());
        grad_temp.fill(0);

        //grad_temp += _grad;

        this->t->backward(grad_temp);
    }
}