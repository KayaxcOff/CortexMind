//
// Created by muham on 15.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_GRADIENT_OPERATIONS_HPP
#define CORTEXMIND_FRAMEWORK_GRADIENT_OPERATIONS_HPP

#include <CortexMind/framework/Gradient/pack.hpp>
#include <CortexMind/framework/Gradient/flow.hpp>

namespace cortex::_fw::meta {
    struct Transpose : GradientFlow {
        explicit Transpose(const GradientPack& p);
        ~Transpose() override;

        void backward(const Tensor &_grad) override;
    private:
        Tensor* t;
    };

    struct Reshape : GradientFlow {
        explicit Reshape(const GradientPack& p, const tlx::vec<std::int64_t, MAX_DIMS> &shape);
        ~Reshape() override;

        void backward(const Tensor &_grad) override;
    private:
        Tensor* t;
        tlx::vec<std::int64_t, MAX_DIMS> m_shape;
    };

    struct Slice : GradientFlow {
        explicit Slice(const GradientPack& p, std::size_t dim, std::int64_t start, std::int64_t end);
        ~Slice() override;

        void backward(const Tensor &_grad) override;
    private:
        Tensor* t;
        std::int64_t m_start, m_end;
        std::size_t m_dim;
    };

    struct Sum : GradientFlow {
        explicit Sum(const GradientPack& p);
        ~Sum() override;

        void backward(const Tensor &_grad) override;
    private:
        Tensor* t;
    };
} //namespace cortex::_fw::meta

#endif //CORTEXMIND_FRAMEWORK_GRADIENT_OPERATIONS_HPP