//
// Created by muham on 15.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_GRADIENT_OPERATIONS_HPP
#define CORTEXMIND_FRAMEWORK_GRADIENT_OPERATIONS_HPP

#include <CortexMind/framework/Gradient/pack.hpp>
#include <CortexMind/framework/Gradient/flow.hpp>

namespace cortex::_fw::meta {
    struct TransposeBackward : GradientFlow {
        explicit TransposeBackward(const GradientPack& p);
        ~TransposeBackward() override;

        void backward(const Tensor &_grad) override;
    private:
        Tensor* t;
    };

    struct ReshapeBackward : GradientFlow {
        explicit ReshapeBackward(const GradientPack& p, const tlx::vec<std::int64_t, MAX_DIMS> &shape);
        ~ReshapeBackward() override;

        void backward(const Tensor &_grad) override;
    private:
        Tensor* t;
        tlx::vec<std::int64_t, MAX_DIMS> m_shape;
    };
} //namespace cortex::_fw::meta

#endif //CORTEXMIND_FRAMEWORK_GRADIENT_OPERATIONS_HPP