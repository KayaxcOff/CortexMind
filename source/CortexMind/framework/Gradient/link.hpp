//
// Created by muham on 6.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_GRADIENT_LINK_HPP
#define CORTEXMIND_FRAMEWORK_GRADIENT_LINK_HPP

#include <CortexMind/framework/Gradient/flow.hpp>
#include <memory>

namespace cortex::_fw::meta {
    /**
     * @brief Associates a gradient computation flow with a tensor.
     *
     * GradientLink provides a function-object interface for attaching
     * a GradientFlow instance to a Tensor. It transfers shared ownership
     * of the gradient flow to the target tensor.
     *
     * Construction and destruction are restricted to the class itself.
     */
    class GradientLink {
    public:
        void operator()(std::shared_ptr<GradientFlow> grad_fn, Tensor& t) const;
    private:
        GradientLink();
        ~GradientLink();
    };
} //namespace cortex::_fw::meta

#endif //CORTEXMIND_FRAMEWORK_GRADIENT_LINK_HPP
