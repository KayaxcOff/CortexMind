//
// Created by muham on 6.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_GRADIENT_LINK_HPP
#define CORTEXMIND_FRAMEWORK_GRADIENT_LINK_HPP

#include <CortexMind/framework/Gradient/flow.hpp>
#include <memory>

namespace cortex::_fw::meta {
    class GradientLink {
    public:
        void operator()(std::shared_ptr<GradientFlow> grad_fn, Tensor& t) const;
    private:
        GradientLink();
        ~GradientLink();
    };
} //namespace cortex::_fw::meta

#endif //CORTEXMIND_FRAMEWORK_GRADIENT_LINK_HPP
