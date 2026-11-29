//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_GRADIENT_FLOW_HPP
#define CORTEXMIND_FRAMEWORK_GRADIENT_FLOW_HPP

#include <tlx/string.hpp>
#include <string>

namespace cortex::_fw {
    class Tensor;

    namespace meta {
        struct GradientFlow {
            explicit GradientFlow(const char* name);
            virtual ~GradientFlow();

            virtual void backward(const Tensor& _grad) = 0;

            [[nodiscard]]
            std::string ToString() const;
        private:
            tlx::vstring m_name;
        };
    } //namespace meta
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_GRADIENT_FLOW_HPP