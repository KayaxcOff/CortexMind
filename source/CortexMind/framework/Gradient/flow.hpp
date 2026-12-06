//
// Created by muham on 29.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_GRADIENT_FLOW_HPP
#define CORTEXMIND_FRAMEWORK_GRADIENT_FLOW_HPP

#include <tlx/string.hpp>
#include <string>

namespace cortex {
    class Tensor;

    namespace _fw::meta {
        /**
         * @brief Abstract base class for automatic differentiation operations.
         *
         * GradientFlow represents a node in the gradient computation graph.
         * Each derived class implements the backward propagation logic
         * associated with a specific tensor operation.
         *
         * The class stores an operation name for identification and
         * provides a common interface for gradient propagation.
         */
        struct GradientFlow {
            explicit GradientFlow(const char* name);
            virtual ~GradientFlow();

            /**
             * @brief Performs backward propagation for the associated operation.
             *
             * Derived classes implement this method to propagate the
             * incoming gradient to the operation's input tensors.
             *
             * @param _grad Gradient received from the subsequent operation.
             */
            virtual void backward(const Tensor& _grad) = 0;

            /**
             * @brief Returns the name of the gradient operation.
             *
             * @return Operation name as a standard string.
             */
            [[nodiscard]]
            std::string ToString() const;
        private:
            tlx::vstring m_name;
        };
    } //namespace _fw::meta
} //namespace cortex

#endif //CORTEXMIND_FRAMEWORK_GRADIENT_FLOW_HPP