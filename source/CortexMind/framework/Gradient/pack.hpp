//
// Created by muham on 1.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_GRADIENT_PACK_HPP
#define CORTEXMIND_FRAMEWORK_GRADIENT_PACK_HPP

#include <CortexMind/framework/Gradient/flow.hpp>
#include <CortexMind/framework/Shape/shape.hpp>
#include <CortexMind/framework/Types/dtype.hpp>
#include <memory>

namespace cortex::_fw {
    class TensorStorage;

    namespace meta {
        /**
         * @brief Stores the metadata and resources required for automatic differentiation.
         *
         * GradientPack holds the tensor storage, gradient computation flow,
         * gradient tensor, shape, data type, and gradient requirement state.
         *
         * It provides the information needed to associate a tensor with
         * its automatic differentiation state throughout gradient computation.
         * Its role is similar to TensorAttribute, but it focuses on
         * gradient tracking rather than general tensor metadata.
         *
         * Access is restricted to the Tensor class.
         */
        struct GradientPack {
            GradientPack(std::shared_ptr<TensorStorage> storage, std::shared_ptr<GradientFlow> flow, std::shared_ptr<Tensor> grad, const TensorShape& shape, DType type, bool requires_grad);

            friend class cortex::Tensor;
        private:
            std::shared_ptr<TensorStorage> storage;
            std::shared_ptr<GradientFlow> flow;
            std::shared_ptr<Tensor> grad;
            TensorShape shape;
            DType type;
            bool is_require;
        };
    } //namespace meta
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_GRADIENT_PACK_HPP