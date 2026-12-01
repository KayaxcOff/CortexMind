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
        * @brief A tensor is designed to own its own memory;
        * however, the automatic differentiation component
        * requires active access to the tensor. Consequently,
        * simple copying is not feasible, nor can a standard "view"
        * class be used, as mathematical functions are also required.
        * `GradientPack` addresses this by leveraging the memory-sharing
        * capabilities of `shared_ptr<>` to provide the tensor with "view"
        * functionality.
        * @code
        * explicit Tensor(GradientPack& packed);
        * @endcode
         */
        struct GradientPack {
            GradientPack(std::shared_ptr<TensorStorage> storage, std::shared_ptr<GradientFlow> flow, std::shared_ptr<Tensor> grad, const TensorShape& shape, DType type, bool requires_grad);

            friend class cortex::_fw::Tensor;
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