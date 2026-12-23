//
// Created by muham on 22.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_NET_LAYER_HPP
#define CORTEXMIND_FRAMEWORK_NET_LAYER_HPP

#include <CortexMind/framework/Tensor/tensor.hpp>
#include <CortexMind/framework/Tools/mode.hpp>
#include <tlx/string.hpp>
#include <tlx/reference.hpp>
#include <string>

namespace cortex::_fw {
    class LayerBase {
    public:
        explicit LayerBase(const char* name, LayerMode mode = LayerMode::kTRAIN);
        LayerBase(const LayerBase&) = delete;
        LayerBase(LayerBase&&) = delete;
        virtual ~LayerBase();

        [[nodiscard]]
        virtual Tensor forward(const Tensor& input) const = 0;
        [[nodiscard]]
        virtual std::span<tlx::reference<Tensor>> getParameters() const noexcept = 0;

        void TrainMode() noexcept;
        void EvalMode() noexcept;
        [[nodiscard]]
        LayerMode mode() const noexcept;
        [[nodiscard]]
        std::string ToString() const;

        LayerBase& operator=(const LayerBase&) = delete;
        LayerBase& operator=(LayerBase&&) = delete;
    private:
        tlx::vstring m_name;
        LayerMode m_mode;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_NET_LAYER_HPP