//
// Created by muham on 14.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TENSOR_VIEW_HPP
#define CORTEXMIND_FRAMEWORK_TENSOR_VIEW_HPP

#include <CortexMind/framework/Types/dtype.hpp>
#include <tlx/vector.hpp>
#include <cstddef>

namespace cortex::_fw {
    class TensorView {
    public:
        TensorView(std::byte* data, tlx::vec<std::int64_t, 5> shape, tlx::vec<std::int64_t, 5> stride, DType dtype);
        ~TensorView();

        [[nodiscard]]
        std::byte* data() noexcept;
        [[nodiscard]]
        const std::byte* data() const noexcept;
        [[nodiscard]]
        bool empty() const noexcept;
        [[nodiscard]]
        std::size_t size() const noexcept;
        [[nodiscard]]
        DType dtype() const noexcept;
        [[nodiscard]]
        tlx::vec<std::int64_t, 5>& getShape() noexcept;
        [[nodiscard]]
        const tlx::vec<std::int64_t, 5>& getShape() const noexcept;
        [[nodiscard]]
        tlx::vec<std::int64_t, 5>& getStride() noexcept;
        [[nodiscard]]
        const tlx::vec<std::int64_t, 5>& getStride() const noexcept;
    private:
        std::byte* m_data;
        tlx::vec<std::int64_t, 5> m_shape, m_stride;
        DType m_dtype;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TENSOR_VIEW_HPP