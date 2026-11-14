//
// Created by muham on 14.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TENSOR_VIEW_HPP
#define CORTEXMIND_FRAMEWORK_TENSOR_VIEW_HPP

#include <CortexMind/framework/Types/dtype.hpp>
#include <tlx/vector.hpp>
#include <cstddef>
#include <vector>

namespace cortex::_fw {
    class TensorView {
    public:
        TensorView(std::byte* data, std::size_t size, tlx::vec<std::int64_t, 4> shape, tlx::vec<std::int64_t, 4> stride, DType dtype);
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
        std::vector<std::int64_t> getShape() const noexcept;
        [[nodiscard]]
        std::vector<std::int64_t> getStride() const noexcept;
    private:
        std::byte* m_data;
        std::size_t m_size;
        tlx::vec<std::int64_t, 4> m_shape, m_stride;
        DType m_dtype;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TENSOR_VIEW_HPP