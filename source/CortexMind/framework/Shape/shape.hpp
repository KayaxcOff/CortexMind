//
// Created by muham on 17.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_SHAPE_SHAPE_HPP
#define CORTEXMIND_FRAMEWORK_SHAPE_SHAPE_HPP

#include <CortexMind/framework/Tools/macros.hpp>
#include <tlx/vector.hpp>
#include <span>

namespace cortex::_fw {
    class TensorShape {
    public:
        TensorShape();
        explicit TensorShape(tlx::vec<std::int64_t, 5> shape);
        explicit TensorShape(std::span<std::int64_t> shape);
        TensorShape(const TensorShape&);
        TensorShape(TensorShape&&) noexcept;
        ~TensorShape();

        [[nodiscard]]
        bool isContiguous() const noexcept;

        void setShape(tlx::vec<std::int64_t, 5> shape) noexcept;

        [[nodiscard]]
        const tlx::vec<std::int64_t, MAX_DIMS>& getShape() const noexcept;
        [[nodiscard]]
        const tlx::vec<std::int64_t, MAX_DIMS>& getStride() const noexcept;
        [[nodiscard]]
        std::int64_t getOffset() const noexcept;

        [[nodiscard]]
        TensorShape transpose(std::size_t a, std::size_t b) const noexcept;
        [[nodiscard]]
        TensorShape slice(std::size_t dim, std::int64_t start, std::int64_t end) const noexcept;
        [[nodiscard]]
        TensorShape reshape(tlx::vec<std::int64_t, 5> shape) const noexcept;

        TensorShape& operator=(const TensorShape&);
        TensorShape& operator=(TensorShape&&) noexcept;
    private:
        tlx::vec<std::int64_t, MAX_DIMS> m_shape, m_stride;
        std::int64_t m_offset;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_SHAPE_SHAPE_HPP