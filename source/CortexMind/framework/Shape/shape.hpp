//
// Created by muham on 17.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_SHAPE_SHAPE_HPP
#define CORTEXMIND_FRAMEWORK_SHAPE_SHAPE_HPP

#include <CortexMind/framework/Tools/macros.hpp>
#include <tlx/vector.hpp>
#include <span>

namespace cortex::_fw {
    /**
     * @brief Represents the dimensions, strides, and offset of a tensor.
     */
    class TensorShape {
    public:
        TensorShape();
        explicit TensorShape(tlx::vec<std::int64_t, 5> shape);
        explicit TensorShape(std::span<std::int64_t> shape);
        TensorShape(const TensorShape&);
        TensorShape(TensorShape&&) noexcept;
        ~TensorShape();

        /**
         * @brief Checks whether the tensor layout is contiguous.
         *
         * @return True if the tensor is contiguous, otherwise false.
         */
        [[nodiscard]]
        bool isContiguous() const noexcept;

        /**
         * @brief Recomputes the strides from the current dimensions.
         */
        void Init() noexcept;

        /**
         * @brief Returns the tensor dimensions.
         *
         * @return Reference to the shape vector.
         */
        [[nodiscard]]
        const tlx::vec<std::int64_t, MAX_DIMS>& getShape() const noexcept;
        /**
         * @brief Returns the tensor strides.
         *
         * @return Reference to the stride vector.
         */
        [[nodiscard]]
        const tlx::vec<std::int64_t, MAX_DIMS>& getStride() const noexcept;

        /**
         * @brief Returns the storage offset of the tensor.
         *
         * @return Tensor offset in the underlying storage.
         */
        [[nodiscard]]
        std::int64_t getOffset() const noexcept;

        /**
         * @brief Swaps two dimensions of the tensor.
         *
         * @param a First dimension index.
         * @param b Second dimension index.
         * @return A new shape with the specified dimensions transposed.
         */
        [[nodiscard]]
        TensorShape transpose(std::size_t a, std::size_t b) const noexcept;
        /**
         * @brief Creates a slice along the specified dimension.
         *
         * @param dim Dimension to slice.
         * @param start Inclusive starting index.
         * @param end Exclusive ending index.
         * @return A new shape representing the sliced tensor.
         */
        [[nodiscard]]
        TensorShape slice(std::size_t dim, std::int64_t start, std::int64_t end) const noexcept;
        /**
         * @brief Creates a new shape with the specified dimensions.
         *
         * @param shape New tensor dimensions.
         * @return A reshaped tensor shape.
         */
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