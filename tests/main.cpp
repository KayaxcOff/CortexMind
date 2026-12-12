//
// Created by muham on 12.12.2026.
//

#include <CortexMind/cortexmind.hpp>
#include <gtest/gtest.h>
#include <array>

#include "CortexMind/framework/Shape/shape.hpp"

namespace cortex::_fw {
    class TensorTest : public ::testing::Test {
    public:
        static constexpr std::int64_t MAX = MAX_DIMS;

        static tlx::vec<std::int64_t, 5> makeShape(std::int64_t d0, std::int64_t d1 = 1, std::int64_t d2 = 1, std::int64_t d3 = 1, std::int64_t d4 = 1) {
            return {d0, d1, d2, d3, d4};
        }
    };
} //namespace cortex::_fw

using namespace cortex::_fw;

TEST_F(TensorTest, DefaultConstructor) {
    const TensorShape shape;

    EXPECT_TRUE(shape.isContiguous());
    EXPECT_EQ(shape.getOffset(), 0);
}

TEST_F(TensorTest, ShapeConstructor) {
    const TensorShape shape(makeShape(2, 3, 4, 5, 6));

    const auto& dimensions = shape.getShape();

    EXPECT_EQ(dimensions[0], 2);
    EXPECT_EQ(dimensions[1], 3);
    EXPECT_EQ(dimensions[2], 4);
    EXPECT_EQ(dimensions[3], 5);
    EXPECT_EQ(dimensions[4], 6);
}

TEST_F(TensorTest, CopyConstructor) {
    const TensorShape original(makeShape(2, 3, 4));
    const TensorShape& copy(original);

    EXPECT_EQ(copy.getShape(), original.getShape());
    EXPECT_EQ(copy.getStride(), original.getStride());
    EXPECT_EQ(copy.getOffset(), original.getOffset());
    EXPECT_EQ(copy.isContiguous(), original.isContiguous());
}

TEST_F(TensorTest, MoveConstructor) {
    TensorShape original(makeShape(2, 3, 4));

    const TensorShape moved(std::move(original));

    EXPECT_EQ(moved.getShape()[0], 2);
    EXPECT_EQ(moved.getShape()[1], 3);
    EXPECT_EQ(moved.getShape()[2], 4);
}

// --------------------------------------------------
// Assignment operators
// --------------------------------------------------

TEST_F(TensorTest, CopyAssignment) {
    const TensorShape original(makeShape(2, 3, 4));

    const TensorShape& destination = original;

    EXPECT_EQ(destination.getShape(), original.getShape());
    EXPECT_EQ(destination.getStride(), original.getStride());
    EXPECT_EQ(destination.getOffset(), original.getOffset());
}

TEST_F(TensorTest, MoveAssignment) {
    TensorShape original(makeShape(2, 3, 4));

    const TensorShape destination = std::move(original);

    EXPECT_EQ(destination.getShape()[0], 2);
    EXPECT_EQ(destination.getShape()[1], 3);
    EXPECT_EQ(destination.getShape()[2], 4);
}

// --------------------------------------------------
// Init
// --------------------------------------------------

TEST_F(TensorTest, InitComputesStrides) {
    const TensorShape shape(makeShape(2, 3, 4));

    const auto& stride = shape.getStride();

    EXPECT_EQ(stride[0], 12);
    EXPECT_EQ(stride[1], 4);
    EXPECT_EQ(stride[2], 1);
}

TEST_F(TensorTest, InitProducesContiguousLayout) {
    TensorShape shape(makeShape(2, 3, 4));

    shape.Init();

    EXPECT_TRUE(shape.isContiguous());
}

// --------------------------------------------------
// Contiguous
// --------------------------------------------------

TEST_F(TensorTest, ContiguousShapeReturnsTrue) {
    const TensorShape shape(makeShape(2, 3, 4, 5));

    EXPECT_TRUE(shape.isContiguous());
}

TEST_F(TensorTest, SingleDimensionShapeIsContiguous) {
    const TensorShape shape(makeShape(10));

    EXPECT_TRUE(shape.isContiguous());
}

// --------------------------------------------------
// Getters
// --------------------------------------------------

TEST_F(TensorTest, GetShapeReturnsCorrectDimensions) {
    const TensorShape shape(makeShape(2, 3, 4, 5, 6));

    const auto& dimensions = shape.getShape();

    EXPECT_EQ(dimensions[0], 2);
    EXPECT_EQ(dimensions[1], 3);
    EXPECT_EQ(dimensions[2], 4);
    EXPECT_EQ(dimensions[3], 5);
    EXPECT_EQ(dimensions[4], 6);
}

TEST_F(TensorTest, GetStrideReturnsCorrectStrides) {
    const TensorShape shape(makeShape(2, 3, 4));

    const auto& stride = shape.getStride();

    EXPECT_EQ(stride[0], 12);
    EXPECT_EQ(stride[1], 4);
    EXPECT_EQ(stride[2], 1);
}

TEST_F(TensorTest, DefaultOffsetIsZero) {
    const TensorShape shape;

    EXPECT_EQ(shape.getOffset(), 0);
}

// --------------------------------------------------
// Transpose
// --------------------------------------------------

TEST_F(TensorTest, TransposeSwapsDimensions) {
    const TensorShape shape(makeShape(2, 3, 4));

    const TensorShape transposed = shape.transpose(0, 1);

    EXPECT_EQ(transposed.getShape()[0], 3);
    EXPECT_EQ(transposed.getShape()[1], 2);
    EXPECT_EQ(transposed.getShape()[2], 4);
}

TEST_F(TensorTest, TransposeSwapsStrides) {
    const TensorShape shape(makeShape(2, 3, 4));

    const TensorShape transposed = shape.transpose(0, 1);

    EXPECT_EQ(transposed.getStride()[0], 4);
    EXPECT_EQ(transposed.getStride()[1], 12);
    EXPECT_EQ(transposed.getStride()[2], 1);
}

TEST_F(TensorTest, TransposeDoesNotModifyOriginal) {
    const TensorShape shape(makeShape(2, 3, 4));

    const auto originalShape = shape.getShape();
    const auto originalStride = shape.getStride();

    [[maybe_unused]] auto transposed = shape.transpose(0, 1);

    EXPECT_EQ(shape.getShape(), originalShape);
    EXPECT_EQ(shape.getStride(), originalStride);
}

TEST_F(TensorTest, TransposeSameDimension) {
    const TensorShape shape(makeShape(2, 3, 4));

    const TensorShape transposed = shape.transpose(1, 1);

    EXPECT_EQ(transposed.getShape(), shape.getShape());
    EXPECT_EQ(transposed.getStride(), shape.getStride());
}

// --------------------------------------------------
// Slice
// --------------------------------------------------

TEST_F(TensorTest, SliceChangesSelectedDimension) {
    const TensorShape shape(makeShape(10, 20, 30));

    const TensorShape sliced = shape.slice(1, 5, 15);

    EXPECT_EQ(sliced.getShape()[0], 10);
    EXPECT_EQ(sliced.getShape()[1], 10);
    EXPECT_EQ(sliced.getShape()[2], 30);
}

TEST_F(TensorTest, SliceUpdatesOffset) {
    const TensorShape shape(makeShape(10, 20, 30));

    const TensorShape sliced = shape.slice(1, 5, 15);

    EXPECT_EQ(sliced.getOffset(), 150);
}

TEST_F(TensorTest, SlicePreservesOtherDimensions) {
    const TensorShape shape(makeShape(10, 20, 30));

    const TensorShape sliced = shape.slice(1, 5, 15);

    EXPECT_EQ(sliced.getShape()[0], 10);
    EXPECT_EQ(sliced.getShape()[2], 30);
}

TEST_F(TensorTest, SliceDoesNotModifyOriginal) {
    const TensorShape shape(makeShape(10, 20, 30));

    const auto originalShape = shape.getShape();
    const auto originalOffset = shape.getOffset();

    [[maybe_unused]] auto sliced = shape.slice(1, 5, 15);

    EXPECT_EQ(shape.getShape(), originalShape);
    EXPECT_EQ(shape.getOffset(), originalOffset);
}

TEST_F(TensorTest, FullSlicePreservesShape) {
    const TensorShape shape(makeShape(10, 20, 30));

    const TensorShape sliced = shape.slice(1, 0, 20);

    EXPECT_EQ(sliced.getShape(), shape.getShape());
}

// --------------------------------------------------
// Reshape
// --------------------------------------------------

TEST_F(TensorTest, ReshapeChangesDimensions) {
    const TensorShape shape(makeShape(2, 3, 4));

    const TensorShape reshaped = shape.reshape(makeShape(4, 6));

    EXPECT_EQ(reshaped.getShape()[0], 4);
    EXPECT_EQ(reshaped.getShape()[1], 6);
}

TEST_F(TensorTest, ReshapePreservesElementCount) {
    const TensorShape shape(makeShape(2, 3, 4));

    const TensorShape reshaped = shape.reshape(makeShape(4, 6));

    EXPECT_EQ(
        reshaped.getShape()[0] * reshaped.getShape()[1],
        2 * 3 * 4
    );
}

TEST_F(TensorTest, ReshapeProducesContiguousLayout) {
    const TensorShape shape(makeShape(2, 3, 4));

    const TensorShape reshaped = shape.reshape(makeShape(4, 6));

    EXPECT_TRUE(reshaped.isContiguous());
}

TEST_F(TensorTest, ReshapeDoesNotModifyOriginal) {
    const TensorShape shape(makeShape(2, 3, 4));

    const auto originalShape = shape.getShape();

    [[maybe_unused]] auto reshaped = shape.reshape(makeShape(4, 6));

    EXPECT_EQ(shape.getShape(), originalShape);
}