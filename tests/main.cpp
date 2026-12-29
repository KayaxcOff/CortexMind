//
// Created by muham on 12.12.2026.
//

#include <CortexMind/cortexmind.hpp>
#include <gtest/gtest.h>

#include "CortexMind/framework/Tensor/tensor.hpp"

using namespace cortex;

class TensorTest : public ::testing::Test {};

TEST(TensorTest, TwoDimensional) {
    const Tensor tensor({2, 3});

    tensor.fill(1.0f);

    const Tensor result = tensor.transpose();

    EXPECT_EQ(result.rank(), 2);
    EXPECT_EQ(result.size(), 6);

    EXPECT_EQ(result.shape()[0], 3);
    EXPECT_EQ(result.shape()[1], 2);
}

TEST(TensorTest, ChangeShape) {
    const Tensor tensor({2, 3});

    const tlx::vec<std::int64_t, MAX_DIMS> new_shape{3, 2};

    const Tensor result = tensor.reshape(new_shape);

    EXPECT_EQ(result.rank(), 2);
    EXPECT_EQ(result.size(), tensor.size());

    EXPECT_EQ(result.shape()[0], 3);
    EXPECT_EQ(result.shape()[1], 2);
}

TEST(TensorTest, FirstDimension) {
    const Tensor tensor({3, 3});

    const Tensor result = tensor.slice(0, 0, 2);

    EXPECT_EQ(result.rank(), 2);
    EXPECT_EQ(result.size(), 6);

    EXPECT_EQ(result.shape()[0], 2);
    EXPECT_EQ(result.shape()[1], 3);
}

TEST(TensorTest, SecondDimension) {
    const Tensor tensor({3, 3});

    const Tensor result = tensor.slice(1, 1, 3);

    EXPECT_EQ(result.rank(), 2);
    EXPECT_EQ(result.size(), 6);

    EXPECT_EQ(result.shape()[0], 3);
    EXPECT_EQ(result.shape()[1], 2);
}