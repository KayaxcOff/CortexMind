//
// Created by muham on 12.12.2026.
//

#include <CortexMind/cortexmind.hpp>
#include <gtest/gtest.h>
#include <tlx/random.hpp>
#include "CortexMind/framework/Tensor/tensor.hpp"
#include <tlx/float.hpp>

using namespace cortex;

namespace {
    float at(const Tensor& t, const std::int64_t i, const std::int64_t j) {
        const auto a = t.attr();
        return a.as<float>()[i * a.getStride()[0] + j * a.getStride()[1]];
    }

    Tensor iota2d(const std::int64_t rows, const std::int64_t cols) {
        Tensor t({rows, cols});
        auto* p = t.attr().as<float>();
        for (std::int64_t i = 0; i < rows * cols; ++i) p[i] = static_cast<float>(i);
        return t;
    }
} //unnamed namespace

TEST(TensorViewTest, TransposeReadsTheTransposedElements) {
    const Tensor t = iota2d(2, 3);
    const Tensor r = t.transpose();
    ASSERT_EQ(r.shape()[0], 3);
    ASSERT_EQ(r.shape()[1], 2);
    for (std::int64_t i = 0; i < 3; ++i) {
        for (std::int64_t j = 0; j < 2; ++j) {
            EXPECT_EQ(at(r, i, j), at(t, j, i));
        }
    }
    EXPECT_FALSE(r.isContiguous());
}

TEST(TensorViewTest, SliceFirstDimensionIsContiguousView) {
    const Tensor r = iota2d(3, 3).slice(0, 1, 3);
    EXPECT_TRUE(r.isContiguous());
    EXPECT_EQ(at(r, 0, 0), 3.f);
    EXPECT_EQ(at(r, 1, 2), 8.f);
}

TEST(TensorViewTest, SliceSecondDimensionIsNonContiguousView) {
    const Tensor r = iota2d(3, 3).slice(1, 1, 3);
    EXPECT_FALSE(r.isContiguous());
    EXPECT_EQ(at(r, 0, 0), 1.f);
    EXPECT_EQ(at(r, 1, 0), 4.f);
    EXPECT_EQ(at(r, 2, 1), 8.f);
}

TEST(TensorViewDeathTest, ReshapeOfTransposedTensorIsRejected) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const Tensor t = iota2d(2, 3).transpose();
    EXPECT_DEATH((void)t.reshape(tlx::vec<std::int64_t, MAX_DIMS>{6}), "new shape");
}

TEST(TensorViewDeathTest, FillOnNonContiguousViewIsRejected) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const Tensor view = iota2d(3, 3).slice(1, 1, 3);
    EXPECT_DEATH(view.fill(1.f), "contiguous");
}

TEST(TensorRandTest, ElementIEqualsUniformOfI) {
    const Tensor t({2, 5});
    t.rand(7);
    const tlx::WyHash64 wy(7);
    const float* p = t.attr().as<float>();
    for (std::uint64_t i = 0; i < 10; ++i) {
        EXPECT_EQ(p[i], wy.uniform<float>(i)) << "i=" << i;
    }
}

TEST(TensorRandTest, Bf16ValuesStayBelowOne) {
    const Tensor t({100000}, _fw::DType::kBF16);
    t.rand(1);
    const auto* p = t.attr().as<tlx::bfloat16>();
    std::size_t ones = 0;
    for (std::size_t i = 0; i < 100000; ++i) {
        ones += (static_cast<float>(p[i]) >= 1.0f);
    }
    EXPECT_EQ(ones, 0u);
}

TEST(TensorRandTest, SeedsDifferingOnlyInUpperBitsGiveDifferentStreams) {
    const Tensor a({64}), b({64});
    a.rand(5);
    b.rand((1ull << 32) + 5);
    const float* pa = a.attr().as<float>();
    const float* pb = b.attr().as<float>();
    bool differ = false;
    for (int i = 0; i < 64; ++i) {
        differ |= (pa[i] != pb[i]);
    }
    EXPECT_TRUE(differ);
}