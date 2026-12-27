//
// Created by muham on 12.12.2026.
//

#include <CortexMind/cortexmind.hpp>
#include <gtest/gtest.h>

#include "CortexMind/framework/Memory/mem.hpp"

using namespace cortex::_fw;

class TensorTest : public ::testing::Test {
public:
    constexpr static std::size_t kTestSize = 16;

    constexpr static auto kDevice = DeviceType::kUNK;
    constexpr static auto kType = DType::kFP32;
};

#include <cstddef>
#include <cstdint>

using namespace cortex::_fw;

class TrackedMemTest : public ::testing::Test {
protected:
    static constexpr std::size_t kPoolSize = 4096;

    TrackedMem pool{kPoolSize};
};

TEST(TrackedMemTest, AllocateBasic) {
    TrackedMem pool(4096);

    auto* ptr = pool.allocate(128, 32);

    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(
        reinterpret_cast<std::uintptr_t>(ptr) % 32,
        0
    );

    EXPECT_EQ(pool.size(), 128);
    EXPECT_TRUE(pool.checkInvariant());
}

TEST(TrackedMemTest, AllocateFullCapacity) {
    TrackedMem pool(4096);

    auto* ptr = pool.allocate(4096, 32);

    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(pool.size(), 4096);
    EXPECT_EQ(pool.largestFree(), 0);
    EXPECT_TRUE(pool.checkInvariant());
}

TEST(TrackedMemTest, AllocateOutOfMemory) {
    TrackedMem pool(4096);

    EXPECT_DEATH(
        {
            (void)pool.allocate(4097, 32);
        },
        "Out of memory"
    );
}

TEST(TrackedMemTest, AllocateMultiple) {
    TrackedMem pool(4096);

    auto* a = pool.allocate(1024, 32);
    auto* b = pool.allocate(1024, 32);
    auto* c = pool.allocate(1024, 32);

    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(c, nullptr);

    EXPECT_NE(a, b);
    EXPECT_NE(b, c);
    EXPECT_NE(a, c);

    EXPECT_EQ(pool.size(), 3072);
    EXPECT_TRUE(pool.checkInvariant());
}

TEST(TrackedMemTest, DeallocateAndReuse) {
    TrackedMem pool(4096);

    auto* a = pool.allocate(1024, 32);
    auto* b = pool.allocate(1024, 32);

    pool.deallocate(a);

    EXPECT_EQ(pool.size(), 1024);
    EXPECT_TRUE(pool.checkInvariant());

    auto* c = pool.allocate(1024, 32);

    ASSERT_NE(c, nullptr);
    EXPECT_EQ(c, a);
    EXPECT_TRUE(pool.checkInvariant());
}

TEST(TrackedMemTest, CoalesceFreeBlocks) {
    TrackedMem pool(4096);

    auto* a = pool.allocate(1024, 32);
    auto* b = pool.allocate(1024, 32);
    auto* c = pool.allocate(1024, 32);

    pool.deallocate(a);
    pool.deallocate(b);

    EXPECT_EQ(pool.largestFree(), 2048);
    EXPECT_TRUE(pool.checkInvariant());

    auto* d = pool.allocate(2048, 32);

    ASSERT_NE(d, nullptr);
    EXPECT_EQ(d, a);
    EXPECT_TRUE(pool.checkInvariant());
}

TEST(TrackedMemTest, Reset) {
    TrackedMem pool(4096);

    (void)pool.allocate(1024, 32);
    (void)pool.allocate(1024, 32);

    pool.reset();

    EXPECT_EQ(pool.size(), 0);
    EXPECT_EQ(pool.largestFree(), 4096);
    EXPECT_TRUE(pool.checkInvariant());

    auto* ptr = pool.allocate(4096, 32);

    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(pool.size(), 4096);
}

TEST(TrackedMemTest, AllocationSizeIsAligned) {
    TrackedMem pool(4096);

    (void)pool.allocate(33, 32);

    EXPECT_EQ(pool.size(), 64);
    EXPECT_TRUE(pool.checkInvariant());
}

TEST(TrackedMemTest, DifferentAlignments) {
    TrackedMem pool(4096);

    auto* a = pool.allocate(64, 32);
    auto* b = pool.allocate(64, 64);
    auto* c = pool.allocate(64, 128);

    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(c, nullptr);

    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(a) % 32, 0);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(b) % 64, 0);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(c) % 128, 0);

    EXPECT_TRUE(pool.checkInvariant());
}

TEST(TrackedMemTest, FragmentedAllocation) {
    TrackedMem pool(4096);

    auto* a = pool.allocate(1024, 32);
    auto* b = pool.allocate(1024, 32);
    auto* c = pool.allocate(1024, 32);

    pool.deallocate(a);
    pool.deallocate(c);

    EXPECT_EQ(pool.largestFree(), 2048);

    const auto* d = pool.allocate(2048, 32);

    (void)d;
}