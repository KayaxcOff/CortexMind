//
// Created by muham on 12.12.2026.
//


#include <gtest/gtest.h>

#include <CortexMind/framework/Storage/storage.hpp>

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

using namespace cortex::_fw;

class TensorStorageTest : public ::testing::Test {
protected:
    static constexpr std::size_t TEST_SIZE = 128;

    DeviceType device = DeviceType::kHOST;
};

TEST_F(TensorStorageTest, DefaultConstructorCreatesEmptyStorage) {
    TensorStorage storage;

    EXPECT_EQ(storage.data(), nullptr);
    EXPECT_EQ(storage.size(), 0);
    EXPECT_TRUE(storage.isEmpty());
    EXPECT_FALSE(storage.isValid());
}

TEST_F(TensorStorageTest, ConstructorAllocatesMemory) {
    TensorStorage storage(TEST_SIZE, device);

    EXPECT_EQ(storage.size(), TEST_SIZE);
    EXPECT_FALSE(storage.isEmpty());
    EXPECT_TRUE(storage.isValid());
    EXPECT_NE(storage.data(), nullptr);
}
/*
TEST_F(TensorStorageTest, ZeroSizeConstructorCreatesEmptyStorage) {
    const TensorStorage storage(0, device);

    EXPECT_EQ(storage.size(), 0); // Finished with CXM_EXIT_IF()
    EXPECT_TRUE(storage.isEmpty());
}
*/
TEST_F(TensorStorageTest, DataReturnsValidPointer) {
    TensorStorage storage(TEST_SIZE, device);

    ASSERT_NE(storage.data(), nullptr);

    storage.data()[0] = std::byte{0x42};

    EXPECT_EQ(storage.data()[0], std::byte{0x42});
}

TEST_F(TensorStorageTest, ConstDataReturnsReadOnlyPointer) {
    const TensorStorage storage(TEST_SIZE, device);

    EXPECT_NE(storage.data(), nullptr);
}

TEST_F(TensorStorageTest, DeviceReturnsCorrectDevice) {
    const TensorStorage storage(TEST_SIZE, device);

    EXPECT_EQ(storage.device(), device);
}

TEST_F(TensorStorageTest, ConstructorCopiesExistingData) {
    std::array<std::byte, TEST_SIZE> source{};

    for (std::size_t i = 0; i < TEST_SIZE; ++i) {
        source[i] = static_cast<std::byte>(i);
    }

    TensorStorage storage(source.data(), TEST_SIZE, device);

    ASSERT_TRUE(storage.isValid());
    EXPECT_EQ(storage.size(), TEST_SIZE);

    EXPECT_EQ(
        std::memcmp(storage.data(), source.data(), TEST_SIZE),
        0
    );
}

TEST_F(TensorStorageTest, CopiedDataIsIndependentFromSource) {
    std::array<std::byte, TEST_SIZE> source{};

    source.fill(std::byte{0x42});

    TensorStorage storage(source.data(), TEST_SIZE, device);

    source[0] = std::byte{0x11};

    EXPECT_EQ(storage.data()[0], std::byte{0x42});
}

TEST_F(TensorStorageTest, CloneCreatesIndependentStorage) {
    TensorStorage original(TEST_SIZE, device);

    ASSERT_TRUE(original.isValid());

    std::memset(original.data(), 0x42, TEST_SIZE);

    TensorStorage cloned = original.clone();

    ASSERT_TRUE(cloned.isValid());

    EXPECT_EQ(cloned.size(), original.size());
    EXPECT_EQ(cloned.device(), original.device());

    EXPECT_NE(cloned.data(), original.data());

    EXPECT_EQ(
        std::memcmp(cloned.data(), original.data(), TEST_SIZE),
        0
    );
}

TEST_F(TensorStorageTest, ClonePreservesDataIndependently) {
    TensorStorage original(TEST_SIZE, device);

    std::memset(original.data(), 0x42, TEST_SIZE);

    TensorStorage cloned = original.clone();

    cloned.data()[0] = std::byte{0x11};

    EXPECT_EQ(original.data()[0], std::byte{0x42});
    EXPECT_EQ(cloned.data()[0], std::byte{0x11});
}
/*
TEST_F(TensorStorageTest, CloneOfEmptyStorageIsEmpty) {
    const TensorStorage original;

    const TensorStorage cloned = original.clone();

    EXPECT_TRUE(cloned.isEmpty());
    EXPECT_FALSE(cloned.isValid());
    EXPECT_EQ(cloned.size(), 0); //[ERROR] : Storage's size is zero
}
*/
TEST_F(TensorStorageTest, MoveConstructorTransfersOwnership) {
    TensorStorage original(TEST_SIZE, device);

    ASSERT_TRUE(original.isValid());

    std::byte* originalData = original.data();

    TensorStorage moved(std::move(original));

    EXPECT_EQ(moved.data(), originalData);
    EXPECT_EQ(moved.size(), TEST_SIZE);
    EXPECT_EQ(moved.device(), device);

    EXPECT_TRUE(moved.isValid());

    EXPECT_EQ(original.data(), nullptr);
    EXPECT_EQ(original.size(), 0);
    EXPECT_TRUE(original.isEmpty());
    EXPECT_FALSE(original.isValid());
}

TEST_F(TensorStorageTest, MoveConstructorPreservesData) {
    TensorStorage original(TEST_SIZE, device);

    std::memset(original.data(), 0x42, TEST_SIZE);

    TensorStorage moved(std::move(original));

    for (std::size_t i = 0; i < TEST_SIZE; ++i) {
        EXPECT_EQ(moved.data()[i], std::byte{0x42});
    }
}

TEST_F(TensorStorageTest, MoveAssignmentTransfersOwnership) {
    TensorStorage original(TEST_SIZE, device);

    ASSERT_TRUE(original.isValid());

    std::byte* originalData = original.data();

    TensorStorage destination;

    destination = std::move(original);

    EXPECT_EQ(destination.data(), originalData);
    EXPECT_EQ(destination.size(), TEST_SIZE);
    EXPECT_EQ(destination.device(), device);

    EXPECT_TRUE(destination.isValid());

    EXPECT_EQ(original.data(), nullptr);
    EXPECT_EQ(original.size(), 0);
    EXPECT_FALSE(original.isValid());
}

TEST_F(TensorStorageTest, MoveAssignmentReleasesPreviousMemory) {
    TensorStorage source(TEST_SIZE, device);
    TensorStorage destination(TEST_SIZE * 2, device);

    std::memset(source.data(), 0x42, TEST_SIZE);

    destination = std::move(source);

    EXPECT_EQ(destination.size(), TEST_SIZE);

    EXPECT_EQ(
        destination.data()[0],
        std::byte{0x42}
    );

    EXPECT_FALSE(source.isValid());
}

TEST_F(TensorStorageTest, MoveAssignmentHandlesSelfAssignment) {
    TensorStorage storage(TEST_SIZE, device);

    ASSERT_TRUE(storage.isValid());

    std::byte* originalData = storage.data();

    storage = std::move(storage);

    EXPECT_TRUE(storage.isValid());
    EXPECT_EQ(storage.data(), originalData);
    EXPECT_EQ(storage.size(), TEST_SIZE);
}

TEST(TensorStorageTypeTest, CopyOperationsAreDisabled) {
    EXPECT_FALSE(std::is_copy_constructible_v<TensorStorage>);
    EXPECT_FALSE(std::is_copy_assignable_v<TensorStorage>);
}

TEST(TensorStorageTypeTest, MoveOperationsAreEnabled) {
    EXPECT_TRUE(std::is_move_constructible_v<TensorStorage>);
    EXPECT_TRUE(std::is_move_assignable_v<TensorStorage>);
}

TEST(TensorStorageTypeTest, MoveOperationsAreNoexcept) {
    EXPECT_TRUE(std::is_nothrow_move_constructible_v<TensorStorage>);
    EXPECT_TRUE(std::is_nothrow_move_assignable_v<TensorStorage>);
}