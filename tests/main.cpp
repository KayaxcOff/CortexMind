//
// Created by muham on 12.12.2026.
//

#include <CortexMind/cortexmind.hpp>
#include <gtest/gtest.h>

using namespace cortex::_fw;

class TensorTest : public ::testing::Test {
public:
    constexpr static std::size_t kTestSize = 16;

    constexpr static auto kDevice = DeviceType::kUNK;
    constexpr static auto kType = DType::kFP32;
};