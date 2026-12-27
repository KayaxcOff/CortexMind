//
// Created by muham on 12.12.2026.
//

#include <CortexMind/cortexmind.hpp>
#include <gtest/gtest.h>

namespace cortex::_fw {
    class TensorTest : public ::testing::Test {
    public:
        constexpr static auto type = DType::kUNK;
        constexpr static auto dev = DeviceType::kUNK;
    };
} //namespace cortex::_fw