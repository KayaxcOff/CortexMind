//
// Created by muham on 15.11.2026.
//

#include "CortexMind/tools/version.hpp"
#include <iostream>

using namespace cortex;

namespace {
    constexpr std::size_t kMajorVersion = 2;
    constexpr std::size_t kMinorVersion = 0;
    constexpr std::size_t kPatchVersion = 0;
} //unnamed namespace

void cortex::printVersion() {
    std::cout << "[CortexMind] - " << kMajorVersion << "." << kMinorVersion << "." << kPatchVersion << std::endl;
}