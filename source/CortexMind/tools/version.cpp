//
// Created by muham on 15.11.2026.
//

#include "CortexMind/tools/version.hpp"
#include <CortexMind/framework/Tools/macros.hpp>
#include <iostream>

using namespace cortex;

void cortex::printVersion() {
    std::cout << "[CortexMind] - " << CXM_MAJOR_ << "." << CXM_MINOR_ << "." << CXM_PATCH_ << std::endl;
}