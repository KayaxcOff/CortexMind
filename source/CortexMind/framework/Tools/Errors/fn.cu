//
// Created by muham on 5.12.2026.
//

#include "CortexMind/framework/Tools/Errors/fn.cuh"
#include <CortexMind/framework/Tools/ConsoleLog/terminal.hpp>
#include <CortexMind/framework/Tools/ConsoleLog/w.hpp>
#include <CortexMind/framework/Tools/Errors/level.hpp>
#include <CortexMind/framework/Tools/Errors/string.hpp>

using namespace cortex::_fw::errors;

void cortex::_fw::errors::error_fn_cuda(const cudaError_t err, const std::string& msg, const std::source_location &sloc) {
    if (err != cudaSuccess) {
        Terminal t;
        t.Init();

        WLog(LogLevel::kERROR) << "[" << asString(LogLevel::kERROR) << "] : " << msg << "\n" <<
        "[" << sloc.file_name() << "] | " << sloc.line() << std::endl;
        std::abort();
    }
}

void cortex::_fw::errors::error_fn_cuBLAS(const cublasStatus_t err, const std::string& msg, const std::source_location &sloc) {
    if (err != CUBLAS_STATUS_SUCCESS) {
        Terminal t;
        t.Init();

        WLog(LogLevel::kERROR) << "[" << asString(LogLevel::kERROR) << "] : " << msg << "\n" <<
        "[" << sloc.file_name() << "] | " << sloc.line() << std::endl;
        std::abort();
    }
}