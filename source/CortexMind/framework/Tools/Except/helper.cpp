//
// Created by muham on 30.12.2026.
//

#include "CortexMind/framework/Tools/Except/helper.hpp"
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Engine/CUDA/error_t.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <CortexMind/framework/Tools/ConsoleLog/w.hpp>
#include <CortexMind/framework/Tools/ConsoleLog/terminal.hpp>
#include <CortexMind/framework/Tools/Except/log_level.hpp>

using namespace cortex::_fw;

namespace {
    constexpr std::int32_t kExitCode = 1;

    Terminal terminal;
} //unnamed namespace

void cortex::_fw::ErrorFn(const std::string &msg, const Level level, const std::source_location &sloc) {
    const LogLevel log(level);
    terminal.Init();

    WLog(log.type()) << "[" << log.ToString() << "] | " << msg << "\n"
    << "[" << sloc.file_name() << "] : " << sloc.line() << std::endl;

    if (log.type() == Level::kERROR) {
        std::abort();
    }
}

#if CXM_IS_CUDA_AVAILABLE
    void cortex::_fw::ErrorFn(const cudaError_t err, const std::source_location& sloc) {
        const nv::error_t err_t(err);

        if (err_t.type() != cudaSuccess) {
            const LogLevel log(Level::kERROR);
            terminal.Init();

            WLog(log.type()) << "[" << log.ToString() << "] | " << err_t.ToString() << "\n"
            << "[" << sloc.file_name() << "] : " << sloc.line() << std::endl;

            std::abort();
        }
    }
#endif //#if CXM_IS_CUDA_AVAILABLE