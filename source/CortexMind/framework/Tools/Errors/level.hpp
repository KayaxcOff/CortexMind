//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_LEVEL_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_LEVEL_HPP

#include <cstdint>
#include <string>

namespace cortex::_fw {
    enum class LogLevel : std::uint8_t {
        kERROR,
        kWARNING,
        kRESET,
        kDEFAULT
    };

    class Level {
    public:
        explicit Level(LogLevel level);
        ~Level();

        [[nodiscard]]
        LogLevel type() const noexcept;
        [[nodiscard]]
        std::string ToString() const noexcept;
    private:
        LogLevel m_level;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TOOLS_ERRORS_LEVEL_HPP