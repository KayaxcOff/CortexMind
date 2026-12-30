//
// Created by muham on 30.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_EXCEPT_LOG_LEVEL_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_EXCEPT_LOG_LEVEL_HPP

#include <CortexMind/framework/Tools/Except/level.hpp>
#include <string>

namespace cortex::_fw {
    class LogLevel {
    public:
        explicit LogLevel(Level level);
        ~LogLevel();

        [[nodiscard]]
        Level type() const noexcept;
        [[nodiscard]]
        std::string ToString() const noexcept;
    private:
        Level m_value;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TOOLS_EXCEPT_LOG_LEVEL_HPP