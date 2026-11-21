//
// Created by muham on 21.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_CONSOLE_LOG_W_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_CONSOLE_LOG_W_HPP

#include <CortexMind/framework/Tools/Errors/level.hpp>
#include <ostream>

namespace cortex::_fw {
    class WLog {
    public:
        explicit WLog(errors::LogLevel level);
        WLog(const WLog&) = delete;
        WLog(WLog&&) = delete;
        ~WLog();

        template<typename T>
        WLog& operator<<(const T& value) {
            this->m_os << value;
            return *this;
        }
        WLog& operator<<(std::ostream& (*manip)(std::ostream&));

        WLog& operator=(const WLog&) = delete;
        WLog& operator=(WLog&&) = delete;
    private:
        std::ostream& m_os;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TOOLS_CONSOLE_LOG_W_HPP