//
// Created by muham on 22.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TOOLS_CONSOLE_LOG_TERMINAL_HPP
#define CORTEXMIND_FRAMEWORK_TOOLS_CONSOLE_LOG_TERMINAL_HPP

#if _WIN32
    #include <windows.h>
#endif //#if _WIN32

namespace cortex::_fw {
    class Terminal {
    public:
        Terminal();
        ~Terminal();

        void Init() noexcept;
    private:
        #if _WIN32
            DWORD m_mode;
        #endif //#if _WIN32
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TOOLS_CONSOLE_LOG_TERMINAL_HPP