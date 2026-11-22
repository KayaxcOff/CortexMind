//
// Created by muham on 22.11.2026.
//

#include "CortexMind/framework/Tools/ConsoleLog/terminal.hpp"

using namespace cortex::_fw;

Terminal::Terminal()  {
    #if _WIN32
        this->m_mode = 0;
    #endif //#if _WIN32
}

Terminal::~Terminal() = default;

void Terminal::Init() noexcept {
    #if _WIN32
        HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);

        GetConsoleMode(hOut, &this->m_mode);

        this->m_mode |= ENABLE_VIRTUAL_TERMINAL_PROCESSING;

        SetConsoleMode(hOut, this->m_mode);
    #endif //#if _WIN32
}