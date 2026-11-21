//
// Created by muham on 21.11.2026.
//

#include "CortexMind/framework/Tools/ConsoleLog/w.hpp"

using namespace cortex::_fw;

WLog &WLog::operator<<(std::ostream &(*manip)(std::ostream &)) {
    manip(this->m_os);
    return *this;
}