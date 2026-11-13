include(FetchContent)

# =============================================================================
# 1. CORE LIBRARIES (Dependencies to be compiled every time)
# =============================================================================

# nlohmann_json
FetchContent_Declare(
        nlohmann_json
        URL https://github.com/nlohmann/json/archive/refs/tags/v3.12.0.zip
)

# TLX
FetchContent_Declare(
        TLX
        GIT_REPOSITORY https://github.com/KayaxcOff/TLX.git
        GIT_TAG main
)

FetchContent_Declare(
        stb
        GIT_REPOSITORY https://github.com/nothings/stb.git
        GIT_TAG master
)

set(CXM_CORE_DEPS nlohmann_json TLX stb)

foreach(dep IN LISTS CXM_CORE_DEPS CXM_TEST_DEPS)
    message(STATUS "CXM: Fetching dependency -> ${dep}")
    FetchContent_MakeAvailable(${dep})
endforeach()