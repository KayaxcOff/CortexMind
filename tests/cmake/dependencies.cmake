include(FetchContent)

set(BUILD_GMOCK OFF CACHE BOOL "Disable building GoogleMock" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "Disable installing GoogleTest" FORCE)
set(gtest_build_tests OFF CACHE BOOL "Disable building GoogleTest's own tests" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "Use shared CRT with GoogleTest on Windows" FORCE)

FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.17.0
)

set(CXM_TEST_DEPS googletest)

foreach(_dep IN LISTS CXM_TEST_DEPS)
    message(STATUS "CXM_TEST: Fetching dependency -> ${_dep}")
    FetchContent_MakeAvailable(${_dep})
endforeach()