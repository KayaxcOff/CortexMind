enable_testing()

set(CXM_TEST_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp
)

add_executable(CortexMindTest
        ${CXM_TEST_SOURCES}
)

target_compile_features(CortexMindTest PRIVATE cxx_std_20)

target_include_directories(CortexMindTest PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(CortexMindTest PRIVATE
        CortexMind
        GTest::gtest
        GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(CortexMindTest)