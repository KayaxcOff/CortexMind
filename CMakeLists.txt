cmake_minimum_required(VERSION 4.1)
project(CortexMind)

set(CMAKE_CXX_STANDARD 20)

if(MSVC)
    add_compile_definitions(
            _DISABLE_STRING_ANNOTATION
            _DISABLE_VECTOR_ANNOTATION
            _DISABLE_OPTIONAL_ANNOTATION
    )
endif()

include(cmake/cuda.cmake)
include(cmake/dependencies.cmake)
include(cmake/targets.cmake)
include(cmake/compile_flags.cmake)

add_subdirectory(tests)