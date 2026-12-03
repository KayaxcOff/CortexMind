# =============================================================================
# CORTEXMIND TARGET CONFIGURATION
# =============================================================================

add_library(CortexMind STATIC
        source/CortexMind/framework/Engine/AVX2/broadcast.cpp
        source/CortexMind/framework/Engine/AVX2/mask-runtime.cpp
        source/CortexMind/framework/Engine/AVX2/matrix.cpp
        source/CortexMind/framework/Engine/AVX2/partial.cpp
        source/CortexMind/framework/Engine/AVX2/reduce.cpp
        source/CortexMind/framework/Engine/AVX2/scalar.cpp
        source/CortexMind/framework/Engine/AVX2/wise.cpp
        source/CortexMind/framework/Gradient/flow.cpp
        source/CortexMind/framework/Gradient/pack.cpp
        source/CortexMind/framework/Memory/as_string.cpp
        source/CortexMind/framework/Memory/device.cpp
        source/CortexMind/framework/Memory/mem.cpp
        source/CortexMind/framework/Memory/operator.cpp
        source/CortexMind/framework/Shape/operator.cpp
        source/CortexMind/framework/Shape/shape.cpp
        source/CortexMind/framework/Tensor/attribute.cpp
        source/CortexMind/framework/Tools/ConsoleLog/ansi.cpp
        source/CortexMind/framework/Tools/ConsoleLog/operator.cpp
        source/CortexMind/framework/Tools/ConsoleLog/terminal.cpp
        source/CortexMind/framework/Tools/ConsoleLog/w.cpp
        source/CortexMind/framework/Tools/Errors/as_string.cpp
        source/CortexMind/framework/Tools/Errors/functions.cpp
        source/CortexMind/framework/Tools/broadcast.cpp
        source/CortexMind/framework/Types/as_string.cpp
        source/CortexMind/framework/Types/operator.cpp
        source/CortexMind/framework/Types/size.cpp
        source/CortexMind/framework/Types/type.cpp
        source/CortexMind/tools/version.cpp
        ../source/CortexMind/framework/Tools/Errors/fn.cpp
)

if(CXM_IS_CUDA_AVAILABLE)
    target_sources(CortexMind PRIVATE
            source/CortexMind/framework/Engine/CUDA/element_wise.cu
            source/CortexMind/framework/Engine/CUDA/error.cu
            source/CortexMind/framework/Engine/CUDA/grid.cu
            source/CortexMind/framework/Engine/CUDA/handle.cu
            source/CortexMind/framework/Engine/CUDA/operator.cu
            source/CortexMind/framework/Engine/CUDA/scalar.cu
            source/CortexMind/framework/Engine/CUDA/status.cu
            source/CortexMind/framework/Engine/CUDA/stream.cu
            source/CortexMind/framework/Memory/transform.cu
            source/CortexMind/framework/Tools/Errors/functions.cu
    )
endif()

target_include_directories(CortexMind PUBLIC
        ${CMAKE_SOURCE_DIR}/include   # header file
        ${CMAKE_SOURCE_DIR}/source    # source files
)

target_link_libraries(CortexMind PRIVATE
        nlohmann_json::nlohmann_json
        TLX::TLX
)

target_include_directories(CortexMind PRIVATE ${stb_SOURCE_DIR})

if(CXM_IS_CUDA_AVAILABLE)
    target_include_directories(CortexMind PRIVATE
            ${CUDAToolkit_INCLUDE_DIRS}
    )

    target_link_libraries(CortexMind PRIVATE
            CUDA::cudart
            CUDA::cublas
            CUDA::curand
    )
endif()

target_compile_definitions(CortexMind PUBLIC
        $<$<BOOL:${CXM_IS_CUDA_AVAILABLE}>:CXM_IS_CUDA_AVAILABLE=1>
        $<$<BOOL:${CXM_IS_CUDA_AVAILABLE}>:CXM_CUDA_ARCH=${CMAKE_CUDA_ARCHITECTURES}>
)