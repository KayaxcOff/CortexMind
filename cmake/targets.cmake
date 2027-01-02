# =============================================================================
# CORTEXMIND TARGET CONFIGURATION
# =============================================================================

add_library(CortexMind STATIC
        source/CortexMind/framework/Engine/AVX2/broadcast.cpp
        source/CortexMind/framework/Engine/AVX2/cast.cpp
        source/CortexMind/framework/Engine/AVX2/compare.cpp
        source/CortexMind/framework/Engine/AVX2/mask-runtime.cpp
        source/CortexMind/framework/Engine/AVX2/matrix.cpp
        source/CortexMind/framework/Engine/AVX2/partial.cpp
        source/CortexMind/framework/Engine/AVX2/reduce.cpp
        source/CortexMind/framework/Engine/AVX2/scalar.cpp
        source/CortexMind/framework/Engine/AVX2/wise.cpp
        source/CortexMind/framework/Engine/Disp/element_wise.cpp
        source/CortexMind/framework/Engine/Disp/matrix.cpp
        source/CortexMind/framework/Engine/Disp/scalar.cpp
        source/CortexMind/framework/Gradient/flow.cpp
        source/CortexMind/framework/Gradient/link.cpp
        source/CortexMind/framework/Gradient/operations.cpp
        source/CortexMind/framework/Gradient/pack.cpp
        source/CortexMind/framework/Memory/arena.cpp
        source/CortexMind/framework/Memory/base.cpp
        source/CortexMind/framework/Memory/device.cpp
        source/CortexMind/framework/Memory/mem.cpp
        source/CortexMind/framework/Memory/operator.cpp
        source/CortexMind/framework/Memory/string.cpp
        source/CortexMind/framework/Net/layer.cpp
        source/CortexMind/framework/Shape/operator.cpp
        source/CortexMind/framework/Shape/shape.cpp
        source/CortexMind/framework/Storage/operator.cpp
        source/CortexMind/framework/Storage/storage.cpp
        source/CortexMind/framework/Tensor/attribute.cpp
        source/CortexMind/framework/Tensor/item.cpp
        source/CortexMind/framework/Tensor/operator.cpp
        source/CortexMind/framework/Tensor/tensor.cpp
        source/CortexMind/framework/Tools/ConsoleLog/ansi.cpp
        source/CortexMind/framework/Tools/ConsoleLog/operator.cpp
        source/CortexMind/framework/Tools/ConsoleLog/terminal.cpp
        source/CortexMind/framework/Tools/ConsoleLog/w.cpp
        source/CortexMind/framework/Tools/Except/helper.cpp
        source/CortexMind/framework/Tools/Except/log_level.cpp
        source/CortexMind/framework/Tools/Except/string.cpp
        source/CortexMind/framework/Tools/broadcast.cpp
        source/CortexMind/framework/Tools/cast.cpp
        source/CortexMind/framework/Tools/memcpy.cpp
        source/CortexMind/framework/Tools/recursive.cpp
        source/CortexMind/framework/Tools/set.cpp
        source/CortexMind/framework/Tools/string.cpp
        source/CortexMind/framework/Types/operator.cpp
        source/CortexMind/framework/Types/size.cpp
        source/CortexMind/framework/Types/string.cpp
        source/CortexMind/framework/Types/type.cpp
        source/CortexMind/tools/version.cpp
)

if(CXM_IS_CUDA_AVAILABLE)
    target_sources(CortexMind PRIVATE
            source/CortexMind/framework/Engine/CUDA/broadcast.cu
            source/CortexMind/framework/Engine/CUDA/cast.cu
            source/CortexMind/framework/Engine/CUDA/compare.cu
            source/CortexMind/framework/Engine/CUDA/element_wise.cu
            source/CortexMind/framework/Engine/CUDA/error_t.cu
            source/CortexMind/framework/Engine/CUDA/grid.cu
            source/CortexMind/framework/Engine/CUDA/handle.cu
            source/CortexMind/framework/Engine/CUDA/matrix.cu
            source/CortexMind/framework/Engine/CUDA/reduce.cu
            source/CortexMind/framework/Engine/CUDA/operator.cu
            source/CortexMind/framework/Engine/CUDA/scalar.cu
            source/CortexMind/framework/Engine/CUDA/set.cu
            source/CortexMind/framework/Engine/CUDA/stream.cu
            source/CortexMind/framework/Engine/CUDA/temp.cu
            source/CortexMind/framework/Memory/forge.cu
            source/CortexMind/framework/Memory/transform.cu
    )
endif()

target_include_directories(CortexMind PUBLIC
        ${CMAKE_SOURCE_DIR}/include   # header file
        ${CMAKE_SOURCE_DIR}/source    # source files
)

target_link_libraries(CortexMind
        PRIVATE
            nlohmann_json::nlohmann_json
        PUBLIC
            TLX::TLX
)

target_include_directories(CortexMind PRIVATE ${stb_SOURCE_DIR})

if(CXM_IS_CUDA_AVAILABLE)
    target_include_directories(CortexMind PUBLIC
            ${CUDAToolkit_INCLUDE_DIRS}
    )

    target_link_libraries(CortexMind PUBLIC
            CUDA::cudart
            CUDA::cublas
            CUDA::curand
    )
endif()

target_compile_definitions(CortexMind PUBLIC
        $<$<BOOL:${CXM_IS_CUDA_AVAILABLE}>:CXM_IS_CUDA_AVAILABLE=1>
        $<$<BOOL:${CXM_IS_CUDA_AVAILABLE}>:CXM_CUDA_ARCH=${CMAKE_CUDA_ARCHITECTURES}>
)