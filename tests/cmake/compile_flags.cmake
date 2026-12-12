set(_cxm_test_targets CortexMindTest)
foreach(_gt_target IN ITEMS gtest gtest_main)
    if(TARGET ${_gt_target})
        list(APPEND _cxm_test_targets ${_gt_target})
    endif()
endforeach()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    foreach(_target IN LISTS _cxm_test_targets)
        target_compile_options(${_target} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:
                -mavx2
                -mfma
                >
                $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:
                -O0
                -g
                -Wall
                -Wextra
                -Wpedantic
                -fsanitize=address
                -fsanitize=undefined
                >
                $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:
                -O3
                -march=native
                -flto
                >
        )
    endforeach()

    target_link_options(CXM_TEST PRIVATE
            $<$<CONFIG:Debug>:-fsanitize=address,undefined>
            $<$<CONFIG:Release>:-flto>
    )
elseif(MSVC)
    foreach(_target IN LISTS _cxm_test_targets)
        target_compile_options(${_target} PRIVATE
                /EHsc
                /arch:AVX2
                $<$<AND:$<STREQUAL:${_target},CXM_TEST>,$<CONFIG:Debug>>:/W4>
                $<$<CONFIG:Debug>:/Od>
                $<$<CONFIG:Debug>:/Zi>
                $<$<CONFIG:Debug>:/fsanitize=address>
                $<$<CONFIG:Release>:/O2>
                $<$<CONFIG:Release>:/Oi>
                $<$<CONFIG:Release>:/Ot>
                $<$<CONFIG:Release>:/GL>
                $<$<CONFIG:Release>:/fp:fast>
        )
    endforeach()

    target_link_options(CortexMindTest PRIVATE
            $<$<CONFIG:Debug>:/INCREMENTAL:NO>
            $<$<CONFIG:Release>:/LTCG>
    )
endif()