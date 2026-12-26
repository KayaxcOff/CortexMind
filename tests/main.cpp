//
// Created by muham on 12.12.2026.
//

#include <CortexMind/cortexmind.hpp>
#include <gtest/gtest.h>

#include "CortexMind/framework/Memory/mem.hpp"

using namespace cortex::_fw;

class TensorTest : public ::testing::Test {
public:
    constexpr static std::size_t kTestSize = 16;

    constexpr static auto kDevice = DeviceType::kUNK;
    constexpr static auto kType = DType::kFP32;
};

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

using namespace cortex::_fw;

class TrackedMemTest : public ::testing::Test {
protected:
    static constexpr std::size_t kPoolSize = 4096;

    TrackedMem pool{kPoolSize};
};

// ------------------------------------------------------------
// Construction
// ------------------------------------------------------------

TEST_F(TrackedMemTest, CapacityIsCorrect) {
    EXPECT_EQ(pool.capacity(), kPoolSize);
}

TEST_F(TrackedMemTest, InitialSizeIsZero) {
    EXPECT_EQ(pool.size(), 0);
}

TEST_F(TrackedMemTest, InitialLargestFreeEqualsCapacity) {
    EXPECT_EQ(pool.largestFree(), pool.capacity());
}

TEST_F(TrackedMemTest, InitialInvariantIsValid) {
    EXPECT_TRUE(pool.checkInvariant());
}

// ------------------------------------------------------------
// Allocation
// ------------------------------------------------------------

TEST_F(TrackedMemTest, AllocateReturnsNonNullPointer) {
    auto* ptr = pool.allocate(64, 32);

    ASSERT_NE(ptr, nullptr);

    pool.deallocate(ptr);
}

TEST_F(TrackedMemTest, AllocateReturnsAlignedPointer) {
    constexpr std::size_t alignment = 32;

    auto* ptr = pool.allocate(64, alignment);

    ASSERT_NE(ptr, nullptr);

    EXPECT_EQ(
        reinterpret_cast<std::uintptr_t>(ptr) % alignment,
        0
    );

    pool.deallocate(ptr);
}

TEST_F(TrackedMemTest, AllocateSupportsHigherAlignment) {
    constexpr std::size_t alignments[] = {
        64, 128, 256, 512
    };

    for (const auto alignment : alignments) {
        auto* ptr = pool.allocate(64, alignment);

        ASSERT_NE(ptr, nullptr)
            << "Alignment: " << alignment;

        EXPECT_EQ(
            reinterpret_cast<std::uintptr_t>(ptr) % alignment,
            0
        ) << "Alignment: " << alignment;

        pool.deallocate(ptr);

        EXPECT_TRUE(pool.checkInvariant());
    }
}

TEST_F(TrackedMemTest, AllocateUpdatesSize) {
    auto* first = pool.allocate(64, 32);
    auto* second = pool.allocate(128, 32);

    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);

    EXPECT_EQ(pool.size(), 192);

    pool.deallocate(first);
    EXPECT_EQ(pool.size(), 128);

    pool.deallocate(second);
    EXPECT_EQ(pool.size(), 0);
}

TEST_F(TrackedMemTest, AllocationSizeIsRoundedUp) {
    auto* ptr = pool.allocate(33, 32);

    ASSERT_NE(ptr, nullptr);

    EXPECT_EQ(pool.size(), 64);

    pool.deallocate(ptr);
}

TEST_F(TrackedMemTest, ZeroSizeAllocationUsesMinimumBlockSize) {
    auto* ptr = pool.allocate(0, 32);

    ASSERT_NE(ptr, nullptr);

    EXPECT_EQ(pool.size(), ArenaBase::kAlignment);

    pool.deallocate(ptr);
}

// ------------------------------------------------------------
// Multiple allocations
// ------------------------------------------------------------

TEST_F(TrackedMemTest, AllocationsDoNotOverlap) {
    constexpr std::size_t count = 10;
    constexpr std::size_t blockSize = 128;

    std::vector<std::byte*> ptrs;
    ptrs.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        auto* ptr = pool.allocate(blockSize, 32);

        ASSERT_NE(ptr, nullptr);

        ptrs.push_back(ptr);
    }

    for (std::size_t i = 0; i < count; ++i) {
        const auto beginI =
            reinterpret_cast<std::uintptr_t>(ptrs[i]);

        const auto endI = beginI + blockSize;

        for (std::size_t j = i + 1; j < count; ++j) {
            const auto beginJ =
                reinterpret_cast<std::uintptr_t>(ptrs[j]);

            const auto endJ = beginJ + blockSize;

            EXPECT_TRUE(endI <= beginJ || endJ <= beginI)
                << "Blocks " << i << " and " << j
                << " overlap";
        }
    }

    for (auto* ptr : ptrs) {
        pool.deallocate(ptr);
    }

    EXPECT_EQ(pool.size(), 0);
    EXPECT_TRUE(pool.checkInvariant());
}

TEST_F(TrackedMemTest, AllocationsCanBeWritten) {
    auto* ptr = pool.allocate(128, 32);

    ASSERT_NE(ptr, nullptr);

    for (std::size_t i = 0; i < 128; ++i) {
        ptr[i] = static_cast<std::byte>(i);
    }

    for (std::size_t i = 0; i < 128; ++i) {
        EXPECT_EQ(ptr[i], static_cast<std::byte>(i));
    }

    pool.deallocate(ptr);
}

TEST_F(TrackedMemTest, DeallocateNullDoesNothing) {
    EXPECT_NO_FATAL_FAILURE(pool.deallocate(nullptr));

    EXPECT_EQ(pool.size(), 0);
    EXPECT_TRUE(pool.checkInvariant());
}

TEST_F(TrackedMemTest, DeallocateRestoresSize) {
    auto* ptr = pool.allocate(256, 32);

    ASSERT_NE(ptr, nullptr);

    EXPECT_EQ(pool.size(), 256);

    pool.deallocate(ptr);

    EXPECT_EQ(pool.size(), 0);
    EXPECT_TRUE(pool.checkInvariant());
}

TEST_F(TrackedMemTest, DeallocateRestoresLargestFreeBlock) {
    auto* ptr = pool.allocate(512, 32);

    ASSERT_NE(ptr, nullptr);

    EXPECT_LT(pool.largestFree(), pool.capacity());

    pool.deallocate(ptr);

    EXPECT_EQ(pool.largestFree(), pool.capacity());
    EXPECT_TRUE(pool.checkInvariant());
}

TEST_F(TrackedMemTest, FreeBlocksAreCoalesced) {
    auto* first = pool.allocate(128, 32);
    auto* second = pool.allocate(256, 32);
    auto* third = pool.allocate(128, 32);

    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    ASSERT_NE(third, nullptr);

    pool.deallocate(second);
    EXPECT_TRUE(pool.checkInvariant());

    pool.deallocate(third);
    EXPECT_TRUE(pool.checkInvariant());

    pool.deallocate(first);

    EXPECT_EQ(pool.size(), 0);
    EXPECT_EQ(pool.largestFree(), pool.capacity());
    EXPECT_TRUE(pool.checkInvariant());
}

TEST_F(TrackedMemTest, FreedMemoryCanBeReused) {
    auto* first = pool.allocate(128, 32);

    ASSERT_NE(first, nullptr);

    pool.deallocate(first);

    auto* second = pool.allocate(128, 32);

    ASSERT_NE(second, nullptr);

    EXPECT_EQ(first, second);

    pool.deallocate(second);

    EXPECT_TRUE(pool.checkInvariant());
}

TEST_F(TrackedMemTest, AllocationFailsWhenCapacityIsExceeded) {
    auto* ptr = pool.allocate(pool.capacity(), 32);

    ASSERT_NE(ptr, nullptr);

    auto* failed = pool.allocate(32, 32);

    EXPECT_EQ(failed, nullptr);

    pool.deallocate(ptr);

    EXPECT_TRUE(pool.checkInvariant());
}

TEST_F(TrackedMemTest, AllocationFailsForInvalidAlignment) {
    EXPECT_EQ(pool.allocate(64, 0), nullptr);
    EXPECT_EQ(pool.allocate(64, 3), nullptr);
    EXPECT_EQ(pool.allocate(64, 24), nullptr);

    EXPECT_EQ(pool.size(), 0);
    EXPECT_TRUE(pool.checkInvariant());
}

TEST_F(TrackedMemTest, AllocationFailsForOverflowingSize) {
    auto* ptr = pool.allocate(
        std::numeric_limits<std::size_t>::max(),
        32
    );

    EXPECT_EQ(ptr, nullptr);

    EXPECT_EQ(pool.size(), 0);
    EXPECT_TRUE(pool.checkInvariant());
}

TEST_F(TrackedMemTest, ResetRestoresInitialState) {
    auto* first = pool.allocate(256, 32);
    auto* second = pool.allocate(512, 32);

    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);

    pool.reset();

    EXPECT_EQ(pool.size(), 0);
    EXPECT_EQ(pool.largestFree(), pool.capacity());
    EXPECT_TRUE(pool.checkInvariant());
}

TEST_F(TrackedMemTest, AllocationWorksAfterReset) {
    auto* first = pool.allocate(256, 32);

    ASSERT_NE(first, nullptr);

    pool.reset();

    auto* second = pool.allocate(256, 32);

    ASSERT_NE(second, nullptr);

    EXPECT_EQ(pool.size(), 256);
    EXPECT_TRUE(pool.checkInvariant());

    pool.deallocate(second);
}

TEST_F(TrackedMemTest, InvariantRemainsValidDuringOperations) {
    auto* first = pool.allocate(64, 32);
    ASSERT_NE(first, nullptr);
    EXPECT_TRUE(pool.checkInvariant());

    auto* second = pool.allocate(128, 64);
    ASSERT_NE(second, nullptr);
    EXPECT_TRUE(pool.checkInvariant());

    auto* third = pool.allocate(256, 128);
    ASSERT_NE(third, nullptr);
    EXPECT_TRUE(pool.checkInvariant());

    pool.deallocate(second);
    EXPECT_TRUE(pool.checkInvariant());

    pool.deallocate(first);
    EXPECT_TRUE(pool.checkInvariant());

    pool.deallocate(third);
    EXPECT_TRUE(pool.checkInvariant());
}
/*
compile error:
====================[ Build | CortexMind | Debug-Visual Studio ]================
"C:\Program Files\JetBrains\CLion 2025.3.1\bin\cmake\win\x64\bin\cmake.exe" --build C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio --target CortexMind -j 14
[1/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Memory\mem.cpp for CXX dependencies
[2/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Memory\block.cpp for CXX dependencies
[3/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Gradient\link.cpp for CXX dependencies
[4/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Gradient\operations.cpp for CXX dependencies
[5/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\Dispatch\scalar.cpp for CXX dependencies
[6/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Gradient\pack.cpp for CXX dependencies
[7/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\reduce.cpp for CXX dependencies
[8/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp for CXX dependencies
[9/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\wise.cpp for CXX dependencies
[10/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\scalar.cpp for CXX dependencies
[11/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\compare.cpp for CXX dependencies
[12/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\matrix.cpp for CXX dependencies
[13/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\partial.cpp for CXX dependencies
[14/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\broadcast.cpp for CXX dependencies
[15/90] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Memory\arena.cpp for CXX dependencies
[16/90] Generating CXX dyndep file _deps\tlx-build\CMakeFiles\TLX.dir\CXX.dd
[17/81] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Storage\storage.cpp for CXX dependencies
[18/81] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Shape\operator.cpp for CXX dependencies
[19/81] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Shape\shape.cpp for CXX dependencies
[20/81] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Tools\Errors\fn.cpp for CXX dependencies
[21/81] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Net\layer.cpp for CXX dependencies
[22/81] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Memory\base.cpp for CXX dependencies
[23/81] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Tensor\attribute.cpp for CXX dependencies
[24/81] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Tools\cast.cpp for CXX dependencies
[25/81] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Tensor\item.cpp for CXX dependencies
[26/81] Scanning C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Tools\set.cpp for CXX dependencies
[27/81] Generating CXX dyndep file CMakeFiles\CortexMind.dir\CXX.dd
[28/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\AVX2\cast.cpp.obj
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp(43): warning C4100: 'size': ba�vurulmayan parametre
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp(43): warning C4100: 'src': ba�vurulmayan parametre
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp(43): warning C4100: 'dst': ba�vurulmayan parametre
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp(80): warning C4100: 'size': ba�vurulmayan parametre
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp(80): warning C4100: 'src': ba�vurulmayan parametre
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp(80): warning C4100: 'dst': ba�vurulmayan parametre
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp(117): warning C4100: 'size': ba�vurulmayan parametre
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp(117): warning C4100: 'src': ba�vurulmayan parametre
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp(117): warning C4100: 'dst': ba�vurulmayan parametre
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp(154): warning C4100: 'size': ba�vurulmayan parametre
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp(154): warning C4100: 'src': ba�vurulmayan parametre
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\AVX2\cast.cpp(154): warning C4100: 'dst': ba�vurulmayan parametre
[29/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\AVX2\compare.cpp.obj
C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include\tlx/math.hpp(24): warning C4244: 'return': 'int' - 'T' d�n���m�; veri kayb� olabilir
        with
        [
            T=float
        ]
C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include\tlx/math.hpp(24): note: �ablon �rne�i olu�turma ba�lam� (�nce en eski olan)
C:\software\Cpp\projects\CortexMind\source\CortexMind/framework/Engine/KernelOps/Gen/ops.hpp(182): note: derlenen �ablon i�levi 'T tlx::sign<float>(const T &)' �rne�i olu�turma ba�vurusuna bak�n
        with
        [
            T=float
        ]
[30/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\AVX2\broadcast.cpp.obj
C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include\tlx/math.hpp(24): warning C4244: 'return': 'int' - 'T' d�n���m�; veri kayb� olabilir
        with
        [
            T=float
        ]
C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include\tlx/math.hpp(24): note: �ablon �rne�i olu�turma ba�lam� (�nce en eski olan)
C:\software\Cpp\projects\CortexMind\source\CortexMind/framework/Engine/KernelOps/Gen/ops.hpp(182): note: derlenen �ablon i�levi 'T tlx::sign<float>(const T &)' �rne�i olu�turma ba�vurusuna bak�n
        with
        [
            T=float
        ]
[31/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\AVX2\matrix.cpp.obj
C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include\tlx/math.hpp(24): warning C4244: 'return': 'int' - 'T' d�n���m�; veri kayb� olabilir
        with
        [
            T=float
        ]
C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include\tlx/math.hpp(24): note: �ablon �rne�i olu�turma ba�lam� (�nce en eski olan)
C:\software\Cpp\projects\CortexMind\source\CortexMind/framework/Engine/KernelOps/Gen/ops.hpp(182): note: derlenen �ablon i�levi 'T tlx::sign<float>(const T &)' �rne�i olu�turma ba�vurusuna bak�n
        with
        [
            T=float
        ]
[32/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\AVX2\partial.cpp.obj
[33/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\AVX2\scalar.cpp.obj
C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include\tlx/math.hpp(24): warning C4244: 'return': 'int' - 'T' d�n���m�; veri kayb� olabilir
        with
        [
            T=float
        ]
C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include\tlx/math.hpp(24): note: �ablon �rne�i olu�turma ba�lam� (�nce en eski olan)
C:\software\Cpp\projects\CortexMind\source\CortexMind/framework/Engine/KernelOps/Gen/ops.hpp(182): note: derlenen �ablon i�levi 'T tlx::sign<float>(const T &)' �rne�i olu�turma ba�vurusuna bak�n
        with
        [
            T=float
        ]
[34/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\AVX2\reduce.cpp.obj
[35/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\AVX2\wise.cpp.obj
C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include\tlx/math.hpp(24): warning C4244: 'return': 'int' - 'T' d�n���m�; veri kayb� olabilir
        with
        [
            T=float
        ]
C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include\tlx/math.hpp(24): note: �ablon �rne�i olu�turma ba�lam� (�nce en eski olan)
C:\software\Cpp\projects\CortexMind\source\CortexMind/framework/Engine/KernelOps/Gen/ops.hpp(182): note: derlenen �ablon i�levi 'T tlx::sign<float>(const T &)' �rne�i olu�turma ba�vurusuna bak�n
        with
        [
            T=float
        ]
[36/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\Dispatch\scalar.cpp.obj
[37/63] Building CUDA object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\set.cu.obj
FAILED: CMakeFiles/CortexMind.dir/source/CortexMind/framework/Engine/CUDA/set.cu.obj
C:\PROGRA~1\NVIDIA~2\CUDA\v13.2\bin\nvcc.exe -forward-unknown-to-host-compiler -DCXM_CUDA_ARCH=native -DCXM_IS_CUDA_AVAILABLE=1 -DTLX_CUDA -D_DISABLE_STRING_ANNOTATION -D_DISABLE_VECTOR_ANNOTATION -IC:\software\Cpp\projects\CortexMind\include -IC:\software\Cpp\projects\CortexMind\source -IC:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\stb-src -IC:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\nlohmann_json-src\include -IC:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include -isystem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\include" -isystem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\include\cccl" -D_WINDOWS -Xcompiler=" /EHsc" -Xcompiler=" -Ob0 -Od" -std=c++20 -arch=native -Xcompiler=-MDd -Xcompiler=-RTC1 -Xcompiler=-Zi --extended-lambda --expt-relaxed-constexpr -Xcompiler=/Zc:preprocessor -g -G -src-in-ptx -diag-suppress=20012 -MD -MT CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\set.cu.obj -MF CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\set.cu.obj.d -x cu -c C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\CUDA\set.cu -o CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\set.cu.obj -Xcompiler=-FdCMakeFiles\CortexMind.dir\CortexMind.pdb,-FS
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\CUDA\set.cu(43): error: An exception specification is not allowed for a __global__ function or function template
      __declspec(__global__) void set_kernel(T* __restrict dst, const float value, const std::size_t N) noexcept {
                 ^

1 error detected in the compilation of "C:/software/Cpp/projects/CortexMind/source/CortexMind/framework/Engine/CUDA/set.cu".
set.cu
[38/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Gradient\link.cpp.obj
[39/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Gradient\operations.cpp.obj
[40/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Gradient\pack.cpp.obj
[41/63] Building CXX object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Memory\block.cpp.obj
[42/63] Building CUDA object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\cast.cu.obj
FAILED: CMakeFiles/CortexMind.dir/source/CortexMind/framework/Engine/CUDA/cast.cu.obj
C:\PROGRA~1\NVIDIA~2\CUDA\v13.2\bin\nvcc.exe -forward-unknown-to-host-compiler -DCXM_CUDA_ARCH=native -DCXM_IS_CUDA_AVAILABLE=1 -DTLX_CUDA -D_DISABLE_STRING_ANNOTATION -D_DISABLE_VECTOR_ANNOTATION -IC:\software\Cpp\projects\CortexMind\include -IC:\software\Cpp\projects\CortexMind\source -IC:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\stb-src -IC:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\nlohmann_json-src\include -IC:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include -isystem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\include" -isystem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\include\cccl" -D_WINDOWS -Xcompiler=" /EHsc" -Xcompiler=" -Ob0 -Od" -std=c++20 -arch=native -Xcompiler=-MDd -Xcompiler=-RTC1 -Xcompiler=-Zi --extended-lambda --expt-relaxed-constexpr -Xcompiler=/Zc:preprocessor -g -G -src-in-ptx -diag-suppress=20012 -MD -MT CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\cast.cu.obj -MF CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\cast.cu.obj.d -x cu -c C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\CUDA\cast.cu -o CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\cast.cu.obj -Xcompiler=-FdCMakeFiles\CortexMind.dir\CortexMind.pdb,-FS
C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\CUDA\cast.cu(74): warning #536-D: exception specification is incompatible with that of previous function "cortex::_fw::nv::cast::operator()(int32_t *, const float *, size_t) const" (declared at line 28 of C:\software\Cpp\projects\CortexMind\source\CortexMind/framework/Engine/CUDA/cast.cuh)
  void cast::operator()(std::int32_t *dst, const float *src, const std::size_t size) const noexcept {
                                                                                           ^

Remark: The warnings can be suppressed with "-diag-suppress <warning-number>"

C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\CUDA\cast.cu(78): warning #536-D: exception specification is incompatible with that of previous function "cortex::_fw::nv::cast::operator()(int32_t *, const tlx::bfloat16 *, size_t) const" (declared at line 29 of C:\software\Cpp\projects\CortexMind\source\CortexMind/framework/Engine/CUDA/cast.cuh)
  void cast::operator()(std::int32_t *dst, const tlx::bfloat16 *src, const std::size_t size) const noexcept {
                                                                                                   ^

C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\CUDA\cast.cu(82): warning #536-D: exception specification is incompatible with that of previous function "cortex::_fw::nv::cast::operator()(int32_t *, const tlx::half *, size_t) const" (declared at line 30 of C:\software\Cpp\projects\CortexMind\source\CortexMind/framework/Engine/CUDA/cast.cuh)
  void cast::operator()(std::int32_t *dst, const tlx::half *src, const std::size_t size) const noexcept {
                                                                                               ^

C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\CUDA\cast.cu(74): warning #536-D: exception specification is incompatible with that of previous function "cortex::_fw::nv::cast::operator()(int32_t *, const float *, size_t) const" (declared at line 28 of C:\software\Cpp\projects\CortexMind\source\CortexMind/framework/Engine/CUDA/cast.cuh)
  void cast::operator()(std::int32_t *dst, const float *src, const std::size_t size) const noexcept {
                                                                                           ^

Remark: The warnings can be suppressed with "-diag-suppress <warning-number>"

C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\CUDA\cast.cu(78): warning #536-D: exception specification is incompatible with that of previous function "cortex::_fw::nv::cast::operator()(int32_t *, const tlx::bfloat16 *, size_t) const" (declared at line 29 of C:\software\Cpp\projects\CortexMind\source\CortexMind/framework/Engine/CUDA/cast.cuh)
  void cast::operator()(std::int32_t *dst, const tlx::bfloat16 *src, const std::size_t size) const noexcept {
                                                                                                   ^

C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\CUDA\cast.cu(82): warning #536-D: exception specification is incompatible with that of previous function "cortex::_fw::nv::cast::operator()(int32_t *, const tlx::half *, size_t) const" (declared at line 30 of C:\software\Cpp\projects\CortexMind\source\CortexMind/framework/Engine/CUDA/cast.cuh)
  void cast::operator()(std::int32_t *dst, const tlx::half *src, const std::size_t size) const noexcept {
                                                                                               ^

C:\software\Cpp\projects\CortexMind\source\CortexMind/framework/Engine/Kernels/cast.cuh(18): error: no suitable user-defined conversion from "tlx::half" to "__nv_bfloat16" exists
          return static_cast<To>(value);
                                 ^
          detected during:
            instantiation of "To cortex::_fw::kernels::convert<To,From>(From) [with To=__nv_bfloat16, From=tlx::half]" at line 106
            instantiation of "void cortex::_fw::kernels::cast(Dst *, const Src *, size_t) [with Dst=__nv_bfloat16, Src=tlx::half]" at line 22 of C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\CUDA\cast.cu
            instantiation of "void <unnamed>::launch(Dst *, const Src *, size_t) [with Dst=__nv_bfloat16, Src=tlx::half]" at line 47 of C:\software\Cpp\projects\CortexMind\source\CortexMind\framework\Engine\CUDA\cast.cu

1 error detected in the compilation of "C:/software/Cpp/projects/CortexMind/source/CortexMind/framework/Engine/CUDA/cast.cu".
cast.cu
[43/63] Building CUDA object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\temp.cu.obj
temp.cu
tmpxft_0000597c_00000000-8_temp.cudafe1.cpp
[44/63] Building CUDA object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Memory\forge.cu.obj
forge.cu
tmpxft_000062fc_00000000-8_forge.cudafe1.cpp
[45/63] Building CUDA object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\compare.cu.obj
compare.cu
tmpxft_00003d84_00000000-8_compare.cudafe1.cpp
[46/63] Building CUDA object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\scalar.cu.obj
scalar.cu
tmpxft_00005eec_00000000-8_scalar.cudafe1.cpp
[47/63] Building CUDA object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\broadcast.cu.obj
C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include\tlx/_detail/error.hpp(15): warning #20011-D: calling a __host__ function("exit") from a __host__ __device__ function("tlx::exitIf") is not allowed

Remark: The warnings can be suppressed with "-diag-suppress <warning-number>"

broadcast.cu
tmpxft_00002c64_00000000-8_broadcast.cudafe1.cpp
[48/63] Building CUDA object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\matrix.cu.obj
C:\software\Cpp\projects\CortexMind\cmake-build-debug-visual-studio\_deps\tlx-src\include\tlx/_detail/error.hpp(15): warning #20011-D: calling a __host__ function("exit") from a __host__ __device__ function("tlx::exitIf") is not allowed

Remark: The warnings can be suppressed with "-diag-suppress <warning-number>"

matrix.cu
tmpxft_00004ec8_00000000-8_matrix.cudafe1.cpp
[49/63] Building CUDA object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\element_wise.cu.obj
element_wise.cu
tmpxft_000051e8_00000000-8_element_wise.cudafe1.cpp
[50/63] Building CUDA object CMakeFiles\CortexMind.dir\source\CortexMind\framework\Engine\CUDA\reduce.cu.obj
reduce.cu
tmpxft_00000268_00000000-8_reduce.cudafe1.cpp
ninja: build stopped: subcommand failed.
*/