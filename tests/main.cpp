//
// Created by muham on 12.12.2026.
//

#include <CortexMind/framework/Memory/forge.cuh>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <ranges>
#include <thread>
#include <vector>

using cortex::_fw::ForgeChunk;

namespace {
    constexpr std::size_t kG = ForgeChunk::kGranule;

    std::size_t round_up(const std::size_t x) { return ((x == 0 ? 1 : x) + kG - 1) & ~(kG - 1); }

    bool aligned(const void* p, const std::size_t a) { return reinterpret_cast<std::uintptr_t>(p) % a == 0; }

    bool dev_fill(std::byte* p, const std::size_t n, const unsigned char v) {
        return cudaMemset(p, v, n) == cudaSuccess;
    }

    bool dev_check(const std::byte* p, const std::size_t n, const unsigned char v) {
        std::vector<unsigned char> h(n);
        if (cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        return std::ranges::all_of(h, [v](const unsigned char c) { return c == v; });
    }
} //unnamed namespace

TEST(ForgeChunkTest, CapacityIsRoundedAndStartsEmpty) {
    const ForgeChunk f(1000);
    EXPECT_EQ(f.capacity(), 1024u);
    EXPECT_EQ(f.size(), 0u);
    EXPECT_EQ(f.largest_free(), f.capacity());
    EXPECT_TRUE(f.check_invariants());
}

TEST(ForgeChunkTest, DefaultAllocationIsAlignedAndOwned) {
    ForgeChunk f(4096);
    auto* p = f.allocate(100);
    ASSERT_NE(p, nullptr);
    EXPECT_TRUE(aligned(p, kG));
    EXPECT_TRUE(f.owns(p));
    EXPECT_TRUE(f.owns(p + 99));
    EXPECT_EQ(f.size(), round_up(100));
    f.deallocate(p);
    EXPECT_EQ(f.size(), 0u);
}

class ForgeAlignmentTest : public ::testing::TestWithParam<std::size_t> {};

TEST_P(ForgeAlignmentTest, AlignedAndPaddingReclaimed) {
    const std::size_t al = GetParam();
    ForgeChunk f(1 << 18);
    const auto* spacer = f.allocate(kG);
    auto* p = f.allocate(100, al);
    ASSERT_NE(p, nullptr);
    EXPECT_TRUE(aligned(p, al));
    f.deallocate(spacer);
    f.deallocate(p);
    EXPECT_EQ(f.largest_free(), f.capacity());
    EXPECT_TRUE(f.check_invariants());
}

INSTANTIATE_TEST_SUITE_P(Powers, ForgeAlignmentTest, ::testing::Values(1, 32, 128, 256, 512, 4096));

TEST(ForgeChunkTest, NeighbouringBlocksKeepTheirContent) {
    ForgeChunk f(1 << 16);
    std::vector<std::pair<std::byte*, std::size_t>> v;
    for (std::size_t s : {1, 31, 32, 33, 100, 500, 1000, 64, 7, 2048}) {
        auto* p = f.allocate(s);
        ASSERT_NE(p, nullptr);
        ASSERT_TRUE(dev_fill(p, s, static_cast<unsigned char>(v.size() + 1)));
        v.emplace_back(p, s);
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        EXPECT_TRUE(dev_check(v[i].first, v[i].second, static_cast<unsigned char>(i + 1))) << "block " << i;
    }
    for (const auto &p: v | std::views::keys) f.deallocate(p);
    EXPECT_EQ(f.largest_free(), f.capacity());
}

TEST(ForgeChunkTest, ReusedBlockIsWritable) {
    ForgeChunk f(4096);
    auto* a = f.allocate(256);
    ASSERT_TRUE(dev_fill(a, 256, 0xAA));
    f.deallocate(a);
    auto* b = f.allocate(256);
    EXPECT_EQ(a, b);
    ASSERT_TRUE(dev_fill(b, 256, 0x55));
    EXPECT_TRUE(dev_check(b, 256, 0x55));
}

TEST(ForgeChunkTest, AnyFreeOrderFullyCoalesces) {
    constexpr int N = 5;
    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    do {
        ForgeChunk f(N * 256);
        std::byte* p[N];
        for (auto& x : p) { x = f.allocate(256); ASSERT_NE(x, nullptr); }
        for (const int i : order) { f.deallocate(p[i]); ASSERT_TRUE(f.check_invariants()); }
        ASSERT_EQ(f.largest_free(), f.capacity());
    } while (std::ranges::next_permutation(order).found);
}

TEST(ForgeChunkTest, BestFitAndFragmentation) {
    ForgeChunk f(4096);
    auto* x1 = f.allocate(512);
    auto* g1 = f.allocate(64);
    auto* x2 = f.allocate(128);
    auto* g2 = f.allocate(64);
    f.deallocate(x1);
    f.deallocate(x2);
    EXPECT_EQ(f.allocate(100), x2);
    EXPECT_EQ(f.allocate(300), x1);
    f.deallocate(g1); f.deallocate(g2);

    ForgeChunk h(32 * kG);
    std::vector<std::byte*> v;
    for (int i = 0; i < 32; ++i) v.push_back(h.allocate(kG));
    for (int i = 0; i < 32; i += 2) h.deallocate(v[i]);
    EXPECT_EQ(h.capacity() - h.size(), 16 * kG);
    EXPECT_EQ(h.allocate(2 * kG), nullptr);
    EXPECT_NE(h.allocate(kG), nullptr);
}

TEST(ForgeChunkTest, OutOfMemoryReturnsNullAndKeepsState) {
    ForgeChunk f(1024);
    EXPECT_EQ(f.allocate(1025), nullptr);
    EXPECT_EQ(f.allocate(std::numeric_limits<std::size_t>::max()), nullptr);
    EXPECT_EQ(f.allocate(10, 3), nullptr);
    EXPECT_EQ(f.size(), 0u);
    EXPECT_TRUE(f.check_invariants());
    auto* all = f.allocate(1024);
    ASSERT_NE(all, nullptr);
    EXPECT_EQ(f.allocate(1), nullptr);
    f.deallocate(all);
}

TEST(ForgeChunkTest, ResetRestoresInitialState) {
    ForgeChunk f(4096);
    auto* first = f.allocate(100);
    (void)f.allocate(500);
    f.reset();
    EXPECT_EQ(f.size(), 0u);
    EXPECT_EQ(f.largest_free(), f.capacity());
    EXPECT_EQ(f.allocate(100), first);
}

TEST(ForgeChunkTest, NullDeallocateIsNoOp) {
    ForgeChunk f(4096);
    f.deallocate(nullptr);
    EXPECT_EQ(f.size(), 0u);
}

TEST(ForgeChunkDeathTest, MisuseAborts) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    ForgeChunk f(4096);
    const auto* p = f.allocate(256);
    EXPECT_DEATH(f.deallocate(p + kG), "Invalid pointer");
    f.deallocate(p);
    EXPECT_DEATH(f.deallocate(p), "Double deallocate");
    constexpr std::byte local{};
    EXPECT_DEATH(f.deallocate(&local), "Out of capacity");
}


TEST(ForgeChunkDeathTest, InvalidCapacityAndDeviceOomAbort) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_DEATH({ ForgeChunk f(0); }, "Invalid capacity");
    EXPECT_DEATH({ ForgeChunk f(std::numeric_limits<std::size_t>::max()); }, "Invalid capacity");
    EXPECT_DEATH({ ForgeChunk f(static_cast<std::size_t>(1) << 50); }, "out of memory");
}

class ForgeStressTest : public ::testing::TestWithParam<std::uint32_t> {};

TEST_P(ForgeStressTest, RandomOpsMatchReferenceModel) {
    struct Live { std::byte* p; std::size_t req, rounded; unsigned char pat; };
    constexpr std::size_t cap = static_cast<std::size_t>(1) << 18;
    ForgeChunk f(cap);
    std::mt19937_64 rng(GetParam());
    std::vector<Live> live;
    std::map<std::uintptr_t, std::size_t> iv;
    std::size_t expect = 0;

    for (int i = 0; i < 8000; ++i) {
        if (live.empty() || rng() % 100 < 55) {
            const std::size_t aligns[] = {1, 32, 64, 256, 4096};
            const std::size_t sz = rng() % 10 == 0 ? rng() % (cap / 8) : rng() % 3000;
            const std::size_t al = aligns[rng() % 5];
            auto* p = f.allocate(sz, al);
            const std::size_t r = round_up(sz);

            if (!p) {
                if (al <= kG) { ASSERT_GT(r, f.largest_free()) << "gereksiz OOM"; }
                continue;
            }

            const auto a = reinterpret_cast<std::uintptr_t>(p);
            ASSERT_TRUE(aligned(p, std::max(al, kG)));
            const auto nx = iv.lower_bound(a);

            if (nx != iv.end()) { ASSERT_LE(a + r, nx->first) << "cakisma (sonraki)"; }
            if (nx != iv.begin()) { const auto pv = std::prev(nx); ASSERT_LE(pv->first + pv->second, a) << "cakisma (onceki)"; }

            iv[a] = r;
            const auto pat = static_cast<unsigned char>(rng());
            const std::size_t req = sz == 0 ? 1 : sz;
            ASSERT_TRUE(dev_fill(p, req, pat));
            live.push_back({p, req, r, pat});
            expect += r;
        } else {
            const std::size_t k = rng() % live.size();
            const auto [p, req, rounded, pat] = live[k];
            live[k] = live.back();
            live.pop_back();

            ASSERT_TRUE(dev_check(p, req, pat)) << "icerik bozuldu";
            f.deallocate(p);
            iv.erase(reinterpret_cast<std::uintptr_t>(p));
            expect -= rounded;
        }

        ASSERT_EQ(f.size(), expect);
        if (i % 13 == 0) { ASSERT_TRUE(f.check_invariants()); }
    }

    for (auto& l : live) f.deallocate(l.p);
    EXPECT_TRUE(f.check_invariants());
    EXPECT_EQ(f.size(), 0u);
    EXPECT_EQ(f.largest_free(), f.capacity());
}

INSTANTIATE_TEST_SUITE_P(
    Seeds,
    ForgeStressTest,
    ::testing::Values(1u, 2u, 3u, 4u)
);

TEST(ForgeChunkConcurrencyTest, ParallelAllocFreeKeepsStateConsistent) {
    ForgeChunk f(static_cast<std::size_t>(1) << 24);
    std::atomic<bool> bad{false};
    std::vector<std::thread> ts;

    for (int t = 0; t < 6; ++t) {
        ts.emplace_back([&, t] {
            std::mt19937 rng(t + 1);
            std::vector<std::pair<std::byte*, std::size_t>> mine;

            for (int i = 0; i < 3000; ++i) {
                if (mine.empty() || rng() % 2) {
                    const std::size_t s = 1 + rng() % 4000;

                    if (auto* p = f.allocate(s)) {
                        if (!dev_fill(p, s, static_cast<unsigned char>(t + 1))) bad = true;
                        mine.emplace_back(p, s);
                    }
                } else {
                    auto [p, s] = mine.back();
                    mine.pop_back();

                    if (!dev_check(p, s, static_cast<unsigned char>(t + 1))) bad = true;
                    f.deallocate(p);
                }
            }

            for (const auto& p : mine | std::views::keys) f.deallocate(p);
        });
    }

    for (auto& t : ts) t.join();

    EXPECT_FALSE(bad.load());
    EXPECT_EQ(f.size(), 0u);
    EXPECT_EQ(f.largest_free(), f.capacity());
    EXPECT_TRUE(f.check_invariants());
}