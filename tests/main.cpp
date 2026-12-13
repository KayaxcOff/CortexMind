//
// Created by muham on 12.12.2026.
//

#include <CortexMind/framework/Memory/mem.hpp>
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

using cortex::_fw::TrackedMem;

namespace {
    constexpr std::size_t kG = TrackedMem::kGranule;
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

    std::size_t round_up(const std::size_t x) { return ((x == 0 ? 1 : x) + kG - 1) & ~(kG - 1); }

    void fill(std::byte* p, const std::size_t n, const unsigned char v) { std::memset(p, v, n); }

    bool check(const std::byte* p, const std::size_t n, const unsigned char v) {
        for (std::size_t i = 0; i < n; ++i) {
            if (static_cast<unsigned char>(p[i]) != v) return false;
        }
        return true;
    }

    bool aligned(const void* p, const std::size_t a) {
        return reinterpret_cast<std::uintptr_t>(p) % a == 0;
    }
} //unnamed namespace

TEST(TrackedMemTest, CapacityIsRoundedUpToGranule) {
    EXPECT_EQ(TrackedMem(1).capacity(), kG);
    EXPECT_EQ(TrackedMem(kG).capacity(), kG);
    EXPECT_EQ(TrackedMem(kG + 1).capacity(), 2 * kG);
    EXPECT_EQ(TrackedMem(1000).capacity(), 1024u);
}

TEST(TrackedMemTest, StartsEmptyAndConsistent) {
    const TrackedMem m(4096);
    EXPECT_EQ(m.size(), 0u);
    EXPECT_EQ(m.largest_free(), m.capacity());
    EXPECT_TRUE(m.check_invariants());
}

TEST(TrackedMemTest, DefaultAllocationIsAlignedAndOwned) {
    TrackedMem m(4096);
    auto* p = m.allocate(100);
    ASSERT_NE(p, nullptr);
    EXPECT_TRUE(aligned(p, kG));
    EXPECT_TRUE(m.owns(p));
    EXPECT_TRUE(m.owns(p + 99));
    EXPECT_FALSE(m.owns(p + 4096));
    m.deallocate(p);
}

TEST(TrackedMemTest, SizeIsRoundedToGranule) {
    TrackedMem m(4096);
    const auto* a = m.allocate(1);
    EXPECT_EQ(m.size(), kG);
    const auto* b = m.allocate(kG);
    EXPECT_EQ(m.size(), 2 * kG);
    const auto* c = m.allocate(kG + 1);
    EXPECT_EQ(m.size(), 4 * kG);
    EXPECT_TRUE(m.check_invariants());
    m.deallocate(a); m.deallocate(b); m.deallocate(c);
    EXPECT_EQ(m.size(), 0u);
}

TEST(TrackedMemTest, ZeroCountAllocatesOneGranuleAndKeepsRestOfPool) {
    TrackedMem m(1024);
    auto* z = m.allocate(0);
    ASSERT_NE(z, nullptr);
    EXPECT_EQ(m.size(), kG);
    EXPECT_EQ(m.largest_free(), 1024 - kG);
    EXPECT_TRUE(m.check_invariants());
    m.deallocate(z);
    EXPECT_EQ(m.largest_free(), 1024u);
}

TEST(TrackedMemTest, InvalidAlignmentReturnsNull) {
    TrackedMem m(4096);
    EXPECT_EQ(m.allocate(10, 0), nullptr);
    EXPECT_EQ(m.allocate(10, 3), nullptr);
    EXPECT_EQ(m.allocate(10, 48), nullptr);
    EXPECT_EQ(m.allocate(10, static_cast<std::size_t>(1) << 62), nullptr);
    EXPECT_EQ(m.size(), 0u);
    EXPECT_TRUE(m.check_invariants());
}

TEST(TrackedMemTest, OverflowingCountsReturnNull) {
    TrackedMem m(4096);
    EXPECT_EQ(m.allocate(kMax), nullptr);
    EXPECT_EQ(m.allocate(kMax - 100), nullptr);
    EXPECT_EQ(m.allocate(kMax - (kG - 1) + 1), nullptr);
    EXPECT_EQ(m.size(), 0u);
    EXPECT_TRUE(m.check_invariants());
}

TEST(TrackedMemTest, ExactCapacityThenFull) {
    TrackedMem m(1024);
    EXPECT_EQ(m.allocate(1025), nullptr);
    auto* all = m.allocate(1024);
    ASSERT_NE(all, nullptr);
    EXPECT_EQ(m.largest_free(), 0u);
    EXPECT_EQ(m.allocate(1), nullptr);
    m.deallocate(all);
    EXPECT_NE(m.allocate(1), nullptr);
}

class AlignmentTest : public ::testing::TestWithParam<std::size_t> {};

TEST_P(AlignmentTest, ReturnsAlignedAddressAndPaddingIsReclaimed) {
    const std::size_t al = GetParam();
    TrackedMem m(1 << 18);
    const auto* spacer = m.allocate(kG);
    auto* p = m.allocate(100, al);
    ASSERT_NE(p, nullptr);
    EXPECT_TRUE(aligned(p, al));
    EXPECT_TRUE(m.check_invariants());
    m.deallocate(spacer);
    m.deallocate(p);
    EXPECT_EQ(m.largest_free(), m.capacity());
    EXPECT_TRUE(m.check_invariants());
}

INSTANTIATE_TEST_SUITE_P(Powers, AlignmentTest,
                         ::testing::Values(1, 8, 32, 64, 128, 256, 1024, 4096));

TEST(TrackedMemTest, BlocksDoNotOverlap) {
    TrackedMem m(1 << 16);
    std::vector<std::pair<std::byte*, std::size_t>> v;
    for (std::size_t s : {1, 31, 32, 33, 100, 500, 1000, 64, 7, 2048}) {
        auto* p = m.allocate(s);
        ASSERT_NE(p, nullptr);
        fill(p, s, static_cast<unsigned char>(v.size() + 1));
        v.emplace_back(p, s);
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        EXPECT_TRUE(check(v[i].first, v[i].second, static_cast<unsigned char>(i + 1))) << "block " << i;
    }
    for (const auto &p: v | std::views::keys) m.deallocate(p);
}

TEST(TrackedMemTest, FreeRestoresSizeAndReusesAddress) {
    TrackedMem m(4096);
    auto* a = m.allocate(200);
    m.deallocate(a);
    EXPECT_EQ(m.size(), 0u);
    EXPECT_EQ(m.largest_free(), 4096u);
    EXPECT_EQ(m.allocate(200), a);
}

TEST(TrackedMemTest, NullDeallocateIsNoOp) {
    TrackedMem m(4096);
    m.deallocate(nullptr);
    EXPECT_EQ(m.size(), 0u);
    EXPECT_TRUE(m.check_invariants());
}

TEST(TrackedMemTest, CoalescesWithNextPrevAndBoth) {
    TrackedMem m(1024);
    const auto* a = m.allocate(256);
    const auto* b = m.allocate(256);
    const auto* c = m.allocate(256);
    auto* d = m.allocate(256);
    ASSERT_NE(d, nullptr);
    EXPECT_EQ(m.largest_free(), 0u);

    m.deallocate(b);
    EXPECT_EQ(m.largest_free(), 256u);
    m.deallocate(c);
    EXPECT_EQ(m.largest_free(), 512u);
    m.deallocate(a);
    EXPECT_EQ(m.largest_free(), 768u);
    m.deallocate(d);
    EXPECT_EQ(m.largest_free(), 1024u);
    EXPECT_TRUE(m.check_invariants());
}

TEST(TrackedMemTest, AnyFreeOrderFullyCoalesces) {
    constexpr int N = 5;
    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    do {
        TrackedMem m(N * 256);
        std::byte* p[N];
        for (auto& x : p) { x = m.allocate(256); ASSERT_NE(x, nullptr); }
        for (const int i : order) {
            m.deallocate(p[i]);
            ASSERT_TRUE(m.check_invariants());
        }
        ASSERT_EQ(m.size(), 0u);
        ASSERT_EQ(m.largest_free(), m.capacity());
    } while (std::ranges::next_permutation(order).found);
}

TEST(TrackedMemTest, BestFitPrefersSmallestSufficientHole) {
    TrackedMem m(4096);
    auto* x1 = m.allocate(512);
    const auto* g1 = m.allocate(64);
    auto* x2 = m.allocate(128);
    const auto* g2 = m.allocate(64);
    m.deallocate(x1);
    m.deallocate(x2);
    EXPECT_EQ(m.allocate(100), x2);
    EXPECT_EQ(m.allocate(300), x1);
    EXPECT_TRUE(m.check_invariants());
    m.deallocate(g1); m.deallocate(g2);
}

TEST(TrackedMemTest, BestFitTieGoesToLowestOffset) {
    TrackedMem m(4096);
    auto* h1 = m.allocate(128);
    const auto* s1 = m.allocate(32);
    const auto* h2 = m.allocate(128);
    const auto* s2 = m.allocate(32);
    m.deallocate(h2);
    m.deallocate(h1);
    EXPECT_EQ(m.allocate(128), h1);
    m.deallocate(s1); m.deallocate(s2);
}

TEST(TrackedMemTest, FragmentationRejectsLargeButAcceptsSmall) {
    TrackedMem m(32 * kG);
    std::vector<std::byte*> v;
    for (int i = 0; i < 32; ++i) v.push_back(m.allocate(kG));
    for (int i = 0; i < 32; i += 2) m.deallocate(v[i]);
    EXPECT_EQ(m.capacity() - m.size(), 16 * kG);
    EXPECT_EQ(m.largest_free(), kG);
    EXPECT_EQ(m.allocate(2 * kG), nullptr);
    EXPECT_NE(m.allocate(kG), nullptr);
    EXPECT_TRUE(m.check_invariants());
}

TEST(TrackedMemTest, ResetRestoresInitialState) {
    TrackedMem m(4096);
    auto* first = m.allocate(100);
    (void)m.allocate(500);
    m.reset();
    EXPECT_EQ(m.size(), 0u);
    EXPECT_EQ(m.largest_free(), m.capacity());
    EXPECT_TRUE(m.check_invariants());
    EXPECT_EQ(m.allocate(100), first);
}

TEST(TrackedMemDeathTest, DoubleDeallocateAborts) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    TrackedMem m(4096);
    const auto* p = m.allocate(100);
    m.deallocate(p);
    EXPECT_DEATH(m.deallocate(p), "Double deallocate");
}

TEST(TrackedMemDeathTest, InteriorPointerAborts) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    TrackedMem m(4096);
    const auto* p = m.allocate(256);
    EXPECT_DEATH(m.deallocate(p + kG), "Invalid pointer");
}

TEST(TrackedMemDeathTest, ForeignPointerAborts) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    TrackedMem m(4096);
    constexpr std::byte local{};
    EXPECT_DEATH(m.deallocate(&local), "Out of capacity");
}

TEST(TrackedMemDeathTest, InvalidCapacityAborts) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_DEATH({ TrackedMem m(0); }, "Invalid capacity");
    EXPECT_DEATH({ TrackedMem m(kMax); }, "Invalid capacity");
}

class StressTest : public ::testing::TestWithParam<std::uint32_t> {};

TEST_P(StressTest, RandomOpsMatchReferenceModel) {
    struct Live { std::byte* p; std::size_t req, rounded; unsigned char pat; };

    constexpr std::size_t cap = static_cast<std::size_t>(1) << 19;
    TrackedMem m(cap);
    std::mt19937_64 rng(GetParam());
    std::vector<Live> live;
    std::map<std::uintptr_t, std::size_t> iv;
    std::size_t expect = 0;

    for (int i = 0; i < 40000; ++i) {
        if (live.empty() || rng() % 100 < 55) {
            const std::size_t aligns[] = {1, 8, 32, 64, 128, 256, 4096};
            const std::size_t sz = rng() % 10 == 0 ? rng() % (cap / 8) : rng() % 3000;
            const std::size_t al = aligns[rng() % 7];
            auto* p = m.allocate(sz, al);
            const std::size_t r = round_up(sz);
            if (!p) {
                if (al <= kG) { ASSERT_GT(r, m.largest_free()) << "gereksiz OOM"; }
                continue;
            }
            const auto a = reinterpret_cast<std::uintptr_t>(p);
            ASSERT_TRUE(aligned(p, std::max(al, kG)));
            ASSERT_TRUE(m.owns(p));
            const auto nx = iv.lower_bound(a);
            if (nx != iv.end()) { ASSERT_LE(a + r, nx->first) << "cakisma (sonraki)"; }
            if (nx != iv.begin()) { const auto pv = std::prev(nx); ASSERT_LE(pv->first + pv->second, a) << "cakisma (onceki)"; }
            iv[a] = r;
            const auto pat = static_cast<unsigned char>(rng());
            fill(p, sz == 0 ? 1 : sz, pat);
            live.push_back({p, sz == 0 ? 1 : sz, r, pat});
            expect += r;
        } else {
            const std::size_t k = rng() % live.size();
            const auto [p, req, rounded, pat] = live[k];
            live[k] = live.back();
            live.pop_back();
            ASSERT_TRUE(check(p, req, pat)) << "icerik bozuldu";
            m.deallocate(p);
            iv.erase(reinterpret_cast<std::uintptr_t>(p));
            expect -= rounded;
        }
        ASSERT_EQ(m.size(), expect);
        if (i % 11 == 0) { ASSERT_TRUE(m.check_invariants()); }
    }
    for (auto& l : live) m.deallocate(l.p);
    EXPECT_TRUE(m.check_invariants());
    EXPECT_EQ(m.size(), 0u);
    EXPECT_EQ(m.largest_free(), m.capacity());
}

INSTANTIATE_TEST_SUITE_P(Seeds, StressTest, ::testing::Values(1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u));

TEST(TrackedMemConcurrencyTest, ParallelAllocFreeKeepsStateConsistent) {
    TrackedMem m(static_cast<std::size_t>(1) << 24);
    std::atomic<bool> bad{false};
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; ++t) {
        ts.emplace_back([&, t] {
            std::mt19937 rng(t + 1);
            std::vector<std::pair<std::byte*, std::size_t>> mine;
            for (int i = 0; i < 20000; ++i) {
                if (mine.empty() || rng() % 2) {
                    const std::size_t s = 1 + rng() % 4000;
                    if (auto* p = m.allocate(s)) { fill(p, s, static_cast<unsigned char>(t + 1)); mine.emplace_back(p, s); }
                } else {
                    auto [p, s] = mine.back();
                    mine.pop_back();
                    if (!check(p, s, static_cast<unsigned char>(t + 1))) bad = true;
                    m.deallocate(p);
                }
            }
            for (const auto &p: mine | std::views::keys) m.deallocate(p);
        });
    }
    for (auto& t : ts) t.join();
    EXPECT_FALSE(bad.load());
    EXPECT_EQ(m.size(), 0u);
    EXPECT_EQ(m.largest_free(), m.capacity());
    EXPECT_TRUE(m.check_invariants());
}