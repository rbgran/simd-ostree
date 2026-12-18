// Differential test: simd_ostree::ordered_set<T> vs std::set<T> (+ pbds-style order statistics)
#include "simd_ostree_cpp.hpp"
#include <set>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>

static uint64_t g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

struct Rng { uint64_t s; uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1DULL; } };

template <class T>
static uint64_t run(uint64_t seed, uint64_t ops, uint64_t domain) {
    Rng rng{seed};
    simd_ostree::ordered_set<T> a;
    std::set<T> b;
    auto gen = [&]() -> T {
        uint64_t r = rng.next();
        switch (r % 16) {
            case 0: return T(0);
            case 1: return static_cast<T>(~T(0));
            case 2: case 3: return static_cast<T>((r >> 8) % 64);
            case 4: case 5: case 6: return static_cast<T>((r >> 8) % domain);
            default: return static_cast<T>(r >> 8);
        }
    };
    auto snapshot_equal = [&]() {
        CHECK(a.size() == b.size());
        std::vector<T> va = a.to_vector(), vb(b.begin(), b.end());
        CHECK(va == vb);
        std::vector<T> vi; for (T v : a) vi.push_back(v);
        CHECK(vi == vb);
    };
    for (uint64_t i = 0; i < ops; ++i) {
        T v = gen();
        uint64_t op = rng.next() % 12;
        if (op <= 3) {
            auto ra = a.insert(v);
            auto rb = b.insert(v);
            CHECK(ra.second == rb.second);
            CHECK(static_cast<size_t>(ra.first - a.begin()) == static_cast<size_t>(std::distance(b.begin(), rb.first)));
        } else if (op <= 6) {
            CHECK(a.erase(v) == b.erase(v));
        } else if (op == 7) {
            CHECK(a.contains(v) == (b.count(v) != 0));
            CHECK(a.count(v) == b.count(v));
            CHECK((a.find(v) == a.end()) == (b.find(v) == b.end()));
        } else if (op == 8) {
            CHECK(a.order_of_key(v) == static_cast<size_t>(std::distance(b.begin(), b.lower_bound(v))));
            auto la = a.lower_bound(v), lb = b.lower_bound(v);
            CHECK((la == a.end()) == (lb == b.end()));
            if (lb != b.end()) CHECK(*la == *lb);
            auto ua = a.upper_bound(v), ub = b.upper_bound(v);
            CHECK((ua == a.end()) == (ub == b.end()));
            if (ub != b.end()) CHECK(*ua == *ub);
            auto lv = a.lower_bound_val(v);
            CHECK(lv.has_value() == (lb != b.end()));
            if (lb != b.end()) CHECK(*lv == *lb);
        } else if (op == 9) {
            size_t k = static_cast<size_t>(rng.next() % (b.size() + 2));
            auto fa = a.find_by_order(k);
            CHECK(fa.has_value() == (k < b.size()));
            if (k < b.size()) { auto it = b.begin(); std::advance(it, k); CHECK(*fa == *it); }
        } else if (op == 10) {
            CHECK(a.min().has_value() == !b.empty());
            CHECK(a.max().has_value() == !b.empty());
            if (!b.empty()) { CHECK(*a.min() == *b.begin()); CHECK(*a.max() == *b.rbegin()); }
            if (!b.empty() && (rng.next() & 1)) {
                size_t k = static_cast<size_t>(rng.next() % b.size());
                auto it = a.begin() + static_cast<std::ptrdiff_t>(k);
                a.erase(it);
                auto jt = b.begin(); std::advance(jt, k); b.erase(jt);
            }
        } else {
            if (rng.next() % 40 == 0) { a.clear(); b.clear(); }
            CHECK(a.empty() == b.empty());
            snapshot_equal();
        }
        CHECK(a.size() == b.size());
        if (i % 500 == 0) {
            snapshot_equal();
            std::vector<T> keys; for (int j = 0; j < 64; ++j) keys.push_back(gen());
            auto cb = a.contains_batch(keys);
            for (size_t j = 0; j < keys.size(); ++j) CHECK((cb[j] != 0) == (b.count(keys[j]) != 0));
            std::vector<size_t> ks; std::vector<uint32_t> ks32;
            for (int j = 0; j < 64; ++j) { size_t k = static_cast<size_t>(rng.next() % (b.size() + 3)); ks.push_back(k); ks32.push_back((uint32_t)k); }
            auto sb = a.select_batch(ks);
            for (size_t j = 0; j < ks.size(); ++j) {
                CHECK(sb[j].has_value() == (ks[j] < b.size()));
                if (ks[j] < b.size()) { auto it = b.begin(); std::advance(it, ks[j]); CHECK(*sb[j] == *it); }
            }
            std::vector<T> raw(ks.size());
            a.select_batch(ks32.data(), raw.data(), ks.size());
            for (size_t j = 0; j < ks.size(); ++j) if (ks[j] < b.size() && sb[j] && *sb[j] != static_cast<T>(~T(0))) CHECK(raw[j] == *sb[j]);
        }
    }
    snapshot_equal();

    // copy / move / range construction / equality
    simd_ostree::ordered_set<T> c(a);
    CHECK(c == a);
    c.insert(gen());
    simd_ostree::ordered_set<T> d(std::move(c));
    CHECK(c.empty());
    simd_ostree::ordered_set<T> e;
    e = d;
    CHECK(e == d);
    simd_ostree::ordered_set<T> f;
    f = std::move(e);
    CHECK(e.empty());
    CHECK(f.size() >= a.size());
    std::vector<T> src(b.begin(), b.end());
    simd_ostree::ordered_set<T> g(src.begin(), src.end());
    CHECK(g == a);
    simd_ostree::ordered_set<T> h{T(3), T(1), T(2), T(1)};
    CHECK(h.size() == 3 && *h.min() == T(1) && *h.max() == T(3));
    // reverse iteration via random-access iterator arithmetic
    if (!a.empty()) { auto it = a.end() - 1; CHECK(*it == *a.max()); }
    return ops;
}

int main() {
    uint64_t n32 = run<uint32_t>(0x123456789abcdef1ULL, 60000, 4096) + run<uint32_t>(0xabcdef01ULL, 15000, 16);
    uint64_t n64 = run<uint64_t>(0x0f1e2d3c4b5a6978ULL, 60000, 4096) + run<uint64_t>(0xabcdef02ULL, 15000, 16);
    std::printf("CPP SHIM PASS: ordered_set<uint32_t> %llu ops, ordered_set<uint64_t> %llu ops, %llu checks, 0 mismatches\n",
                (unsigned long long)n32, (unsigned long long)n64, (unsigned long long)g_checks);
    return 0;
}
