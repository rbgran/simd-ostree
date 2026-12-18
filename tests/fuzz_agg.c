#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>

#include "os_agg_btree_avx512.h"
#include "os_agg_rbtree.h"

static uint64_t rng_s = 0x20261218deadbeefULL;
static inline uint64_t rng64(void) {
    uint64_t x = rng_s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_s = x;
    return x * 2685821657736338717ULL;
}
static inline uint32_t rng32(void) { return (uint32_t)(rng64() >> 32); }
// Signed 64-bit values spanning negative and large positive ranges (without overflowing int64 sum)
static inline int64_t rng_val(void) { return (int64_t)(rng64() & 0xFFFFFFFFFFULL) - (int64_t)0x8000000000LL; }

static void check_all(const OSAggBTAVX512 *bt, const AggRBTree *rb, uint32_t k1, uint32_t k2, uint32_t rk) {
    assert(bt->size == rb->size);
    int64_t bv = 0, rv = 0;
    bool bg = osagg_get(bt, k1, &bv), rg = aggrb_get(rb, k1, &rv);
    assert(bg == rg && (!bg || bv == rv));
    assert(osagg_rank(bt, k1) == aggrb_rank(rb, k1));
    assert(osagg_select(bt, rk) == aggrb_select(rb, rk));
    assert(osagg_prefix_sum(bt, k1) == aggrb_prefix_sum(rb, k1));
    uint32_t lo = k1 < k2 ? k1 : k2, hi = k1 < k2 ? k2 : k1;
    assert(osagg_range_sum(bt, lo, hi) == aggrb_range_sum(rb, lo, hi));
}

int main(void) {
    OSAggBTAVX512 bt; osagg_init(&bt);
    AggRBTree rb; aggrb_init(&rb);
    uint64_t ops = 0;

    // Phase 1: Edge cases (0, UINT32_MAX-1, negative/zero/large values)
    uint32_t edges[] = {0u, 1u, 10u, UINT32_MAX - 2u, UINT32_MAX - 1u};
    int64_t evals[] = {-1000000000000LL, 0LL, 42LL, -7LL, 999999999999LL};
    for (int i = 0; i < 5; ++i) {
        assert(osagg_insert(&bt, edges[i], evals[i]) == true);
        assert(aggrb_insert(&rb, edges[i], evals[i]) == true);
        assert(osagg_insert(&bt, edges[i], 123) == false);
        assert(osagg_update(&bt, edges[i], evals[i] * 2) == true);
        assert(aggrb_update(&rb, edges[i], evals[i] * 2) == true);
        check_all(&bt, &rb, edges[i], UINT32_MAX - 1u, 0);
        ops += 5;
    }
    for (int i = 0; i < 5; ++i) {
        assert(osagg_erase(&bt, edges[i]) == true);
        assert(aggrb_erase(&rb, edges[i]) == true);
        assert(osagg_update(&bt, edges[i], 99) == false);
        check_all(&bt, &rb, edges[i], edges[i] + 1, 0);
        ops += 4;
    }
    assert(bt.size == 0 && bt.height == 0);

    // Phase 2: 300,000 mixed random ops (insert, erase, update, queries)
    for (int i = 0; i < 300000; ++i) {
        uint32_t op = rng32() % 12;
        uint32_t k = rng32() % 30000;
        if (op < 5) {
            int64_t v = rng_val();
            bool bi = osagg_insert(&bt, k, v);
            bool ri = aggrb_insert(&rb, k, v);
            assert(bi == ri);
        } else if (op < 8) {
            bool be = osagg_erase(&bt, k);
            bool re = aggrb_erase(&rb, k);
            assert(be == re);
        } else if (op < 10) {
            int64_t v = rng_val();
            bool bu = osagg_update(&bt, k, v);
            bool ru = aggrb_update(&rb, k, v);
            assert(bu == ru);
        } else {
            uint32_t k2 = rng32() % 30000;
            uint32_t rk = rb.size ? (rng32() % (rb.size + 2)) : 0;
            check_all(&bt, &rb, k, k2, rk);
        }
        ops++;
    }

    // Phase 3: Sequential 25,000 ascending insert -> update all -> descending full erase to root collapse
    OSAggBTAVX512 bt2; osagg_init(&bt2);
    AggRBTree rb2; aggrb_init(&rb2);
    for (uint32_t i = 0; i < 25000; ++i) {
        uint32_t k = i * 3 + 1;
        int64_t v = (i & 1) ? (int64_t)i * 1000000LL : -(int64_t)i * 500000LL;
        assert(osagg_insert(&bt2, k, v));
        assert(aggrb_insert(&rb2, k, v));
        if ((i & 511) == 0) check_all(&bt2, &rb2, k / 2, k + 1, i / 2);
        ops++;
    }
    for (uint32_t i = 0; i < 25000; i += 5) {
        uint32_t k = i * 3 + 1;
        int64_t v = rng_val();
        assert(osagg_update(&bt2, k, v));
        assert(aggrb_update(&rb2, k, v));
        ops++;
    }
    for (int i = 24999; i >= 0; --i) {
        uint32_t k = (uint32_t)i * 3 + 1;
        assert(osagg_erase(&bt2, k));
        assert(aggrb_erase(&rb2, k));
        if ((i & 511) == 0) check_all(&bt2, &rb2, 0, k + 1, rb2.size ? rb2.size / 2 : 0);
        ops++;
    }
    assert(bt2.size == 0 && bt2.height == 0);

    osagg_destroy(&bt); aggrb_destroy(&rb);
    osagg_destroy(&bt2); aggrb_destroy(&rb2);
    printf("FUZZ_AGG PASS: %llu verified operations, 0 mismatches!\n", (unsigned long long)ops);
    return 0;
}
