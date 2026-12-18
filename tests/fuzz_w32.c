#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>

#include "os_btree_avx512.h"
#include "os_btree_avx512_w32.h"
#include "os_rbtree.h"

static uint64_t rng_s = 0x20261218feedfaceULL;
static inline uint32_t rng32(void) {
    uint64_t x = rng_s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_s = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

static void check_one(const OSBT32AVX512 *w32, const OSRBTree *ref, uint32_t pk, uint32_t rk) {
    assert(w32->size == ref->size);
    assert(osbt32_contains(w32, pk) == osrb_contains(ref, pk));
    assert(osbt32_lower_bound(w32, pk) == osrb_lower_bound(ref, pk));
    assert(osbt32_rank(w32, pk) == osrb_rank(ref, pk));
    assert(osbt32_select(w32, rk) == osrb_select(ref, rk));
}

int main(void) {
    OSBT32AVX512 w32; osbt32_init(&w32);
    OSBTAVX512 w16; osbt_init(&w16);
    OSRBTree ref; osrb_init(&ref);
    uint64_t ops = 0;

    // Phase 1: Edge cases
    uint32_t edges[] = {0u, 1u, 2u, 31u, 32u, UINT32_MAX - 2u, UINT32_MAX - 1u};
    for (int i = 0; i < 7; ++i) {
        uint32_t k = edges[i];
        assert(osbt32_insert(&w32, k) == true);
        assert(osbt32_insert(&w32, k) == false);
        assert(osrb_insert(&ref, k) == true);
        check_one(&w32, &ref, k, 0);
        ops += 4;
    }
    for (int i = 0; i < 7; ++i) {
        uint32_t k = edges[i];
        assert(osbt32_erase(&w32, k) == true);
        assert(osbt32_erase(&w32, k) == false);
        assert(osrb_erase(&ref, k) == true);
        check_one(&w32, &ref, k, 0);
        ops += 4;
    }
    assert(w32.size == 0 && w32.height == 0);

    // Phase 2: 300,000 mixed random ops
    for (int i = 0; i < 300000; ++i) {
        uint32_t op = rng32() % 10;
        uint32_t k = rng32() % 60000;
        if (op < 5) {
            bool ri = osrb_insert(&ref, k);
            bool wi = osbt32_insert(&w32, k);
            osbt_insert(&w16, k);
            assert(wi == ri);
        } else if (op < 8) {
            bool re = osrb_erase(&ref, k);
            bool we = osbt32_erase(&w32, k);
            osbt_erase(&w16, k);
            assert(we == re);
        } else {
            uint32_t qk = ref.size ? (rng32() % (ref.size + 2)) : 0;
            check_one(&w32, &ref, k, qk);
        }
        ops++;
    }

    // Phase 3: Batch equivalence (20,005 queries - tests full batches + non-multiple-of-16 tail!)
    const uint32_t BQ = 20005;
    uint32_t *bkeys = (uint32_t *)malloc(BQ * sizeof(uint32_t));
    uint32_t *bks = (uint32_t *)malloc(BQ * sizeof(uint32_t));
    uint8_t *bc16 = (uint8_t *)malloc(BQ), *bc32 = (uint8_t *)malloc(BQ);
    uint32_t *br16 = (uint32_t *)malloc(BQ * sizeof(uint32_t)), *br32 = (uint32_t *)malloc(BQ * sizeof(uint32_t));
    uint32_t *bs16 = (uint32_t *)malloc(BQ * sizeof(uint32_t)), *bs32 = (uint32_t *)malloc(BQ * sizeof(uint32_t));
    for (uint32_t i = 0; i < BQ; ++i) {
        bkeys[i] = rng32() % 60000;
        bks[i] = rng32() % (ref.size + 5);
    }
    osbt_contains_batch(&w16, bkeys, bc16, BQ);
    osbt32_contains_batch(&w32, bkeys, bc32, BQ);
    osbt_rank_batch(&w16, bkeys, br16, BQ);
    osbt32_rank_batch(&w32, bkeys, br32, BQ);
    osbt_select_batch(&w16, bks, bs16, BQ);
    osbt32_select_batch(&w32, bks, bs32, BQ);
    for (uint32_t i = 0; i < BQ; ++i) {
        assert(bc16[i] == (uint8_t)osrb_contains(&ref, bkeys[i]));
        assert(bc32[i] == bc16[i]);
        assert(br16[i] == osrb_rank(&ref, bkeys[i]));
        assert(br32[i] == br16[i]);
        assert(bs16[i] == osrb_select(&ref, bks[i]));
        assert(bs32[i] == bs16[i]);
        ops += 6;
    }
    free(bkeys); free(bks); free(bc16); free(bc32); free(br16); free(br32); free(bs16); free(bs32);

    // Phase 4: Sequential 40,000 ascending insert -> descending full erase to height=0
    OSBT32AVX512 w32b; osbt32_init(&w32b);
    OSRBTree refb; osrb_init(&refb);
    for (uint32_t i = 0; i < 40000; ++i) {
        uint32_t k = i * 5 + 3;
        assert(osbt32_insert(&w32b, k));
        assert(osrb_insert(&refb, k));
        if ((i & 1023) == 0) check_one(&w32b, &refb, k + 1, i / 2);
        ops++;
    }
    for (int i = 39999; i >= 0; --i) {
        uint32_t k = (uint32_t)i * 5 + 3;
        assert(osbt32_erase(&w32b, k));
        assert(osrb_erase(&refb, k));
        if ((i & 1023) == 0) check_one(&w32b, &refb, k, refb.size ? refb.size / 2 : 0);
        ops++;
    }
    assert(w32b.size == 0 && w32b.height == 0);

    osbt32_destroy(&w32); osbt_destroy(&w16); osrb_destroy(&ref);
    osbt32_destroy(&w32b); osrb_destroy(&refb);
    printf("FUZZ_W32+BATCH PASS: %llu verified operations, 0 mismatches!\n", (unsigned long long)ops);
    return 0;
}
