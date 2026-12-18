#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>

#include "os_btree_avx512.h"
#include "os_btree_scalar.h"
#include "os_rbtree.h"

static uint64_t rng_state = 0x20261218cafebabeULL;
static inline uint32_t xorshift32(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

static void check_all(const OSBTAVX512 *avx, const OSBTScalar *sc, const OSRBTree *ref, uint32_t pk, uint32_t rk) {
    if (avx->size != ref->size || sc->size != ref->size) {
        fprintf(stderr, "SIZE MISMATCH: avx=%u sc=%u ref=%u\n", avx->size, sc->size, ref->size);
        abort();
    }
    bool rc = osrb_contains(ref, pk);
    if (osbt_contains(avx, pk) != rc || scbt_contains(sc, pk) != rc) {
        fprintf(stderr, "CONTAINS MISMATCH key=%u\n", pk);
        abort();
    }
    uint32_t rlb = osrb_lower_bound(ref, pk);
    uint32_t alb = osbt_lower_bound(avx, pk);
    uint32_t slb = scbt_lower_bound(sc, pk);
    if (alb != rlb || slb != rlb) {
        fprintf(stderr, "LOWER_BOUND MISMATCH key=%u avx=%u sc=%u ref=%u\n", pk, alb, slb, rlb);
        abort();
    }
    uint32_t rrk = osrb_rank(ref, pk);
    uint32_t ark = osbt_rank(avx, pk);
    uint32_t srk = scbt_rank(sc, pk);
    if (ark != rrk || srk != rrk) {
        fprintf(stderr, "RANK MISMATCH key=%u avx=%u sc=%u ref=%u\n", pk, ark, srk, rrk);
        abort();
    }
    uint32_t rsel = osrb_select(ref, rk);
    uint32_t asel = osbt_select(avx, rk);
    uint32_t ssel = scbt_select(sc, rk);
    if (asel != rsel || ssel != rsel) {
        fprintf(stderr, "SELECT MISMATCH k=%u size=%u avx=%u sc=%u ref=%u\n", rk, ref->size, asel, ssel, rsel);
        abort();
    }
}

int main(void) {
    OSBTAVX512 avx; osbt_init(&avx);
    OSBTScalar sc; scbt_init(&sc);
    OSRBTree ref; osrb_init(&ref);
    uint64_t total_ops = 0;

    // Phase 1: Edge cases
    uint32_t edges[] = {0u, 1u, 2u, 100u, UINT32_MAX - 2u, UINT32_MAX - 1u};
    for (int i = 0; i < 6; ++i) {
        uint32_t k = edges[i];
        check_all(&avx, &sc, &ref, k, 0);
        assert(osrb_insert(&ref, k) == true);
        assert(osbt_insert(&avx, k) == true);
        assert(scbt_insert(&sc, k) == true);
        assert(osbt_insert(&avx, k) == false);
        assert(scbt_insert(&sc, k) == false);
        check_all(&avx, &sc, &ref, k, 0);
        total_ops += 6;
    }
    for (int i = 0; i < 6; ++i) {
        uint32_t k = edges[i];
        assert(osrb_erase(&ref, k) == true);
        assert(osbt_erase(&avx, k) == true);
        assert(scbt_erase(&sc, k) == true);
        assert(osbt_erase(&avx, k) == false);
        assert(scbt_erase(&sc, k) == false);
        check_all(&avx, &sc, &ref, k, 0);
        total_ops += 6;
    }
    assert(avx.size == 0 && sc.size == 0 && ref.size == 0);

    // Phase 2: 300,000 mixed random ops
    for (int i = 0; i < 300000; ++i) {
        uint32_t op = xorshift32() % 10;
        uint32_t k = xorshift32() % 40000;
        if (op < 5) {
            bool ri = osrb_insert(&ref, k);
            bool ai = osbt_insert(&avx, k);
            bool si = scbt_insert(&sc, k);
            if (ai != ri || si != ri) { fprintf(stderr, "INSERT MISMATCH i=%d k=%u\n", i, k); abort(); }
        } else if (op < 8) {
            bool re = osrb_erase(&ref, k);
            bool ae = osbt_erase(&avx, k);
            bool se = scbt_erase(&sc, k);
            if (ae != re || se != re) { fprintf(stderr, "ERASE MISMATCH i=%d k=%u\n", i, k); abort(); }
        } else {
            uint32_t qk = ref.size ? (xorshift32() % (ref.size + 2)) : 0;
            check_all(&avx, &sc, &ref, k, qk);
        }
        total_ops++;
    }
    // Exhaustive rank/select check over all remaining elements
    for (uint32_t i = 0; i < ref.size; ++i) {
        uint32_t x = osrb_select(&ref, i);
        assert(osbt_select(&avx, i) == x);
        assert(scbt_select(&sc, i) == x);
        assert(osbt_rank(&avx, x) == i);
        assert(scbt_rank(&sc, x) == i);
        total_ops += 4;
    }

    // Phase 3: Sequential ascending insert 25,000 -> descending erase all
    OSBTAVX512 avx2; osbt_init(&avx2);
    OSBTScalar sc2; scbt_init(&sc2);
    OSRBTree ref2; osrb_init(&ref2);
    for (uint32_t i = 0; i < 25000; ++i) {
        uint32_t k = i * 3 + 1;
        assert(osrb_insert(&ref2, k));
        assert(osbt_insert(&avx2, k));
        assert(scbt_insert(&sc2, k));
        if ((i & 511) == 0) check_all(&avx2, &sc2, &ref2, k + 1, i / 2);
        total_ops++;
    }
    for (int i = 24999; i >= 0; --i) {
        uint32_t k = (uint32_t)i * 3 + 1;
        assert(osrb_erase(&ref2, k));
        assert(osbt_erase(&avx2, k));
        assert(scbt_erase(&sc2, k));
        if ((i & 511) == 0) check_all(&avx2, &sc2, &ref2, k, ref2.size ? ref2.size / 2 : 0);
        total_ops++;
    }
    assert(avx2.size == 0 && avx2.height == 0 && sc2.size == 0 && sc2.height == 0);

    // Phase 4: Descending insert 10,000 -> random shuffle erase all
    uint32_t *vals = (uint32_t *)malloc(10000 * sizeof(uint32_t));
    for (int i = 9999; i >= 0; --i) {
        uint32_t k = (uint32_t)i * 7;
        vals[9999 - i] = k;
        assert(osrb_insert(&ref2, k));
        assert(osbt_insert(&avx2, k));
        assert(scbt_insert(&sc2, k));
        total_ops++;
    }
    for (int i = 9999; i > 0; --i) {
        uint32_t j = xorshift32() % (uint32_t)(i + 1);
        uint32_t tmp = vals[i]; vals[i] = vals[j]; vals[j] = tmp;
    }
    for (int i = 0; i < 10000; ++i) {
        assert(osrb_erase(&ref2, vals[i]));
        assert(osbt_erase(&avx2, vals[i]));
        assert(scbt_erase(&sc2, vals[i]));
        if ((i & 255) == 0) check_all(&avx2, &sc2, &ref2, vals[i], ref2.size ? ((uint32_t)i % ref2.size) : 0);
        total_ops++;
    }
    assert(avx2.size == 0 && avx2.height == 0 && sc2.size == 0 && sc2.height == 0);

    free(vals);
    osbt_destroy(&avx); scbt_destroy(&sc); osrb_destroy(&ref);
    osbt_destroy(&avx2); scbt_destroy(&sc2); osrb_destroy(&ref2);
    printf("FUZZ PASS: %llu verified operations, 0 mismatches!\n", (unsigned long long)total_ops);
    return 0;
}
