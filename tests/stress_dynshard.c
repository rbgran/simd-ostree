#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
#include <pthread.h>

#include "os_btree_avx512_dynshard.h"
#include "os_rbtree.h"

typedef struct {
    int tid;
    OSBTDynShard *ds;
    int64_t net;
} WArg;

static void *skew_worker(void *p) {
    WArg *a = (WArg *)p;
    uint64_t s = 0x123456789abcdef0ULL ^ ((uint64_t)(a->tid + 1) * 0x9e3779b97f4a7c15ULL);
    int64_t net = 0;
    uint64_t sink = 0;
    // 300k ops/thread * 8 = 2.4M concurrent ops, ALL inside a narrow 1% keyspace [0x40000000, 0x42800000)!
    for (uint32_t i = 0; i < 300000; ++i) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint32_t r = (uint32_t)((s * 2685821657736338717ULL) >> 32);
        uint32_t key = 0x40000000u + (((r % 40000u) * 8u) + (uint32_t)a->tid);
        uint32_t op = (r >> 20) % 10u;
        if (op < 4) { if (dynshard_insert(a->ds, key)) net++; }
        else if (op < 6) { if (dynshard_erase(a->ds, key)) net--; }
        else if (op < 8) sink += dynshard_contains(a->ds, key);
        else if (op < 9) sink += dynshard_rank(a->ds, key);
        else {
            uint32_t sz = dynshard_size(a->ds);
            if (sz) sink += dynshard_select(a->ds, r % sz);
        }
    }
    a->net = net + (int64_t)(sink & 0);
    return NULL;
}

int main(void) {
    // Part 1: 120,000-op single-thread differential fuzz triggering live splits (threshold=500)
    OSBTDynShard ds; dynshard_init(&ds, 500);
    OSRBTree rb; osrb_init(&rb);
    uint64_t rs = 0x20261218cafef00dULL;
    for (int i = 0; i < 120000; ++i) {
        rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
        uint32_t r = (uint32_t)((rs * 2685821657736338717ULL) >> 32);
        // Narrow skewed keyspace to force many median splits!
        uint32_t k = 0x40000000u + (r % 20000u);
        uint32_t op = (r >> 20) % 10u;
        if (op < 5) {
            assert(dynshard_insert(&ds, k) == osrb_insert(&rb, k));
        } else if (op < 8) {
            assert(dynshard_erase(&ds, k) == osrb_erase(&rb, k));
        } else {
            assert(dynshard_contains(&ds, k) == osrb_contains(&rb, k));
            assert(dynshard_rank(&ds, k) == osrb_rank(&rb, k));
            uint32_t qk = rb.size ? (r % (rb.size + 2)) : 0;
            assert(dynshard_select(&ds, qk) == osrb_select(&rb, qk));
        }
    }
    assert(dynshard_size(&ds) == rb.size);
    uint32_t bks[64], bout[64];
    for (uint32_t i = 0; i < 64; ++i) bks[i] = rb.size ? (i * 151u) % (rb.size + 2) : 0;
    dynshard_select_batch(&ds, bks, bout, 64);
    for (uint32_t i = 0; i < 64; ++i) assert(bout[i] == osrb_select(&rb, bks[i]));
    printf("PART 1 PASS: 120,000 single-thread skewed fuzz ops, 0 mismatches (expanded 1 -> %u shards)!\n", ds.num_shards);
    dynshard_destroy(&ds); osrb_destroy(&rb);

    // Part 2: 8-thread 2.4M-op 100%-clustered skewed concurrent stress test
    dynshard_init(&ds, 8000);
    pthread_t th[8]; WArg args[8];
    for (int t = 0; t < 8; ++t) { args[t] = (WArg){ .tid=t, .ds=&ds, .net=0 }; pthread_create(&th[t], NULL, skew_worker, &args[t]); }
    int64_t expected = 0;
    for (int t = 0; t < 8; ++t) { pthread_join(th[t], NULL); expected += args[t].net; }
    uint32_t actual = dynshard_size(&ds);
    assert((int64_t)actual == expected);
    // Verify global sortedness & rank(select(k)) == k across shards
    uint32_t prev_k = 0;
    for (uint32_t k = 0; k < actual; k += (actual > 500 ? actual / 500 : 1)) {
        uint32_t key = dynshard_select(&ds, k);
        assert(dynshard_contains(&ds, key));
        assert(dynshard_rank(&ds, key) == k);
        if (k > 0) assert(key > prev_k);
        prev_k = key;
    }
    uint32_t min_s = UINT32_MAX, max_s = 0;
    for (uint32_t i = 0; i < ds.num_shards; ++i) {
        uint32_t ssz = atomic_load(&ds.shards[i]->size);
        if (ssz < min_s) min_s = ssz;
        if (ssz > max_s) max_s = ssz;
    }
    printf("PART 2 PASS: 8 threads, 2,400,000 skewed concurrent ops, exact size=%u, shards=1->%u (min=%u, max=%u), 0 deadlocks!\n",
           actual, ds.num_shards, min_s, max_s);
    dynshard_destroy(&ds);
    return 0;
}
