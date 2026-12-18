#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
#include <pthread.h>

#include "os_btree_avx512_olc.h"
#include "os_btree_avx512_sharded.h"
#include "os_rbtree.h"

// Full recursive structural invariant audit for OSBTOLC
static uint32_t audit_olc_rec(const OSBTOLC *t, uint32_t id, uint32_t depth, uint32_t height, uint32_t lo, uint32_t hi) {
    if (depth == height) {
        const OSBTOLCLeaf *leaf = olc_leaf_ptr(t, id);
        assert((atomic_load(&leaf->version) & 1u) == 0);
        uint32_t cnt = olc_cnt32(leaf->keys);
        for (uint32_t i = 0; i < cnt; ++i) {
            assert(leaf->keys[i] >= lo && leaf->keys[i] < hi);
            if (i > 0) assert(leaf->keys[i - 1] < leaf->keys[i]);
        }
        for (uint32_t i = cnt; i < 32; ++i) assert(leaf->keys[i] == OLC_EMPTY);
        return cnt;
    }
    const OSBTOLCInternal *node = olc_int_ptr(t, id);
    assert((atomic_load(&node->version) & 1u) == 0);
    uint32_t cnt = olc_cnt32(node->prefix);
    assert(cnt >= 1 && cnt <= 32);
    uint32_t total = 0;
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t clo = (i == 0) ? lo : node->keys[i - 1];
        uint32_t chi = (i + 1 < cnt) ? node->keys[i] : hi;
        if (i + 1 < cnt) assert(node->keys[i] >= lo && node->keys[i] < hi);
        if (i > 0 && i + 1 < cnt) assert(node->keys[i - 1] < node->keys[i]);
        total += audit_olc_rec(t, node->children[i], depth + 1, height, clo, chi);
        assert(node->prefix[i] == total);
    }
    for (uint32_t i = cnt - 1; i < 32; ++i) assert(node->keys[i] == OLC_EMPTY);
    for (uint32_t i = cnt; i < 32; ++i) assert(node->prefix[i] == OLC_EMPTY);
    return total;
}

static void audit_olc(const OSBTOLC *t) {
    uint64_t meta = atomic_load(&t->root_meta);
    uint32_t root = (uint32_t)meta, h = (uint32_t)(meta >> 32);
    uint32_t counted = audit_olc_rec(t, root, 0, h, 0, OLC_EMPTY);
    uint32_t sz = atomic_load(&t->size);
    assert(counted == sz);
    // Spot-check rank(select(k)) == k
    uint32_t step = sz > 500 ? sz / 500 : 1;
    for (uint32_t k = 0; k < sz; k += step) {
        uint32_t key = osbt_olc_select(t, k);
        assert(osbt_olc_contains(t, key));
        assert(osbt_olc_rank(t, key) == k);
    }
}

typedef struct {
    int tid;
    OSBTOLC *olc;
    OSBTShardedOLC *sharded;
    int64_t net_olc;
    int64_t net_sharded;
    uint64_t ops;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *w = (WorkerArg *)arg;
    uint64_t s = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)w->tid * 0xbf58476d1ce4e5b9ULL);
    int64_t net_o = 0, net_s = 0;
    const uint32_t OPS_PER_THREAD = 300000; // 8 * 300k = 2.4M concurrent ops!
    uint64_t sink = 0;

    for (uint32_t i = 0; i < OPS_PER_THREAD; ++i) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint32_t r = (uint32_t)((s * 2685821657736338717ULL) >> 32);
        uint32_t op = r % 10;
        // Disjoint stripe per thread (key % 8 == tid) across full 32-bit range so all 16 shards get hit!
        uint32_t shard = (r >> 4) & 15u;
        uint32_t local = ((r >> 8) % 2000u) * 8u + (uint32_t)w->tid;
        uint32_t key = (shard << 28) | local;

        if (op < 3) {
            if (osbt_olc_insert(w->olc, key)) net_o++;
            if (sharded_olc_insert(w->sharded, key)) net_s++;
        } else if (op < 5) {
            if (osbt_olc_erase(w->olc, key)) net_o--;
            if (sharded_olc_erase(w->sharded, key)) net_s--;
        } else if (op < 7) {
            sink += osbt_olc_contains(w->olc, key);
            sink += sharded_olc_contains(w->sharded, key);
        } else if (op < 9) {
            sink += osbt_olc_rank(w->olc, key);
            sink += sharded_olc_rank(w->sharded, key);
        } else {
            uint32_t sz_o = atomic_load_explicit(&w->olc->size, memory_order_relaxed);
            uint32_t sz_s = sharded_olc_size(w->sharded);
            if (sz_o) sink += osbt_olc_select(w->olc, r % sz_o);
            if (sz_s) sink += sharded_olc_select(w->sharded, r % sz_s);
        }
    }
    w->net_olc = net_o;
    w->net_sharded = net_s;
    w->ops = OPS_PER_THREAD * 2ULL + (sink & 0);
    return NULL;
}

int main(void) {
    // Part 1: 150,000-op single-thread differential fuzz against CLRS RB-Tree
    OSBTOLC olc; olc_init(&olc);
    OSBTShardedOLC sh; sharded_olc_init(&sh);
    OSRBTree rb; osrb_init(&rb);
    uint64_t rs = 0x20261218abcd1234ULL;
    for (int i = 0; i < 150000; ++i) {
        rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
        uint32_t r = (uint32_t)((rs * 2685821657736338717ULL) >> 32);
        uint32_t k = ((r & 15u) << 28) | ((r >> 4) % 2500u);
        uint32_t op = (r >> 20) % 10;
        if (op < 5) {
            bool ri = osrb_insert(&rb, k);
            assert(osbt_olc_insert(&olc, k) == ri);
            assert(sharded_olc_insert(&sh, k) == ri);
        } else if (op < 8) {
            bool re = osrb_erase(&rb, k);
            assert(osbt_olc_erase(&olc, k) == re);
            assert(sharded_olc_erase(&sh, k) == re);
        } else {
            assert(osbt_olc_contains(&olc, k) == osrb_contains(&rb, k));
            assert(sharded_olc_contains(&sh, k) == osrb_contains(&rb, k));
            assert(osbt_olc_rank(&olc, k) == osrb_rank(&rb, k));
            assert(sharded_olc_rank(&sh, k) == osrb_rank(&rb, k));
            uint32_t qk = rb.size ? (r % (rb.size + 2)) : 0;
            assert(osbt_olc_select(&olc, qk) == osrb_select(&rb, qk));
            assert(sharded_olc_select(&sh, qk) == osrb_select(&rb, qk));
        }
    }
    audit_olc(&olc);
    for (int s = 0; s < OSBT_NUM_SHARDS; ++s) audit_olc(&sh.shards[s]);
    assert(sharded_olc_size(&sh) == rb.size);
    olc_destroy(&olc); sharded_olc_destroy(&sh); osrb_destroy(&rb);
    printf("PART 1 PASS: 150,000 single-thread differential fuzz ops, 0 mismatches!\n");

    // Part 2: 8-thread concurrent stress test (4.8M total concurrent ops across both structures!)
    olc_init(&olc); sharded_olc_init(&sh);
    pthread_t th[8];
    WorkerArg args[8];
    for (int t = 0; t < 8; ++t) {
        args[t] = (WorkerArg){ .tid = t, .olc = &olc, .sharded = &sh, .net_olc = 0, .net_sharded = 0, .ops = 0 };
        pthread_create(&th[t], NULL, worker_fn, &args[t]);
    }
    int64_t exp_o = 0, exp_s = 0;
    uint64_t tot_ops = 0;
    for (int t = 0; t < 8; ++t) {
        pthread_join(th[t], NULL);
        exp_o += args[t].net_olc;
        exp_s += args[t].net_sharded;
        tot_ops += args[t].ops;
    }
    assert((int64_t)atomic_load(&olc.size) == exp_o);
    assert((int64_t)sharded_olc_size(&sh) == exp_s);
    assert(exp_o == exp_s);
    audit_olc(&olc);
    for (int s = 0; s < OSBT_NUM_SHARDS; ++s) audit_olc(&sh.shards[s]);

    // Verify Sharded rank(select(k)) == k after quiesce
    uint32_t sz = sharded_olc_size(&sh);
    for (uint32_t k = 0; k < sz; k += (sz > 500 ? sz / 500 : 1)) {
        uint32_t key = sharded_olc_select(&sh, k);
        assert(sharded_olc_contains(&sh, key));
        assert(sharded_olc_rank(&sh, key) == k);
    }

    printf("PART 2 PASS: 8 threads, %llu concurrent ops, exact final size=%u, full structural audit PASSED (0 deadlocks, 0 corruption)!\n",
           (unsigned long long)tot_ops, sz);
    olc_destroy(&olc); sharded_olc_destroy(&sh);
    return 0;
}
