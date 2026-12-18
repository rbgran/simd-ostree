#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <time.h>
#include <pthread.h>

#include "os_btree_avx512_w32.h"
#include "os_btree_avx512_sharded.h"

// Authentic Redis t_zset.c 32-level zskiplist with span pointers (ZSKIPLIST_MAXLEVEL=32, P=0.25)
#define ZSL_MAXLEVEL 32

typedef struct zskiplistNode {
    uint32_t key; // composite (score << 20) | user_id
    struct zskiplistLevel {
        struct zskiplistNode *forward;
        uint32_t span;
    } level[];
} zskiplistNode;

typedef struct {
    zskiplistNode *header;
    uint32_t length;
    int level;
    size_t mem_bytes;
    uint64_t rng;
} zskiplist;

static inline int zsl_random_level(zskiplist *zsl) {
    int level = 1;
    while (level < ZSL_MAXLEVEL) {
        uint64_t x = zsl->rng;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        zsl->rng = x;
        if ((x & 3u) != 0) break; // P = 0.25
        level++;
    }
    return level;
}

static zskiplistNode *zsl_create_node(zskiplist *zsl, int level, uint32_t key) {
    size_t sz = sizeof(zskiplistNode) + (size_t)level * sizeof(struct zskiplistLevel);
    zskiplistNode *zn = (zskiplistNode *)malloc(sz);
    zn->key = key;
    zsl->mem_bytes += sz;
    return zn;
}

static void zsl_init(zskiplist *zsl) {
    zsl->level = 1;
    zsl->length = 0;
    zsl->mem_bytes = 0;
    zsl->rng = 0x9e3779b97f4a7c15ULL;
    zsl->header = zsl_create_node(zsl, ZSL_MAXLEVEL, 0);
    for (int i = 0; i < ZSL_MAXLEVEL; ++i) {
        zsl->header->level[i].forward = NULL;
        zsl->header->level[i].span = 0;
    }
}

static void zsl_destroy(zskiplist *zsl) {
    zskiplistNode *node = zsl->header->level[0].forward;
    free(zsl->header);
    while (node) {
        zskiplistNode *next = node->level[0].forward;
        free(node);
        node = next;
    }
}

static void zsl_insert(zskiplist *zsl, uint32_t key) {
    zskiplistNode *update[ZSL_MAXLEVEL];
    uint32_t rank[ZSL_MAXLEVEL];
    zskiplistNode *x = zsl->header;
    for (int i = zsl->level - 1; i >= 0; --i) {
        rank[i] = (i == zsl->level - 1) ? 0 : rank[i + 1];
        while (x->level[i].forward && x->level[i].forward->key < key) {
            rank[i] += x->level[i].span;
            x = x->level[i].forward;
        }
        update[i] = x;
    }
    int lvl = zsl_random_level(zsl);
    if (lvl > zsl->level) {
        for (int i = zsl->level; i < lvl; ++i) {
            rank[i] = 0;
            update[i] = zsl->header;
            update[i]->level[i].span = zsl->length;
        }
        zsl->level = lvl;
    }
    x = zsl_create_node(zsl, lvl, key);
    for (int i = 0; i < lvl; ++i) {
        x->level[i].forward = update[i]->level[i].forward;
        update[i]->level[i].forward = x;
        x->level[i].span = update[i]->level[i].span - (rank[0] - rank[i]);
        update[i]->level[i].span = (rank[0] - rank[i]) + 1;
    }
    for (int i = lvl; i < zsl->level; ++i) update[i]->level[i].span++;
    zsl->length++;
}

static bool zsl_delete(zskiplist *zsl, uint32_t key) {
    zskiplistNode *update[ZSL_MAXLEVEL];
    zskiplistNode *x = zsl->header;
    for (int i = zsl->level - 1; i >= 0; --i) {
        while (x->level[i].forward && x->level[i].forward->key < key) x = x->level[i].forward;
        update[i] = x;
    }
    x = x->level[0].forward;
    if (!x || x->key != key) return false;
    for (int i = 0; i < zsl->level; ++i) {
        if (update[i]->level[i].forward == x) {
            update[i]->level[i].span += x->level[i].span - 1;
            update[i]->level[i].forward = x->level[i].forward;
        } else {
            update[i]->level[i].span -= 1;
        }
    }
    while (zsl->level > 1 && zsl->header->level[zsl->level - 1].forward == NULL) zsl->level--;
    zsl->length--;
    free(x);
    return true;
}

static uint32_t zsl_rank(const zskiplist *zsl, uint32_t key) {
    uint32_t r = 0;
    const zskiplistNode *x = zsl->header;
    for (int i = zsl->level - 1; i >= 0; --i) {
        while (x->level[i].forward && x->level[i].forward->key < key) {
            r += x->level[i].span;
            x = x->level[i].forward;
        }
    }
    return r;
}

static uint32_t zsl_select(const zskiplist *zsl, uint32_t k) {
    uint32_t target = k + 1; // 1-based span
    uint32_t traversed = 0;
    const zskiplistNode *x = zsl->header;
    for (int i = zsl->level - 1; i >= 0; --i) {
        while (x->level[i].forward && traversed + x->level[i].span <= target) {
            traversed += x->level[i].span;
            x = x->level[i].forward;
        }
        if (traversed == target) return x->key;
    }
    return UINT32_MAX;
}

static inline uint64_t now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static int cmp_u64(const void *a, const void *b) { uint64_t x=*(const uint64_t*)a, y=*(const uint64_t*)b; return (x>y)-(x<y); }

typedef struct {
    uint8_t op; // 0 = ZRANK, 1 = quantile select, 2 = score update (ZREM+ZADD)
    uint32_t uid;
    uint32_t arg; // new_score for op 2, rank k for op 1
} Event;

// 8-thread worker for Sharded-OLC leaderboard
typedef struct {
    int tid;
    OSBTShardedOLC *sh;
    const Event *ev;
    uint32_t *user_score; // partitioned per thread for writes
    uint32_t count;
    pthread_barrier_t *bar;
    uint64_t sink;
} MTArg;

static void *sharded_lb_worker(void *p) {
    MTArg *a = (MTArg *)p;
    uint64_t acc = 0;
    pthread_barrier_wait(a->bar);
    for (uint32_t i = 0; i < a->count; ++i) {
        Event e = a->ev[i];
        if (e.op == 0) {
            uint32_t key = (a->user_score[e.uid] << 20) | e.uid;
            acc += sharded_olc_rank(a->sh, key);
        } else if (e.op == 1) {
            acc += sharded_olc_select(a->sh, e.arg);
        } else {
            // Only modify users owned by this thread's stripe (uid % 8 == tid) so user_score is race-free
            uint32_t uid = (e.uid & ~7u) | (uint32_t)a->tid;
            uint32_t old_key = (a->user_score[uid] << 20) | uid;
            uint32_t new_key = (e.arg << 20) | uid;
            sharded_olc_erase(a->sh, old_key);
            sharded_olc_insert(a->sh, new_key);
            a->user_score[uid] = e.arg;
            acc += new_key;
        }
    }
    pthread_barrier_wait(a->bar);
    a->sink = acc;
    return NULL;
}

int main(void) {
    const uint32_t N = 1000000;
    const uint32_t OPS = 500000;
    uint32_t *init_scores = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *sc_zsl = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *sc_bt  = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *sc_sh  = (uint32_t *)malloc(N * sizeof(uint32_t));
    Event *trace = (Event *)malloc(OPS * sizeof(Event));

    uint64_t rs = 0x20261218feed1234ULL;
    for (uint32_t i = 0; i < N; ++i) {
        rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
        init_scores[i] = (uint32_t)(((rs * 2685821657736338717ULL) >> 32) % 4094u);
    }
    memcpy(sc_zsl, init_scores, N * sizeof(uint32_t));
    memcpy(sc_bt,  init_scores, N * sizeof(uint32_t));
    memcpy(sc_sh,  init_scores, N * sizeof(uint32_t));

    // Generate 500k Zipfian leaderboard events: 65% ZRANK, 20% p50/p95/p99 select, 15% score updates
    for (uint32_t i = 0; i < OPS; ++i) {
        rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
        uint32_t r = (uint32_t)((rs * 2685821657736338717ULL) >> 32);
        uint32_t pct = r % 100u;
        double u = (double)(r & 0xFFFFu) / 65536.0;
        uint32_t zipf_uid = (uint32_t)(u * u * u * (double)N);
        if (zipf_uid >= N) zipf_uid = N - 1;
        if (pct < 65) {
            trace[i] = (Event){ .op = 0, .uid = zipf_uid, .arg = 0 };
        } else if (pct < 85) {
            uint32_t q = (pct < 72) ? (N / 2) : (pct < 79) ? (N * 95 / 100) : (N * 99 / 100);
            trace[i] = (Event){ .op = 1, .uid = 0, .arg = q + (r & 63u) };
        } else {
            trace[i] = (Event){ .op = 2, .uid = zipf_uid, .arg = (r >> 16) % 4094u };
        }
    }

    zskiplist zsl; zsl_init(&zsl);
    OSBT32AVX512 bt; osbt32_init(&bt);
    OSBTShardedOLC sh; sharded_olc_init(&sh);
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t key = (init_scores[i] << 20) | i;
        zsl_insert(&zsl, key);
        osbt32_insert(&bt, key);
        sharded_olc_insert(&sh, key);
    }

    size_t zsl_mb = zsl.mem_bytes + N * sizeof(uint32_t);
    size_t bt_mb  = osbt32_memory_bytes(&bt) + N * sizeof(uint32_t);

    // Measure single-thread exact equivalence + throughput + sampled p50/p99 latency
    uint64_t *lat_zsl = (uint64_t *)malloc((OPS / 16) * sizeof(uint64_t));
    uint64_t *lat_bt  = (uint64_t *)malloc((OPS / 16) * sizeof(uint64_t));

    uint64_t chk_zsl = 0, t0 = now_ns();
    for (uint32_t i = 0; i < OPS; ++i) {
        uint64_t s0 = ((i & 15) == 0) ? now_ns() : 0;
        Event e = trace[i];
        if (e.op == 0) {
            chk_zsl += zsl_rank(&zsl, (sc_zsl[e.uid] << 20) | e.uid);
        } else if (e.op == 1) {
            chk_zsl += zsl_select(&zsl, e.arg);
        } else {
            zsl_delete(&zsl, (sc_zsl[e.uid] << 20) | e.uid);
            zsl_insert(&zsl, (e.arg << 20) | e.uid);
            sc_zsl[e.uid] = e.arg;
        }
        if ((i & 15) == 0) lat_zsl[i >> 4] = now_ns() - s0;
    }
    uint64_t t1 = now_ns();
    double mops_zsl = (double)OPS / ((double)(t1 - t0) / 1e9) / 1e6;

    uint64_t chk_bt = 0; t0 = now_ns();
    for (uint32_t i = 0; i < OPS; ++i) {
        uint64_t s0 = ((i & 15) == 0) ? now_ns() : 0;
        Event e = trace[i];
        if (e.op == 0) {
            chk_bt += osbt32_rank(&bt, (sc_bt[e.uid] << 20) | e.uid);
        } else if (e.op == 1) {
            chk_bt += osbt32_select(&bt, e.arg);
        } else {
            osbt32_erase(&bt, (sc_bt[e.uid] << 20) | e.uid);
            osbt32_insert(&bt, (e.arg << 20) | e.uid);
            sc_bt[e.uid] = e.arg;
        }
        if ((i & 15) == 0) lat_bt[i >> 4] = now_ns() - s0;
    }
    t1 = now_ns();
    double mops_bt = (double)OPS / ((double)(t1 - t0) / 1e9) / 1e6;

    assert(chk_zsl == chk_bt); // EXACT OUTPUT EQUIVALENCE!

    qsort(lat_zsl, OPS / 16, sizeof(uint64_t), cmp_u64);
    qsort(lat_bt,  OPS / 16, sizeof(uint64_t), cmp_u64);

    // 8-thread Sharded-OLC leaderboard run
    pthread_barrier_t bar; pthread_barrier_init(&bar, NULL, 9);
    pthread_t th[8]; MTArg args[8];
    for (int t = 0; t < 8; ++t) {
        args[t] = (MTArg){ .tid=t, .sh=&sh, .ev=trace, .user_score=sc_sh, .count=OPS, .bar=&bar, .sink=0 };
        pthread_create(&th[t], NULL, sharded_lb_worker, &args[t]);
    }
    pthread_barrier_wait(&bar); t0 = now_ns();
    pthread_barrier_wait(&bar); t1 = now_ns();
    uint64_t mt_sink = 0;
    for (int t = 0; t < 8; ++t) { pthread_join(th[t], NULL); mt_sink ^= args[t].sink; }
    pthread_barrier_destroy(&bar);
    double mops_sh8 = ((double)OPS * 8.0) / ((double)(t1 - t0) / 1e9) / 1e6;

    printf("=== DROP-IN #1: Redis ZSET (zskiplist) vs simd-ostree (1M Users, 85%% ZRANK/Quantile + 15%% Score Update) ===\n");
    printf("Exact Checksum Verification: MATCH (0x%llx == 0x%llx) [mt_sink=0x%llx]\n",
           (unsigned long long)chk_zsl, (unsigned long long)chk_bt, (unsigned long long)mt_sink);
    printf("%-24s | %10s | %9s | %9s | %10s\n", "Engine", "Throughput", "p50 lat", "p99 lat", "Memory");
    printf("-------------------------|------------|-----------|-----------|-----------\n");
    printf("%-24s | %6.2f M/s | %6llu ns | %6llu ns | %6.2f MiB\n",
           "Redis ZSET (zskiplist)", mops_zsl,
           (unsigned long long)lat_zsl[(OPS/16)/2], (unsigned long long)lat_zsl[(OPS/16)*99/100],
           (double)zsl_mb / (1024.0 * 1024.0));
    printf("%-24s | %6.2f M/s | %6llu ns | %6llu ns | %6.2f MiB  (%.2fx thru, %.2fx less RAM)\n",
           "simd-ostree AVX32 (1T)", mops_bt,
           (unsigned long long)lat_bt[(OPS/16)/2], (unsigned long long)lat_bt[(OPS/16)*99/100],
           (double)bt_mb / (1024.0 * 1024.0), mops_bt / mops_zsl, (double)zsl_mb / (double)bt_mb);
    printf("%-24s | %6.2f M/s | %9s | %9s | %10s  (%.2fx vs Redis 1T)\n",
           "simd-ostree Sharded (8T)", mops_sh8, "-", "-", "-", mops_sh8 / mops_zsl);

    zsl_destroy(&zsl); osbt32_destroy(&bt); sharded_olc_destroy(&sh);
    free(init_scores); free(sc_zsl); free(sc_bt); free(sc_sh); free(trace); free(lat_zsl); free(lat_bt);
    return 0;
}
