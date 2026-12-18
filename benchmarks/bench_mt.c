#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

#include "os_rbtree.h"
#include "os_btree_avx512_w32.h"
#include "os_btree_avx512_olc.h"
#include "os_btree_avx512_sharded.h"

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_d(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}
static double median3(double v[3]) { qsort(v, 3, sizeof(double), cmp_d); return v[1]; }

enum DsType { DS_MUTEX_RB = 0, DS_RWLOCK_AVX32 = 1, DS_OLC_AVX32 = 2, DS_SHARDED_OLC = 3 };
enum WkType {
    WK_READ_CONTAINS = 0,
    WK_READ_RANK = 1,
    WK_READ_SELECT = 2,
    WK_READ_SELECT_BATCH = 3,
    WK_MIX_95_5 = 4,
    WK_MIX_80_20 = 5,
    WK_MIX_50_50 = 6
};

typedef struct {
    OSRBTree rb;
    pthread_mutex_t rb_mu;

    OSBT32AVX512 w32;
    pthread_rwlock_t w32_rw;

    OSBTOLC olc;
    OSBTShardedOLC sharded;

    uint32_t N;
} BenchEnv;

typedef struct {
    int tid;
    int nthreads;
    enum DsType ds;
    enum WkType wk;
    BenchEnv *env;
    pthread_barrier_t *bar;
    uint32_t ops_per_thread;
    uint64_t sink;
} ThreadArg;

static void *mt_worker(void *arg) {
    ThreadArg *a = (ThreadArg *)arg;
    BenchEnv *env = a->env;
    uint32_t N = env->N;
    uint64_t s = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)(a->tid + 1) * 0xbf58476d1ce4e5b9ULL) ^ ((uint64_t)a->wk << 17);
    uint64_t acc = 0;

    // For write workloads, each thread keeps a small ring of 256 owned keys so every erase hits & size stays ~N
    uint32_t ring[256];
    uint32_t rpos = 0;
    uint32_t seq = (uint32_t)(a->tid + 1) * 10000000u;
    uint32_t stride = 2654435761u | 1u;
    for (int i = 0; i < 256; ++i) {
        // Odd keys (init keys are even) in thread-disjoint stripes
        ring[i] = ((((seq++ * stride) & 0x1FFFFFFFu) << 3) | (uint32_t)a->tid) | 1u;
        // Wait: ensure tid doesn't collide across threads: put tid in bits [1..3], bit 0 = 1 (odd)!
        ring[i] = ((((seq * stride) & 0x0FFFFFFFu) << 4) | ((uint32_t)a->tid << 1) | 1u);
    }
    bool ring_live[256];
    memset(ring_live, 0, sizeof(ring_live));

    uint32_t b_ks[16], b_out[16];

    pthread_barrier_wait(a->bar);

    uint32_t ops = a->ops_per_thread;
    int write_pct = (a->wk == WK_MIX_95_5) ? 5 : (a->wk == WK_MIX_80_20) ? 20 : (a->wk == WK_MIX_50_50) ? 50 : 0;

    if (a->wk == WK_READ_SELECT_BATCH) {
        uint32_t batches = ops / 16;
        for (uint32_t i = 0; i < batches; ++i) {
            for (int b = 0; b < 16; ++b) {
                s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                uint32_t r = (uint32_t)((s * 2685821657736338717ULL) >> 32);
                b_ks[b] = r % N;
            }
            if (a->ds == DS_OLC_AVX32) {
                osbt_olc_select_batch(&env->olc, b_ks, b_out, 16);
                acc += b_out[0];
            } else if (a->ds == DS_SHARDED_OLC) {
                sharded_olc_select_batch(&env->sharded, b_ks, b_out, 16);
                acc += b_out[0];
            } else if (a->ds == DS_RWLOCK_AVX32) {
                pthread_rwlock_rdlock(&env->w32_rw);
                osbt32_select_batch(&env->w32, b_ks, b_out, 16);
                pthread_rwlock_unlock(&env->w32_rw);
                acc += b_out[0];
            } else {
                pthread_mutex_lock(&env->rb_mu);
                for (int b = 0; b < 16; ++b) acc += osrb_select(&env->rb, b_ks[b]);
                pthread_mutex_unlock(&env->rb_mu);
            }
        }
    } else {
        for (uint32_t i = 0; i < ops; ++i) {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            uint32_t r = (uint32_t)((s * 2685821657736338717ULL) >> 32);
            // Uniform key across full 32-bit space (even)
            uint32_t qkey = r & 0xFFFFFFFEu;
            uint32_t qk = r % N;

            bool do_write = (write_pct > 0) && ((int)(r % 100u) < write_pct);
            if (!do_write) {
                int rtype = (a->wk == WK_READ_CONTAINS) ? 0 :
                            (a->wk == WK_READ_RANK) ? 1 :
                            (a->wk == WK_READ_SELECT) ? 2 : (int)((r >> 16) % 3u);
                if (a->ds == DS_MUTEX_RB) {
                    pthread_mutex_lock(&env->rb_mu);
                    if (rtype == 0) acc += osrb_contains(&env->rb, qkey);
                    else if (rtype == 1) acc += osrb_rank(&env->rb, qkey);
                    else acc += osrb_select(&env->rb, qk);
                    pthread_mutex_unlock(&env->rb_mu);
                } else if (a->ds == DS_RWLOCK_AVX32) {
                    pthread_rwlock_rdlock(&env->w32_rw);
                    if (rtype == 0) acc += osbt32_contains(&env->w32, qkey);
                    else if (rtype == 1) acc += osbt32_rank(&env->w32, qkey);
                    else acc += osbt32_select(&env->w32, qk);
                    pthread_rwlock_unlock(&env->w32_rw);
                } else if (a->ds == DS_OLC_AVX32) {
                    if (rtype == 0) acc += osbt_olc_contains(&env->olc, qkey);
                    else if (rtype == 1) acc += osbt_olc_rank(&env->olc, qkey);
                    else acc += osbt_olc_select(&env->olc, qk);
                } else {
                    if (rtype == 0) acc += sharded_olc_contains(&env->sharded, qkey);
                    else if (rtype == 1) acc += sharded_olc_rank(&env->sharded, qkey);
                    else acc += sharded_olc_select(&env->sharded, qk);
                }
            } else {
                uint32_t slot = rpos++ & 255u;
                bool is_ins = !ring_live[slot];
                uint32_t wk = ring[slot];
                if (is_ins) {
                    wk = ((((++seq * stride) & 0x0FFFFFFFu) << 4) | ((uint32_t)a->tid << 1) | 1u);
                    ring[slot] = wk;
                    ring_live[slot] = true;
                } else {
                    ring_live[slot] = false;
                }
                if (a->ds == DS_MUTEX_RB) {
                    pthread_mutex_lock(&env->rb_mu);
                    acc += is_ins ? osrb_insert(&env->rb, wk) : osrb_erase(&env->rb, wk);
                    pthread_mutex_unlock(&env->rb_mu);
                } else if (a->ds == DS_RWLOCK_AVX32) {
                    pthread_rwlock_wrlock(&env->w32_rw);
                    acc += is_ins ? osbt32_insert(&env->w32, wk) : osbt32_erase(&env->w32, wk);
                    pthread_rwlock_unlock(&env->w32_rw);
                } else if (a->ds == DS_OLC_AVX32) {
                    acc += is_ins ? osbt_olc_insert(&env->olc, wk) : osbt_olc_erase(&env->olc, wk);
                } else {
                    acc += is_ins ? sharded_olc_insert(&env->sharded, wk) : sharded_olc_erase(&env->sharded, wk);
                }
            }
        }
    }

    // Clean up any leftover live ring keys after timing ends? We barrier first so cleanup isn't timed!
    pthread_barrier_wait(a->bar);

    for (int i = 0; i < 256; ++i) {
        if (ring_live[i]) {
            if (a->ds == DS_MUTEX_RB) { pthread_mutex_lock(&env->rb_mu); osrb_erase(&env->rb, ring[i]); pthread_mutex_unlock(&env->rb_mu); }
            else if (a->ds == DS_RWLOCK_AVX32) { pthread_rwlock_wrlock(&env->w32_rw); osbt32_erase(&env->w32, ring[i]); pthread_rwlock_unlock(&env->w32_rw); }
            else if (a->ds == DS_OLC_AVX32) osbt_olc_erase(&env->olc, ring[i]);
            else sharded_olc_erase(&env->sharded, ring[i]);
        }
    }

    a->sink = acc;
    return NULL;
}

static volatile uint64_t g_sink = 0;

static double bench_one(BenchEnv *env, enum DsType ds, enum WkType wk, int nthreads, uint32_t ops_per_thread) {
    double runs[3];
    for (int tr = 0; tr < 3; ++tr) {
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, (unsigned)(nthreads + 1));
        pthread_t th[8];
        ThreadArg args[8];
        for (int t = 0; t < nthreads; ++t) {
            args[t] = (ThreadArg){ .tid = t, .nthreads = nthreads, .ds = ds, .wk = wk, .env = env, .bar = &bar, .ops_per_thread = ops_per_thread, .sink = 0 };
            pthread_create(&th[t], NULL, mt_worker, &args[t]);
        }
        pthread_barrier_wait(&bar);
        uint64_t t0 = now_ns();
        pthread_barrier_wait(&bar);
        uint64_t t1 = now_ns();
        for (int t = 0; t < nthreads; ++t) { pthread_join(th[t], NULL); g_sink ^= args[t].sink; }
        pthread_barrier_destroy(&bar);
        double sec = (double)(t1 - t0) / 1e9;
        runs[tr] = ((double)ops_per_thread * nthreads) / sec / 1e6; // M ops/sec
    }
    return median3(runs);
}

int main(void) {
    const uint32_t N = 4000000;
    BenchEnv env;
    env.N = N;
    osrb_init(&env.rb); pthread_mutex_init(&env.rb_mu, NULL);
    osbt32_init(&env.w32); pthread_rwlock_init(&env.w32_rw, NULL);
    olc_init(&env.olc);
    sharded_olc_init(&env.sharded);

    // Populate N = 4,000,000 keys uniformly across full 32-bit keyspace (even keys)
    uint32_t stride = 2654435761u | 1u;
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t k = (i * stride) & 0xFFFFFFFEu;
        osrb_insert(&env.rb, k);
        osbt32_insert(&env.w32, k);
        osbt_olc_insert(&env.olc, k);
        sharded_olc_insert(&env.sharded, k);
    }
    printf("Populated N = %u keys across all 4 structures.\n", N);

    const char *ds_names[4] = {"Mutex-RB", "RWLock-AVX32", "OLC-AVX32", "Sharded-OLC"};
    const char *wk_names[7] = {
        "100% Read: contains",
        "100% Read: rank",
        "100% Read: select",
        "100% Read: select_batch(16)",
        "95% Read / 5% Write",
        "80% Read / 20% Write",
        "50% Read / 50% Write"
    };
    int threads[4] = {1, 2, 4, 8};

    for (int wk = 0; wk < 7; ++wk) {
        printf("\n=== %s (N = 4M, aggregate M ops/sec, median of 3) ===\n", wk_names[wk]);
        printf("%-14s | %9s | %9s | %9s | %9s | %8s\n", "Structure", "1T", "2T", "4T", "8T", "1->8x");
        printf("---------------|-----------|-----------|-----------|-----------|---------\n");
        for (int ds = 0; ds < 4; ++ds) {
            double res[4];
            for (int ti = 0; ti < 4; ++ti) {
                int nt = threads[ti];
                // Scale ops_per_thread so each run takes ~0.1-0.4s (keep Mutex-RB snappy)
                uint32_t ops = (ds == DS_MUTEX_RB) ? (60000u / (uint32_t)nt) :
                               (ds == DS_RWLOCK_AVX32 && nt >= 4) ? 100000u : 250000u;
                if (wk == WK_READ_SELECT_BATCH && ds >= DS_OLC_AVX32) ops = 400000u;
                if (ops < 16000u) ops = 16000u;
                res[ti] = bench_one(&env, (enum DsType)ds, (enum WkType)wk, nt, ops);
            }
            printf("%-14s | %6.2f M/s | %6.2f M/s | %6.2f M/s | %6.2f M/s | %6.2fx\n",
                   ds_names[ds], res[0], res[1], res[2], res[3], res[3] / res[0]);
            fflush(stdout);
        }
    }

    osrb_destroy(&env.rb); pthread_mutex_destroy(&env.rb_mu);
    osbt32_destroy(&env.w32); pthread_rwlock_destroy(&env.w32_rw);
    olc_destroy(&env.olc);
    sharded_olc_destroy(&env.sharded);
    return 0;
}
