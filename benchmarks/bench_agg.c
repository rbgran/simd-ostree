#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "os_agg_btree_avx512.h"
#include "os_agg_rbtree.h"

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t rng_s;
static inline void rng_seed(uint64_t s) { rng_s = s; }
static inline uint64_t rng64(void) {
    uint64_t x = rng_s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_s = x;
    return x * 2685821657736338717ULL;
}
static inline uint32_t rng32(void) { return (uint32_t)(rng64() >> 32); }

static int cmp_d(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}
static double median5(double v[5]) { qsort(v, 5, sizeof(double), cmp_d); return v[2]; }

static volatile int64_t g_sink = 0;

static void run_size(uint32_t N, uint32_t Q) {
    uint32_t *init_keys = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    int64_t  *init_vals = (int64_t  *)malloc((size_t)N * sizeof(int64_t));
    uint32_t *q_get  = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_rank = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_sel  = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_lo   = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_hi   = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_upd  = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    int64_t  *q_uval = (int64_t  *)malloc((size_t)Q * sizeof(int64_t));
    uint32_t *q_del  = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_ins  = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));

    rng_seed(0xabcdef1234567890ULL ^ N);
    uint32_t stride = 2654435761u | 1u;
    for (uint32_t i = 0; i < N; ++i) {
        init_keys[i] = ((i * stride) & 0x7FFFFFFFu) << 1;
        init_vals[i] = (int64_t)(rng64() & 0xFFFFFFFFFFULL) - (int64_t)0x8000000000LL;
    }
    for (uint32_t i = 0; i < Q; ++i) {
        uint32_t base = init_keys[rng32() % N];
        q_get[i]  = (i & 1) ? base : (base | 1u);
        q_rank[i] = ((rng32() & 0x7FFFFFFFu) << 1) | (i & 1);
        q_sel[i]  = rng32() % N;
        uint32_t a = rng32() & 0xFFFFFFFEu, b = rng32() & 0xFFFFFFFEu;
        q_lo[i] = a < b ? a : b;
        q_hi[i] = a < b ? b : a;
        q_upd[i] = init_keys[rng32() % N];
        q_uval[i] = (int64_t)(rng64() & 0xFFFFFFFFFFULL) - (int64_t)0x8000000000LL;
    }
    uint32_t *live = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    memcpy(live, init_keys, (size_t)N * sizeof(uint32_t));
    uint32_t next_seq = N;
    for (uint32_t i = 0; i < Q; ++i) {
        uint32_t slot = rng32() % N;
        q_del[i] = live[slot];
        uint32_t nk = ((next_seq++ * stride) & 0x7FFFFFFFu) << 1;
        q_ins[i] = nk;
        live[slot] = nk;
    }
    free(live);

    OSAggBTAVX512 bt; osagg_init(&bt);
    AggRBTree rb; aggrb_init(&rb);
    for (uint32_t i = 0; i < N; ++i) {
        osagg_insert(&bt, init_keys[i], init_vals[i]);
        aggrb_insert(&rb, init_keys[i], init_vals[i]);
    }

    printf("\n=== KV+Agg N = %u (Q = %u) | height=%u | Mem: AVX512-Agg=%.2f B/el (%.2f MB), Agg-RB=%.2f B/el (%.2f MB) ===\n",
           N, Q, bt.height,
           (double)osagg_memory_bytes(&bt) / N, (double)osagg_memory_bytes(&bt) / (1024.0 * 1024.0),
           (double)aggrb_memory_bytes(&rb) / N, (double)aggrb_memory_bytes(&rb) / (1024.0 * 1024.0));
    printf("%-16s | %10s | %10s | %8s\n", "Workload", "Agg-RB", "AVX512-Agg", "Speedup");
    printf("-----------------|------------|------------|---------\n");

    const char *names[6] = {"get", "rank", "select", "range_sum", "update", "churn_ins_del"};
    for (int w = 0; w < 6; ++w) {
        double trb[5], tbt[5];
        for (int tr = 0; tr < 5; ++tr) {
            uint64_t t0, t1; int64_t acc = 0, outv = 0;
            if (w == 0) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { if (aggrb_get(&rb, q_get[i], &outv)) acc += outv; } t1 = now_ns(); trb[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { if (osagg_get(&bt, q_get[i], &outv)) acc += outv; } t1 = now_ns(); tbt[tr] = (double)(t1 - t0) / Q;
            } else if (w == 1) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += aggrb_rank(&rb, q_rank[i]); t1 = now_ns(); trb[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osagg_rank(&bt, q_rank[i]); t1 = now_ns(); tbt[tr] = (double)(t1 - t0) / Q;
            } else if (w == 2) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += aggrb_select(&rb, q_sel[i]); t1 = now_ns(); trb[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osagg_select(&bt, q_sel[i]); t1 = now_ns(); tbt[tr] = (double)(t1 - t0) / Q;
            } else if (w == 3) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += aggrb_range_sum(&rb, q_lo[i], q_hi[i]); t1 = now_ns(); trb[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osagg_range_sum(&bt, q_lo[i], q_hi[i]); t1 = now_ns(); tbt[tr] = (double)(t1 - t0) / Q;
            } else if (w == 4) {
                uint32_t chunk = Q / 5, base = (uint32_t)tr * chunk;
                t0 = now_ns(); for (uint32_t i = 0; i < chunk; ++i) acc += aggrb_update(&rb, q_upd[base + i], q_uval[base + i]); t1 = now_ns(); trb[tr] = (double)(t1 - t0) / chunk;
                t0 = now_ns(); for (uint32_t i = 0; i < chunk; ++i) acc += osagg_update(&bt, q_upd[base + i], q_uval[base + i]); t1 = now_ns(); tbt[tr] = (double)(t1 - t0) / chunk;
            } else {
                uint32_t chunk = Q / 5, base = (uint32_t)tr * chunk;
                t0 = now_ns(); for (uint32_t i = 0; i < chunk; ++i) { acc += aggrb_erase(&rb, q_del[base + i]); acc += aggrb_insert(&rb, q_ins[base + i], q_uval[base + i]); } t1 = now_ns(); trb[tr] = (double)(t1 - t0) / (2.0 * chunk);
                t0 = now_ns(); for (uint32_t i = 0; i < chunk; ++i) { acc += osagg_erase(&bt, q_del[base + i]); acc += osagg_insert(&bt, q_ins[base + i], q_uval[base + i]); } t1 = now_ns(); tbt[tr] = (double)(t1 - t0) / (2.0 * chunk);
            }
            g_sink ^= acc;
        }
        double mrb = median5(trb), mbt = median5(tbt);
        printf("%-16s | %7.1f ns | %7.1f ns | %7.2fx\n", names[w], mrb, mbt, mrb / mbt);
    }

    osagg_destroy(&bt); aggrb_destroy(&rb);
    free(init_keys); free(init_vals); free(q_get); free(q_rank); free(q_sel);
    free(q_lo); free(q_hi); free(q_upd); free(q_uval); free(q_del); free(q_ins);
}

int main(void) {
    run_size(1000,    400000);
    run_size(16000,   400000);
    run_size(256000,  400000);
    run_size(4000000, 300000);
    return 0;
}
