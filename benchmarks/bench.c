#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "os_btree_avx512.h"
#include "os_btree_scalar.h"
#include "os_rbtree.h"

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t rng_s;
static inline void rng_seed(uint64_t s) { rng_s = s; }
static inline uint32_t rng32(void) {
    uint64_t x = rng_s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_s = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median5(double v[5]) {
    qsort(v, 5, sizeof(double), cmp_double);
    return v[2];
}

static inline uint32_t zipf_idx(uint32_t n) {
    double u = (double)(rng32() & 0xFFFFFFu) / (double)0x1000000u;
    double z = u * u * u * u;
    uint32_t idx = (uint32_t)(z * (double)n);
    return idx < n ? idx : n - 1;
}

static volatile uint64_t g_sink = 0;

static void run_size(uint32_t N, uint32_t Q) {
    uint32_t *init_keys = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *q_contains = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_rank = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_select = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_zipf_k = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_churn_del = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_churn_ins = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));

    rng_seed(0x123456789abcdef0ULL ^ N);
    uint32_t stride = 2654435761u | 1u;
    for (uint32_t i = 0; i < N; ++i) {
        init_keys[i] = ((i * stride) & 0x7FFFFFFFu) << 1;
    }
    for (uint32_t i = 0; i < Q; ++i) {
        uint32_t base = init_keys[rng32() % N];
        q_contains[i] = (i & 1) ? base : (base | 1u);
        q_rank[i] = (rng32() & 0x7FFFFFFFu) << 1 | (i & 1);
        q_select[i] = rng32() % N;
        q_zipf_k[i] = zipf_idx(N);
    }
    uint32_t *live = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    memcpy(live, init_keys, (size_t)N * sizeof(uint32_t));
    uint32_t next_seq = N;
    for (uint32_t i = 0; i < Q; ++i) {
        uint32_t slot = rng32() % N;
        q_churn_del[i] = live[slot];
        uint32_t nk = ((next_seq++ * stride) & 0x7FFFFFFFu) << 1;
        q_churn_ins[i] = nk;
        live[slot] = nk;
    }
    free(live);

    OSBTAVX512 avx; osbt_init(&avx);
    OSBTScalar sc; scbt_init(&sc);
    OSRBTree rb; osrb_init(&rb);
    for (uint32_t i = 0; i < N; ++i) {
        osbt_insert(&avx, init_keys[i]);
        scbt_insert(&sc, init_keys[i]);
        osrb_insert(&rb, init_keys[i]);
    }

    size_t avx_mem = osbt_memory_bytes(&avx);
    size_t rb_mem = osrb_memory_bytes(&rb);
    printf("\n=== N = %u (Q = %u) | height=%u | Mem: AVX512=%.2f B/el (%.2f MB), RB=%.2f B/el (%.2f MB) ===\n",
           N, Q, avx.height,
           (double)avx_mem / N, (double)avx_mem / (1024.0 * 1024.0),
           (double)rb_mem / N, (double)rb_mem / (1024.0 * 1024.0));
    printf("%-18s | %10s | %10s | %10s | %8s | %8s\n",
           "Workload", "RB-Tree", "Scalar-BT", "AVX512-BT", "vs RB", "vs ScBT");
    printf("-------------------|------------|------------|------------|----------|---------\n");

    const char *names[8] = {
        "contains (thru)", "lower_bound (thru)", "rank (thru)", "select (thru)",
        "zipf_select (thru)", "rank (dep lat)", "select (dep lat)", "churn_ins_del"
    };
    for (int w = 0; w < 8; ++w) {
        double t_rb[5], t_sc[5], t_avx[5];
        for (int tr = 0; tr < 5; ++tr) {
            uint64_t t0, t1, acc = 0;
            uint32_t dep = 0;
            if (w == 0) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osrb_contains(&rb, q_contains[i]); t1 = now_ns(); t_rb[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += scbt_contains(&sc, q_contains[i]); t1 = now_ns(); t_sc[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt_contains(&avx, q_contains[i]); t1 = now_ns(); t_avx[tr] = (double)(t1 - t0) / Q;
            } else if (w == 1) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osrb_lower_bound(&rb, q_contains[i]); t1 = now_ns(); t_rb[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += scbt_lower_bound(&sc, q_contains[i]); t1 = now_ns(); t_sc[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt_lower_bound(&avx, q_contains[i]); t1 = now_ns(); t_avx[tr] = (double)(t1 - t0) / Q;
            } else if (w == 2) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osrb_rank(&rb, q_rank[i]); t1 = now_ns(); t_rb[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += scbt_rank(&sc, q_rank[i]); t1 = now_ns(); t_sc[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt_rank(&avx, q_rank[i]); t1 = now_ns(); t_avx[tr] = (double)(t1 - t0) / Q;
            } else if (w == 3) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osrb_select(&rb, q_select[i]); t1 = now_ns(); t_rb[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += scbt_select(&sc, q_select[i]); t1 = now_ns(); t_sc[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt_select(&avx, q_select[i]); t1 = now_ns(); t_avx[tr] = (double)(t1 - t0) / Q;
            } else if (w == 4) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osrb_select(&rb, q_zipf_k[i]); t1 = now_ns(); t_rb[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += scbt_select(&sc, q_zipf_k[i]); t1 = now_ns(); t_sc[tr] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt_select(&avx, q_zipf_k[i]); t1 = now_ns(); t_avx[tr] = (double)(t1 - t0) / Q;
            } else if (w == 5) {
                // Serialized dependent-chain latency (no MLP across queries)
                dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { dep = osrb_rank(&rb, q_rank[i] ^ (dep & 1u)); acc += dep; } t1 = now_ns(); t_rb[tr] = (double)(t1 - t0) / Q;
                dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { dep = scbt_rank(&sc, q_rank[i] ^ (dep & 1u)); acc += dep; } t1 = now_ns(); t_sc[tr] = (double)(t1 - t0) / Q;
                dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { dep = osbt_rank(&avx, q_rank[i] ^ (dep & 1u)); acc += dep; } t1 = now_ns(); t_avx[tr] = (double)(t1 - t0) / Q;
            } else if (w == 6) {
                dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { uint32_t k = q_select[i] ^ (dep & 1u); if (k >= N) k = N - 1; dep = osrb_select(&rb, k); acc += dep; } t1 = now_ns(); t_rb[tr] = (double)(t1 - t0) / Q;
                dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { uint32_t k = q_select[i] ^ (dep & 1u); if (k >= N) k = N - 1; dep = scbt_select(&sc, k); acc += dep; } t1 = now_ns(); t_sc[tr] = (double)(t1 - t0) / Q;
                dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { uint32_t k = q_select[i] ^ (dep & 1u); if (k >= N) k = N - 1; dep = osbt_select(&avx, k); acc += dep; } t1 = now_ns(); t_avx[tr] = (double)(t1 - t0) / Q;
            } else {
                uint32_t chunk = Q / 5;
                uint32_t base = (uint32_t)tr * chunk;
                t0 = now_ns(); for (uint32_t i = 0; i < chunk; ++i) { acc += osrb_erase(&rb, q_churn_del[base + i]); acc += osrb_insert(&rb, q_churn_ins[base + i]); } t1 = now_ns(); t_rb[tr] = (double)(t1 - t0) / (2.0 * chunk);
                t0 = now_ns(); for (uint32_t i = 0; i < chunk; ++i) { acc += scbt_erase(&sc, q_churn_del[base + i]); acc += scbt_insert(&sc, q_churn_ins[base + i]); } t1 = now_ns(); t_sc[tr] = (double)(t1 - t0) / (2.0 * chunk);
                t0 = now_ns(); for (uint32_t i = 0; i < chunk; ++i) { acc += osbt_erase(&avx, q_churn_del[base + i]); acc += osbt_insert(&avx, q_churn_ins[base + i]); } t1 = now_ns(); t_avx[tr] = (double)(t1 - t0) / (2.0 * chunk);
            }
            g_sink ^= acc;
        }
        double mrb = median5(t_rb), msc = median5(t_sc), mavx = median5(t_avx);
        printf("%-18s | %7.1f ns | %7.1f ns | %7.1f ns | %7.2fx | %7.2fx\n",
               names[w], mrb, msc, mavx, mrb / mavx, msc / mavx);
    }

    osbt_destroy(&avx); scbt_destroy(&sc); osrb_destroy(&rb);
    free(init_keys); free(q_contains); free(q_rank); free(q_select);
    free(q_zipf_k); free(q_churn_del); free(q_churn_ins);
}

int main(void) {
    run_size(1000,    500000);
    run_size(16000,   500000);
    run_size(256000,  500000);
    run_size(4000000, 300000);
    return 0;
}
