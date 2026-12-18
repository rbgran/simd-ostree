#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "os_btree_avx512.h"
#include "os_btree_avx512_w32.h"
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

static int cmp_d(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}
static double median5(double v[5]) { qsort(v, 5, sizeof(double), cmp_d); return v[2]; }

static volatile uint64_t g_sink = 0;

static void run_size(uint32_t N, uint32_t Q, bool include_rb) {
    uint32_t *init_keys = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *q_cont = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_rank = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_sel  = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_del  = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint32_t *q_ins  = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    uint8_t  *out_b  = (uint8_t  *)malloc((size_t)Q);
    uint32_t *out_u  = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));

    rng_seed(0x123456789abcdef0ULL ^ N);
    uint32_t stride = 2654435761u | 1u;
    for (uint32_t i = 0; i < N; ++i) init_keys[i] = ((i * stride) & 0x7FFFFFFFu) << 1;
    for (uint32_t i = 0; i < Q; ++i) {
        uint32_t base = init_keys[rng32() % N];
        q_cont[i] = (i & 1) ? base : (base | 1u);
        q_rank[i] = ((rng32() & 0x7FFFFFFFu) << 1) | (i & 1);
        q_sel[i]  = rng32() % N;
    }
    if (include_rb) {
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
    }

    OSBTAVX512 w16; osbt_init(&w16);
    OSBT32AVX512 w32; osbt32_init(&w32);
    OSBTScalar sc; scbt_init(&sc);
    OSRBTree rb; if (include_rb) osrb_init(&rb);

    for (uint32_t i = 0; i < N; ++i) {
        osbt_insert(&w16, init_keys[i]);
        osbt32_insert(&w32, init_keys[i]);
        scbt_insert(&sc, init_keys[i]);
        if (include_rb) osrb_insert(&rb, init_keys[i]);
    }

    printf("\n=== N = %u (Q = %u) | Heights: 16w=%u, 32w=%u | Mem(B/el): 16w=%.2f, 32w=%.2f",
           N, Q, w16.height, w32.height,
           (double)osbt_memory_bytes(&w16) / N, (double)osbt32_memory_bytes(&w32) / N);
    if (include_rb) printf(", RB=%.2f", (double)osrb_memory_bytes(&rb) / N);
    printf(" ===\n");

    printf("%-18s | %9s | %9s | %9s | %9s | %9s | %9s\n",
           "Workload", "RB-Tree", "Scalar16", "AVX16", "AVX32", "AVX16-B16", "AVX32-B16");
    printf("-------------------|-----------|-----------|-----------|-----------|-----------|----------\n");

    // 1. contains (thru) + batch
    double trb[5], tsc[5], t16[5], t32[5], tb16[5], tb32[5];
    for (int tr = 0; tr < 5; ++tr) {
        uint64_t t0, t1, acc = 0;
        if (include_rb) { t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osrb_contains(&rb, q_cont[i]); t1 = now_ns(); trb[tr] = (double)(t1 - t0) / Q; } else trb[tr] = 0;
        t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += scbt_contains(&sc, q_cont[i]); t1 = now_ns(); tsc[tr] = (double)(t1 - t0) / Q;
        t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt_contains(&w16, q_cont[i]); t1 = now_ns(); t16[tr] = (double)(t1 - t0) / Q;
        t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt32_contains(&w32, q_cont[i]); t1 = now_ns(); t32[tr] = (double)(t1 - t0) / Q;
        t0 = now_ns(); osbt_contains_batch(&w16, q_cont, out_b, Q); t1 = now_ns(); tb16[tr] = (double)(t1 - t0) / Q; acc += out_b[tr];
        t0 = now_ns(); osbt32_contains_batch(&w32, q_cont, out_b, Q); t1 = now_ns(); tb32[tr] = (double)(t1 - t0) / Q; acc += out_b[tr];
        g_sink ^= acc;
    }
    printf("%-18s | %6.1f ns | %6.1f ns | %6.1f ns | %6.1f ns | %6.1f ns | %6.1f ns\n",
           "contains (thru)", median5(trb), median5(tsc), median5(t16), median5(t32), median5(tb16), median5(tb32));

    // 2. rank (thru) + batch
    for (int tr = 0; tr < 5; ++tr) {
        uint64_t t0, t1, acc = 0;
        if (include_rb) { t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osrb_rank(&rb, q_rank[i]); t1 = now_ns(); trb[tr] = (double)(t1 - t0) / Q; } else trb[tr] = 0;
        t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += scbt_rank(&sc, q_rank[i]); t1 = now_ns(); tsc[tr] = (double)(t1 - t0) / Q;
        t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt_rank(&w16, q_rank[i]); t1 = now_ns(); t16[tr] = (double)(t1 - t0) / Q;
        t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt32_rank(&w32, q_rank[i]); t1 = now_ns(); t32[tr] = (double)(t1 - t0) / Q;
        t0 = now_ns(); osbt_rank_batch(&w16, q_rank, out_u, Q); t1 = now_ns(); tb16[tr] = (double)(t1 - t0) / Q; acc += out_u[tr];
        t0 = now_ns(); osbt32_rank_batch(&w32, q_rank, out_u, Q); t1 = now_ns(); tb32[tr] = (double)(t1 - t0) / Q; acc += out_u[tr];
        g_sink ^= acc;
    }
    printf("%-18s | %6.1f ns | %6.1f ns | %6.1f ns | %6.1f ns | %6.1f ns | %6.1f ns\n",
           "rank (thru)", median5(trb), median5(tsc), median5(t16), median5(t32), median5(tb16), median5(tb32));

    // 3. select (thru) + batch
    for (int tr = 0; tr < 5; ++tr) {
        uint64_t t0, t1, acc = 0;
        if (include_rb) { t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osrb_select(&rb, q_sel[i]); t1 = now_ns(); trb[tr] = (double)(t1 - t0) / Q; } else trb[tr] = 0;
        t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += scbt_select(&sc, q_sel[i]); t1 = now_ns(); tsc[tr] = (double)(t1 - t0) / Q;
        t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt_select(&w16, q_sel[i]); t1 = now_ns(); t16[tr] = (double)(t1 - t0) / Q;
        t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt32_select(&w32, q_sel[i]); t1 = now_ns(); t32[tr] = (double)(t1 - t0) / Q;
        t0 = now_ns(); osbt_select_batch(&w16, q_sel, out_u, Q); t1 = now_ns(); tb16[tr] = (double)(t1 - t0) / Q; acc += out_u[tr];
        t0 = now_ns(); osbt32_select_batch(&w32, q_sel, out_u, Q); t1 = now_ns(); tb32[tr] = (double)(t1 - t0) / Q; acc += out_u[tr];
        g_sink ^= acc;
    }
    printf("%-18s | %6.1f ns | %6.1f ns | %6.1f ns | %6.1f ns | %6.1f ns | %6.1f ns\n",
           "select (thru)", median5(trb), median5(tsc), median5(t16), median5(t32), median5(tb16), median5(tb32));

    // 4. rank (dep lat)
    for (int tr = 0; tr < 5; ++tr) {
        uint64_t t0, t1, acc = 0; uint32_t dep;
        if (include_rb) { dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { dep = osrb_rank(&rb, q_rank[i] ^ (dep & 1u)); acc += dep; } t1 = now_ns(); trb[tr] = (double)(t1 - t0) / Q; } else trb[tr] = 0;
        dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { dep = scbt_rank(&sc, q_rank[i] ^ (dep & 1u)); acc += dep; } t1 = now_ns(); tsc[tr] = (double)(t1 - t0) / Q;
        dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { dep = osbt_rank(&w16, q_rank[i] ^ (dep & 1u)); acc += dep; } t1 = now_ns(); t16[tr] = (double)(t1 - t0) / Q;
        dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { dep = osbt32_rank(&w32, q_rank[i] ^ (dep & 1u)); acc += dep; } t1 = now_ns(); t32[tr] = (double)(t1 - t0) / Q;
        g_sink ^= acc;
    }
    printf("%-18s | %6.1f ns | %6.1f ns | %6.1f ns | %6.1f ns | %9s | %9s\n",
           "rank (dep lat)", median5(trb), median5(tsc), median5(t16), median5(t32), "-", "-");

    // 5. select (dep lat)
    for (int tr = 0; tr < 5; ++tr) {
        uint64_t t0, t1, acc = 0; uint32_t dep;
        if (include_rb) { dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { uint32_t k = q_sel[i] ^ (dep & 1u); if (k >= N) k = N - 1; dep = osrb_select(&rb, k); acc += dep; } t1 = now_ns(); trb[tr] = (double)(t1 - t0) / Q; } else trb[tr] = 0;
        dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { uint32_t k = q_sel[i] ^ (dep & 1u); if (k >= N) k = N - 1; dep = scbt_select(&sc, k); acc += dep; } t1 = now_ns(); tsc[tr] = (double)(t1 - t0) / Q;
        dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { uint32_t k = q_sel[i] ^ (dep & 1u); if (k >= N) k = N - 1; dep = osbt_select(&w16, k); acc += dep; } t1 = now_ns(); t16[tr] = (double)(t1 - t0) / Q;
        dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { uint32_t k = q_sel[i] ^ (dep & 1u); if (k >= N) k = N - 1; dep = osbt32_select(&w32, k); acc += dep; } t1 = now_ns(); t32[tr] = (double)(t1 - t0) / Q;
        g_sink ^= acc;
    }
    printf("%-18s | %6.1f ns | %6.1f ns | %6.1f ns | %6.1f ns | %9s | %9s\n",
           "select (dep lat)", median5(trb), median5(tsc), median5(t16), median5(t32), "-", "-");

    // 6. churn_ins_del (when include_rb)
    if (include_rb) {
        uint32_t chunk = Q / 5;
        for (int tr = 0; tr < 5; ++tr) {
            uint32_t base = (uint32_t)tr * chunk;
            uint64_t t0, t1, acc = 0;
            t0 = now_ns(); for (uint32_t i = 0; i < chunk; ++i) { acc += osrb_erase(&rb, q_del[base + i]); acc += osrb_insert(&rb, q_ins[base + i]); } t1 = now_ns(); trb[tr] = (double)(t1 - t0) / (2.0 * chunk);
            t0 = now_ns(); for (uint32_t i = 0; i < chunk; ++i) { acc += scbt_erase(&sc, q_del[base + i]); acc += scbt_insert(&sc, q_ins[base + i]); } t1 = now_ns(); tsc[tr] = (double)(t1 - t0) / (2.0 * chunk);
            t0 = now_ns(); for (uint32_t i = 0; i < chunk; ++i) { acc += osbt_erase(&w16, q_del[base + i]); acc += osbt_insert(&w16, q_ins[base + i]); } t1 = now_ns(); t16[tr] = (double)(t1 - t0) / (2.0 * chunk);
            t0 = now_ns(); for (uint32_t i = 0; i < chunk; ++i) { acc += osbt32_erase(&w32, q_del[base + i]); acc += osbt32_insert(&w32, q_ins[base + i]); } t1 = now_ns(); t32[tr] = (double)(t1 - t0) / (2.0 * chunk);
            g_sink ^= acc;
        }
        printf("%-18s | %6.1f ns | %6.1f ns | %6.1f ns | %6.1f ns | %9s | %9s\n",
               "churn_ins_del", median5(trb), median5(tsc), median5(t16), median5(t32), "-", "-");
    }

    osbt_destroy(&w16); osbt32_destroy(&w32); scbt_destroy(&sc);
    if (include_rb) osrb_destroy(&rb);
    free(init_keys); free(q_cont); free(q_rank); free(q_sel);
    free(q_del); free(q_ins); free(out_b); free(out_u);
}

int main(void) {
    run_size(1000,     400000, true);
    run_size(16000,    400000, true);
    run_size(256000,   400000, true);
    run_size(4000000,  300000, true);
    run_size(16000000, 300000, false);
    return 0;
}
