#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

#include "os_btree_avx512_w32.h"
#include "os_btree_avx512_u64.h"
#include "os_rbtree_u64.h"
#include "os_btree_avx512_sharded.h"
#include "os_btree_avx512_dynshard.h"

static inline uint64_t now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static int cmp_d(const void *a, const void *b) { double x=*(const double*)a, y=*(const double*)b; return (x>y)-(x<y); }
static double median5(double v[5]) { qsort(v, 5, sizeof(double), cmp_d); return v[2]; }
static double median3(double v[3]) { qsort(v, 3, sizeof(double), cmp_d); return v[1]; }

static uint64_t read_anon_huge_kb(void) {
    FILE *f = fopen("/proc/self/smaps_rollup", "r");
    if (!f) f = fopen("/proc/self/smaps", "r");
    if (!f) return 0;
    char line[256];
    uint64_t total = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "AnonHugePages:", 14) == 0) {
            uint64_t kb = 0;
            if (sscanf(line + 14, "%llu", (unsigned long long *)&kb) == 1) total += kb;
        }
    }
    fclose(f);
    return total;
}

static volatile uint64_t g_sink = 0;

// ==================== A. 4 KiB vs 2 MiB THP A/B ====================
static void bench_thp_size(uint32_t N, uint32_t Q) {
    uint32_t *q_c = (uint32_t *)malloc(Q * 4), *q_k = (uint32_t *)malloc(Q * 4), *out = (uint32_t *)malloc(Q * 4);
    uint64_t rs = 0x1111222233334444ULL ^ N;
    uint32_t stride = 2654435761u | 1u;
    for (uint32_t i = 0; i < Q; ++i) {
        rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
        uint32_t r = (uint32_t)((rs * 2685821657736338717ULL) >> 32);
        q_c[i] = r & 0xFFFFFFFEu;
        q_k[i] = r % N;
    }

    printf("\n=== A. 4 KiB vs 2 MiB Huge Pages A/B (OSBT32AVX512, N = %u, Q = %u) ===\n", N, Q);
    printf("%-16s | %12s | %10s | %10s | %10s | %10s\n",
           "Page Mode", "AnonHugeKB", "cont(thru)", "rank(dep)", "sel(dep)", "sel_b(16)");
    printf("-----------------|--------------|------------|------------|------------|-----------\n");

    for (int mode = 0; mode <= 1; ++mode) {
        simd_ostree_hugepages_mode = mode;
        OSBT32AVX512 bt; osbt32_init(&bt);
        for (uint32_t i = 0; i < N; ++i) osbt32_insert(&bt, ((i * stride) & 0x7FFFFFFFu) << 1);
        uint64_t ahp = read_anon_huge_kb();

        double tc[5], tr[5], ts[5], tb[5];
        for (int t = 0; t < 5; ++t) {
            uint64_t t0, t1, acc = 0; uint32_t dep;
            t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt32_contains(&bt, q_c[i]); t1 = now_ns(); tc[t] = (double)(t1 - t0) / Q;
            dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { dep = osbt32_rank(&bt, q_c[i] ^ (dep & 1u)); acc += dep; } t1 = now_ns(); tr[t] = (double)(t1 - t0) / Q;
            dep = 0; t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) { uint32_t k = q_k[i] ^ (dep & 1u); if (k >= N) k = N - 1; dep = osbt32_select(&bt, k); acc += dep; } t1 = now_ns(); ts[t] = (double)(t1 - t0) / Q;
            t0 = now_ns(); osbt32_select_batch(&bt, q_k, out, Q); t1 = now_ns(); tb[t] = (double)(t1 - t0) / Q; acc += out[0];
            g_sink ^= acc;
        }
        printf("%-16s | %9llu KB | %7.1f ns | %7.1f ns | %7.1f ns | %7.1f ns\n",
               mode ? "2 MiB HUGEPAGE" : "4 KiB NOHUGEPAGE", (unsigned long long)ahp,
               median5(tc), median5(tr), median5(ts), median5(tb));
        osbt32_destroy(&bt);
    }
    simd_ostree_hugepages_mode = 1;
    free(q_c); free(q_k); free(out);
}

// ==================== B. 64-Bit Key AVX-512 vs 64-Bit RB-Tree ====================
static void bench_u64_size(uint32_t N, uint32_t Q) {
    uint64_t *keys = (uint64_t *)malloc((size_t)N * 8);
    uint64_t *q_c  = (uint64_t *)malloc((size_t)Q * 8);
    uint32_t *q_k  = (uint32_t *)malloc((size_t)Q * 4);
    uint64_t *out  = (uint64_t *)malloc((size_t)Q * 8);
    uint64_t *q_del = (uint64_t *)malloc((size_t)Q * 8);
    uint64_t *q_ins = (uint64_t *)malloc((size_t)Q * 8);

    uint64_t rs = 0xabcdef9876543210ULL ^ N;
    uint64_t stride = 11400714819323198485ULL | 1ULL;
    for (uint32_t i = 0; i < N; ++i) keys[i] = ((uint64_t)i * stride) & ~1ULL;
    for (uint32_t i = 0; i < Q; ++i) {
        rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
        uint64_t r = rs * 2685821657736338717ULL;
        uint64_t base = keys[r % N];
        q_c[i] = (i & 1) ? base : (base | 1ULL);
        q_k[i] = (uint32_t)((r >> 32) % N);
    }
    uint64_t *live = (uint64_t *)malloc((size_t)N * 8);
    memcpy(live, keys, (size_t)N * 8);
    uint64_t seq = N;
    for (uint32_t i = 0; i < Q; ++i) {
        rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
        uint32_t slot = (uint32_t)((rs * 2685821657736338717ULL) % N);
        q_del[i] = live[slot];
        uint64_t nk = (seq++ * stride) & ~1ULL;
        q_ins[i] = nk;
        live[slot] = nk;
    }
    free(live);

    OSBT64AVX512 bt; osbt64_init(&bt);
    OSRB64Tree rb; osrb64_init(&rb);
    for (uint32_t i = 0; i < N; ++i) { osbt64_insert(&bt, keys[i]); osrb64_insert(&rb, keys[i]); }

    printf("\n=== B. 64-Bit Key (uint64_t) N = %u | height=%u | Mem: AVX64=%.2f B/el, RB64=%.2f B/el ===\n",
           N, bt.height, (double)osbt64_memory_bytes(&bt) / N, (double)osrb64_memory_bytes(&rb) / N);
    printf("%-16s | %10s | %10s | %8s\n", "Workload", "RB64-Tree", "AVX64-BT", "Speedup");
    printf("-----------------|------------|------------|---------\n");

    const char *names[5] = {"contains", "rank", "select", "select_batch(16)", "churn_ins_del"};
    for (int w = 0; w < 5; ++w) {
        double trb[5], tbt[5];
        for (int t = 0; t < 5; ++t) {
            uint64_t t0, t1, acc = 0;
            if (w == 0) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osrb64_contains(&rb, q_c[i]); t1 = now_ns(); trb[t] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt64_contains(&bt, q_c[i]); t1 = now_ns(); tbt[t] = (double)(t1 - t0) / Q;
            } else if (w == 1) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osrb64_rank(&rb, q_c[i]); t1 = now_ns(); trb[t] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt64_rank(&bt, q_c[i]); t1 = now_ns(); tbt[t] = (double)(t1 - t0) / Q;
            } else if (w == 2) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osrb64_select(&rb, q_k[i]); t1 = now_ns(); trb[t] = (double)(t1 - t0) / Q;
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osbt64_select(&bt, q_k[i]); t1 = now_ns(); tbt[t] = (double)(t1 - t0) / Q;
            } else if (w == 3) {
                t0 = now_ns(); for (uint32_t i = 0; i < Q; ++i) acc += osrb64_select(&rb, q_k[i]); t1 = now_ns(); trb[t] = (double)(t1 - t0) / Q;
                t0 = now_ns(); osbt64_select_batch(&bt, q_k, out, Q); t1 = now_ns(); tbt[t] = (double)(t1 - t0) / Q; acc += out[0];
            } else {
                uint32_t ch = Q / 5, base = (uint32_t)t * ch;
                t0 = now_ns(); for (uint32_t i = 0; i < ch; ++i) { acc += osrb64_erase(&rb, q_del[base+i]); acc += osrb64_insert(&rb, q_ins[base+i]); } t1 = now_ns(); trb[t] = (double)(t1 - t0) / (2.0 * ch);
                t0 = now_ns(); for (uint32_t i = 0; i < ch; ++i) { acc += osbt64_erase(&bt, q_del[base+i]); acc += osbt64_insert(&bt, q_ins[base+i]); } t1 = now_ns(); tbt[t] = (double)(t1 - t0) / (2.0 * ch);
            }
            g_sink ^= acc;
        }
        double mrb = median5(trb), mbt = median5(tbt);
        printf("%-16s | %7.1f ns | %7.1f ns | %7.2fx\n", names[w], mrb, mbt, mrb / mbt);
    }
    osbt64_destroy(&bt); osrb64_destroy(&rb);
    free(keys); free(q_c); free(q_k); free(out); free(q_del); free(q_ins);
}

// ==================== C. Skewed 8-Thread: Static Sharded vs Dynamic Median-Split Sharded ====================
typedef struct {
    int tid;
    int is_dyn;
    int write_pct;
    uint32_t N;
    uint32_t ops;
    OSBTShardedOLC *st;
    OSBTDynShard *dy;
    pthread_barrier_t *bar;
    uint64_t sink;
} SkewArg;

static void *skew_bench_worker(void *p) {
    SkewArg *a = (SkewArg *)p;
    uint64_t s = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)(a->tid + 1) * 0xbf58476d1ce4e5b9ULL);
    uint64_t acc = 0;
    uint32_t ring[256]; bool live[256]; memset(live, 0, sizeof(live));
    uint32_t rpos = 0, seq = (uint32_t)(a->tid + 1) * 1000000u;

    pthread_barrier_wait(a->bar);
    for (uint32_t i = 0; i < a->ops; ++i) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint32_t r = (uint32_t)((s * 2685821657736338717ULL) >> 32);
        // 100% clustered inside 1% keyspace window [0x40000000, 0x42800000) -> Static sharding collapses to 1 shard!
        uint32_t qkey = 0x40000000u + ((r % 4000000u) & ~1u);
        bool do_w = ((int)(r % 100u) < a->write_pct);
        if (!do_w) {
            int rt = (int)((r >> 16) % 3u);
            if (!a->is_dyn) {
                if (rt == 0) acc += sharded_olc_contains(a->st, qkey);
                else if (rt == 1) acc += sharded_olc_rank(a->st, qkey);
                else acc += sharded_olc_select(a->st, r % a->N);
            } else {
                if (rt == 0) acc += dynshard_contains(a->dy, qkey);
                else if (rt == 1) acc += dynshard_rank(a->dy, qkey);
                else acc += dynshard_select(a->dy, r % a->N);
            }
        } else {
            uint32_t slot = rpos++ & 255u;
            bool is_ins = !live[slot];
            uint32_t wk = ring[slot];
            if (is_ins) {
                // Odd key inside the SAME 1% clustered window, thread-disjoint
                wk = 0x40000000u + ((((++seq * 2654435761u) % 250000u) << 4) | ((uint32_t)a->tid << 1) | 1u);
                ring[slot] = wk; live[slot] = true;
            } else {
                live[slot] = false;
            }
            if (!a->is_dyn) acc += is_ins ? sharded_olc_insert(a->st, wk) : sharded_olc_erase(a->st, wk);
            else acc += is_ins ? dynshard_insert(a->dy, wk) : dynshard_erase(a->dy, wk);
        }
    }
    pthread_barrier_wait(a->bar);
    for (int i = 0; i < 256; ++i) if (live[i]) {
        if (!a->is_dyn) sharded_olc_erase(a->st, ring[i]);
        else dynshard_erase(a->dy, ring[i]);
    }
    a->sink = acc;
    return NULL;
}

static void bench_skew(void) {
    const uint32_t N = 2000000;
    OSBTShardedOLC st; sharded_olc_init(&st);
    OSBTDynShard dy; dynshard_init(&dy, 65536); // splits up to ~64 shards at N=2M!
    for (uint32_t i = 0; i < N; ++i) {
        // 100% clustered inside [0x40000000, 0x40000000 + 4,000,000)
        uint32_t k = 0x40000000u + (i * 2u);
        sharded_olc_insert(&st, k);
        dynshard_insert(&dy, k);
    }
    uint32_t min_s = UINT32_MAX, max_s = 0;
    for (uint32_t i = 0; i < dy.num_shards; ++i) {
        uint32_t ssz = atomic_load(&dy.shards[i]->size);
        if (ssz < min_s) min_s = ssz;
        if (ssz > max_s) max_s = ssz;
    }
    printf("\n=== C. 100%%-Clustered Skewed Workload (N = %u in [0x40000000, 0x403D0900]) ===\n", N);
    printf("Static Sharded active shards: 1 / 16 (shard 4 holds 100%% = %u keys)\n", atomic_load(&st.shards[4].size));
    printf("DynShard active shards:       %u / 64 (min=%u, max=%u keys/shard)\n", dy.num_shards, min_s, max_s);

    int wpcts[2] = {20, 50};
    int ts[3] = {1, 4, 8};
    for (int wi = 0; wi < 2; ++wi) {
        printf("\n--- Skewed %d%% Read / %d%% Write (M ops/sec, median of 3) ---\n", 100 - wpcts[wi], wpcts[wi]);
        printf("%-18s | %9s | %9s | %9s | %8s\n", "Structure", "1T", "4T", "8T", "8T Gain");
        printf("-------------------|-----------|-----------|-----------|---------\n");
        double st_8t = 1.0;
        for (int is_dyn = 0; is_dyn <= 1; ++is_dyn) {
            double res[3];
            for (int ti = 0; ti < 3; ++ti) {
                int nt = ts[ti];
                double runs[3];
                uint32_t ops = 150000;
                for (int tr = 0; tr < 3; ++tr) {
                    pthread_barrier_t bar; pthread_barrier_init(&bar, NULL, (unsigned)(nt + 1));
                    pthread_t th[8]; SkewArg args[8];
                    for (int t = 0; t < nt; ++t) {
                        args[t] = (SkewArg){ .tid=t, .is_dyn=is_dyn, .write_pct=wpcts[wi], .N=N, .ops=ops, .st=&st, .dy=&dy, .bar=&bar, .sink=0 };
                        pthread_create(&th[t], NULL, skew_bench_worker, &args[t]);
                    }
                    pthread_barrier_wait(&bar); uint64_t t0 = now_ns();
                    pthread_barrier_wait(&bar); uint64_t t1 = now_ns();
                    for (int t = 0; t < nt; ++t) { pthread_join(th[t], NULL); g_sink ^= args[t].sink; }
                    pthread_barrier_destroy(&bar);
                    runs[tr] = ((double)ops * nt) / ((double)(t1 - t0) / 1e9) / 1e6;
                }
                res[ti] = median3(runs);
            }
            if (!is_dyn) st_8t = res[2];
            printf("%-18s | %6.2f M/s | %6.2f M/s | %6.2f M/s | %6.2fx\n",
                   is_dyn ? "DynShard-OLC" : "Static Sharded-OLC", res[0], res[1], res[2], res[2] / st_8t);
        }
    }
    sharded_olc_destroy(&st); dynshard_destroy(&dy);
}

int main(void) {
    bench_thp_size(4000000,  300000);
    bench_thp_size(16000000, 300000);
    bench_u64_size(16000,    300000);
    bench_u64_size(256000,   300000);
    bench_u64_size(4000000,  250000);
    bench_skew();
    return 0;
}
