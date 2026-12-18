#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
#include <time.h>
#include <pthread.h>
#include "os_btree_avx512_sharded.h"

static inline uint64_t now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static int cmp_d(const void *a, const void *b) { double x=*(const double*)a, y=*(const double*)b; return (x>y)-(x<y); }

typedef struct {
    int tid;
    const OSBTShardedOLC *sh;
    const OSBTOLC *olc;
    int mode; // 0 = olc_select_batch, 1 = sharded_select_batch, 2 = sharded_contains_batch, 3 = sharded_rank_batch
    uint32_t N;
    uint32_t batches;
    pthread_barrier_t *bar;
    uint64_t sink;
} Arg;

static void *fn(void *p) {
    Arg *a = (Arg *)p;
    uint64_t s = 0x123456789abcdef0ULL ^ ((uint64_t)(a->tid + 1) * 0x9e3779b97f4a7c15ULL);
    uint32_t ks[16], out[16];
    uint8_t outb[16];
    uint64_t acc = 0;
    pthread_barrier_wait(a->bar);
    for (uint32_t i = 0; i < a->batches; ++i) {
        for (int b = 0; b < 16; ++b) {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            uint32_t r = (uint32_t)((s * 2685821657736338717ULL) >> 32);
            ks[b] = (a->mode <= 1) ? (r % a->N) : (r & 0xFFFFFFFEu);
        }
        if (a->mode == 0) { osbt_olc_select_batch(a->olc, ks, out, 16); acc += out[0]; }
        else if (a->mode == 1) { sharded_olc_select_batch(a->sh, ks, out, 16); acc += out[0]; }
        else if (a->mode == 2) { sharded_olc_contains_batch(a->sh, ks, outb, 16); acc += outb[0]; }
        else { sharded_olc_rank_batch(a->sh, ks, out, 16); acc += out[0]; }
    }
    pthread_barrier_wait(a->bar);
    a->sink = acc;
    return NULL;
}

int main(void) {
    const uint32_t N = 4000000;
    OSBTOLC olc; olc_init(&olc);
    OSBTShardedOLC sh; sharded_olc_init(&sh);
    uint32_t stride = 2654435761u | 1u;
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t k = (i * stride) & 0xFFFFFFFEu;
        osbt_olc_insert(&olc, k);
        sharded_olc_insert(&sh, k);
    }
    // Verify 100% batch equivalence on 10,005 queries
    const uint32_t VQ = 10005;
    uint32_t *vk = (uint32_t *)malloc(VQ * 4), *vs = (uint32_t *)malloc(VQ * 4), *vo = (uint32_t *)malloc(VQ * 4);
    uint8_t *vb = (uint8_t *)malloc(VQ);
    for (uint32_t i = 0; i < VQ; ++i) { vk[i] = (i * 1000003u) & 0xFFFFFFFEu; vs[i] = (i * 397u) % (N + 5); }
    sharded_olc_contains_batch(&sh, vk, vb, VQ);
    for (uint32_t i = 0; i < VQ; ++i) assert(vb[i] == (uint8_t)sharded_olc_contains(&sh, vk[i]));
    sharded_olc_rank_batch(&sh, vk, vo, VQ);
    for (uint32_t i = 0; i < VQ; ++i) assert(vo[i] == sharded_olc_rank(&sh, vk[i]));
    sharded_olc_select_batch(&sh, vs, vo, VQ);
    for (uint32_t i = 0; i < VQ; ++i) assert(vo[i] == sharded_olc_select(&sh, vs[i]));
    free(vk); free(vs); free(vo); free(vb);
    printf("SHARDED BATCH EQUIVALENCE PASS (30,015 verified queries, 0 mismatches)!\n");

    const char *names[4] = {"OLC-AVX32 select_batch(16)", "Sharded-OLC select_batch(16)", "Sharded-OLC contains_batch(16)", "Sharded-OLC rank_batch(16)"};
    int ts[4] = {1, 2, 4, 8};
    volatile uint64_t sink = 0;
    for (int m = 0; m < 4; ++m) {
        double res[4];
        for (int ti = 0; ti < 4; ++ti) {
            int nt = ts[ti];
            double runs[3];
            for (int tr = 0; tr < 3; ++tr) {
                pthread_barrier_t bar; pthread_barrier_init(&bar, NULL, (unsigned)(nt + 1));
                pthread_t th[8]; Arg args[8];
                uint32_t batches = 25000; // 400k ops/thread
                for (int t = 0; t < nt; ++t) {
                    args[t] = (Arg){ .tid=t, .sh=&sh, .olc=&olc, .mode=m, .N=N, .batches=batches, .bar=&bar, .sink=0 };
                    pthread_create(&th[t], NULL, fn, &args[t]);
                }
                pthread_barrier_wait(&bar); uint64_t t0 = now_ns();
                pthread_barrier_wait(&bar); uint64_t t1 = now_ns();
                for (int t = 0; t < nt; ++t) { pthread_join(th[t], NULL); sink ^= args[t].sink; }
                pthread_barrier_destroy(&bar);
                runs[tr] = ((double)batches * 16.0 * nt) / ((double)(t1 - t0) / 1e9) / 1e6;
            }
            qsort(runs, 3, sizeof(double), cmp_d);
            res[ti] = runs[1];
        }
        printf("%-31s | 1T=%6.2f | 2T=%6.2f | 4T=%6.2f | 8T=%6.2f M/s | 1->8x=%.2fx\n",
               names[m], res[0], res[1], res[2], res[3], res[3] / res[0]);
    }
    olc_destroy(&olc); sharded_olc_destroy(&sh);
    return 0;
}
