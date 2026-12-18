#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <time.h>

#include "os_agg_btree_avx512.h"
#include "os_agg_rbtree.h"

static inline uint64_t now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static int cmp_u64(const void *a, const void *b) { uint64_t x=*(const uint64_t*)a, y=*(const uint64_t*)b; return (x>y)-(x<y); }

typedef struct {
    uint8_t op; // 0 = modify_liq (update), 1 = cancel+add level (erase+insert), 2 = depth_in_bps (range_sum), 3 = kth_level (select)
    uint32_t a, b;
    int64_t qty;
} LobEvent;

int main(void) {
    const uint32_t N = 200000;
    const uint32_t OPS = 1000000;
    uint32_t *prices = (uint32_t *)malloc(N * sizeof(uint32_t));
    int64_t  *qtys   = (int64_t  *)malloc(N * sizeof(int64_t));
    LobEvent *ev     = (LobEvent *)malloc(OPS * sizeof(LobEvent));

    uint64_t rs = 0x20261218beefcafeULL;
    // 200k price ticks spaced by 10 around mid=1,000,000
    for (uint32_t i = 0; i < N; ++i) {
        prices[i] = 100000u + i * 10u;
        rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
        qtys[i] = (int64_t)((rs % 50000u) + 100u);
    }

    uint32_t *live = (uint32_t *)malloc(N * sizeof(uint32_t));
    memcpy(live, prices, N * sizeof(uint32_t));
    uint32_t next_new_price = 100000u + N * 10u + 5u;

    for (uint32_t i = 0; i < OPS; ++i) {
        rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
        uint32_t r = (uint32_t)((rs * 2685821657736338717ULL) >> 32);
        uint32_t pct = r % 100u;
        if (pct < 40) {
            uint32_t slot = r % N;
            ev[i] = (LobEvent){ .op = 0, .a = live[slot], .b = 0, .qty = (int64_t)((r >> 16) % 50000u + 100u) };
        } else if (pct < 55) {
            uint32_t slot = r % N;
            uint32_t del_p = live[slot];
            uint32_t add_p = next_new_price; next_new_price += 10u;
            live[slot] = add_p;
            ev[i] = (LobEvent){ .op = 1, .a = del_p, .b = add_p, .qty = (int64_t)((r >> 16) % 50000u + 100u) };
        } else if (pct < 85) {
            uint32_t p1 = 100000u + (r % (N * 10u));
            uint32_t span = 500u + ((r >> 16) % 200000u);
            ev[i] = (LobEvent){ .op = 2, .a = p1, .b = p1 + span, .qty = 0 };
        } else {
            ev[i] = (LobEvent){ .op = 3, .a = r % N, .b = 0, .qty = 0 };
        }
    }
    free(live);

    AggRBTree rb; aggrb_init(&rb);
    OSAggBTAVX512 bt; osagg_init(&bt);
    for (uint32_t i = 0; i < N; ++i) {
        aggrb_insert(&rb, prices[i], qtys[i]);
        osagg_insert(&bt, prices[i], qtys[i]);
    }

    size_t rb_mem = aggrb_memory_bytes(&rb);
    size_t bt_mem = osagg_memory_bytes(&bt);
    uint64_t *lat_rb = (uint64_t *)malloc((OPS / 16) * sizeof(uint64_t));
    uint64_t *lat_bt = (uint64_t *)malloc((OPS / 16) * sizeof(uint64_t));

    int64_t chk_rb = 0; uint64_t t0 = now_ns();
    for (uint32_t i = 0; i < OPS; ++i) {
        uint64_t s0 = ((i & 15) == 0) ? now_ns() : 0;
        LobEvent e = ev[i];
        if (e.op == 0) chk_rb += aggrb_update(&rb, e.a, e.qty);
        else if (e.op == 1) { aggrb_erase(&rb, e.a); aggrb_insert(&rb, e.b, e.qty); }
        else if (e.op == 2) chk_rb += aggrb_range_sum(&rb, e.a, e.b);
        else chk_rb += (int64_t)aggrb_select(&rb, e.a);
        if ((i & 15) == 0) lat_rb[i >> 4] = now_ns() - s0;
    }
    uint64_t t1 = now_ns();
    double mops_rb = (double)OPS / ((double)(t1 - t0) / 1e9) / 1e6;

    int64_t chk_bt = 0; t0 = now_ns();
    for (uint32_t i = 0; i < OPS; ++i) {
        uint64_t s0 = ((i & 15) == 0) ? now_ns() : 0;
        LobEvent e = ev[i];
        if (e.op == 0) chk_bt += osagg_update(&bt, e.a, e.qty);
        else if (e.op == 1) { osagg_erase(&bt, e.a); osagg_insert(&bt, e.b, e.qty); }
        else if (e.op == 2) chk_bt += osagg_range_sum(&bt, e.a, e.b);
        else chk_bt += (int64_t)osagg_select(&bt, e.a);
        if ((i & 15) == 0) lat_bt[i >> 4] = now_ns() - s0;
    }
    t1 = now_ns();
    double mops_bt = (double)OPS / ((double)(t1 - t0) / 1e9) / 1e6;

    assert(chk_rb == chk_bt); // EXACT CUMULATIVE VOLUME & LEVEL EQUIVALENCE!

    qsort(lat_rb, OPS / 16, sizeof(uint64_t), cmp_u64);
    qsort(lat_bt, OPS / 16, sizeof(uint64_t), cmp_u64);

    printf("\n=== DROP-IN #2: Limit Order Book (200K Price Levels, 1M L3 Ticks + Depth range_sum + select) ===\n");
    printf("Exact Cumulative Volume Checksum: MATCH (%lld == %lld)\n", (long long)chk_rb, (long long)chk_bt);
    printf("%-24s | %10s | %9s | %9s | %10s\n", "Engine", "Throughput", "p50 lat", "p99 lat", "Memory");
    printf("-------------------------|------------|-----------|-----------|-----------\n");
    printf("%-24s | %6.2f M/s | %6llu ns | %6llu ns | %6.2f MiB\n",
           "Std Ordered LOB (Agg-RB)", mops_rb,
           (unsigned long long)lat_rb[(OPS/16)/2], (unsigned long long)lat_rb[(OPS/16)*99/100],
           (double)rb_mem / (1024.0 * 1024.0));
    printf("%-24s | %6.2f M/s | %6llu ns | %6llu ns | %6.2f MiB  (%.2fx thru, %.2fx less RAM)\n",
           "simd-ostree AVX512-Agg", mops_bt,
           (unsigned long long)lat_bt[(OPS/16)/2], (unsigned long long)lat_bt[(OPS/16)*99/100],
           (double)bt_mem / (1024.0 * 1024.0), mops_bt / mops_rb, (double)rb_mem / (double)bt_mem);

    aggrb_destroy(&rb); osagg_destroy(&bt);
    free(prices); free(qtys); free(ev); free(lat_rb); free(lat_bt);
    return 0;
}
