#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
#include "os_btree_avx512_u64.h"
#include "os_rbtree_u64.h"

static uint64_t rng_s = 0x2026121864646464ULL;
static inline uint64_t rng64(void) {
    uint64_t x = rng_s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_s = x;
    return x * 2685821657736338717ULL;
}

int main(void) {
    OSBT64AVX512 bt; osbt64_init(&bt);
    OSRB64Tree rb; osrb64_init(&rb);
    uint64_t ops = 0;

    // Edge cases: 0, 1, high 64-bit composite keys, UINT64_MAX - 1
    uint64_t edges[] = {0ULL, 1ULL, (1ULL << 32) | 42ULL, (0xFFFFFFFEULL << 32) | 999ULL, UINT64_MAX - 2ULL, UINT64_MAX - 1ULL};
    for (int i = 0; i < 6; ++i) {
        assert(osbt64_insert(&bt, edges[i]) == true);
        assert(osrb64_insert(&rb, edges[i]) == true);
        assert(osbt64_insert(&bt, edges[i]) == false);
        assert(osbt64_rank(&bt, edges[i]) == osrb64_rank(&rb, edges[i]));
        assert(osbt64_lower_bound(&bt, edges[i]) == osrb64_lower_bound(&rb, edges[i]));
        ops += 5;
    }
    for (int i = 0; i < 6; ++i) {
        assert(osbt64_erase(&bt, edges[i]) == true);
        assert(osrb64_erase(&rb, edges[i]) == true);
        ops += 2;
    }
    assert(bt.size == 0 && bt.height == 0);

    // 320,000 random ops with composite (score << 32) | uid keys
    for (int i = 0; i < 320000; ++i) {
        uint64_t r = rng64();
        uint64_t score = (r >> 32) % 200u;
        uint64_t uid = (r & 0xFFFFFFFFULL) % 250u;
        uint64_t k = (score << 32) | uid;
        uint32_t op = (uint32_t)((r >> 56) % 10u);
        if (op < 5) {
            assert(osbt64_insert(&bt, k) == osrb64_insert(&rb, k));
        } else if (op < 8) {
            assert(osbt64_erase(&bt, k) == osrb64_erase(&rb, k));
        } else {
            assert(osbt64_contains(&bt, k) == osrb64_contains(&rb, k));
            assert(osbt64_lower_bound(&bt, k) == osrb64_lower_bound(&rb, k));
            assert(osbt64_rank(&bt, k) == osrb64_rank(&rb, k));
            uint32_t qk = rb.size ? (uint32_t)(r % (rb.size + 2)) : 0;
            assert(osbt64_select(&bt, qk) == osrb64_select(&rb, qk));
        }
        ops++;
    }

    // Verify batch select
    uint32_t ks[100]; uint64_t out[100];
    for (uint32_t i = 0; i < 100; ++i) ks[i] = rb.size ? (i * 173u) % (rb.size + 3) : 0;
    osbt64_select_batch(&bt, ks, out, 100);
    for (uint32_t i = 0; i < 100; ++i) assert(out[i] == osrb64_select(&rb, ks[i]));
    ops += 100;

    // Sequential 20,000 ascending insert -> descending full erase to root collapse
    OSBT64AVX512 bt2; osbt64_init(&bt2);
    OSRB64Tree rb2; osrb64_init(&rb2);
    for (uint64_t i = 0; i < 20000; ++i) {
        uint64_t k = (i << 32) | (i * 7 + 1);
        assert(osbt64_insert(&bt2, k));
        assert(osrb64_insert(&rb2, k));
        ops++;
    }
    for (int i = 19999; i >= 0; --i) {
        uint64_t k = ((uint64_t)i << 32) | ((uint64_t)i * 7 + 1);
        assert(osbt64_erase(&bt2, k));
        assert(osrb64_erase(&rb2, k));
        ops++;
    }
    assert(bt2.size == 0 && bt2.height == 0);

    osbt64_destroy(&bt); osrb64_destroy(&rb);
    osbt64_destroy(&bt2); osrb64_destroy(&rb2);
    printf("FUZZ_U64 PASS: %llu verified operations, 0 mismatches!\n", (unsigned long long)ops);
    return 0;
}
