#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <pthread.h>
#include <immintrin.h>
#include "os_btree_avx512_olc.h"

// Dynamic Median-Split Sharded AVX-512 OLC Order-Statistic B+Tree
// Solves key-skew collapse of static sharding: starts with 1 shard (or N initial shards) and
// dynamically splits any hot shard at its EXACT median key up to DYN_MAX_SHARDS = 64.
// Routing table split_keys[64] is searched branchlessly via 4x _mm512_cmple_epu32_mask + popcnt.

#define DYN_MAX_SHARDS 64

typedef struct __attribute__((aligned(64))) {
    _Atomic uint64_t dir_ver; // seqlock for directory updates (even=stable, odd=publishing)
    uint32_t num_shards;
    uint32_t split_threshold;
    uint8_t  pad0[48];

    uint32_t split_keys[DYN_MAX_SHARDS]; // 256B (4 cache lines), sorted ascending, padded with OLC_EMPTY
    OSBTOLC *shards[DYN_MAX_SHARDS];

    OSBTOLC *retired[DYN_MAX_SHARDS * 2];
    uint32_t retired_cnt;
    pthread_mutex_t split_lock;
} OSBTDynShard;

static inline OSBTOLC *dyn_new_shard(void) {
    OSBTOLC *s = (OSBTOLC *)aligned_alloc(64, (sizeof(OSBTOLC) + 63u) & ~(size_t)63u);
    olc_init(s);
    return s;
}

static inline void dynshard_init(OSBTDynShard *t, uint32_t split_threshold) {
    memset(t, 0, sizeof(*t));
    pthread_mutex_init(&t->split_lock, NULL);
    atomic_init(&t->dir_ver, 0);
    t->split_threshold = split_threshold ? split_threshold : 32768u;
    for (int i = 0; i < DYN_MAX_SHARDS; ++i) t->split_keys[i] = OLC_EMPTY;
    t->shards[0] = dyn_new_shard();
    t->num_shards = 1;
}

static inline void dynshard_destroy(OSBTDynShard *t) {
    for (uint32_t i = 0; i < t->num_shards; ++i) { olc_destroy(t->shards[i]); free(t->shards[i]); }
    for (uint32_t i = 0; i < t->retired_cnt; ++i) { olc_destroy(t->retired[i]); free(t->retired[i]); }
    pthread_mutex_destroy(&t->split_lock);
    memset(t, 0, sizeof(*t));
}

// Branchless 64-way AVX-512 routing over split_keys[64] (4x zmm)
static inline uint32_t dyn_route_key(const uint32_t *split_keys, uint32_t key) {
    __m512i vk = _mm512_set1_epi32((int)key);
    uint32_t m0 = _mm512_cmple_epu32_mask(_mm512_load_si512(split_keys), vk);
    uint32_t m1 = _mm512_cmple_epu32_mask(_mm512_load_si512(split_keys + 16), vk);
    uint32_t m2 = _mm512_cmple_epu32_mask(_mm512_load_si512(split_keys + 32), vk);
    uint32_t m3 = _mm512_cmple_epu32_mask(_mm512_load_si512(split_keys + 48), vk);
    return (uint32_t)_mm_popcnt_u64(((uint64_t)m3 << 48) | ((uint64_t)m2 << 32) | ((uint64_t)m1 << 16) | (uint64_t)m0);
}

static inline uint32_t dynshard_size(const OSBTDynShard *t) {
restart:
    uint64_t dv = atomic_load_explicit(&t->dir_ver, memory_order_acquire);
    if (dv & 1u) { _mm_pause(); goto restart; }
    uint32_t n = t->num_shards;
    uint32_t sum = 0;
    for (uint32_t i = 0; i < n; ++i) sum += atomic_load_explicit(&t->shards[i]->size, memory_order_relaxed);
    atomic_thread_fence(memory_order_acquire);
    if (atomic_load_explicit(&t->dir_ver, memory_order_relaxed) != dv) { _mm_pause(); goto restart; }
    return sum;
}

static inline void dynshard_maybe_split(OSBTDynShard *t, uint32_t target_idx) {
    if (pthread_mutex_trylock(&t->split_lock) != 0) return;
    if (t->num_shards >= DYN_MAX_SHARDS || target_idx >= t->num_shards) {
        pthread_mutex_unlock(&t->split_lock);
        return;
    }
    OSBTOLC *old = t->shards[target_idx];
    pthread_mutex_lock(&old->write_lock);
    uint32_t sz = atomic_load_explicit(&old->size, memory_order_relaxed);
    if (atomic_load_explicit(&old->retired, memory_order_relaxed) || sz < t->split_threshold || sz < 64) {
        pthread_mutex_unlock(&old->write_lock);
        pthread_mutex_unlock(&t->split_lock);
        return;
    }

    // Collect all sorted keys in O(sz) sequential leaf scan
    uint32_t *buf = (uint32_t *)malloc((size_t)sz * sizeof(uint32_t));
    uint64_t meta = atomic_load_explicit(&old->root_meta, memory_order_relaxed);
    uint32_t pos = 0;
    olc_collect_rec(old, (uint32_t)meta, 0, (uint32_t)(meta >> 32), buf, &pos);

    uint32_t mid = pos / 2;
    uint32_t med_key = buf[mid];

    OSBTOLC *L = dyn_new_shard();
    OSBTOLC *R = dyn_new_shard();
    for (uint32_t i = 0; i < mid; ++i) osbt_olc_insert(L, buf[i]);
    for (uint32_t i = mid; i < pos; ++i) osbt_olc_insert(R, buf[i]);
    free(buf);

    // Retire old shard (readers already in old finish safely; writers see retired=true and re-route)
    atomic_store_explicit(&old->retired, true, memory_order_release);

    // Publish new split_keys + shards atomically under dir_ver seqlock
    uint64_t dv = atomic_fetch_add_explicit(&t->dir_ver, 1, memory_order_acq_rel);
    uint32_t n = t->num_shards;
    for (int i = (int)n - 1; i > (int)target_idx; --i) t->shards[i + 1] = t->shards[i];
    t->shards[target_idx] = L;
    t->shards[target_idx + 1] = R;
    for (int i = (int)n - 2; i >= (int)target_idx; --i) t->split_keys[i + 1] = t->split_keys[i];
    t->split_keys[target_idx] = med_key;
    t->num_shards = n + 1;
    t->retired[t->retired_cnt++] = old;
    atomic_store_explicit(&t->dir_ver, dv + 2, memory_order_release);

    pthread_mutex_unlock(&old->write_lock);
    pthread_mutex_unlock(&t->split_lock);
}

static inline bool dynshard_insert(OSBTDynShard *t, uint32_t key) {
    for (;;) {
        uint64_t dv = atomic_load_explicit(&t->dir_ver, memory_order_acquire);
        if (dv & 1u) { _mm_pause(); continue; }
        uint32_t s = dyn_route_key(t->split_keys, key);
        OSBTOLC *sh = t->shards[s];
        uint32_t n = t->num_shards;
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&t->dir_ver, memory_order_relaxed) != dv) continue;

        int rc = osbt_olc_insert_ex(sh, key);
        if (rc == -1) continue; // shard was retired mid-flight -> re-route!
        if (rc == 1 && n < DYN_MAX_SHARDS && atomic_load_explicit(&sh->size, memory_order_relaxed) >= t->split_threshold) {
            dynshard_maybe_split(t, s);
        }
        return rc == 1;
    }
}

static inline bool dynshard_erase(OSBTDynShard *t, uint32_t key) {
    for (;;) {
        uint64_t dv = atomic_load_explicit(&t->dir_ver, memory_order_acquire);
        if (dv & 1u) { _mm_pause(); continue; }
        uint32_t s = dyn_route_key(t->split_keys, key);
        OSBTOLC *sh = t->shards[s];
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&t->dir_ver, memory_order_relaxed) != dv) continue;

        int rc = osbt_olc_erase_ex(sh, key);
        if (rc == -1) continue;
        return rc == 1;
    }
}

static inline bool dynshard_contains(const OSBTDynShard *t, uint32_t key) {
restart:
    uint64_t dv = atomic_load_explicit(&t->dir_ver, memory_order_acquire);
    if (dv & 1u) { _mm_pause(); goto restart; }
    uint32_t s = dyn_route_key(t->split_keys, key);
    const OSBTOLC *sh = t->shards[s];
    atomic_thread_fence(memory_order_acquire);
    if (atomic_load_explicit(&t->dir_ver, memory_order_relaxed) != dv) { _mm_pause(); goto restart; }
    return osbt_olc_contains(sh, key);
}

static inline uint32_t dynshard_rank(const OSBTDynShard *t, uint32_t key) {
restart:
    uint64_t dv = atomic_load_explicit(&t->dir_ver, memory_order_acquire);
    if (dv & 1u) { _mm_pause(); goto restart; }
    uint32_t s = dyn_route_key(t->split_keys, key);
    uint32_t r = 0;
    for (uint32_t i = 0; i < s; ++i) r += atomic_load_explicit(&t->shards[i]->size, memory_order_relaxed);
    const OSBTOLC *sh = t->shards[s];
    atomic_thread_fence(memory_order_acquire);
    if (atomic_load_explicit(&t->dir_ver, memory_order_relaxed) != dv) { _mm_pause(); goto restart; }
    return r + osbt_olc_rank(sh, key);
}

static inline uint32_t dynshard_select(const OSBTDynShard *t, uint32_t k) {
    for (int attempt = 0; attempt < 4; ++attempt) {
        uint64_t dv = atomic_load_explicit(&t->dir_ver, memory_order_acquire);
        if (dv & 1u) { _mm_pause(); continue; }
        uint32_t n = t->num_shards;
        uint32_t rem = k;
        const OSBTOLC *target = NULL;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t sz = atomic_load_explicit(&t->shards[i]->size, memory_order_relaxed);
            if (rem < sz) { target = t->shards[i]; break; }
            rem -= sz;
        }
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&t->dir_ver, memory_order_relaxed) != dv) continue;
        if (!target) return OLC_EMPTY;
        uint32_t ans = osbt_olc_select(target, rem);
        if (ans != OLC_EMPTY) return ans;
    }
    return OLC_EMPTY;
}

static inline void dynshard_select_batch(const OSBTDynShard *t, const uint32_t *ks, uint32_t *out, uint32_t count) {
    uint32_t n;
    uint32_t pref[DYN_MAX_SHARDS];
    const OSBTOLC *sh_snap[DYN_MAX_SHARDS];
    for (;;) {
        uint64_t dv = atomic_load_explicit(&t->dir_ver, memory_order_acquire);
        if (dv & 1u) { _mm_pause(); continue; }
        n = t->num_shards;
        uint32_t acc = 0;
        for (uint32_t i = 0; i < n; ++i) {
            sh_snap[i] = t->shards[i];
            acc += atomic_load_explicit(&sh_snap[i]->size, memory_order_relaxed);
            pref[i] = acc;
        }
        for (uint32_t i = n; i < DYN_MAX_SHARDS; ++i) pref[i] = OLC_EMPTY;
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&t->dir_ver, memory_order_relaxed) == dv) break;
    }

    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t sid[16], cur[16], h[16], rem[16];
        uint64_t ver[16];
        uint16_t retry = 0;
        uint32_t max_h = 0;

        for (int b = 0; b < 16; ++b) {
            uint32_t k = ks[i + b];
            uint32_t s = dyn_route_key(pref, k);
            if (s >= n) { sid[b]=0; cur[b]=0; h[b]=0; rem[b]=0; retry |= (uint16_t)(1u << b); continue; }
            sid[b] = s;
            rem[b] = k - (s ? pref[s - 1] : 0u);
            uint64_t meta = atomic_load_explicit(&sh_snap[s]->root_meta, memory_order_acquire);
            cur[b] = (uint32_t)meta; h[b] = (uint32_t)(meta >> 32);
            if (h[b] > max_h) max_h = h[b];
            if (h[b] == 0) { retry |= (uint16_t)(1u << b); }
            else {
                const OSBTOLCInternal *rn = olc_int_ptr(sh_snap[s], cur[b]);
                uint64_t rv = atomic_load_explicit(&rn->version, memory_order_acquire);
                if ((rv & 1u) || atomic_load_explicit(&sh_snap[s]->root_meta, memory_order_acquire) != meta) retry |= (uint16_t)(1u << b);
                else ver[b] = rv;
            }
        }
        for (uint32_t d = 0; d < max_h; ++d) {
            for (int b = 0; b < 16; ++b) {
                if ((retry & (1u << b)) || d >= h[b]) continue;
                const OSBTOLC *sh = sh_snap[sid[b]];
                const OSBTOLCInternal *node = olc_int_ptr(sh, cur[b]);
                uint32_t idx = olc_ub32(node->prefix, _mm512_set1_epi32((int)rem[b]));
                if (idx >= 32 || node->prefix[idx] == OLC_EMPTY) { retry |= (uint16_t)(1u << b); continue; }
                uint32_t prev = node->prefix[(idx - 1u) & 31u];
                uint32_t nxt = node->children[idx];
                atomic_thread_fence(memory_order_acquire);
                if (atomic_load_explicit(&node->version, memory_order_relaxed) != ver[b]) { retry |= (uint16_t)(1u << b); continue; }
                rem[b] -= idx ? prev : 0u;
                cur[b] = nxt;
                if (d + 1 == h[b]) {
                    const char *p = (const char *)olc_leaf_ptr(sh, nxt);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64 + (rem[b] >= 16 ? 64 : 0), _MM_HINT_T0);
                } else {
                    const char *p = (const char *)olc_int_ptr(sh, nxt);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                    _mm_prefetch(p + 256, _MM_HINT_T0);
                    _mm_prefetch(p + 320, _MM_HINT_T0);
                }
            }
            for (int b = 0; b < 16; ++b) {
                if ((retry & (1u << b)) || d + 1 >= h[b]) continue;
                const OSBTOLCInternal *cn = olc_int_ptr(sh_snap[sid[b]], cur[b]);
                uint64_t cv = atomic_load_explicit(&cn->version, memory_order_acquire);
                if (cv & 1u) retry |= (uint16_t)(1u << b);
                else ver[b] = cv;
            }
        }
        for (int b = 0; b < 16; ++b) {
            if (retry & (1u << b)) { out[i + b] = dynshard_select(t, ks[i + b]); continue; }
            const OSBTOLCLeaf *leaf = olc_leaf_ptr(sh_snap[sid[b]], cur[b]);
            uint64_t lv = atomic_load_explicit(&leaf->version, memory_order_acquire);
            if (lv & 1u) { out[i + b] = dynshard_select(t, ks[i + b]); continue; }
            uint32_t ans = (rem[b] < 32) ? leaf->keys[rem[b]] : OLC_EMPTY;
            atomic_thread_fence(memory_order_acquire);
            if (atomic_load_explicit(&leaf->version, memory_order_relaxed) != lv) out[i + b] = dynshard_select(t, ks[i + b]);
            else out[i + b] = ans;
        }
    }
    for (; i < count; ++i) out[i] = dynshard_select(t, ks[i]);
}
