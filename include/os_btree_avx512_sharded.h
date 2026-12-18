#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdatomic.h>
#include "os_btree_avx512_olc.h"

// 16-Shard Range-Partitioned Concurrent AVX-512 OLC Order-Statistic B+Tree
// Keyspace [0, UINT32_MAX) partitioned by top 4 bits (key >> 28) into 16 independent OLC subtrees.
// - Writers on different shards touch ZERO shared cache lines -> scalable writes across cores!
// - Interleaved Batched Prefetch (B=16) descends all 16 shard subtrees simultaneously level-by-level.
// - Consistency: per-shard ops are linearizable; cross-shard rank/select sums per-shard atomic sizes
//   (eventually consistent under concurrent writes, exact once quiesced).

#define OSBT_NUM_SHARDS 16

typedef struct __attribute__((aligned(64))) {
    OSBTOLC shards[OSBT_NUM_SHARDS];
} OSBTShardedOLC;

static inline void sharded_olc_init(OSBTShardedOLC *t) {
    for (int i = 0; i < OSBT_NUM_SHARDS; ++i) olc_init(&t->shards[i]);
}

static inline void sharded_olc_destroy(OSBTShardedOLC *t) {
    for (int i = 0; i < OSBT_NUM_SHARDS; ++i) olc_destroy(&t->shards[i]);
}

static inline uint32_t sharded_olc_size(const OSBTShardedOLC *t) {
    uint32_t s = 0;
    for (int i = 0; i < OSBT_NUM_SHARDS; ++i) {
        s += atomic_load_explicit(&t->shards[i].size, memory_order_relaxed);
    }
    return s;
}

static inline bool sharded_olc_contains(const OSBTShardedOLC *t, uint32_t key) {
    return osbt_olc_contains(&t->shards[key >> 28], key);
}

static inline bool sharded_olc_insert(OSBTShardedOLC *t, uint32_t key) {
    return osbt_olc_insert(&t->shards[key >> 28], key);
}

static inline bool sharded_olc_erase(OSBTShardedOLC *t, uint32_t key) {
    return osbt_olc_erase(&t->shards[key >> 28], key);
}

static inline uint32_t sharded_olc_rank(const OSBTShardedOLC *t, uint32_t key) {
    uint32_t s = key >> 28;
    uint32_t r = 0;
    for (uint32_t i = 0; i < s; ++i) {
        r += atomic_load_explicit(&t->shards[i].size, memory_order_relaxed);
    }
    return r + osbt_olc_rank(&t->shards[s], key);
}

static inline uint32_t sharded_olc_select(const OSBTShardedOLC *t, uint32_t k) {
    for (int attempt = 0; attempt < 4; ++attempt) {
        uint32_t rem = k;
        for (int i = 0; i < OSBT_NUM_SHARDS; ++i) {
            uint32_t sz = atomic_load_explicit(&t->shards[i].size, memory_order_relaxed);
            if (rem < sz) {
                uint32_t ans = osbt_olc_select(&t->shards[i], rem);
                if (ans != OLC_EMPTY) return ans;
                break;
            }
            rem -= sz;
        }
        if (attempt == 0) {
            if (k >= sharded_olc_size(t)) return OLC_EMPTY;
        }
    }
    return OLC_EMPTY;
}

// True level-interleaved batched prefetch across all 16 shards (B = 16)
static inline void sharded_olc_contains_batch(const OSBTShardedOLC *t, const uint32_t *keys, uint8_t *out, uint32_t count) {
    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t sid[16], cur[16], h[16];
        uint64_t ver[16];
        __m512i vk[16];
        uint16_t retry = 0;
        uint32_t max_h = 0;

        for (int b = 0; b < 16; ++b) {
            uint32_t k = keys[i + b];
            uint32_t s = k >> 28;
            sid[b] = s;
            vk[b] = _mm512_set1_epi32((int)k);
            uint64_t meta = atomic_load_explicit(&t->shards[s].root_meta, memory_order_acquire);
            cur[b] = (uint32_t)meta;
            h[b] = (uint32_t)(meta >> 32);
            if (h[b] > max_h) max_h = h[b];
            if (h[b] == 0) {
                retry |= (uint16_t)(1u << b);
            } else {
                const OSBTOLCInternal *rn = olc_int_ptr(&t->shards[s], cur[b]);
                uint64_t rv = atomic_load_explicit(&rn->version, memory_order_acquire);
                if ((rv & 1u) || atomic_load_explicit(&t->shards[s].root_meta, memory_order_acquire) != meta) {
                    retry |= (uint16_t)(1u << b);
                } else {
                    ver[b] = rv;
                }
            }
        }

        for (uint32_t d = 0; d < max_h; ++d) {
            for (int b = 0; b < 16; ++b) {
                if ((retry & (1u << b)) || d >= h[b]) continue;
                const OSBTOLC *sh = &t->shards[sid[b]];
                const OSBTOLCInternal *node = olc_int_ptr(sh, cur[b]);
                uint32_t idx = olc_ub32(node->keys, vk[b]);
                uint32_t nxt = node->children[idx];
                atomic_thread_fence(memory_order_acquire);
                if (atomic_load_explicit(&node->version, memory_order_relaxed) != ver[b]) {
                    retry |= (uint16_t)(1u << b);
                    continue;
                }
                cur[b] = nxt;
                if (d + 1 == h[b]) {
                    const char *p = (const char *)olc_leaf_ptr(sh, nxt);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64, _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                } else {
                    const char *p = (const char *)olc_int_ptr(sh, nxt);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64, _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                    _mm_prefetch(p + 320, _MM_HINT_T0);
                }
            }
            for (int b = 0; b < 16; ++b) {
                if ((retry & (1u << b)) || d + 1 >= h[b]) continue;
                const OSBTOLCInternal *cn = olc_int_ptr(&t->shards[sid[b]], cur[b]);
                uint64_t cv = atomic_load_explicit(&cn->version, memory_order_acquire);
                if (cv & 1u) retry |= (uint16_t)(1u << b);
                else ver[b] = cv;
            }
        }

        for (int b = 0; b < 16; ++b) {
            if (retry & (1u << b)) { out[i + b] = (uint8_t)sharded_olc_contains(t, keys[i + b]); continue; }
            const OSBTOLCLeaf *leaf = olc_leaf_ptr(&t->shards[sid[b]], cur[b]);
            uint64_t lv = atomic_load_explicit(&leaf->version, memory_order_acquire);
            if (lv & 1u) { out[i + b] = (uint8_t)sharded_olc_contains(t, keys[i + b]); continue; }
            __mmask16 e0 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys), vk[b]);
            __mmask16 e1 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys + 16), vk[b]);
            atomic_thread_fence(memory_order_acquire);
            if (atomic_load_explicit(&leaf->version, memory_order_relaxed) != lv) out[i + b] = (uint8_t)sharded_olc_contains(t, keys[i + b]);
            else out[i + b] = ((e0 | e1) != 0);
        }
    }
    for (; i < count; ++i) out[i] = (uint8_t)sharded_olc_contains(t, keys[i]);
}

static inline void sharded_olc_rank_batch(const OSBTShardedOLC *t, const uint32_t *keys, uint32_t *out, uint32_t count) {
    uint32_t pref[16], acc = 0;
    for (int s = 0; s < 16; ++s) { pref[s] = acc; acc += atomic_load_explicit(&t->shards[s].size, memory_order_relaxed); }

    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t sid[16], cur[16], h[16], r[16];
        uint64_t ver[16];
        __m512i vk[16];
        uint16_t retry = 0;
        uint32_t max_h = 0;

        for (int b = 0; b < 16; ++b) {
            uint32_t k = keys[i + b];
            uint32_t s = k >> 28;
            sid[b] = s;
            r[b] = pref[s];
            vk[b] = _mm512_set1_epi32((int)k);
            uint64_t meta = atomic_load_explicit(&t->shards[s].root_meta, memory_order_acquire);
            cur[b] = (uint32_t)meta;
            h[b] = (uint32_t)(meta >> 32);
            if (h[b] > max_h) max_h = h[b];
            if (h[b] == 0) {
                retry |= (uint16_t)(1u << b);
            } else {
                const OSBTOLCInternal *rn = olc_int_ptr(&t->shards[s], cur[b]);
                uint64_t rv = atomic_load_explicit(&rn->version, memory_order_acquire);
                if ((rv & 1u) || atomic_load_explicit(&t->shards[s].root_meta, memory_order_acquire) != meta) retry |= (uint16_t)(1u << b);
                else ver[b] = rv;
            }
        }

        for (uint32_t d = 0; d < max_h; ++d) {
            for (int b = 0; b < 16; ++b) {
                if ((retry & (1u << b)) || d >= h[b]) continue;
                const OSBTOLC *sh = &t->shards[sid[b]];
                const OSBTOLCInternal *node = olc_int_ptr(sh, cur[b]);
                uint32_t idx = olc_ub32(node->keys, vk[b]);
                uint32_t prev = node->prefix[(idx - 1u) & 31u];
                uint32_t nxt = node->children[idx];
                atomic_thread_fence(memory_order_acquire);
                if (atomic_load_explicit(&node->version, memory_order_relaxed) != ver[b]) { retry |= (uint16_t)(1u << b); continue; }
                r[b] += idx ? prev : 0u;
                cur[b] = nxt;
                if (d + 1 == h[b]) {
                    const char *p = (const char *)olc_leaf_ptr(sh, nxt);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64, _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                } else {
                    const char *p = (const char *)olc_int_ptr(sh, nxt);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                    _mm_prefetch(p + 320, _MM_HINT_T0);
                }
            }
            for (int b = 0; b < 16; ++b) {
                if ((retry & (1u << b)) || d + 1 >= h[b]) continue;
                const OSBTOLCInternal *cn = olc_int_ptr(&t->shards[sid[b]], cur[b]);
                uint64_t cv = atomic_load_explicit(&cn->version, memory_order_acquire);
                if (cv & 1u) retry |= (uint16_t)(1u << b);
                else ver[b] = cv;
            }
        }

        for (int b = 0; b < 16; ++b) {
            if (retry & (1u << b)) { out[i + b] = sharded_olc_rank(t, keys[i + b]); continue; }
            const OSBTOLCLeaf *leaf = olc_leaf_ptr(&t->shards[sid[b]], cur[b]);
            uint64_t lv = atomic_load_explicit(&leaf->version, memory_order_acquire);
            if (lv & 1u) { out[i + b] = sharded_olc_rank(t, keys[i + b]); continue; }
            uint32_t lr = olc_lb32(leaf->keys, vk[b]);
            atomic_thread_fence(memory_order_acquire);
            if (atomic_load_explicit(&leaf->version, memory_order_relaxed) != lv) out[i + b] = sharded_olc_rank(t, keys[i + b]);
            else out[i + b] = r[b] + lr;
        }
    }
    for (; i < count; ++i) out[i] = sharded_olc_rank(t, keys[i]);
}

static inline void sharded_olc_select_batch(const OSBTShardedOLC *t, const uint32_t *ks, uint32_t *out, uint32_t count) {
    uint32_t pref[16], acc = 0;
    for (int s = 0; s < 16; ++s) { acc += atomic_load_explicit(&t->shards[s].size, memory_order_relaxed); pref[s] = acc; }
    __m512i vpref = _mm512_loadu_si512(pref);

    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t sid[16], cur[16], h[16], rem[16];
        uint64_t ver[16];
        uint16_t retry = 0;
        uint32_t max_h = 0;

        for (int b = 0; b < 16; ++b) {
            uint32_t k = ks[i + b];
            uint32_t s = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(vpref, _mm512_set1_epi32((int)k)));
            if (s >= 16) {
                sid[b] = 0; cur[b] = 0; h[b] = 0; rem[b] = 0;
                retry |= (uint16_t)(1u << b);
                continue;
            }
            sid[b] = s;
            rem[b] = k - (s ? pref[s - 1] : 0u);
            uint64_t meta = atomic_load_explicit(&t->shards[s].root_meta, memory_order_acquire);
            cur[b] = (uint32_t)meta;
            h[b] = (uint32_t)(meta >> 32);
            if (h[b] > max_h) max_h = h[b];
            if (h[b] == 0) {
                retry |= (uint16_t)(1u << b);
            } else {
                const OSBTOLCInternal *rn = olc_int_ptr(&t->shards[s], cur[b]);
                uint64_t rv = atomic_load_explicit(&rn->version, memory_order_acquire);
                if ((rv & 1u) || atomic_load_explicit(&t->shards[s].root_meta, memory_order_acquire) != meta) retry |= (uint16_t)(1u << b);
                else ver[b] = rv;
            }
        }

        for (uint32_t d = 0; d < max_h; ++d) {
            for (int b = 0; b < 16; ++b) {
                if ((retry & (1u << b)) || d >= h[b]) continue;
                const OSBTOLC *sh = &t->shards[sid[b]];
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
                const OSBTOLCInternal *cn = olc_int_ptr(&t->shards[sid[b]], cur[b]);
                uint64_t cv = atomic_load_explicit(&cn->version, memory_order_acquire);
                if (cv & 1u) retry |= (uint16_t)(1u << b);
                else ver[b] = cv;
            }
        }

        for (int b = 0; b < 16; ++b) {
            if (retry & (1u << b)) { out[i + b] = sharded_olc_select(t, ks[i + b]); continue; }
            const OSBTOLCLeaf *leaf = olc_leaf_ptr(&t->shards[sid[b]], cur[b]);
            uint64_t lv = atomic_load_explicit(&leaf->version, memory_order_acquire);
            if (lv & 1u) { out[i + b] = sharded_olc_select(t, ks[i + b]); continue; }
            uint32_t ans = (rem[b] < 32) ? leaf->keys[rem[b]] : OLC_EMPTY;
            atomic_thread_fence(memory_order_acquire);
            if (atomic_load_explicit(&leaf->version, memory_order_relaxed) != lv) out[i + b] = sharded_olc_select(t, ks[i + b]);
            else out[i + b] = ans;
        }
    }
    for (; i < count; ++i) out[i] = sharded_olc_select(t, ks[i]);
}
