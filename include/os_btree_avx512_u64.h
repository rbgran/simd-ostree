#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <immintrin.h>
#include "simd_ostree_alloc.h"

// Native 64-Bit Key (uint64_t) 16-Wide Cache-Line-Native AVX-512 Order-Statistic B+Tree
// Leaf:     128 bytes (2 cache lines, 16 x uint64_t keys, 0 metadata bytes)
// Internal: 256 bytes (4 cache lines: keys[16] (128B), prefix[16] (64B), children[16] (64B))
// Uses AVX-512F vpexpandq / vpcompressq and 2x _mm512_cmple_epu64_mask.

#define OSBT64_EMPTY UINT64_MAX
#define OSBT64_EMPTY32 UINT32_MAX
#define OSBT64_MAX_LEAF 16
#define OSBT64_MIN_LEAF 6
#define OSBT64_MAX_CHILDREN 16
#define OSBT64_MIN_CHILDREN 6
#define OSBT64_MAX_HEIGHT 16

typedef struct __attribute__((aligned(64))) {
    uint64_t keys[16];
} OSBT64Leaf;

typedef struct __attribute__((aligned(64))) {
    uint64_t keys[16];     // 128B (2 cache lines)
    uint32_t prefix[16];   // 64B  (1 cache line)
    uint32_t children[16]; // 64B  (1 cache line)
} OSBT64Internal;

typedef struct {
    OSBT64Leaf *leaves;
    size_t leaf_mapped;
    uint32_t leaf_cap, leaf_used;
    uint32_t *leaf_free;
    uint32_t leaf_free_len, leaf_free_cap;

    OSBT64Internal *internals;
    size_t internal_mapped;
    uint32_t internal_cap, internal_used;
    uint32_t *internal_free;
    uint32_t internal_free_len, internal_free_cap;

    uint32_t root;
    uint32_t height;
    uint32_t size;
    uint32_t leftmost_leaf;
    uint32_t rightmost_leaf;
} OSBT64AVX512;

static inline uint32_t osbt64_alloc_leaf(OSBT64AVX512 *t) {
    uint32_t id;
    if (t->leaf_free_len > 0) {
        id = t->leaf_free[--t->leaf_free_len];
    } else {
        if (t->leaf_used == t->leaf_cap) {
            uint32_t nc = t->leaf_cap ? t->leaf_cap * 2 : 64;
            size_t new_mapped = 0;
            OSBT64Leaf *nl = (OSBT64Leaf *)simd_ostree_alloc_pool((size_t)nc * sizeof(OSBT64Leaf), &new_mapped);
            if (t->leaves) {
                memcpy(nl, t->leaves, (size_t)t->leaf_cap * sizeof(OSBT64Leaf));
                simd_ostree_free_pool(t->leaves, t->leaf_mapped);
            }
            t->leaves = nl;
            t->leaf_mapped = new_mapped;
            t->leaf_cap = nc;
        }
        id = t->leaf_used++;
    }
    __m512i vmax = _mm512_set1_epi64((long long)OSBT64_EMPTY);
    _mm512_store_si512(t->leaves[id].keys, vmax);
    _mm512_store_si512(t->leaves[id].keys + 8, vmax);
    return id;
}

static inline void osbt64_free_leaf(OSBT64AVX512 *t, uint32_t id) {
    if (t->leaf_free_len == t->leaf_free_cap) {
        uint32_t nc = t->leaf_free_cap ? t->leaf_free_cap * 2 : 64;
        t->leaf_free = (uint32_t *)realloc(t->leaf_free, (size_t)nc * sizeof(uint32_t));
        t->leaf_free_cap = nc;
    }
    t->leaf_free[t->leaf_free_len++] = id;
}

static inline uint32_t osbt64_alloc_internal(OSBT64AVX512 *t) {
    uint32_t id;
    if (t->internal_free_len > 0) {
        id = t->internal_free[--t->internal_free_len];
    } else {
        if (t->internal_used == t->internal_cap) {
            uint32_t nc = t->internal_cap ? t->internal_cap * 2 : 16;
            size_t new_mapped = 0;
            OSBT64Internal *ni = (OSBT64Internal *)simd_ostree_alloc_pool((size_t)nc * sizeof(OSBT64Internal), &new_mapped);
            if (t->internals) {
                memcpy(ni, t->internals, (size_t)t->internal_cap * sizeof(OSBT64Internal));
                simd_ostree_free_pool(t->internals, t->internal_mapped);
            }
            t->internals = ni;
            t->internal_mapped = new_mapped;
            t->internal_cap = nc;
        }
        id = t->internal_used++;
    }
    __m512i vmax64 = _mm512_set1_epi64((long long)OSBT64_EMPTY);
    __m512i vmax32 = _mm512_set1_epi32((int)OSBT64_EMPTY32);
    _mm512_store_si512(t->internals[id].keys, vmax64);
    _mm512_store_si512(t->internals[id].keys + 8, vmax64);
    _mm512_store_si512(t->internals[id].prefix, vmax32);
    _mm512_store_si512(t->internals[id].children, _mm512_setzero_si512());
    return id;
}

static inline void osbt64_free_internal(OSBT64AVX512 *t, uint32_t id) {
    if (t->internal_free_len == t->internal_free_cap) {
        uint32_t nc = t->internal_free_cap ? t->internal_free_cap * 2 : 16;
        t->internal_free = (uint32_t *)realloc(t->internal_free, (size_t)nc * sizeof(uint32_t));
        t->internal_free_cap = nc;
    }
    t->internal_free[t->internal_free_len++] = id;
}

static inline void osbt64_init(OSBT64AVX512 *t) {
    memset(t, 0, sizeof(*t));
    t->root = osbt64_alloc_leaf(t);
    t->leftmost_leaf = t->root;
    t->rightmost_leaf = t->root;
}

static inline void osbt64_destroy(OSBT64AVX512 *t) {
    simd_ostree_free_pool(t->leaves, t->leaf_mapped);
    simd_ostree_free_pool(t->internals, t->internal_mapped);
    free(t->leaf_free);
    free(t->internal_free);
    memset(t, 0, sizeof(*t));
}

static inline size_t osbt64_memory_bytes(const OSBT64AVX512 *t) {
    uint32_t ll = t->leaf_used - t->leaf_free_len;
    uint32_t li = t->internal_used - t->internal_free_len;
    return (size_t)ll * sizeof(OSBT64Leaf) + (size_t)li * sizeof(OSBT64Internal);
}

// 16-lane uint64_t AVX-512 primitives (2x zmm)
static inline uint32_t osbt64_ub16(const uint64_t *a, __m512i vkey) {
    __mmask8 m0 = _mm512_cmple_epu64_mask(_mm512_load_si512(a), vkey);
    __mmask8 m1 = _mm512_cmple_epu64_mask(_mm512_load_si512(a + 8), vkey);
    return (uint32_t)_mm_popcnt_u32(((uint32_t)m1 << 8) | (uint32_t)m0);
}

static inline uint32_t osbt64_lb16(const uint64_t *a, __m512i vkey) {
    __mmask8 m0 = _mm512_cmplt_epu64_mask(_mm512_load_si512(a), vkey);
    __mmask8 m1 = _mm512_cmplt_epu64_mask(_mm512_load_si512(a + 8), vkey);
    return (uint32_t)_mm_popcnt_u32(((uint32_t)m1 << 8) | (uint32_t)m0);
}

static inline uint32_t osbt64_cnt_u64(const uint64_t *a) {
    __m512i vmax = _mm512_set1_epi64((long long)OSBT64_EMPTY);
    __mmask8 m0 = _mm512_cmpneq_epu64_mask(_mm512_load_si512(a), vmax);
    __mmask8 m1 = _mm512_cmpneq_epu64_mask(_mm512_load_si512(a + 8), vmax);
    return (uint32_t)_mm_popcnt_u32(((uint32_t)m1 << 8) | (uint32_t)m0);
}

static inline uint32_t osbt64_cnt_u32(const uint32_t *a) {
    return (uint32_t)_mm_popcnt_u32(_mm512_cmpneq_epu32_mask(_mm512_load_si512(a), _mm512_set1_epi32((int)OSBT64_EMPTY32)));
}

static inline void osbt64_insert_u64(uint64_t *a, uint32_t pos, uint64_t val) {
    __m512i vhi = _mm512_load_si512(a + 8);
    if (pos < 8) {
        __m512i vlo = _mm512_load_si512(a);
        uint64_t carry = a[7];
        vlo = _mm512_mask_expand_epi64(_mm512_set1_epi64((long long)val), (__mmask8)~(1u << pos), vlo);
        vhi = _mm512_mask_expand_epi64(_mm512_set1_epi64((long long)carry), 0xFEu, vhi);
        _mm512_store_si512(a, vlo);
        _mm512_store_si512(a + 8, vhi);
    } else {
        vhi = _mm512_mask_expand_epi64(_mm512_set1_epi64((long long)val), (__mmask8)~(1u << (pos - 8)), vhi);
        _mm512_store_si512(a + 8, vhi);
    }
}

static inline void osbt64_erase_u64(uint64_t *a, uint32_t pos) {
    __m512i vhi = _mm512_load_si512(a + 8);
    __m512i vmax = _mm512_set1_epi64((long long)OSBT64_EMPTY);
    if (pos < 8) {
        __m512i vlo = _mm512_load_si512(a);
        uint64_t carry = a[8];
        vlo = _mm512_mask_compress_epi64(_mm512_set1_epi64((long long)carry), (__mmask8)~(1u << pos), vlo);
        vhi = _mm512_mask_compress_epi64(vmax, 0xFEu, vhi);
        _mm512_store_si512(a, vlo);
        _mm512_store_si512(a + 8, vhi);
    } else {
        vhi = _mm512_mask_compress_epi64(vmax, (__mmask8)~(1u << (pos - 8)), vhi);
        _mm512_store_si512(a + 8, vhi);
    }
}

static inline bool osbt64_contains(const OSBT64AVX512 *t, uint64_t key) {
    __m512i vkey = _mm512_set1_epi64((long long)key);
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBT64Internal *node = &t->internals[cur];
        cur = node->children[osbt64_ub16(node->keys, vkey)];
    }
    const OSBT64Leaf *leaf = &t->leaves[cur];
    __mmask8 e0 = _mm512_cmpeq_epu64_mask(_mm512_load_si512(leaf->keys), vkey);
    __mmask8 e1 = _mm512_cmpeq_epu64_mask(_mm512_load_si512(leaf->keys + 8), vkey);
    return (e0 | e1) != 0;
}

static inline uint64_t osbt64_lower_bound(const OSBT64AVX512 *t, uint64_t key) {
    __m512i vkey = _mm512_set1_epi64((long long)key);
    uint32_t cur = t->root, fb_node = OSBT64_EMPTY32, fb_child = 0, fb_depth = 0;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBT64Internal *node = &t->internals[cur];
        uint32_t idx = osbt64_ub16(node->keys, vkey);
        if (node->keys[idx] != OSBT64_EMPTY) { fb_node = cur; fb_child = idx + 1; fb_depth = d; }
        cur = node->children[idx];
    }
    const OSBT64Leaf *leaf = &t->leaves[cur];
    uint32_t pos = osbt64_lb16(leaf->keys, vkey);
    if (pos < 16 && leaf->keys[pos] != OSBT64_EMPTY) return leaf->keys[pos];
    if (fb_node == OSBT64_EMPTY32) return OSBT64_EMPTY;
    cur = t->internals[fb_node].children[fb_child];
    for (uint32_t d = fb_depth + 1; d < t->height; ++d) cur = t->internals[cur].children[0];
    return t->leaves[cur].keys[0];
}

static inline uint32_t osbt64_rank(const OSBT64AVX512 *t, uint64_t key) {
    __m512i vkey = _mm512_set1_epi64((long long)key);
    uint32_t cur = t->root, r = 0;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBT64Internal *node = &t->internals[cur];
        uint32_t idx = osbt64_ub16(node->keys, vkey);
        uint32_t prev = node->prefix[(idx - 1u) & 15u];
        r += idx ? prev : 0u;
        cur = node->children[idx];
    }
    return r + osbt64_lb16(t->leaves[cur].keys, vkey);
}

static inline uint64_t osbt64_select(const OSBT64AVX512 *t, uint32_t k) {
    if (k >= t->size) return OSBT64_EMPTY;
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBT64Internal *node = &t->internals[cur];
        uint32_t idx = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(_mm512_load_si512(node->prefix), _mm512_set1_epi32((int)k)));
        uint32_t prev = node->prefix[(idx - 1u) & 15u];
        k -= idx ? prev : 0u;
        cur = node->children[idx];
    }
    return t->leaves[cur].keys[k];
}

static inline void osbt64_select_batch(const OSBT64AVX512 *t, const uint32_t *ks, uint64_t *out, uint32_t count) {
    const uint32_t H = t->height, sz = t->size;
    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t cur[16], rem[16];
        for (int b = 0; b < 16; ++b) { cur[b] = t->root; rem[b] = ks[i + b]; }
        for (uint32_t d = 0; d < H; ++d) {
            bool next_is_leaf = (d + 1 == H);
            for (int b = 0; b < 16; ++b) {
                const OSBT64Internal *node = &t->internals[cur[b]];
                uint32_t idx = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(_mm512_load_si512(node->prefix), _mm512_set1_epi32((int)rem[b])));
                uint32_t prev = node->prefix[(idx - 1u) & 15u];
                rem[b] -= idx ? prev : 0u;
                uint32_t nxt = node->children[idx];
                cur[b] = nxt;
                if (next_is_leaf) {
                    const char *p = (const char *)&t->leaves[nxt];
                    _mm_prefetch(p + (rem[b] >= 8 ? 64 : 0), _MM_HINT_T0);
                } else {
                    const char *p = (const char *)&t->internals[nxt];
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                }
            }
        }
        for (int b = 0; b < 16; ++b) out[i + b] = (ks[i + b] < sz) ? t->leaves[cur[b]].keys[rem[b]] : OSBT64_EMPTY;
    }
    for (; i < count; ++i) out[i] = osbt64_select(t, ks[i]);
}

static inline uint32_t osbt64_rank_ex(const OSBT64AVX512 *t, uint64_t key, uint8_t *maybe_tie) {
    __m512i vkey = _mm512_set1_epi64((long long)key);
    uint32_t cur = t->root, r = 0;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBT64Internal *node = &t->internals[cur];
        uint32_t idx = osbt64_ub16(node->keys, vkey);
        uint32_t prev = node->prefix[(idx - 1u) & 15u];
        r += idx ? prev : 0u;
        cur = node->children[idx];
    }
    const OSBT64Leaf *leaf = &t->leaves[cur];
    uint32_t pos = osbt64_lb16(leaf->keys, vkey);
    uint32_t rk = r + pos;
    if (maybe_tie) {
        uint32_t bkt = (uint32_t)(key >> 32);
        bool left_ok = (rk == 0) || (pos > 0 && (uint32_t)(leaf->keys[pos - 1] >> 32) != bkt);
        bool right_ok = (rk + 1 >= t->size) || (pos + 1 < 16 && leaf->keys[pos + 1] != OSBT64_EMPTY && (uint32_t)(leaf->keys[pos + 1] >> 32) != bkt);
        *maybe_tie = (uint8_t)!(left_ok && right_ok);
    }
    return rk;
}

static inline void osbt64_rank_batch_ex(const OSBT64AVX512 *t, const uint64_t *keys, uint32_t *out, uint8_t *maybe_tie, uint32_t count) {
    const uint32_t H = t->height, sz = t->size;
    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t cur[16], rk[16];
        __m512i vkeys[16];
        for (int b = 0; b < 16; ++b) {
            cur[b] = t->root;
            rk[b] = 0;
            vkeys[b] = _mm512_set1_epi64((long long)keys[i + b]);
        }
        for (uint32_t d = 0; d < H; ++d) {
            bool next_is_leaf = (d + 1 == H);
            for (int b = 0; b < 16; ++b) {
                const OSBT64Internal *node = &t->internals[cur[b]];
                uint32_t idx = osbt64_ub16(node->keys, vkeys[b]);
                uint32_t prev = node->prefix[(idx - 1u) & 15u];
                rk[b] += idx ? prev : 0u;
                uint32_t nxt = node->children[idx];
                cur[b] = nxt;
                if (next_is_leaf) {
                    const char *p = (const char *)&t->leaves[nxt];
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64, _MM_HINT_T0);
                } else {
                    const char *p = (const char *)&t->internals[nxt];
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64, _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                }
            }
        }
        for (int b = 0; b < 16; ++b) {
            const OSBT64Leaf *leaf = &t->leaves[cur[b]];
            uint32_t pos = osbt64_lb16(leaf->keys, vkeys[b]);
            uint32_t r = rk[b] + pos;
            out[i + b] = r;
            if (maybe_tie) {
                uint32_t bkt = (uint32_t)(keys[i + b] >> 32);
                bool left_ok = (r == 0) || (pos > 0 && (uint32_t)(leaf->keys[pos - 1] >> 32) != bkt);
                bool right_ok = (r + 1 >= sz) || (pos + 1 < 16 && leaf->keys[pos + 1] != OSBT64_EMPTY && (uint32_t)(leaf->keys[pos + 1] >> 32) != bkt);
                maybe_tie[i + b] = (uint8_t)!(left_ok && right_ok);
            }
        }
    }
    for (; i < count; ++i) out[i] = osbt64_rank_ex(t, keys[i], maybe_tie ? &maybe_tie[i] : NULL);
}

static inline void osbt64_rank_batch(const OSBT64AVX512 *t, const uint64_t *keys, uint32_t *out, uint32_t count) {
    osbt64_rank_batch_ex(t, keys, out, NULL, count);
}

static inline void osbt64_select_batch_ex(const OSBT64AVX512 *t, const uint32_t *ks, uint64_t *out, uint8_t *maybe_tie, uint32_t count) {
    const uint32_t H = t->height, sz = t->size;
    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t cur[16], rem[16];
        for (int b = 0; b < 16; ++b) { cur[b] = t->root; rem[b] = ks[i + b]; }
        for (uint32_t d = 0; d < H; ++d) {
            bool next_is_leaf = (d + 1 == H);
            for (int b = 0; b < 16; ++b) {
                const OSBT64Internal *node = &t->internals[cur[b]];
                uint32_t idx = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(_mm512_load_si512(node->prefix), _mm512_set1_epi32((int)rem[b])));
                uint32_t prev = node->prefix[(idx - 1u) & 15u];
                rem[b] -= idx ? prev : 0u;
                uint32_t nxt = node->children[idx];
                cur[b] = nxt;
                if (next_is_leaf) {
                    const char *p = (const char *)&t->leaves[nxt];
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64, _MM_HINT_T0);
                } else {
                    const char *p = (const char *)&t->internals[nxt];
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                }
            }
        }
        for (int b = 0; b < 16; ++b) {
            uint32_t k_idx = ks[i + b];
            if (k_idx < sz) {
                const OSBT64Leaf *leaf = &t->leaves[cur[b]];
                uint32_t pos = rem[b];
                uint64_t val = leaf->keys[pos];
                out[i + b] = val;
                if (maybe_tie) {
                    uint32_t bkt = (uint32_t)(val >> 32);
                    bool left_ok = (k_idx == 0) || (pos > 0 && (uint32_t)(leaf->keys[pos - 1] >> 32) != bkt);
                    bool right_ok = (k_idx + 1 >= sz) || (pos + 1 < 16 && leaf->keys[pos + 1] != OSBT64_EMPTY && (uint32_t)(leaf->keys[pos + 1] >> 32) != bkt);
                    maybe_tie[i + b] = (uint8_t)!(left_ok && right_ok);
                }
            } else {
                out[i + b] = OSBT64_EMPTY;
                if (maybe_tie) maybe_tie[i + b] = 0;
            }
        }
    }
    for (; i < count; ++i) {
        uint32_t k_idx = ks[i];
        if (k_idx >= sz) {
            out[i] = OSBT64_EMPTY;
            if (maybe_tie) maybe_tie[i] = 0;
            continue;
        }
        uint32_t cur = t->root, rem = k_idx;
        for (uint32_t d = 0; d < H; ++d) {
            const OSBT64Internal *node = &t->internals[cur];
            uint32_t idx = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(_mm512_load_si512(node->prefix), _mm512_set1_epi32((int)rem)));
            uint32_t prev = node->prefix[(idx - 1u) & 15u];
            rem -= idx ? prev : 0u;
            cur = node->children[idx];
        }
        const OSBT64Leaf *leaf = &t->leaves[cur];
        uint64_t val = leaf->keys[rem];
        out[i] = val;
        if (maybe_tie) {
            uint32_t bkt = (uint32_t)(val >> 32);
            bool left_ok = (k_idx == 0) || (rem > 0 && (uint32_t)(leaf->keys[rem - 1] >> 32) != bkt);
            bool right_ok = (k_idx + 1 >= sz) || (rem + 1 < 16 && leaf->keys[rem + 1] != OSBT64_EMPTY && (uint32_t)(leaf->keys[rem + 1] >> 32) != bkt);
            maybe_tie[i] = (uint8_t)!(left_ok && right_ok);
        }
    }
}

static inline uint64_t osbt64_min(const OSBT64AVX512 *t) {
    return t->size ? t->leaves[t->leftmost_leaf].keys[0] : OSBT64_EMPTY;
}

static inline uint64_t osbt64_max(const OSBT64AVX512 *t) {
    if (!t->size) return OSBT64_EMPTY;
    const OSBT64Leaf *lf = &t->leaves[t->rightmost_leaf];
    return lf->keys[osbt64_cnt_u64(lf->keys) - 1u];
}

/* Copy cnt consecutive sorted keys starting at 0-based rank lo.
 * Uses O(1) leftmost_leaf shortcut when lo == 0, and leaf-at-a-time copying thereafter. */
static inline void osbt64_copy_slice(const OSBT64AVX512 *t, uint32_t lo, uint32_t cnt, uint64_t *out) {
    if (cnt == 0 || lo >= t->size) return;
    if (lo + cnt > t->size) cnt = t->size - lo;
    if (lo == 0) {
        const OSBT64Leaf *lf = &t->leaves[t->leftmost_leaf];
        uint32_t lcnt = osbt64_cnt_u64(lf->keys);
        uint32_t take = cnt < lcnt ? cnt : lcnt;
        memcpy(out, lf->keys, (size_t)take * sizeof(uint64_t));
        if (take == cnt) return;
        lo = take;
        out += take;
        cnt -= take;
    }
    const uint32_t H = t->height;
    while (cnt > 0) {
        uint32_t cur = t->root, rem = lo;
        for (uint32_t d = 0; d < H; ++d) {
            const OSBT64Internal *node = &t->internals[cur];
            uint32_t idx = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(
                _mm512_load_si512(node->prefix), _mm512_set1_epi32((int)rem)));
            uint32_t prev = node->prefix[(idx - 1u) & 15u];
            rem -= idx ? prev : 0u;
            cur = node->children[idx];
        }
        const OSBT64Leaf *lf = &t->leaves[cur];
        uint32_t lcnt = osbt64_cnt_u64(lf->keys);
        uint32_t avail = lcnt - rem;
        uint32_t take = cnt < avail ? cnt : avail;
        memcpy(out, lf->keys + rem, (size_t)take * sizeof(uint64_t));
        lo += take;
        out += take;
        cnt -= take;
    }
}

static inline void osbt64_internal_insert_split(
    OSBT64Internal *node, uint32_t idx, uint64_t sep_key, uint32_t right_child, uint32_t left_sz
) {
    __m512i vmax32 = _mm512_set1_epi32((int)OSBT64_EMPTY32);
    osbt64_insert_u64(node->keys, idx, sep_key);
    __m512i vc = _mm512_load_si512(node->children);
    _mm512_store_si512(node->children, _mm512_mask_expand_epi32(_mm512_set1_epi32((int)right_child), (__mmask16)~(1u << (idx + 1)), vc));
    uint32_t prev = (idx > 0) ? node->prefix[idx - 1] : 0;
    __m512i vp = _mm512_load_si512(node->prefix);
    __mmask16 valid = _mm512_cmpneq_epu32_mask(vp, vmax32);
    __mmask16 suf = valid & (__mmask16)(0xFFFFu << idx);
    vp = _mm512_mask_add_epi32(vp, suf, vp, _mm512_set1_epi32(1));
    vp = _mm512_mask_expand_epi32(_mm512_set1_epi32((int)(prev + left_sz)), (__mmask16)~(1u << idx), vp);
    _mm512_store_si512(node->prefix, vp);
}

static inline bool osbt64_insert(OSBT64AVX512 *t, uint64_t key) {
    __m512i vkey = _mm512_set1_epi64((long long)key);
    __m512i vmax32 = _mm512_set1_epi32((int)OSBT64_EMPTY32);
    __m512i vone = _mm512_set1_epi32(1);

    uint32_t path_node[OSBT64_MAX_HEIGHT], path_idx[OSBT64_MAX_HEIGHT];
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        path_node[d] = cur;
        uint32_t idx = osbt64_ub16(t->internals[cur].keys, vkey);
        path_idx[d] = idx;
        cur = t->internals[cur].children[idx];
    }

    OSBT64Leaf *leaf = &t->leaves[cur];
    __mmask8 e0 = _mm512_cmpeq_epu64_mask(_mm512_load_si512(leaf->keys), vkey);
    __mmask8 e1 = _mm512_cmpeq_epu64_mask(_mm512_load_si512(leaf->keys + 8), vkey);
    if ((e0 | e1) != 0) return false;

    uint32_t pos = osbt64_lb16(leaf->keys, vkey);
    t->size++;

    if (leaf->keys[15] == OSBT64_EMPTY) {
        osbt64_insert_u64(leaf->keys, pos, key);
        for (int d = (int)t->height - 1; d >= 0; --d) {
            OSBT64Internal *node = &t->internals[path_node[d]];
            __m512i vp = _mm512_load_si512(node->prefix);
            __mmask16 suf = _mm512_cmpneq_epu32_mask(vp, vmax32) & (__mmask16)(0xFFFFu << path_idx[d]);
            _mm512_store_si512(node->prefix, _mm512_mask_add_epi32(vp, suf, vp, vone));
        }
        return true;
    }

    uint64_t tmp[17];
    memcpy(tmp, leaf->keys, 16 * sizeof(uint64_t));
    if (pos < 16) memmove(&tmp[pos + 1], &tmp[pos], (16 - pos) * sizeof(uint64_t));
    tmp[pos] = key;

    uint32_t right_id = osbt64_alloc_leaf(t);
    if (cur == t->rightmost_leaf) t->rightmost_leaf = right_id;
    leaf = &t->leaves[cur];
    OSBT64Leaf *rleaf = &t->leaves[right_id];
    __m512i vmax64 = _mm512_set1_epi64((long long)OSBT64_EMPTY);
    _mm512_store_si512(leaf->keys, _mm512_loadu_si512(tmp));
    _mm512_store_si512(leaf->keys + 8, vmax64);
    _mm512_store_si512(rleaf->keys, _mm512_loadu_si512(tmp + 8));
    _mm512_store_si512(rleaf->keys + 8, _mm512_mask_loadu_epi64(vmax64, 0x01u, tmp + 16));

    uint64_t promote_key = tmp[8];
    uint32_t new_right = right_id, left_sz = 8, right_sz = 9;

    for (int d = (int)t->height - 1; d >= 0; --d) {
        uint32_t nid = path_node[d], idx = path_idx[d];
        OSBT64Internal *node = &t->internals[nid];
        if (node->prefix[15] == OSBT64_EMPTY32) {
            osbt64_internal_insert_split(node, idx, promote_key, new_right, left_sz);
            for (int a = d - 1; a >= 0; --a) {
                OSBT64Internal *anc = &t->internals[path_node[a]];
                __m512i vp = _mm512_load_si512(anc->prefix);
                __mmask16 suf = _mm512_cmpneq_epu32_mask(vp, vmax32) & (__mmask16)(0xFFFFu << path_idx[a]);
                _mm512_store_si512(anc->prefix, _mm512_mask_add_epi32(vp, suf, vp, vone));
            }
            return true;
        }
        uint64_t tkeys[16];
        uint32_t tchild[17], tsz[17], prev_p = 0;
        for (uint32_t i = 0; i < 16; ++i) { tsz[i] = node->prefix[i] - prev_p; prev_p = node->prefix[i]; }
        memcpy(tkeys, node->keys, 15 * sizeof(uint64_t));
        memcpy(tchild, node->children, 16 * sizeof(uint32_t));
        if (idx < 15) memmove(&tkeys[idx + 1], &tkeys[idx], (15 - idx) * sizeof(uint64_t));
        tkeys[idx] = promote_key;
        if (idx + 1 < 16) {
            memmove(&tchild[idx + 2], &tchild[idx + 1], (16 - (idx + 1)) * sizeof(uint32_t));
            memmove(&tsz[idx + 2], &tsz[idx + 1], (16 - (idx + 1)) * sizeof(uint32_t));
        }
        tchild[idx + 1] = new_right; tsz[idx] = left_sz; tsz[idx + 1] = right_sz;

        uint32_t rid = osbt64_alloc_internal(t);
        node = &t->internals[nid];
        OSBT64Internal *rnode = &t->internals[rid];
        _mm512_store_si512(node->keys, _mm512_mask_loadu_epi64(vmax64, 0x7Fu, tkeys));
        _mm512_store_si512(node->keys + 8, vmax64);
        _mm512_store_si512(node->children, _mm512_mask_loadu_epi32(_mm512_setzero_si512(), 0x00FFu, tchild));
        uint32_t lp = 0;
        for (int i = 0; i < 8; ++i) { lp += tsz[i]; node->prefix[i] = lp; }
        for (int i = 8; i < 16; ++i) node->prefix[i] = OSBT64_EMPTY32;

        _mm512_store_si512(rnode->keys, _mm512_loadu_si512(tkeys + 8));
        _mm512_store_si512(rnode->keys + 8, vmax64);
        _mm512_store_si512(rnode->children, _mm512_mask_loadu_epi32(_mm512_setzero_si512(), 0x01FFu, tchild + 8));
        uint32_t rp = 0;
        for (int i = 0; i < 9; ++i) { rp += tsz[8 + i]; rnode->prefix[i] = rp; }
        for (int i = 9; i < 16; ++i) rnode->prefix[i] = OSBT64_EMPTY32;

        promote_key = tkeys[7]; new_right = rid; left_sz = lp; right_sz = rp;
    }

    uint32_t nr_id = osbt64_alloc_internal(t);
    OSBT64Internal *nr = &t->internals[nr_id];
    nr->keys[0] = promote_key;
    nr->children[0] = t->root; nr->children[1] = new_right;
    nr->prefix[0] = left_sz; nr->prefix[1] = left_sz + right_sz;
    t->root = nr_id;
    t->height++;
    return true;
}

static inline void osbt64_internal_remove_child(OSBT64Internal *node, uint32_t key_idx, uint32_t del_idx) {
    __m512i vmax32 = _mm512_set1_epi32((int)OSBT64_EMPTY32);
    osbt64_erase_u64(node->keys, key_idx);
    _mm512_store_si512(node->children, _mm512_mask_compress_epi32(_mm512_setzero_si512(), (__mmask16)~(1u << del_idx), _mm512_load_si512(node->children)));
    _mm512_store_si512(node->prefix, _mm512_mask_compress_epi32(vmax32, (__mmask16)~(1u << del_idx), _mm512_load_si512(node->prefix)));
}

static inline bool osbt64_erase(OSBT64AVX512 *t, uint64_t key) {
    __m512i vkey = _mm512_set1_epi64((long long)key);
    __m512i vmax32 = _mm512_set1_epi32((int)OSBT64_EMPTY32);
    __m512i vone = _mm512_set1_epi32(1);

    uint32_t path_node[OSBT64_MAX_HEIGHT], path_idx[OSBT64_MAX_HEIGHT];
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        path_node[d] = cur;
        uint32_t idx = osbt64_ub16(t->internals[cur].keys, vkey);
        path_idx[d] = idx;
        cur = t->internals[cur].children[idx];
    }

    OSBT64Leaf *leaf = &t->leaves[cur];
    __mmask8 e0 = _mm512_cmpeq_epu64_mask(_mm512_load_si512(leaf->keys), vkey);
    __mmask8 e1 = _mm512_cmpeq_epu64_mask(_mm512_load_si512(leaf->keys + 8), vkey);
    uint32_t em = ((uint32_t)e1 << 8) | (uint32_t)e0;
    if (!em) return false;

    osbt64_erase_u64(leaf->keys, (uint32_t)__builtin_ctz(em));
    t->size--;

    for (int d = (int)t->height - 1; d >= 0; --d) {
        OSBT64Internal *node = &t->internals[path_node[d]];
        __m512i vp = _mm512_load_si512(node->prefix);
        __mmask16 suf = _mm512_cmpneq_epu32_mask(vp, vmax32) & (__mmask16)(0xFFFFu << path_idx[d]);
        _mm512_store_si512(node->prefix, _mm512_mask_sub_epi32(vp, suf, vp, vone));
    }

    if (t->height == 0 || leaf->keys[OSBT64_MIN_LEAF - 1] != OSBT64_EMPTY) return true;

    int d = (int)t->height - 1;
    OSBT64Internal *parent = &t->internals[path_node[d]];
    uint32_t idx = path_idx[d], pcount = osbt64_cnt_u32(parent->prefix), lcount = osbt64_cnt_u64(leaf->keys);
    bool merged = false;

    if (idx > 0) {
        OSBT64Leaf *left = &t->leaves[parent->children[idx - 1]];
        uint32_t left_cnt = osbt64_cnt_u64(left->keys);
        if (left_cnt > OSBT64_MIN_LEAF) {
            uint64_t bk = left->keys[left_cnt - 1];
            left->keys[left_cnt - 1] = OSBT64_EMPTY;
            osbt64_insert_u64(leaf->keys, 0, bk);
            parent->keys[idx - 1] = bk;
            parent->prefix[idx - 1]--;
            return true;
        } else {
            for (uint32_t i = 0; i < lcount; ++i) left->keys[left_cnt + i] = leaf->keys[i];
            parent->prefix[idx - 1] = parent->prefix[idx];
            if (cur == t->rightmost_leaf) t->rightmost_leaf = parent->children[idx - 1];
            osbt64_free_leaf(t, cur);
            osbt64_internal_remove_child(parent, idx - 1, idx);
            merged = true;
        }
    } else if (idx + 1 < pcount) {
        OSBT64Leaf *right = &t->leaves[parent->children[idx + 1]];
        uint32_t right_cnt = osbt64_cnt_u64(right->keys);
        if (right_cnt > OSBT64_MIN_LEAF) {
            uint64_t bk = right->keys[0];
            osbt64_erase_u64(right->keys, 0);
            leaf->keys[lcount] = bk;
            parent->keys[idx] = right->keys[0];
            parent->prefix[idx]++;
            return true;
        } else {
            for (uint32_t i = 0; i < right_cnt; ++i) leaf->keys[lcount + i] = right->keys[i];
            parent->prefix[idx] = parent->prefix[idx + 1];
            if (parent->children[idx + 1] == t->rightmost_leaf) t->rightmost_leaf = cur;
            osbt64_free_leaf(t, parent->children[idx + 1]);
            osbt64_internal_remove_child(parent, idx, idx + 1);
            merged = true;
        }
    }
    if (!merged) return true;

    for (; d > 0; --d) {
        uint32_t nid = path_node[d];
        OSBT64Internal *node = &t->internals[nid];
        uint32_t ncnt = osbt64_cnt_u32(node->prefix);
        if (ncnt >= OSBT64_MIN_CHILDREN) return true;

        OSBT64Internal *par = &t->internals[path_node[d - 1]];
        uint32_t pidx = path_idx[d - 1], pcnt = osbt64_cnt_u32(par->prefix);
        if (pidx > 0) {
            uint32_t lid = par->children[pidx - 1];
            OSBT64Internal *left = &t->internals[lid];
            uint32_t lcnt = osbt64_cnt_u32(left->prefix);
            if (lcnt > OSBT64_MIN_CHILDREN) {
                uint32_t mc = left->children[lcnt - 1];
                uint64_t mk = par->keys[pidx - 1], npk = left->keys[lcnt - 2];
                uint32_t msz = left->prefix[lcnt - 1] - left->prefix[lcnt - 2];
                left->keys[lcnt - 2] = OSBT64_EMPTY; left->prefix[lcnt - 1] = OSBT64_EMPTY32; left->children[lcnt - 1] = 0;
                osbt64_insert_u64(node->keys, 0, mk);
                _mm512_store_si512(node->children, _mm512_mask_expand_epi32(_mm512_set1_epi32((int)mc), 0xFFFEu, _mm512_load_si512(node->children)));
                __m512i np = _mm512_load_si512(node->prefix);
                __mmask16 valid = _mm512_cmpneq_epu32_mask(np, vmax32);
                np = _mm512_mask_add_epi32(np, valid, np, _mm512_set1_epi32((int)msz));
                np = _mm512_mask_expand_epi32(_mm512_set1_epi32((int)msz), 0xFFFEu, np);
                _mm512_store_si512(node->prefix, np);
                par->keys[pidx - 1] = npk; par->prefix[pidx - 1] -= msz;
                return true;
            } else {
                uint32_t lt = left->prefix[lcnt - 1];
                left->keys[lcnt - 1] = par->keys[pidx - 1];
                for (uint32_t i = 0; i + 1 < ncnt; ++i) left->keys[lcnt + i] = node->keys[i];
                for (uint32_t i = 0; i < ncnt; ++i) { left->children[lcnt + i] = node->children[i]; left->prefix[lcnt + i] = lt + node->prefix[i]; }
                par->prefix[pidx - 1] = par->prefix[pidx];
                osbt64_free_internal(t, nid);
                osbt64_internal_remove_child(par, pidx - 1, pidx);
            }
        } else if (pidx + 1 < pcnt) {
            uint32_t rid = par->children[pidx + 1];
            OSBT64Internal *right = &t->internals[rid];
            uint32_t rcnt = osbt64_cnt_u32(right->prefix);
            if (rcnt > OSBT64_MIN_CHILDREN) {
                uint32_t mc = right->children[0], msz = right->prefix[0];
                uint64_t mk = par->keys[pidx], npk = right->keys[0];
                node->keys[ncnt - 1] = mk; node->children[ncnt] = mc; node->prefix[ncnt] = node->prefix[ncnt - 1] + msz;
                osbt64_erase_u64(right->keys, 0);
                _mm512_store_si512(right->children, _mm512_mask_compress_epi32(_mm512_setzero_si512(), 0xFFFEu, _mm512_load_si512(right->children)));
                __m512i rp = _mm512_mask_compress_epi32(vmax32, 0xFFFEu, _mm512_load_si512(right->prefix));
                __mmask16 rv = _mm512_cmpneq_epu32_mask(rp, vmax32);
                _mm512_store_si512(right->prefix, _mm512_mask_sub_epi32(rp, rv, rp, _mm512_set1_epi32((int)msz)));
                par->keys[pidx] = npk; par->prefix[pidx] += msz;
                return true;
            } else {
                uint32_t nt = node->prefix[ncnt - 1];
                node->keys[ncnt - 1] = par->keys[pidx];
                for (uint32_t i = 0; i + 1 < rcnt; ++i) node->keys[ncnt + i] = right->keys[i];
                for (uint32_t i = 0; i < rcnt; ++i) { node->children[ncnt + i] = right->children[i]; node->prefix[ncnt + i] = nt + right->prefix[i]; }
                par->prefix[pidx] = par->prefix[pidx + 1];
                osbt64_free_internal(t, rid);
                osbt64_internal_remove_child(par, pidx, pidx + 1);
            }
        }
    }

    if (t->height > 0 && t->internals[t->root].prefix[1] == OSBT64_EMPTY32) {
        uint32_t old_root = t->root;
        t->root = t->internals[old_root].children[0];
        t->height--;
        osbt64_free_internal(t, old_root);
    }
    return true;
}
