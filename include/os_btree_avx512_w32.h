#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <immintrin.h>
#include "simd_ostree_alloc.h"

// 32-Wide Cache-Line-Native AVX-512 Dynamic Order-Statistic B+Tree
// Leaf:     128 bytes (2 cache lines, 32 keys, 0 metadata bytes)
// Internal: 384 bytes (6 cache lines: keys[32], prefix[32], children[32])

#define OSBT32_EMPTY UINT32_MAX
#define OSBT32_MAX_LEAF 32
#define OSBT32_MIN_LEAF 12
#define OSBT32_MAX_CHILDREN 32
#define OSBT32_MIN_CHILDREN 12
#define OSBT32_MAX_HEIGHT 12

typedef struct __attribute__((aligned(64))) {
    uint32_t keys[32];
} OSBT32Leaf;

typedef struct __attribute__((aligned(64))) {
    uint32_t keys[32];     // keys[0..C-2], rest OSBT32_EMPTY
    uint32_t prefix[32];   // prefix[0..C-1] = inclusive subtree sizes, rest OSBT32_EMPTY
    uint32_t children[32]; // 32-bit pool indices
} OSBT32Internal;

typedef struct {
    OSBT32Leaf *leaves;
    size_t leaf_mapped;
    uint32_t leaf_cap, leaf_used;
    uint32_t *leaf_free;
    uint32_t leaf_free_len, leaf_free_cap;

    OSBT32Internal *internals;
    size_t internal_mapped;
    uint32_t internal_cap, internal_used;
    uint32_t *internal_free;
    uint32_t internal_free_len, internal_free_cap;

    uint32_t root;
    uint32_t height;
    uint32_t size;
} OSBT32AVX512;

static inline void *osbt32_aligned_alloc64(size_t bytes) {
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (sz == 0) sz = 64;
    return aligned_alloc(64, sz);
}

static inline uint32_t osbt32_alloc_leaf(OSBT32AVX512 *t) {
    uint32_t id;
    if (t->leaf_free_len > 0) {
        id = t->leaf_free[--t->leaf_free_len];
    } else {
        if (t->leaf_used == t->leaf_cap) {
            uint32_t nc = t->leaf_cap ? t->leaf_cap * 2 : 64;
            size_t nm = 0;
            OSBT32Leaf *nl = (OSBT32Leaf *)simd_ostree_alloc_pool((size_t)nc * sizeof(OSBT32Leaf), &nm);
            if (t->leaves) { memcpy(nl, t->leaves, (size_t)t->leaf_cap * sizeof(OSBT32Leaf)); simd_ostree_free_pool(t->leaves, t->leaf_mapped); }
            t->leaves = nl; t->leaf_mapped = nm;
            t->leaf_cap = nc;
        }
        id = t->leaf_used++;
    }
    __m512i vmax = _mm512_set1_epi32((int)OSBT32_EMPTY);
    _mm512_store_si512(t->leaves[id].keys, vmax);
    _mm512_store_si512(t->leaves[id].keys + 16, vmax);
    return id;
}

static inline void osbt32_free_leaf(OSBT32AVX512 *t, uint32_t id) {
    if (t->leaf_free_len == t->leaf_free_cap) {
        uint32_t nc = t->leaf_free_cap ? t->leaf_free_cap * 2 : 64;
        t->leaf_free = (uint32_t *)realloc(t->leaf_free, (size_t)nc * sizeof(uint32_t));
        t->leaf_free_cap = nc;
    }
    t->leaf_free[t->leaf_free_len++] = id;
}

static inline uint32_t osbt32_alloc_internal(OSBT32AVX512 *t) {
    uint32_t id;
    if (t->internal_free_len > 0) {
        id = t->internal_free[--t->internal_free_len];
    } else {
        if (t->internal_used == t->internal_cap) {
            uint32_t nc = t->internal_cap ? t->internal_cap * 2 : 16;
            size_t nm = 0;
            OSBT32Internal *ni = (OSBT32Internal *)simd_ostree_alloc_pool((size_t)nc * sizeof(OSBT32Internal), &nm);
            if (t->internals) { memcpy(ni, t->internals, (size_t)t->internal_cap * sizeof(OSBT32Internal)); simd_ostree_free_pool(t->internals, t->internal_mapped); }
            t->internals = ni; t->internal_mapped = nm;
            t->internal_cap = nc;
        }
        id = t->internal_used++;
    }
    __m512i vmax = _mm512_set1_epi32((int)OSBT32_EMPTY);
    __m512i vzero = _mm512_setzero_si512();
    _mm512_store_si512(t->internals[id].keys, vmax);
    _mm512_store_si512(t->internals[id].keys + 16, vmax);
    _mm512_store_si512(t->internals[id].prefix, vmax);
    _mm512_store_si512(t->internals[id].prefix + 16, vmax);
    _mm512_store_si512(t->internals[id].children, vzero);
    _mm512_store_si512(t->internals[id].children + 16, vzero);
    return id;
}

static inline void osbt32_free_internal(OSBT32AVX512 *t, uint32_t id) {
    if (t->internal_free_len == t->internal_free_cap) {
        uint32_t nc = t->internal_free_cap ? t->internal_free_cap * 2 : 16;
        t->internal_free = (uint32_t *)realloc(t->internal_free, (size_t)nc * sizeof(uint32_t));
        t->internal_free_cap = nc;
    }
    t->internal_free[t->internal_free_len++] = id;
}

static inline void osbt32_init(OSBT32AVX512 *t) {
    memset(t, 0, sizeof(*t));
    t->root = osbt32_alloc_leaf(t);
}

static inline void osbt32_destroy(OSBT32AVX512 *t) {
    simd_ostree_free_pool(t->leaves, t->leaf_mapped); free(t->leaf_free);
    simd_ostree_free_pool(t->internals, t->internal_mapped); free(t->internal_free);
    memset(t, 0, sizeof(*t));
}

static inline size_t osbt32_memory_bytes(const OSBT32AVX512 *t) {
    uint32_t ll = t->leaf_used - t->leaf_free_len;
    uint32_t li = t->internal_used - t->internal_free_len;
    return (size_t)ll * sizeof(OSBT32Leaf) + (size_t)li * sizeof(OSBT32Internal);
}

// 32-lane AVX-512 primitives
static inline uint32_t osbt32_upper_bound32(const uint32_t *a, __m512i vkey) {
    __mmask16 m0 = _mm512_cmple_epu32_mask(_mm512_load_si512(a), vkey);
    __mmask16 m1 = _mm512_cmple_epu32_mask(_mm512_load_si512(a + 16), vkey);
    return (uint32_t)_mm_popcnt_u32(((uint32_t)m1 << 16) | (uint32_t)m0);
}

static inline uint32_t osbt32_lower_bound32(const uint32_t *a, __m512i vkey) {
    __mmask16 m0 = _mm512_cmplt_epu32_mask(_mm512_load_si512(a), vkey);
    __mmask16 m1 = _mm512_cmplt_epu32_mask(_mm512_load_si512(a + 16), vkey);
    return (uint32_t)_mm_popcnt_u32(((uint32_t)m1 << 16) | (uint32_t)m0);
}

static inline uint32_t osbt32_count32(const uint32_t *a) {
    __m512i vmax = _mm512_set1_epi32((int)OSBT32_EMPTY);
    __mmask16 m0 = _mm512_cmpneq_epu32_mask(_mm512_load_si512(a), vmax);
    __mmask16 m1 = _mm512_cmpneq_epu32_mask(_mm512_load_si512(a + 16), vmax);
    return (uint32_t)_mm_popcnt_u32(((uint32_t)m1 << 16) | (uint32_t)m0);
}

// In-register insert val at pos (0..31) in 32-element aligned array via vpexpandd
static inline void osbt32_insert_at32(uint32_t *a, uint32_t pos, uint32_t val) {
    __m512i vhi = _mm512_load_si512(a + 16);
    if (pos < 16) {
        __m512i vlo = _mm512_load_si512(a);
        uint32_t carry = a[15];
        vlo = _mm512_mask_expand_epi32(_mm512_set1_epi32((int)val), (__mmask16)~(1u << pos), vlo);
        vhi = _mm512_mask_expand_epi32(_mm512_set1_epi32((int)carry), 0xFFFEu, vhi);
        _mm512_store_si512(a, vlo);
        _mm512_store_si512(a + 16, vhi);
    } else {
        vhi = _mm512_mask_expand_epi32(_mm512_set1_epi32((int)val), (__mmask16)~(1u << (pos - 16)), vhi);
        _mm512_store_si512(a + 16, vhi);
    }
}

// In-register delete at pos (0..31) in 32-element aligned array via vpcompressd
static inline void osbt32_erase_at32(uint32_t *a, uint32_t pos, uint32_t pad) {
    __m512i vhi = _mm512_load_si512(a + 16);
    __m512i vpad = _mm512_set1_epi32((int)pad);
    if (pos < 16) {
        __m512i vlo = _mm512_load_si512(a);
        uint32_t carry = a[16];
        vlo = _mm512_mask_compress_epi32(_mm512_set1_epi32((int)carry), (__mmask16)~(1u << pos), vlo);
        vhi = _mm512_mask_compress_epi32(vpad, 0xFFFEu, vhi);
        _mm512_store_si512(a, vlo);
        _mm512_store_si512(a + 16, vhi);
    } else {
        vhi = _mm512_mask_compress_epi32(vpad, (__mmask16)~(1u << (pos - 16)), vhi);
        _mm512_store_si512(a + 16, vhi);
    }
}

static inline void osbt32_prefix_add_suffix(uint32_t *prefix, uint32_t idx, uint32_t delta) {
    __m512i vmax = _mm512_set1_epi32((int)OSBT32_EMPTY);
    __m512i vdel = _mm512_set1_epi32((int)delta);
    uint32_t suf = 0xFFFFFFFFu << idx;
    __m512i p0 = _mm512_load_si512(prefix);
    __m512i p1 = _mm512_load_si512(prefix + 16);
    __mmask16 m0 = _mm512_cmpneq_epu32_mask(p0, vmax) & (__mmask16)(suf & 0xFFFFu);
    __mmask16 m1 = _mm512_cmpneq_epu32_mask(p1, vmax) & (__mmask16)(suf >> 16);
    _mm512_store_si512(prefix, _mm512_mask_add_epi32(p0, m0, p0, vdel));
    _mm512_store_si512(prefix + 16, _mm512_mask_add_epi32(p1, m1, p1, vdel));
}

static inline void osbt32_prefix_sub_suffix(uint32_t *prefix, uint32_t idx, uint32_t delta) {
    __m512i vmax = _mm512_set1_epi32((int)OSBT32_EMPTY);
    __m512i vdel = _mm512_set1_epi32((int)delta);
    uint32_t suf = 0xFFFFFFFFu << idx;
    __m512i p0 = _mm512_load_si512(prefix);
    __m512i p1 = _mm512_load_si512(prefix + 16);
    __mmask16 m0 = _mm512_cmpneq_epu32_mask(p0, vmax) & (__mmask16)(suf & 0xFFFFu);
    __mmask16 m1 = _mm512_cmpneq_epu32_mask(p1, vmax) & (__mmask16)(suf >> 16);
    _mm512_store_si512(prefix, _mm512_mask_sub_epi32(p0, m0, p0, vdel));
    _mm512_store_si512(prefix + 16, _mm512_mask_sub_epi32(p1, m1, p1, vdel));
}

static inline bool osbt32_contains(const OSBT32AVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBT32Internal *node = &t->internals[cur];
        uint32_t idx = osbt32_upper_bound32(node->keys, vkey);
        cur = node->children[idx];
    }
    const OSBT32Leaf *leaf = &t->leaves[cur];
    __mmask16 e0 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys), vkey);
    __mmask16 e1 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys + 16), vkey);
    return (e0 | e1) != 0;
}

static inline uint32_t osbt32_lower_bound(const OSBT32AVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    uint32_t cur = t->root;
    uint32_t fb_node = OSBT32_EMPTY, fb_child = 0, fb_depth = 0;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBT32Internal *node = &t->internals[cur];
        uint32_t idx = osbt32_upper_bound32(node->keys, vkey);
        if (node->keys[idx] != OSBT32_EMPTY) {
            fb_node = cur; fb_child = idx + 1; fb_depth = d;
        }
        cur = node->children[idx];
    }
    const OSBT32Leaf *leaf = &t->leaves[cur];
    uint32_t pos = osbt32_lower_bound32(leaf->keys, vkey);
    if (pos < 32 && leaf->keys[pos] != OSBT32_EMPTY) return leaf->keys[pos];
    if (fb_node == OSBT32_EMPTY) return OSBT32_EMPTY;
    cur = t->internals[fb_node].children[fb_child];
    for (uint32_t d = fb_depth + 1; d < t->height; ++d) cur = t->internals[cur].children[0];
    return t->leaves[cur].keys[0];
}

static inline uint32_t osbt32_rank(const OSBT32AVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    uint32_t cur = t->root, r = 0;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBT32Internal *node = &t->internals[cur];
        uint32_t idx = osbt32_upper_bound32(node->keys, vkey);
        uint32_t prev = node->prefix[(idx - 1u) & 31u];
        r += idx ? prev : 0u;
        cur = node->children[idx];
    }
    return r + osbt32_lower_bound32(t->leaves[cur].keys, vkey);
}

static inline uint32_t osbt32_select(const OSBT32AVX512 *t, uint32_t k) {
    if (k >= t->size) return OSBT32_EMPTY;
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBT32Internal *node = &t->internals[cur];
        uint32_t idx = osbt32_upper_bound32(node->prefix, _mm512_set1_epi32((int)k));
        uint32_t prev = node->prefix[(idx - 1u) & 31u];
        k -= idx ? prev : 0u;
        cur = node->children[idx];
    }
    return t->leaves[cur].keys[k];
}

// Interleaved Batched Prefetch Traversal (B = 16)
static inline void osbt32_contains_batch(const OSBT32AVX512 *t, const uint32_t *keys, uint8_t *out, uint32_t count) {
    const uint32_t H = t->height;
    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t cur[16];
        __m512i vk[16];
        for (int b = 0; b < 16; ++b) {
            cur[b] = t->root;
            vk[b] = _mm512_set1_epi32((int)keys[i + b]);
        }
        for (uint32_t d = 0; d < H; ++d) {
            bool next_is_leaf = (d + 1 == H);
            for (int b = 0; b < 16; ++b) {
                const OSBT32Internal *node = &t->internals[cur[b]];
                uint32_t idx = osbt32_upper_bound32(node->keys, vk[b]);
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
                    _mm_prefetch(p + 256, _MM_HINT_T0);
                    _mm_prefetch(p + 320, _MM_HINT_T0);
                }
            }
        }
        for (int b = 0; b < 16; ++b) {
            const OSBT32Leaf *leaf = &t->leaves[cur[b]];
            __mmask16 e0 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys), vk[b]);
            __mmask16 e1 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys + 16), vk[b]);
            out[i + b] = ((e0 | e1) != 0);
        }
    }
    for (; i < count; ++i) out[i] = (uint8_t)osbt32_contains(t, keys[i]);
}

static inline void osbt32_rank_batch(const OSBT32AVX512 *t, const uint32_t *keys, uint32_t *out, uint32_t count) {
    const uint32_t H = t->height;
    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t cur[16], r[16];
        __m512i vk[16];
        for (int b = 0; b < 16; ++b) {
            cur[b] = t->root; r[b] = 0;
            vk[b] = _mm512_set1_epi32((int)keys[i + b]);
        }
        for (uint32_t d = 0; d < H; ++d) {
            bool next_is_leaf = (d + 1 == H);
            for (int b = 0; b < 16; ++b) {
                const OSBT32Internal *node = &t->internals[cur[b]];
                uint32_t idx = osbt32_upper_bound32(node->keys, vk[b]);
                uint32_t prev = node->prefix[(idx - 1u) & 31u];
                r[b] += idx ? prev : 0u;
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
                    _mm_prefetch(p + 256, _MM_HINT_T0);
                }
            }
        }
        for (int b = 0; b < 16; ++b) {
            out[i + b] = r[b] + osbt32_lower_bound32(t->leaves[cur[b]].keys, vk[b]);
        }
    }
    for (; i < count; ++i) out[i] = osbt32_rank(t, keys[i]);
}

static inline void osbt32_select_batch(const OSBT32AVX512 *t, const uint32_t *ks, uint32_t *out, uint32_t count) {
    const uint32_t H = t->height;
    const uint32_t sz = t->size;
    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t cur[16], rem[16];
        for (int b = 0; b < 16; ++b) {
            cur[b] = t->root;
            rem[b] = ks[i + b];
        }
        for (uint32_t d = 0; d < H; ++d) {
            bool next_is_leaf = (d + 1 == H);
            for (int b = 0; b < 16; ++b) {
                const OSBT32Internal *node = &t->internals[cur[b]];
                uint32_t idx = osbt32_upper_bound32(node->prefix, _mm512_set1_epi32((int)rem[b]));
                uint32_t prev = node->prefix[(idx - 1u) & 31u];
                rem[b] -= idx ? prev : 0u;
                uint32_t nxt = node->children[idx];
                cur[b] = nxt;
                if (next_is_leaf) {
                    const char *p = (const char *)&t->leaves[nxt];
                    _mm_prefetch(p + (rem[b] >= 16 ? 64 : 0), _MM_HINT_T0);
                } else {
                    const char *p = (const char *)&t->internals[nxt];
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                    _mm_prefetch(p + 256, _MM_HINT_T0);
                    _mm_prefetch(p + 320, _MM_HINT_T0);
                }
            }
        }
        for (int b = 0; b < 16; ++b) {
            out[i + b] = (ks[i + b] < sz) ? t->leaves[cur[b]].keys[rem[b]] : OSBT32_EMPTY;
        }
    }
    for (; i < count; ++i) out[i] = osbt32_select(t, ks[i]);
}

static inline void osbt32_internal_insert_split(
    OSBT32Internal *node, uint32_t idx, uint32_t sep_key,
    uint32_t right_child, uint32_t left_sz
) {
    uint32_t prev = (idx > 0) ? node->prefix[idx - 1] : 0;
    uint32_t new_left_pref = prev + left_sz;
    osbt32_insert_at32(node->keys, idx, sep_key);
    osbt32_insert_at32(node->children, idx + 1, right_child);
    osbt32_prefix_add_suffix(node->prefix, idx, 1);
    osbt32_insert_at32(node->prefix, idx, new_left_pref);
}

static inline bool osbt32_insert(OSBT32AVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    uint32_t path_node[OSBT32_MAX_HEIGHT], path_idx[OSBT32_MAX_HEIGHT];
    uint32_t cur = t->root;

    for (uint32_t d = 0; d < t->height; ++d) {
        path_node[d] = cur;
        uint32_t idx = osbt32_upper_bound32(t->internals[cur].keys, vkey);
        path_idx[d] = idx;
        cur = t->internals[cur].children[idx];
    }

    OSBT32Leaf *leaf = &t->leaves[cur];
    __mmask16 e0 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys), vkey);
    __mmask16 e1 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys + 16), vkey);
    if ((e0 | e1) != 0) return false;

    uint32_t pos = osbt32_lower_bound32(leaf->keys, vkey);
    t->size++;

    if (leaf->keys[31] == OSBT32_EMPTY) {
        osbt32_insert_at32(leaf->keys, pos, key);
        for (int d = (int)t->height - 1; d >= 0; --d) {
            osbt32_prefix_add_suffix(t->internals[path_node[d]].prefix, path_idx[d], 1);
        }
        return true;
    }

    // Leaf full (32 keys) -> split into 16 + 17
    uint32_t tmp[33];
    memcpy(tmp, leaf->keys, 32 * sizeof(uint32_t));
    if (pos < 32) memmove(&tmp[pos + 1], &tmp[pos], (32 - pos) * sizeof(uint32_t));
    tmp[pos] = key;

    uint32_t right_id = osbt32_alloc_leaf(t);
    leaf = &t->leaves[cur];
    OSBT32Leaf *rleaf = &t->leaves[right_id];
    __m512i vmax = _mm512_set1_epi32((int)OSBT32_EMPTY);
    _mm512_store_si512(leaf->keys, _mm512_loadu_si512(tmp));
    _mm512_store_si512(leaf->keys + 16, vmax);
    _mm512_store_si512(rleaf->keys, _mm512_loadu_si512(tmp + 16));
    _mm512_store_si512(rleaf->keys + 16, _mm512_mask_loadu_epi32(vmax, 0x0001u, tmp + 32));

    uint32_t promote_key = tmp[16], new_right = right_id, left_sz = 16, right_sz = 17;

    for (int d = (int)t->height - 1; d >= 0; --d) {
        uint32_t nid = path_node[d], idx = path_idx[d];
        OSBT32Internal *node = &t->internals[nid];
        if (node->prefix[31] == OSBT32_EMPTY) {
            osbt32_internal_insert_split(node, idx, promote_key, new_right, left_sz);
            for (int a = d - 1; a >= 0; --a) {
                osbt32_prefix_add_suffix(t->internals[path_node[a]].prefix, path_idx[a], 1);
            }
            return true;
        }

        // Internal node full (32 children) -> split into 16 + 17
        uint32_t tkeys[32], tchild[33], tsz[33], prev_p = 0;
        for (uint32_t i = 0; i < 32; ++i) { tsz[i] = node->prefix[i] - prev_p; prev_p = node->prefix[i]; }
        memcpy(tkeys, node->keys, 31 * sizeof(uint32_t));
        memcpy(tchild, node->children, 32 * sizeof(uint32_t));
        if (idx < 31) memmove(&tkeys[idx + 1], &tkeys[idx], (31 - idx) * sizeof(uint32_t));
        tkeys[idx] = promote_key;
        if (idx + 1 < 32) memmove(&tchild[idx + 2], &tchild[idx + 1], (32 - (idx + 1)) * sizeof(uint32_t));
        tchild[idx + 1] = new_right;
        if (idx + 1 < 32) memmove(&tsz[idx + 2], &tsz[idx + 1], (32 - (idx + 1)) * sizeof(uint32_t));
        tsz[idx] = left_sz; tsz[idx + 1] = right_sz;

        uint32_t rid = osbt32_alloc_internal(t);
        node = &t->internals[nid];
        OSBT32Internal *rnode = &t->internals[rid];
        __m512i vzero = _mm512_setzero_si512();

        // Left: 16 children (0..15), 15 keys (0..14); promote tkeys[15]; Right: 17 children (16..32), 16 keys (16..31)
        _mm512_store_si512(node->keys, _mm512_mask_loadu_epi32(vmax, 0x7FFFu, tkeys));
        _mm512_store_si512(node->keys + 16, vmax);
        _mm512_store_si512(node->children, _mm512_loadu_si512(tchild));
        _mm512_store_si512(node->children + 16, vzero);
        uint32_t lp = 0;
        for (uint32_t i = 0; i < 16; ++i) { lp += tsz[i]; node->prefix[i] = lp; }
        _mm512_store_si512(node->prefix + 16, vmax);

        _mm512_store_si512(rnode->keys, _mm512_loadu_si512(tkeys + 16));
        _mm512_store_si512(rnode->keys + 16, vmax);
        _mm512_store_si512(rnode->children, _mm512_loadu_si512(tchild + 16));
        _mm512_store_si512(rnode->children + 16, _mm512_mask_loadu_epi32(vzero, 0x0001u, tchild + 32));
        uint32_t rp = 0;
        for (uint32_t i = 0; i < 17; ++i) { rp += tsz[16 + i]; rnode->prefix[i] = rp; }
        for (uint32_t i = 17; i < 32; ++i) rnode->prefix[i] = OSBT32_EMPTY;

        promote_key = tkeys[15]; new_right = rid; left_sz = lp; right_sz = rp;
    }

    uint32_t nr_id = osbt32_alloc_internal(t);
    OSBT32Internal *nr = &t->internals[nr_id];
    nr->keys[0] = promote_key;
    nr->children[0] = t->root; nr->children[1] = new_right;
    nr->prefix[0] = left_sz; nr->prefix[1] = left_sz + right_sz;
    t->root = nr_id;
    t->height++;
    return true;
}

static inline void osbt32_internal_remove_child(OSBT32Internal *node, uint32_t key_idx, uint32_t del_idx) {
    osbt32_erase_at32(node->keys, key_idx, OSBT32_EMPTY);
    osbt32_erase_at32(node->children, del_idx, 0);
    osbt32_erase_at32(node->prefix, del_idx, OSBT32_EMPTY);
}

static inline bool osbt32_erase(OSBT32AVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    uint32_t path_node[OSBT32_MAX_HEIGHT], path_idx[OSBT32_MAX_HEIGHT];
    uint32_t cur = t->root;

    for (uint32_t d = 0; d < t->height; ++d) {
        path_node[d] = cur;
        uint32_t idx = osbt32_upper_bound32(t->internals[cur].keys, vkey);
        path_idx[d] = idx;
        cur = t->internals[cur].children[idx];
    }

    OSBT32Leaf *leaf = &t->leaves[cur];
    __mmask16 e0 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys), vkey);
    __mmask16 e1 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys + 16), vkey);
    uint32_t em = ((uint32_t)e1 << 16) | (uint32_t)e0;
    if (em == 0) return false;

    uint32_t pos = (uint32_t)__builtin_ctz(em);
    osbt32_erase_at32(leaf->keys, pos, OSBT32_EMPTY);
    t->size--;

    for (int d = (int)t->height - 1; d >= 0; --d) {
        osbt32_prefix_sub_suffix(t->internals[path_node[d]].prefix, path_idx[d], 1);
    }

    if (t->height == 0 || leaf->keys[OSBT32_MIN_LEAF - 1] != OSBT32_EMPTY) return true;

    int d = (int)t->height - 1;
    OSBT32Internal *parent = &t->internals[path_node[d]];
    uint32_t idx = path_idx[d], pcount = osbt32_count32(parent->prefix), lcount = osbt32_count32(leaf->keys);
    bool merged = false;

    if (idx > 0) {
        OSBT32Leaf *left = &t->leaves[parent->children[idx - 1]];
        uint32_t left_cnt = osbt32_count32(left->keys);
        if (left_cnt > OSBT32_MIN_LEAF) {
            uint32_t borrowed = left->keys[left_cnt - 1];
            left->keys[left_cnt - 1] = OSBT32_EMPTY;
            osbt32_insert_at32(leaf->keys, 0, borrowed);
            parent->keys[idx - 1] = borrowed;
            parent->prefix[idx - 1]--;
            return true;
        } else {
            for (uint32_t i = 0; i < lcount; ++i) left->keys[left_cnt + i] = leaf->keys[i];
            parent->prefix[idx - 1] = parent->prefix[idx];
            osbt32_free_leaf(t, cur);
            osbt32_internal_remove_child(parent, idx - 1, idx);
            merged = true;
        }
    } else if (idx + 1 < pcount) {
        OSBT32Leaf *right = &t->leaves[parent->children[idx + 1]];
        uint32_t right_cnt = osbt32_count32(right->keys);
        if (right_cnt > OSBT32_MIN_LEAF) {
            uint32_t borrowed = right->keys[0];
            osbt32_erase_at32(right->keys, 0, OSBT32_EMPTY);
            leaf->keys[lcount] = borrowed;
            parent->keys[idx] = right->keys[0];
            parent->prefix[idx]++;
            return true;
        } else {
            for (uint32_t i = 0; i < right_cnt; ++i) leaf->keys[lcount + i] = right->keys[i];
            parent->prefix[idx] = parent->prefix[idx + 1];
            osbt32_free_leaf(t, parent->children[idx + 1]);
            osbt32_internal_remove_child(parent, idx, idx + 1);
            merged = true;
        }
    }
    if (!merged) return true;

    for (; d > 0; --d) {
        uint32_t nid = path_node[d];
        OSBT32Internal *node = &t->internals[nid];
        uint32_t ncnt = osbt32_count32(node->prefix);
        if (ncnt >= OSBT32_MIN_CHILDREN) return true;

        OSBT32Internal *par = &t->internals[path_node[d - 1]];
        uint32_t pidx = path_idx[d - 1], pcnt = osbt32_count32(par->prefix);
        if (pidx > 0) {
            uint32_t lid = par->children[pidx - 1];
            OSBT32Internal *left = &t->internals[lid];
            uint32_t lcnt = osbt32_count32(left->prefix);
            if (lcnt > OSBT32_MIN_CHILDREN) {
                uint32_t mc = left->children[lcnt - 1], mk = par->keys[pidx - 1], npk = left->keys[lcnt - 2];
                uint32_t msz = left->prefix[lcnt - 1] - left->prefix[lcnt - 2];
                left->keys[lcnt - 2] = OSBT32_EMPTY; left->prefix[lcnt - 1] = OSBT32_EMPTY; left->children[lcnt - 1] = 0;
                osbt32_insert_at32(node->keys, 0, mk);
                osbt32_insert_at32(node->children, 0, mc);
                osbt32_prefix_add_suffix(node->prefix, 0, msz);
                osbt32_insert_at32(node->prefix, 0, msz);
                par->keys[pidx - 1] = npk; par->prefix[pidx - 1] -= msz;
                return true;
            } else {
                uint32_t lt = left->prefix[lcnt - 1];
                left->keys[lcnt - 1] = par->keys[pidx - 1];
                for (uint32_t i = 0; i + 1 < ncnt; ++i) left->keys[lcnt + i] = node->keys[i];
                for (uint32_t i = 0; i < ncnt; ++i) { left->children[lcnt + i] = node->children[i]; left->prefix[lcnt + i] = lt + node->prefix[i]; }
                par->prefix[pidx - 1] = par->prefix[pidx];
                osbt32_free_internal(t, nid);
                osbt32_internal_remove_child(par, pidx - 1, pidx);
            }
        } else if (pidx + 1 < pcnt) {
            uint32_t rid = par->children[pidx + 1];
            OSBT32Internal *right = &t->internals[rid];
            uint32_t rcnt = osbt32_count32(right->prefix);
            if (rcnt > OSBT32_MIN_CHILDREN) {
                uint32_t mc = right->children[0], mk = par->keys[pidx], npk = right->keys[0], msz = right->prefix[0];
                node->keys[ncnt - 1] = mk; node->children[ncnt] = mc; node->prefix[ncnt] = node->prefix[ncnt - 1] + msz;
                osbt32_erase_at32(right->keys, 0, OSBT32_EMPTY);
                osbt32_erase_at32(right->children, 0, 0);
                osbt32_erase_at32(right->prefix, 0, OSBT32_EMPTY);
                osbt32_prefix_sub_suffix(right->prefix, 0, msz);
                par->keys[pidx] = npk; par->prefix[pidx] += msz;
                return true;
            } else {
                uint32_t nt = node->prefix[ncnt - 1];
                node->keys[ncnt - 1] = par->keys[pidx];
                for (uint32_t i = 0; i + 1 < rcnt; ++i) node->keys[ncnt + i] = right->keys[i];
                for (uint32_t i = 0; i < rcnt; ++i) { node->children[ncnt + i] = right->children[i]; node->prefix[ncnt + i] = nt + right->prefix[i]; }
                par->prefix[pidx] = par->prefix[pidx + 1];
                osbt32_free_internal(t, rid);
                osbt32_internal_remove_child(par, pidx, pidx + 1);
            }
        }
    }

    if (t->height > 0 && t->internals[t->root].prefix[1] == OSBT32_EMPTY) {
        uint32_t old_root = t->root;
        t->root = t->internals[old_root].children[0];
        t->height--;
        osbt32_free_internal(t, old_root);
    }
    return true;
}
