#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <immintrin.h>

// Key-Value + 64-Bit Range-Aggregate AVX-512 Dynamic Order-Statistic B+Tree
// Supports: insert(k, v), erase(k), update(k, new_v), get(k, *out_v),
//           rank(k), select(idx), prefix_sum(k), range_sum(lo, hi)

#define OSAGG_EMPTY UINT32_MAX
#define OSAGG_MAX_LEAF 16
#define OSAGG_MIN_LEAF 6
#define OSAGG_MAX_CHILDREN 16
#define OSAGG_MIN_CHILDREN 6
#define OSAGG_MAX_HEIGHT 16

typedef struct __attribute__((aligned(64))) {
    uint32_t keys[16];  // 64B (Line 0): sorted ascending, padded with OSAGG_EMPTY
    int64_t  vals[16];  // 128B (Lines 1-2): associated 64-bit signed values
} OSAggLeaf;

typedef struct __attribute__((aligned(64))) {
    uint32_t keys[16];       // 64B  (Line 0)
    uint32_t prefix[16];     // 64B  (Line 1): inclusive subtree counts, unused = OSAGG_EMPTY
    uint32_t children[16];   // 64B  (Line 2): 32-bit pool indices
    int64_t  sum_prefix[16]; // 128B (Lines 3-4): inclusive subtree 64-bit value sums
} OSAggInternal;

typedef struct {
    OSAggLeaf *leaves;
    uint32_t leaf_cap, leaf_used;
    uint32_t *leaf_free;
    uint32_t leaf_free_len, leaf_free_cap;

    OSAggInternal *internals;
    uint32_t internal_cap, internal_used;
    uint32_t *internal_free;
    uint32_t internal_free_len, internal_free_cap;

    uint32_t root;
    uint32_t height;
    uint32_t size;
} OSAggBTAVX512;

static inline void *osagg_aligned_alloc64(size_t bytes) {
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (sz == 0) sz = 64;
    return aligned_alloc(64, sz);
}

static inline uint32_t osagg_alloc_leaf(OSAggBTAVX512 *t) {
    uint32_t id;
    if (t->leaf_free_len > 0) {
        id = t->leaf_free[--t->leaf_free_len];
    } else {
        if (t->leaf_used == t->leaf_cap) {
            uint32_t nc = t->leaf_cap ? t->leaf_cap * 2 : 64;
            OSAggLeaf *nl = (OSAggLeaf *)osagg_aligned_alloc64((size_t)nc * sizeof(OSAggLeaf));
            if (t->leaves) { memcpy(nl, t->leaves, (size_t)t->leaf_cap * sizeof(OSAggLeaf)); free(t->leaves); }
            t->leaves = nl;
            t->leaf_cap = nc;
        }
        id = t->leaf_used++;
    }
    _mm512_store_si512(t->leaves[id].keys, _mm512_set1_epi32((int)OSAGG_EMPTY));
    __m512i vz = _mm512_setzero_si512();
    _mm512_store_si512(t->leaves[id].vals, vz);
    _mm512_store_si512(t->leaves[id].vals + 8, vz);
    return id;
}

static inline void osagg_free_leaf(OSAggBTAVX512 *t, uint32_t id) {
    if (t->leaf_free_len == t->leaf_free_cap) {
        uint32_t nc = t->leaf_free_cap ? t->leaf_free_cap * 2 : 64;
        t->leaf_free = (uint32_t *)realloc(t->leaf_free, (size_t)nc * sizeof(uint32_t));
        t->leaf_free_cap = nc;
    }
    t->leaf_free[t->leaf_free_len++] = id;
}

static inline uint32_t osagg_alloc_internal(OSAggBTAVX512 *t) {
    uint32_t id;
    if (t->internal_free_len > 0) {
        id = t->internal_free[--t->internal_free_len];
    } else {
        if (t->internal_used == t->internal_cap) {
            uint32_t nc = t->internal_cap ? t->internal_cap * 2 : 16;
            OSAggInternal *ni = (OSAggInternal *)osagg_aligned_alloc64((size_t)nc * sizeof(OSAggInternal));
            if (t->internals) { memcpy(ni, t->internals, (size_t)t->internal_cap * sizeof(OSAggInternal)); free(t->internals); }
            t->internals = ni;
            t->internal_cap = nc;
        }
        id = t->internal_used++;
    }
    __m512i vmax = _mm512_set1_epi32((int)OSAGG_EMPTY);
    __m512i vz = _mm512_setzero_si512();
    _mm512_store_si512(t->internals[id].keys, vmax);
    _mm512_store_si512(t->internals[id].prefix, vmax);
    _mm512_store_si512(t->internals[id].children, vz);
    _mm512_store_si512(t->internals[id].sum_prefix, vz);
    _mm512_store_si512(t->internals[id].sum_prefix + 8, vz);
    return id;
}

static inline void osagg_free_internal(OSAggBTAVX512 *t, uint32_t id) {
    if (t->internal_free_len == t->internal_free_cap) {
        uint32_t nc = t->internal_free_cap ? t->internal_free_cap * 2 : 16;
        t->internal_free = (uint32_t *)realloc(t->internal_free, (size_t)nc * sizeof(uint32_t));
        t->internal_free_cap = nc;
    }
    t->internal_free[t->internal_free_len++] = id;
}

static inline void osagg_init(OSAggBTAVX512 *t) {
    memset(t, 0, sizeof(*t));
    t->root = osagg_alloc_leaf(t);
}

static inline void osagg_destroy(OSAggBTAVX512 *t) {
    free(t->leaves); free(t->leaf_free);
    free(t->internals); free(t->internal_free);
    memset(t, 0, sizeof(*t));
}

static inline size_t osagg_memory_bytes(const OSAggBTAVX512 *t) {
    uint32_t ll = t->leaf_used - t->leaf_free_len;
    uint32_t li = t->internal_used - t->internal_free_len;
    return (size_t)ll * sizeof(OSAggLeaf) + (size_t)li * sizeof(OSAggInternal);
}

static inline uint32_t osagg_count16(const uint32_t *a) {
    __mmask16 m = _mm512_cmpneq_epu32_mask(_mm512_load_si512(a), _mm512_set1_epi32((int)OSAGG_EMPTY));
    return (uint32_t)_mm_popcnt_u32(m);
}

// In-register insert val at pos (0..15) in 16x int64_t array using vpexpandq
static inline void osagg_insert_i64_16(int64_t *a, uint32_t pos, int64_t val) {
    __m512i vhi = _mm512_load_si512(a + 8);
    if (pos < 8) {
        __m512i vlo = _mm512_load_si512(a);
        int64_t carry = a[7];
        vlo = _mm512_mask_expand_epi64(_mm512_set1_epi64(val), (__mmask8)~(1u << pos), vlo);
        vhi = _mm512_mask_expand_epi64(_mm512_set1_epi64(carry), 0xFEu, vhi);
        _mm512_store_si512(a, vlo);
        _mm512_store_si512(a + 8, vhi);
    } else {
        vhi = _mm512_mask_expand_epi64(_mm512_set1_epi64(val), (__mmask8)~(1u << (pos - 8)), vhi);
        _mm512_store_si512(a + 8, vhi);
    }
}

// In-register erase at pos (0..15) in 16x int64_t array using vpcompressq (pads lane 15 with 0)
static inline void osagg_erase_i64_16(int64_t *a, uint32_t pos) {
    __m512i vhi = _mm512_load_si512(a + 8);
    __m512i vz = _mm512_setzero_si512();
    if (pos < 8) {
        __m512i vlo = _mm512_load_si512(a);
        int64_t carry = a[8];
        vlo = _mm512_mask_compress_epi64(_mm512_set1_epi64(carry), (__mmask8)~(1u << pos), vlo);
        vhi = _mm512_mask_compress_epi64(vz, 0xFEu, vhi);
        _mm512_store_si512(a, vlo);
        _mm512_store_si512(a + 8, vhi);
    } else {
        vhi = _mm512_mask_compress_epi64(vz, (__mmask8)~(1u << (pos - 8)), vhi);
        _mm512_store_si512(a + 8, vhi);
    }
}

// Masked 64-bit suffix add on sum_prefix[16] using 2x vpaddq
static inline void osagg_sum_add_suffix(OSAggInternal *node, uint32_t idx, int64_t delta) {
    __m512i vp = _mm512_load_si512(node->prefix);
    __mmask16 valid = _mm512_cmpneq_epu32_mask(vp, _mm512_set1_epi32((int)OSAGG_EMPTY));
    uint16_t suf = (uint16_t)(valid & (0xFFFFu << idx));
    __m512i vd = _mm512_set1_epi64(delta);
    __m512i s0 = _mm512_load_si512(node->sum_prefix);
    __m512i s1 = _mm512_load_si512(node->sum_prefix + 8);
    _mm512_store_si512(node->sum_prefix,     _mm512_mask_add_epi64(s0, (__mmask8)(suf & 0xFFu), s0, vd));
    _mm512_store_si512(node->sum_prefix + 8, _mm512_mask_add_epi64(s1, (__mmask8)(suf >> 8),    s1, vd));
}

// Update both count prefix (+1/-1) and 64-bit sum_prefix (+delta) at an ancestor node
static inline void osagg_anc_add(OSAggInternal *node, uint32_t idx, int32_t cnt_delta, int64_t val_delta) {
    __m512i vmax = _mm512_set1_epi32((int)OSAGG_EMPTY);
    __m512i vp = _mm512_load_si512(node->prefix);
    __mmask16 valid = _mm512_cmpneq_epu32_mask(vp, vmax);
    __mmask16 suf = valid & (__mmask16)(0xFFFFu << idx);
    vp = _mm512_mask_add_epi32(vp, suf, vp, _mm512_set1_epi32(cnt_delta));
    _mm512_store_si512(node->prefix, vp);

    __m512i vd = _mm512_set1_epi64(val_delta);
    __m512i s0 = _mm512_load_si512(node->sum_prefix);
    __m512i s1 = _mm512_load_si512(node->sum_prefix + 8);
    _mm512_store_si512(node->sum_prefix,     _mm512_mask_add_epi64(s0, (__mmask8)(suf & 0xFFu), s0, vd));
    _mm512_store_si512(node->sum_prefix + 8, _mm512_mask_add_epi64(s1, (__mmask8)(suf >> 8),    s1, vd));
}

static inline bool osagg_get(const OSAggBTAVX512 *t, uint32_t key, int64_t *out_val) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSAggInternal *node = &t->internals[cur];
        uint32_t idx = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(_mm512_load_si512(node->keys), vkey));
        cur = node->children[idx];
    }
    const OSAggLeaf *leaf = &t->leaves[cur];
    __mmask16 eq = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys), vkey);
    if (!eq) return false;
    if (out_val) *out_val = leaf->vals[__builtin_ctz((uint32_t)eq)];
    return true;
}

static inline uint32_t osagg_rank(const OSAggBTAVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    uint32_t cur = t->root, r = 0;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSAggInternal *node = &t->internals[cur];
        uint32_t idx = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(_mm512_load_si512(node->keys), vkey));
        uint32_t prev = node->prefix[(idx - 1u) & 15u];
        r += idx ? prev : 0u;
        cur = node->children[idx];
    }
    return r + (uint32_t)_mm_popcnt_u32(_mm512_cmplt_epu32_mask(_mm512_load_si512(t->leaves[cur].keys), vkey));
}

static inline uint32_t osagg_select(const OSAggBTAVX512 *t, uint32_t k) {
    if (k >= t->size) return OSAGG_EMPTY;
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSAggInternal *node = &t->internals[cur];
        uint32_t idx = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(_mm512_load_si512(node->prefix), _mm512_set1_epi32((int)k)));
        uint32_t prev = node->prefix[(idx - 1u) & 15u];
        k -= idx ? prev : 0u;
        cur = node->children[idx];
    }
    return t->leaves[cur].keys[k];
}

// Sum of values for all keys strictly less than key
static inline int64_t osagg_prefix_sum(const OSAggBTAVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    uint32_t cur = t->root;
    int64_t sum = 0;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSAggInternal *node = &t->internals[cur];
        uint32_t idx = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(_mm512_load_si512(node->keys), vkey));
        int64_t prev = node->sum_prefix[(idx - 1u) & 15u];
        sum += idx ? prev : 0;
        cur = node->children[idx];
    }
    const OSAggLeaf *leaf = &t->leaves[cur];
    __mmask16 lt = _mm512_cmplt_epu32_mask(_mm512_load_si512(leaf->keys), vkey);
    __m512i v0 = _mm512_maskz_load_epi64((__mmask8)(lt & 0xFFu), leaf->vals);
    __m512i v1 = _mm512_maskz_load_epi64((__mmask8)(lt >> 8),    leaf->vals + 8);
    sum += _mm512_reduce_add_epi64(_mm512_add_epi64(v0, v1));
    return sum;
}

// Sum of values for keys in [lo, hi)
static inline int64_t osagg_range_sum(const OSAggBTAVX512 *t, uint32_t lo, uint32_t hi) {
    if (lo >= hi) return 0;
    return osagg_prefix_sum(t, hi) - osagg_prefix_sum(t, lo);
}

// Update existing key's value in-place, propagating 64-bit delta via 2x masked vpaddq per level
static inline bool osagg_update(OSAggBTAVX512 *t, uint32_t key, int64_t new_val) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    uint32_t path_node[OSAGG_MAX_HEIGHT], path_idx[OSAGG_MAX_HEIGHT];
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        path_node[d] = cur;
        uint32_t idx = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(_mm512_load_si512(t->internals[cur].keys), vkey));
        path_idx[d] = idx;
        cur = t->internals[cur].children[idx];
    }
    OSAggLeaf *leaf = &t->leaves[cur];
    __mmask16 eq = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys), vkey);
    if (!eq) return false;
    uint32_t pos = (uint32_t)__builtin_ctz((uint32_t)eq);
    int64_t delta = new_val - leaf->vals[pos];
    leaf->vals[pos] = new_val;
    if (delta != 0) {
        for (int d = (int)t->height - 1; d >= 0; --d) {
            osagg_sum_add_suffix(&t->internals[path_node[d]], path_idx[d], delta);
        }
    }
    return true;
}

static inline void osagg_internal_insert_split(
    OSAggInternal *node, uint32_t idx, uint32_t sep_key,
    uint32_t right_child, uint32_t left_sz, int64_t left_sum, int64_t val_delta
) {
    __mmask16 km = (__mmask16)~(1u << idx);
    __mmask16 cm = (__mmask16)~(1u << (idx + 1));

    __m512i vk = _mm512_load_si512(node->keys);
    _mm512_store_si512(node->keys, _mm512_mask_expand_epi32(_mm512_set1_epi32((int)sep_key), km, vk));

    __m512i vc = _mm512_load_si512(node->children);
    _mm512_store_si512(node->children, _mm512_mask_expand_epi32(_mm512_set1_epi32((int)right_child), cm, vc));

    uint32_t prev_c = (idx > 0) ? node->prefix[idx - 1] : 0;
    int64_t  prev_s = (idx > 0) ? node->sum_prefix[idx - 1] : 0;

    // Increment suffix of prefix (+1) and sum_prefix (+val_delta), then insert left's new prefix at idx
    osagg_anc_add(node, idx, 1, val_delta);
    __m512i vp = _mm512_load_si512(node->prefix);
    _mm512_store_si512(node->prefix, _mm512_mask_expand_epi32(_mm512_set1_epi32((int)(prev_c + left_sz)), km, vp));
    osagg_insert_i64_16(node->sum_prefix, idx, prev_s + left_sum);
}

static inline bool osagg_insert(OSAggBTAVX512 *t, uint32_t key, int64_t val) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    __m512i vmax = _mm512_set1_epi32((int)OSAGG_EMPTY);

    uint32_t path_node[OSAGG_MAX_HEIGHT], path_idx[OSAGG_MAX_HEIGHT];
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        path_node[d] = cur;
        uint32_t idx = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(_mm512_load_si512(t->internals[cur].keys), vkey));
        path_idx[d] = idx;
        cur = t->internals[cur].children[idx];
    }

    OSAggLeaf *leaf = &t->leaves[cur];
    __m512i vk = _mm512_load_si512(leaf->keys);
    if (_mm512_cmpeq_epu32_mask(vk, vkey) != 0) return false;
    uint32_t pos = (uint32_t)_mm_popcnt_u32(_mm512_cmplt_epu32_mask(vk, vkey));
    t->size++;

    if (leaf->keys[15] == OSAGG_EMPTY) {
        vk = _mm512_mask_expand_epi32(vkey, (__mmask16)~(1u << pos), vk);
        _mm512_store_si512(leaf->keys, vk);
        osagg_insert_i64_16(leaf->vals, pos, val);
        for (int d = (int)t->height - 1; d >= 0; --d) {
            osagg_anc_add(&t->internals[path_node[d]], path_idx[d], 1, val);
        }
        return true;
    }

    // Leaf full (16 keys) -> split into 8 + 9
    uint32_t tk[17];
    int64_t  tv[17];
    memcpy(tk, leaf->keys, 16 * sizeof(uint32_t));
    memcpy(tv, leaf->vals, 16 * sizeof(int64_t));
    if (pos < 16) {
        memmove(&tk[pos + 1], &tk[pos], (16 - pos) * sizeof(uint32_t));
        memmove(&tv[pos + 1], &tv[pos], (16 - pos) * sizeof(int64_t));
    }
    tk[pos] = key; tv[pos] = val;

    uint32_t right_id = osagg_alloc_leaf(t);
    leaf = &t->leaves[cur];
    OSAggLeaf *rleaf = &t->leaves[right_id];
    _mm512_store_si512(leaf->keys, _mm512_mask_loadu_epi32(vmax, 0x00FFu, tk));
    _mm512_store_si512(rleaf->keys, _mm512_mask_loadu_epi32(vmax, 0x01FFu, tk + 8));

    int64_t left_sum = 0, right_sum = 0;
    for (int i = 0; i < 8; ++i) { leaf->vals[i] = tv[i]; left_sum += tv[i]; }
    for (int i = 8; i < 16; ++i) leaf->vals[i] = 0;
    for (int i = 0; i < 9; ++i) { rleaf->vals[i] = tv[8 + i]; right_sum += tv[8 + i]; }
    for (int i = 9; i < 16; ++i) rleaf->vals[i] = 0;

    uint32_t promote_key = tk[8], new_right = right_id, left_sz = 8, right_sz = 9;

    for (int d = (int)t->height - 1; d >= 0; --d) {
        uint32_t nid = path_node[d], idx = path_idx[d];
        OSAggInternal *node = &t->internals[nid];
        if (node->prefix[15] == OSAGG_EMPTY) {
            osagg_internal_insert_split(node, idx, promote_key, new_right, left_sz, left_sum, val);
            for (int a = d - 1; a >= 0; --a) {
                osagg_anc_add(&t->internals[path_node[a]], path_idx[a], 1, val);
            }
            return true;
        }

        // Split full internal node (16 children -> 8 + 9)
        uint32_t tkeys[16], tchild[17], tsz[17];
        int64_t  tsum[17];
        uint32_t prev_p = 0; int64_t prev_s = 0;
        for (uint32_t i = 0; i < 16; ++i) {
            tsz[i] = node->prefix[i] - prev_p; prev_p = node->prefix[i];
            tsum[i] = node->sum_prefix[i] - prev_s; prev_s = node->sum_prefix[i];
        }
        memcpy(tkeys, node->keys, 15 * sizeof(uint32_t));
        memcpy(tchild, node->children, 16 * sizeof(uint32_t));
        if (idx < 15) memmove(&tkeys[idx + 1], &tkeys[idx], (15 - idx) * sizeof(uint32_t));
        tkeys[idx] = promote_key;
        if (idx + 1 < 16) {
            memmove(&tchild[idx + 2], &tchild[idx + 1], (16 - (idx + 1)) * sizeof(uint32_t));
            memmove(&tsz[idx + 2], &tsz[idx + 1], (16 - (idx + 1)) * sizeof(uint32_t));
            memmove(&tsum[idx + 2], &tsum[idx + 1], (16 - (idx + 1)) * sizeof(int64_t));
        }
        tchild[idx + 1] = new_right;
        tsz[idx] = left_sz; tsz[idx + 1] = right_sz;
        tsum[idx] = left_sum; tsum[idx + 1] = right_sum;

        uint32_t rid = osagg_alloc_internal(t);
        node = &t->internals[nid];
        OSAggInternal *rnode = &t->internals[rid];

        _mm512_store_si512(node->keys, _mm512_mask_loadu_epi32(vmax, 0x007Fu, tkeys));
        _mm512_store_si512(node->children, _mm512_mask_loadu_epi32(_mm512_setzero_si512(), 0x00FFu, tchild));
        uint32_t lp = 0; int64_t ls = 0;
        for (int i = 0; i < 8; ++i) { lp += tsz[i]; ls += tsum[i]; node->prefix[i] = lp; node->sum_prefix[i] = ls; }
        for (int i = 8; i < 16; ++i) { node->prefix[i] = OSAGG_EMPTY; node->sum_prefix[i] = 0; }

        _mm512_store_si512(rnode->keys, _mm512_mask_loadu_epi32(vmax, 0x00FFu, tkeys + 8));
        _mm512_store_si512(rnode->children, _mm512_mask_loadu_epi32(_mm512_setzero_si512(), 0x01FFu, tchild + 8));
        uint32_t rp = 0; int64_t rs = 0;
        for (int i = 0; i < 9; ++i) { rp += tsz[8 + i]; rs += tsum[8 + i]; rnode->prefix[i] = rp; rnode->sum_prefix[i] = rs; }
        for (int i = 9; i < 16; ++i) { rnode->prefix[i] = OSAGG_EMPTY; rnode->sum_prefix[i] = 0; }

        promote_key = tkeys[7]; new_right = rid; left_sz = lp; right_sz = rp; left_sum = ls; right_sum = rs;
    }

    uint32_t nr_id = osagg_alloc_internal(t);
    OSAggInternal *nr = &t->internals[nr_id];
    nr->keys[0] = promote_key;
    nr->children[0] = t->root; nr->children[1] = new_right;
    nr->prefix[0] = left_sz; nr->prefix[1] = left_sz + right_sz;
    nr->sum_prefix[0] = left_sum; nr->sum_prefix[1] = left_sum + right_sum;
    t->root = nr_id;
    t->height++;
    return true;
}

static inline void osagg_internal_remove_child(OSAggInternal *node, uint32_t key_idx, uint32_t del_idx) {
    __m512i vmax = _mm512_set1_epi32((int)OSAGG_EMPTY);
    _mm512_store_si512(node->keys, _mm512_mask_compress_epi32(vmax, (__mmask16)~(1u << key_idx), _mm512_load_si512(node->keys)));
    _mm512_store_si512(node->children, _mm512_mask_compress_epi32(_mm512_setzero_si512(), (__mmask16)~(1u << del_idx), _mm512_load_si512(node->children)));
    _mm512_store_si512(node->prefix, _mm512_mask_compress_epi32(vmax, (__mmask16)~(1u << del_idx), _mm512_load_si512(node->prefix)));
    osagg_erase_i64_16(node->sum_prefix, del_idx);
}

static inline bool osagg_erase(OSAggBTAVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    __m512i vmax = _mm512_set1_epi32((int)OSAGG_EMPTY);

    uint32_t path_node[OSAGG_MAX_HEIGHT], path_idx[OSAGG_MAX_HEIGHT];
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        path_node[d] = cur;
        uint32_t idx = (uint32_t)_mm_popcnt_u32(_mm512_cmple_epu32_mask(_mm512_load_si512(t->internals[cur].keys), vkey));
        path_idx[d] = idx;
        cur = t->internals[cur].children[idx];
    }

    OSAggLeaf *leaf = &t->leaves[cur];
    __m512i vk = _mm512_load_si512(leaf->keys);
    __mmask16 eq = _mm512_cmpeq_epu32_mask(vk, vkey);
    if (!eq) return false;
    uint32_t pos = (uint32_t)__builtin_ctz((uint32_t)eq);
    int64_t removed_val = leaf->vals[pos];

    _mm512_store_si512(leaf->keys, _mm512_mask_compress_epi32(vmax, (__mmask16)~eq, vk));
    osagg_erase_i64_16(leaf->vals, pos);
    t->size--;

    for (int d = (int)t->height - 1; d >= 0; --d) {
        osagg_anc_add(&t->internals[path_node[d]], path_idx[d], -1, -removed_val);
    }

    if (t->height == 0 || leaf->keys[OSAGG_MIN_LEAF - 1] != OSAGG_EMPTY) return true;

    int d = (int)t->height - 1;
    OSAggInternal *parent = &t->internals[path_node[d]];
    uint32_t idx = path_idx[d], pcount = osagg_count16(parent->prefix), lcount = osagg_count16(leaf->keys);
    bool merged = false;

    if (idx > 0) {
        OSAggLeaf *left = &t->leaves[parent->children[idx - 1]];
        uint32_t left_cnt = osagg_count16(left->keys);
        if (left_cnt > OSAGG_MIN_LEAF) {
            uint32_t bk = left->keys[left_cnt - 1];
            int64_t  bv = left->vals[left_cnt - 1];
            left->keys[left_cnt - 1] = OSAGG_EMPTY; left->vals[left_cnt - 1] = 0;
            _mm512_store_si512(leaf->keys, _mm512_mask_expand_epi32(_mm512_set1_epi32((int)bk), 0xFFFEu, _mm512_load_si512(leaf->keys)));
            osagg_insert_i64_16(leaf->vals, 0, bv);
            parent->keys[idx - 1] = bk;
            parent->prefix[idx - 1] -= 1;
            parent->sum_prefix[idx - 1] -= bv;
            return true;
        } else {
            for (uint32_t i = 0; i < lcount; ++i) { left->keys[left_cnt + i] = leaf->keys[i]; left->vals[left_cnt + i] = leaf->vals[i]; }
            parent->prefix[idx - 1] = parent->prefix[idx];
            parent->sum_prefix[idx - 1] = parent->sum_prefix[idx];
            osagg_free_leaf(t, cur);
            osagg_internal_remove_child(parent, idx - 1, idx);
            merged = true;
        }
    } else if (idx + 1 < pcount) {
        OSAggLeaf *right = &t->leaves[parent->children[idx + 1]];
        uint32_t right_cnt = osagg_count16(right->keys);
        if (right_cnt > OSAGG_MIN_LEAF) {
            uint32_t bk = right->keys[0];
            int64_t  bv = right->vals[0];
            _mm512_store_si512(right->keys, _mm512_mask_compress_epi32(vmax, 0xFFFEu, _mm512_load_si512(right->keys)));
            osagg_erase_i64_16(right->vals, 0);
            leaf->keys[lcount] = bk; leaf->vals[lcount] = bv;
            parent->keys[idx] = right->keys[0];
            parent->prefix[idx] += 1;
            parent->sum_prefix[idx] += bv;
            return true;
        } else {
            for (uint32_t i = 0; i < right_cnt; ++i) { leaf->keys[lcount + i] = right->keys[i]; leaf->vals[lcount + i] = right->vals[i]; }
            parent->prefix[idx] = parent->prefix[idx + 1];
            parent->sum_prefix[idx] = parent->sum_prefix[idx + 1];
            osagg_free_leaf(t, parent->children[idx + 1]);
            osagg_internal_remove_child(parent, idx, idx + 1);
            merged = true;
        }
    }
    if (!merged) return true;

    for (; d > 0; --d) {
        uint32_t nid = path_node[d];
        OSAggInternal *node = &t->internals[nid];
        uint32_t ncnt = osagg_count16(node->prefix);
        if (ncnt >= OSAGG_MIN_CHILDREN) return true;

        OSAggInternal *par = &t->internals[path_node[d - 1]];
        uint32_t pidx = path_idx[d - 1], pcnt = osagg_count16(par->prefix);
        if (pidx > 0) {
            uint32_t lid = par->children[pidx - 1];
            OSAggInternal *left = &t->internals[lid];
            uint32_t lcnt = osagg_count16(left->prefix);
            if (lcnt > OSAGG_MIN_CHILDREN) {
                uint32_t mc = left->children[lcnt - 1], mk = par->keys[pidx - 1], npk = left->keys[lcnt - 2];
                uint32_t msz = left->prefix[lcnt - 1] - left->prefix[lcnt - 2];
                int64_t  msum = left->sum_prefix[lcnt - 1] - left->sum_prefix[lcnt - 2];
                left->keys[lcnt - 2] = OSAGG_EMPTY; left->prefix[lcnt - 1] = OSAGG_EMPTY;
                left->children[lcnt - 1] = 0; left->sum_prefix[lcnt - 1] = 0;

                _mm512_store_si512(node->keys, _mm512_mask_expand_epi32(_mm512_set1_epi32((int)mk), 0xFFFEu, _mm512_load_si512(node->keys)));
                _mm512_store_si512(node->children, _mm512_mask_expand_epi32(_mm512_set1_epi32((int)mc), 0xFFFEu, _mm512_load_si512(node->children)));
                osagg_anc_add(node, 0, (int32_t)msz, msum);
                _mm512_store_si512(node->prefix, _mm512_mask_expand_epi32(_mm512_set1_epi32((int)msz), 0xFFFEu, _mm512_load_si512(node->prefix)));
                osagg_insert_i64_16(node->sum_prefix, 0, msum);

                par->keys[pidx - 1] = npk;
                par->prefix[pidx - 1] -= msz;
                par->sum_prefix[pidx - 1] -= msum;
                return true;
            } else {
                uint32_t lt = left->prefix[lcnt - 1];
                int64_t  ls = left->sum_prefix[lcnt - 1];
                left->keys[lcnt - 1] = par->keys[pidx - 1];
                for (uint32_t i = 0; i + 1 < ncnt; ++i) left->keys[lcnt + i] = node->keys[i];
                for (uint32_t i = 0; i < ncnt; ++i) {
                    left->children[lcnt + i] = node->children[i];
                    left->prefix[lcnt + i] = lt + node->prefix[i];
                    left->sum_prefix[lcnt + i] = ls + node->sum_prefix[i];
                }
                par->prefix[pidx - 1] = par->prefix[pidx];
                par->sum_prefix[pidx - 1] = par->sum_prefix[pidx];
                osagg_free_internal(t, nid);
                osagg_internal_remove_child(par, pidx - 1, pidx);
            }
        } else if (pidx + 1 < pcnt) {
            uint32_t rid = par->children[pidx + 1];
            OSAggInternal *right = &t->internals[rid];
            uint32_t rcnt = osagg_count16(right->prefix);
            if (rcnt > OSAGG_MIN_CHILDREN) {
                uint32_t mc = right->children[0], mk = par->keys[pidx], npk = right->keys[0];
                uint32_t msz = right->prefix[0];
                int64_t  msum = right->sum_prefix[0];
                node->keys[ncnt - 1] = mk; node->children[ncnt] = mc;
                node->prefix[ncnt] = node->prefix[ncnt - 1] + msz;
                node->sum_prefix[ncnt] = node->sum_prefix[ncnt - 1] + msum;

                _mm512_store_si512(right->keys, _mm512_mask_compress_epi32(vmax, 0xFFFEu, _mm512_load_si512(right->keys)));
                _mm512_store_si512(right->children, _mm512_mask_compress_epi32(_mm512_setzero_si512(), 0xFFFEu, _mm512_load_si512(right->children)));
                _mm512_store_si512(right->prefix, _mm512_mask_compress_epi32(vmax, 0xFFFEu, _mm512_load_si512(right->prefix)));
                osagg_erase_i64_16(right->sum_prefix, 0);
                osagg_anc_add(right, 0, -(int32_t)msz, -msum);

                par->keys[pidx] = npk;
                par->prefix[pidx] += msz;
                par->sum_prefix[pidx] += msum;
                return true;
            } else {
                uint32_t nt = node->prefix[ncnt - 1];
                int64_t  ns = node->sum_prefix[ncnt - 1];
                node->keys[ncnt - 1] = par->keys[pidx];
                for (uint32_t i = 0; i + 1 < rcnt; ++i) node->keys[ncnt + i] = right->keys[i];
                for (uint32_t i = 0; i < rcnt; ++i) {
                    node->children[ncnt + i] = right->children[i];
                    node->prefix[ncnt + i] = nt + right->prefix[i];
                    node->sum_prefix[ncnt + i] = ns + right->sum_prefix[i];
                }
                par->prefix[pidx] = par->prefix[pidx + 1];
                par->sum_prefix[pidx] = par->sum_prefix[pidx + 1];
                osagg_free_internal(t, rid);
                osagg_internal_remove_child(par, pidx, pidx + 1);
            }
        }
    }

    if (t->height > 0 && t->internals[t->root].prefix[1] == OSAGG_EMPTY) {
        uint32_t old_root = t->root;
        t->root = t->internals[old_root].children[0];
        t->height--;
        osagg_free_internal(t, old_root);
    }
    return true;
}
