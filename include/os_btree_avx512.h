#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <immintrin.h>

#define OSBT_EMPTY UINT32_MAX
#define OSBT_MAX_LEAF 16
#define OSBT_MIN_LEAF 6
#define OSBT_MAX_CHILDREN 16
#define OSBT_MIN_CHILDREN 6
#define OSBT_MAX_HEIGHT 16

typedef struct __attribute__((aligned(64))) {
    uint32_t keys[16];
} OSBTLeaf;

typedef struct __attribute__((aligned(64))) {
    uint32_t keys[16];     // keys[0..C-2], rest OSBT_EMPTY
    uint32_t prefix[16];   // prefix[0..C-1] = inclusive subtree sizes, rest OSBT_EMPTY
    uint32_t children[16]; // pool indices
} OSBTInternal;

typedef struct {
    OSBTLeaf *leaves;
    uint32_t leaf_cap;
    uint32_t leaf_used;
    uint32_t *leaf_free;
    uint32_t leaf_free_len;
    uint32_t leaf_free_cap;

    OSBTInternal *internals;
    uint32_t internal_cap;
    uint32_t internal_used;
    uint32_t *internal_free;
    uint32_t internal_free_len;
    uint32_t internal_free_cap;

    uint32_t root;
    uint32_t height; // 0 = root is a leaf
    uint32_t size;
} OSBTAVX512;

static inline void *osbt_aligned_alloc64(size_t bytes) {
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (sz == 0) sz = 64;
    void *p = aligned_alloc(64, sz);
    return p;
}

static inline uint32_t osbt_alloc_leaf(OSBTAVX512 *t) {
    uint32_t id;
    if (t->leaf_free_len > 0) {
        id = t->leaf_free[--t->leaf_free_len];
    } else {
        if (t->leaf_used == t->leaf_cap) {
            uint32_t new_cap = t->leaf_cap ? t->leaf_cap * 2 : 64;
            OSBTLeaf *nl = (OSBTLeaf *)osbt_aligned_alloc64((size_t)new_cap * sizeof(OSBTLeaf));
            if (t->leaves) {
                memcpy(nl, t->leaves, (size_t)t->leaf_cap * sizeof(OSBTLeaf));
                free(t->leaves);
            }
            t->leaves = nl;
            t->leaf_cap = new_cap;
        }
        id = t->leaf_used++;
    }
    _mm512_store_si512(t->leaves[id].keys, _mm512_set1_epi32((int)OSBT_EMPTY));
    return id;
}

static inline void osbt_free_leaf(OSBTAVX512 *t, uint32_t id) {
    if (t->leaf_free_len == t->leaf_free_cap) {
        uint32_t nc = t->leaf_free_cap ? t->leaf_free_cap * 2 : 64;
        t->leaf_free = (uint32_t *)realloc(t->leaf_free, (size_t)nc * sizeof(uint32_t));
        t->leaf_free_cap = nc;
    }
    t->leaf_free[t->leaf_free_len++] = id;
}

static inline uint32_t osbt_alloc_internal(OSBTAVX512 *t) {
    uint32_t id;
    if (t->internal_free_len > 0) {
        id = t->internal_free[--t->internal_free_len];
    } else {
        if (t->internal_used == t->internal_cap) {
            uint32_t new_cap = t->internal_cap ? t->internal_cap * 2 : 16;
            OSBTInternal *ni = (OSBTInternal *)osbt_aligned_alloc64((size_t)new_cap * sizeof(OSBTInternal));
            if (t->internals) {
                memcpy(ni, t->internals, (size_t)t->internal_cap * sizeof(OSBTInternal));
                free(t->internals);
            }
            t->internals = ni;
            t->internal_cap = new_cap;
        }
        id = t->internal_used++;
    }
    __m512i vmax = _mm512_set1_epi32((int)OSBT_EMPTY);
    _mm512_store_si512(t->internals[id].keys, vmax);
    _mm512_store_si512(t->internals[id].prefix, vmax);
    _mm512_store_si512(t->internals[id].children, _mm512_setzero_si512());
    return id;
}

static inline void osbt_free_internal(OSBTAVX512 *t, uint32_t id) {
    if (t->internal_free_len == t->internal_free_cap) {
        uint32_t nc = t->internal_free_cap ? t->internal_free_cap * 2 : 16;
        t->internal_free = (uint32_t *)realloc(t->internal_free, (size_t)nc * sizeof(uint32_t));
        t->internal_free_cap = nc;
    }
    t->internal_free[t->internal_free_len++] = id;
}

static inline void osbt_init(OSBTAVX512 *t) {
    memset(t, 0, sizeof(*t));
    t->root = osbt_alloc_leaf(t);
    t->height = 0;
    t->size = 0;
}

static inline void osbt_destroy(OSBTAVX512 *t) {
    free(t->leaves);
    free(t->leaf_free);
    free(t->internals);
    free(t->internal_free);
    memset(t, 0, sizeof(*t));
}

static inline size_t osbt_memory_bytes(const OSBTAVX512 *t) {
    uint32_t live_leaves = t->leaf_used - t->leaf_free_len;
    uint32_t live_internals = t->internal_used - t->internal_free_len;
    return (size_t)live_leaves * sizeof(OSBTLeaf) + (size_t)live_internals * sizeof(OSBTInternal);
}

static inline uint32_t osbt_leaf_count(const OSBTLeaf *leaf) {
    __m512i vk = _mm512_load_si512(leaf->keys);
    __mmask16 m = _mm512_cmpneq_epu32_mask(vk, _mm512_set1_epi32((int)OSBT_EMPTY));
    return (uint32_t)_mm_popcnt_u32(m);
}

static inline uint32_t osbt_internal_count(const OSBTInternal *node) {
    __m512i vp = _mm512_load_si512(node->prefix);
    __mmask16 m = _mm512_cmpneq_epu32_mask(vp, _mm512_set1_epi32((int)OSBT_EMPTY));
    return (uint32_t)_mm_popcnt_u32(m);
}

static inline bool osbt_contains(const OSBTAVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBTInternal *node = &t->internals[cur];
        __m512i vk = _mm512_load_si512(node->keys);
        __mmask16 m = _mm512_cmple_epu32_mask(vk, vkey);
        uint32_t idx = (uint32_t)_mm_popcnt_u32(m);
        cur = node->children[idx];
    }
    __m512i vk = _mm512_load_si512(t->leaves[cur].keys);
    return _mm512_cmpeq_epu32_mask(vk, vkey) != 0;
}

static inline uint32_t osbt_lower_bound(const OSBTAVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    uint32_t cur = t->root;
    uint32_t fb_node = OSBT_EMPTY;
    uint32_t fb_child = 0;
    uint32_t fb_depth = 0;

    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBTInternal *node = &t->internals[cur];
        __m512i vk = _mm512_load_si512(node->keys);
        __mmask16 m = _mm512_cmple_epu32_mask(vk, vkey);
        uint32_t idx = (uint32_t)_mm_popcnt_u32(m);
        if (node->keys[idx] != OSBT_EMPTY) {
            fb_node = cur;
            fb_child = idx + 1;
            fb_depth = d;
        }
        cur = node->children[idx];
    }
    const OSBTLeaf *leaf = &t->leaves[cur];
    __m512i vk = _mm512_load_si512(leaf->keys);
    __mmask16 lt = _mm512_cmplt_epu32_mask(vk, vkey);
    uint32_t pos = (uint32_t)_mm_popcnt_u32(lt);
    if (pos < 16 && leaf->keys[pos] != OSBT_EMPTY) {
        return leaf->keys[pos];
    }
    if (fb_node == OSBT_EMPTY) return OSBT_EMPTY;
    cur = t->internals[fb_node].children[fb_child];
    for (uint32_t d = fb_depth + 1; d < t->height; ++d) {
        cur = t->internals[cur].children[0];
    }
    return t->leaves[cur].keys[0];
}

// Number of elements strictly less than key
static inline uint32_t osbt_rank(const OSBTAVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    uint32_t cur = t->root;
    uint32_t r = 0;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBTInternal *node = &t->internals[cur];
        __m512i vk = _mm512_load_si512(node->keys);
        __mmask16 m = _mm512_cmple_epu32_mask(vk, vkey);
        uint32_t idx = (uint32_t)_mm_popcnt_u32(m);
        uint32_t prev = node->prefix[(idx - 1u) & 15u];
        r += idx ? prev : 0u;
        cur = node->children[idx];
    }
    __m512i vk = _mm512_load_si512(t->leaves[cur].keys);
    r += (uint32_t)_mm_popcnt_u32(_mm512_cmplt_epu32_mask(vk, vkey));
    return r;
}

// k-th smallest element (0-indexed), returns OSBT_EMPTY if k >= size
static inline uint32_t osbt_select(const OSBTAVX512 *t, uint32_t k) {
    if (k >= t->size) return OSBT_EMPTY;
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        const OSBTInternal *node = &t->internals[cur];
        __m512i vp = _mm512_load_si512(node->prefix);
        __mmask16 m = _mm512_cmple_epu32_mask(vp, _mm512_set1_epi32((int)k));
        uint32_t idx = (uint32_t)_mm_popcnt_u32(m);
        uint32_t prev = node->prefix[(idx - 1u) & 15u];
        k -= idx ? prev : 0u;
        cur = node->children[idx];
    }
    return t->leaves[cur].keys[k];
}

// Helper: insert (sep_key, right_child, left_new_size, right_size) into internal node at child position idx
// Precondition: node has < 16 children, and prefix[idx..C-1] has NOT yet been incremented for the new key.
// On entry: old child[idx] was split into (child[idx] of size left_sz) and (right_child of size right_sz).
// Note: left_sz + right_sz == old_child_size + 1!
static inline void osbt_internal_insert_split(
    OSBTInternal *node, uint32_t idx, uint32_t sep_key,
    uint32_t right_child, uint32_t left_sz
) {
    __m512i vmax = _mm512_set1_epi32((int)OSBT_EMPTY);
    // 1. Insert sep_key into keys at position idx (single vpexpandd!)
    __m512i vk = _mm512_load_si512(node->keys);
    __mmask16 km = (__mmask16)~(1u << idx);
    vk = _mm512_mask_expand_epi32(_mm512_set1_epi32((int)sep_key), km, vk);
    _mm512_store_si512(node->keys, vk);

    // 2. Insert right_child into children at position idx+1 (single vpexpandd!)
    __m512i vc = _mm512_load_si512(node->children);
    __mmask16 cm = (__mmask16)~(1u << (idx + 1));
    vc = _mm512_mask_expand_epi32(_mm512_set1_epi32((int)right_child), cm, vc);
    _mm512_store_si512(node->children, vc);

    // 3. Update prefix:
    //    prefix_before = (idx > 0 ? node->prefix[idx - 1] : 0)
    //    new prefix[idx] = prefix_before + left_sz
    //    new prefix[idx+1] = prefix_before + left_sz + right_sz (= old prefix[idx] + 1)
    //    new prefix[j+1] = old prefix[j] + 1 for j > idx (valid lanes)
    uint32_t prev = (idx > 0) ? node->prefix[idx - 1] : 0;
    uint32_t new_left_pref = prev + left_sz;
    __m512i vp = _mm512_load_si512(node->prefix);
    __mmask16 valid = _mm512_cmpneq_epu32_mask(vp, vmax);
    __mmask16 suf = valid & (__mmask16)(0xFFFFu << idx);
    // First increment old prefix[idx..C-1] by 1 (now old prefix[idx] == new prefix[idx+1]!)
    vp = _mm512_mask_add_epi32(vp, suf, vp, _mm512_set1_epi32(1));
    // Then expand at position idx inserting new_left_pref!
    vp = _mm512_mask_expand_epi32(_mm512_set1_epi32((int)new_left_pref), km, vp);
    _mm512_store_si512(node->prefix, vp);
}

static inline bool osbt_insert(OSBTAVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    __m512i vmax = _mm512_set1_epi32((int)OSBT_EMPTY);
    __m512i vone = _mm512_set1_epi32(1);

    uint32_t path_node[OSBT_MAX_HEIGHT];
    uint32_t path_idx[OSBT_MAX_HEIGHT];
    uint32_t cur = t->root;

    for (uint32_t d = 0; d < t->height; ++d) {
        path_node[d] = cur;
        const OSBTInternal *node = &t->internals[cur];
        __m512i vk = _mm512_load_si512(node->keys);
        __mmask16 m = _mm512_cmple_epu32_mask(vk, vkey);
        uint32_t idx = (uint32_t)_mm_popcnt_u32(m);
        path_idx[d] = idx;
        cur = node->children[idx];
    }

    OSBTLeaf *leaf = &t->leaves[cur];
    __m512i vk = _mm512_load_si512(leaf->keys);
    if (_mm512_cmpeq_epu32_mask(vk, vkey) != 0) {
        return false; // duplicate
    }
    uint32_t pos = (uint32_t)_mm_popcnt_u32(_mm512_cmplt_epu32_mask(vk, vkey));
    t->size++;

    // Fast path: leaf not full (keys[15] == OSBT_EMPTY)
    if (leaf->keys[15] == OSBT_EMPTY) {
        __mmask16 em = (__mmask16)~(1u << pos);
        vk = _mm512_mask_expand_epi32(vkey, em, vk);
        _mm512_store_si512(leaf->keys, vk);
        for (int d = (int)t->height - 1; d >= 0; --d) {
            OSBTInternal *node = &t->internals[path_node[d]];
            __m512i vp = _mm512_load_si512(node->prefix);
            __mmask16 valid = _mm512_cmpneq_epu32_mask(vp, vmax);
            __mmask16 suf = valid & (__mmask16)(0xFFFFu << path_idx[d]);
            vp = _mm512_mask_add_epi32(vp, suf, vp, vone);
            _mm512_store_si512(node->prefix, vp);
        }
        return true;
    }

    // Leaf is full (16 keys) -> split into 8 + 9 (total 17 keys)
    uint32_t tmp[17];
    _mm512_storeu_si512(tmp, vk);
    if (pos < 16) {
        memmove(&tmp[pos + 1], &tmp[pos], (16 - pos) * sizeof(uint32_t));
    }
    tmp[pos] = key;

    uint32_t right_id = osbt_alloc_leaf(t);
    leaf = &t->leaves[cur]; // re-fetch in case realloc moved leaves
    OSBTLeaf *rleaf = &t->leaves[right_id];
    // Left gets 8 keys, right gets 9 keys
    __m512i vl = _mm512_mask_loadu_epi32(vmax, 0x00FFu, tmp);
    __m512i vr = _mm512_mask_loadu_epi32(vmax, 0x01FFu, tmp + 8);
    _mm512_store_si512(leaf->keys, vl);
    _mm512_store_si512(rleaf->keys, vr);

    uint32_t promote_key = tmp[8];
    uint32_t new_right = right_id;
    uint32_t left_sz = 8;
    uint32_t right_sz = 9;

    // Propagate split upward
    for (int d = (int)t->height - 1; d >= 0; --d) {
        uint32_t nid = path_node[d];
        uint32_t idx = path_idx[d];
        OSBTInternal *node = &t->internals[nid];

        if (node->prefix[15] == OSBT_EMPTY) {
            // Internal node has room (< 16 children)
            osbt_internal_insert_split(node, idx, promote_key, new_right, left_sz);
            // Increment prefix on remaining ancestors
            for (int a = d - 1; a >= 0; --a) {
                OSBTInternal *anc = &t->internals[path_node[a]];
                __m512i vp = _mm512_load_si512(anc->prefix);
                __mmask16 valid = _mm512_cmpneq_epu32_mask(vp, vmax);
                __mmask16 suf = valid & (__mmask16)(0xFFFFu << path_idx[a]);
                vp = _mm512_mask_add_epi32(vp, suf, vp, vone);
                _mm512_store_si512(anc->prefix, vp);
            }
            return true;
        }

        // Internal node is full (16 children) -> split into 8 left + 9 right (17 children)
        uint32_t tkeys[16];
        uint32_t tchild[17];
        uint32_t tsz[17];

        // Extract individual child sizes from prefix[0..15]
        uint32_t prev_p = 0;
        for (uint32_t i = 0; i < 16; ++i) {
            tsz[i] = node->prefix[i] - prev_p;
            prev_p = node->prefix[i];
        }
        memcpy(tkeys, node->keys, 15 * sizeof(uint32_t));
        memcpy(tchild, node->children, 16 * sizeof(uint32_t));

        // Insert promote_key at tkeys[idx]
        if (idx < 15) memmove(&tkeys[idx + 1], &tkeys[idx], (15 - idx) * sizeof(uint32_t));
        tkeys[idx] = promote_key;

        // Insert new_right at tchild[idx + 1]
        if (idx + 1 < 16) memmove(&tchild[idx + 2], &tchild[idx + 1], (16 - (idx + 1)) * sizeof(uint32_t));
        tchild[idx + 1] = new_right;

        // Update tsz: split tsz[idx] into left_sz, right_sz
        if (idx + 1 < 16) memmove(&tsz[idx + 2], &tsz[idx + 1], (16 - (idx + 1)) * sizeof(uint32_t));
        tsz[idx] = left_sz;
        tsz[idx + 1] = right_sz;

        uint32_t rnode_id = osbt_alloc_internal(t);
        node = &t->internals[nid]; // re-fetch after possible realloc
        OSBTInternal *rnode = &t->internals[rnode_id];

        // Left gets 8 children (0..7) and 7 keys (0..6)
        // Promote tkeys[7]
        // Right gets 9 children (8..16) and 8 keys (8..15)
        _mm512_store_si512(node->keys, _mm512_mask_loadu_epi32(vmax, 0x007Fu, tkeys));
        _mm512_store_si512(node->children, _mm512_mask_loadu_epi32(_mm512_setzero_si512(), 0x00FFu, tchild));

        uint32_t lp = 0;
        for (uint32_t i = 0; i < 8; ++i) { lp += tsz[i]; node->prefix[i] = lp; }
        for (uint32_t i = 8; i < 16; ++i) node->prefix[i] = OSBT_EMPTY;

        _mm512_store_si512(rnode->keys, _mm512_mask_loadu_epi32(vmax, 0x00FFu, tkeys + 8));
        _mm512_store_si512(rnode->children, _mm512_mask_loadu_epi32(_mm512_setzero_si512(), 0x01FFu, tchild + 8));

        uint32_t rp = 0;
        for (uint32_t i = 0; i < 9; ++i) { rp += tsz[8 + i]; rnode->prefix[i] = rp; }
        for (uint32_t i = 9; i < 16; ++i) rnode->prefix[i] = OSBT_EMPTY;

        promote_key = tkeys[7];
        new_right = rnode_id;
        left_sz = lp;
        right_sz = rp;
    }

    // Root split: create new root
    uint32_t new_root = osbt_alloc_internal(t);
    OSBTInternal *nr = &t->internals[new_root];
    nr->keys[0] = promote_key;
    nr->children[0] = t->root;
    nr->children[1] = new_right;
    nr->prefix[0] = left_sz;
    nr->prefix[1] = left_sz + right_sz;
    t->root = new_root;
    t->height++;
    return true;
}

// Helper: remove child at position del_idx (and key at key_idx) from internal node
static inline void osbt_internal_remove_child(OSBTInternal *node, uint32_t key_idx, uint32_t del_idx) {
    __m512i vmax = _mm512_set1_epi32((int)OSBT_EMPTY);
    __m512i vk = _mm512_load_si512(node->keys);
    vk = _mm512_mask_compress_epi32(vmax, (__mmask16)~(1u << key_idx), vk);
    _mm512_store_si512(node->keys, vk);

    __m512i vc = _mm512_load_si512(node->children);
    vc = _mm512_mask_compress_epi32(_mm512_setzero_si512(), (__mmask16)~(1u << del_idx), vc);
    _mm512_store_si512(node->children, vc);

    __m512i vp = _mm512_load_si512(node->prefix);
    vp = _mm512_mask_compress_epi32(vmax, (__mmask16)~(1u << del_idx), vp);
    _mm512_store_si512(node->prefix, vp);
}

static inline bool osbt_erase(OSBTAVX512 *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    __m512i vmax = _mm512_set1_epi32((int)OSBT_EMPTY);
    __m512i vone = _mm512_set1_epi32(1);

    uint32_t path_node[OSBT_MAX_HEIGHT];
    uint32_t path_idx[OSBT_MAX_HEIGHT];
    uint32_t cur = t->root;

    for (uint32_t d = 0; d < t->height; ++d) {
        path_node[d] = cur;
        const OSBTInternal *node = &t->internals[cur];
        __m512i vk = _mm512_load_si512(node->keys);
        __mmask16 m = _mm512_cmple_epu32_mask(vk, vkey);
        uint32_t idx = (uint32_t)_mm_popcnt_u32(m);
        path_idx[d] = idx;
        cur = node->children[idx];
    }

    OSBTLeaf *leaf = &t->leaves[cur];
    __m512i vk = _mm512_load_si512(leaf->keys);
    __mmask16 eq = _mm512_cmpeq_epu32_mask(vk, vkey);
    if (eq == 0) return false;

    // Single-instruction branchless delete via vpcompressd!
    vk = _mm512_mask_compress_epi32(vmax, (__mmask16)~eq, vk);
    _mm512_store_si512(leaf->keys, vk);
    t->size--;

    // Decrement prefix along entire path
    for (int d = (int)t->height - 1; d >= 0; --d) {
        OSBTInternal *node = &t->internals[path_node[d]];
        __m512i vp = _mm512_load_si512(node->prefix);
        __mmask16 valid = _mm512_cmpneq_epu32_mask(vp, vmax);
        __mmask16 suf = valid & (__mmask16)(0xFFFFu << path_idx[d]);
        vp = _mm512_mask_sub_epi32(vp, suf, vp, vone);
        _mm512_store_si512(node->prefix, vp);
    }

    if (t->height == 0) return true; // root is leaf

    // Check leaf underflow (< OSBT_MIN_LEAF)
    if (leaf->keys[OSBT_MIN_LEAF - 1] != OSBT_EMPTY) {
        return true; // fast path: no underflow!
    }

    // Rebalance leaf with sibling
    int d = (int)t->height - 1;
    OSBTInternal *parent = &t->internals[path_node[d]];
    uint32_t idx = path_idx[d];
    uint32_t pcount = osbt_internal_count(parent);
    uint32_t lcount = osbt_leaf_count(leaf);

    bool merged = false;
    if (idx > 0) {
        OSBTLeaf *left = &t->leaves[parent->children[idx - 1]];
        uint32_t left_cnt = osbt_leaf_count(left);
        if (left_cnt > OSBT_MIN_LEAF) {
            // Borrow max key from left sibling
            uint32_t borrowed = left->keys[left_cnt - 1];
            left->keys[left_cnt - 1] = OSBT_EMPTY;
            __m512i lv = _mm512_load_si512(leaf->keys);
            lv = _mm512_mask_expand_epi32(_mm512_set1_epi32((int)borrowed), 0xFFFEu, lv);
            _mm512_store_si512(leaf->keys, lv);
            parent->keys[idx - 1] = borrowed;
            parent->prefix[idx - 1] -= 1;
            return true;
        } else {
            // Merge leaf into left sibling
            for (uint32_t i = 0; i < lcount; ++i) left->keys[left_cnt + i] = leaf->keys[i];
            parent->prefix[idx - 1] = parent->prefix[idx]; // left absorbs leaf's count
            osbt_free_leaf(t, cur);
            osbt_internal_remove_child(parent, idx - 1, idx);
            merged = true;
        }
    } else if (idx + 1 < pcount) {
        OSBTLeaf *right = &t->leaves[parent->children[idx + 1]];
        uint32_t right_cnt = osbt_leaf_count(right);
        if (right_cnt > OSBT_MIN_LEAF) {
            // Borrow min key from right sibling
            uint32_t borrowed = right->keys[0];
            __m512i rv = _mm512_load_si512(right->keys);
            rv = _mm512_mask_compress_epi32(vmax, 0xFFFEu, rv);
            _mm512_store_si512(right->keys, rv);
            leaf->keys[lcount] = borrowed;
            parent->keys[idx] = right->keys[0];
            parent->prefix[idx] += 1;
            return true;
        } else {
            // Merge right sibling into leaf
            for (uint32_t i = 0; i < right_cnt; ++i) leaf->keys[lcount + i] = right->keys[i];
            parent->prefix[idx] = parent->prefix[idx + 1];
            osbt_free_leaf(t, parent->children[idx + 1]);
            osbt_internal_remove_child(parent, idx, idx + 1);
            merged = true;
        }
    }

    if (!merged) return true;

    // Propagate internal node underflow upward
    for (; d > 0; --d) {
        uint32_t nid = path_node[d];
        OSBTInternal *node = &t->internals[nid];
        uint32_t ncnt = osbt_internal_count(node);
        if (ncnt >= OSBT_MIN_CHILDREN) return true;

        OSBTInternal *par = &t->internals[path_node[d - 1]];
        uint32_t pidx = path_idx[d - 1];
        uint32_t pcnt = osbt_internal_count(par);

        if (pidx > 0) {
            uint32_t lid = par->children[pidx - 1];
            OSBTInternal *left = &t->internals[lid];
            uint32_t lcnt = osbt_internal_count(left);
            if (lcnt > OSBT_MIN_CHILDREN) {
                // Borrow rightmost child from left sibling
                uint32_t moved_child = left->children[lcnt - 1];
                uint32_t moved_key = par->keys[pidx - 1];
                uint32_t new_par_key = left->keys[lcnt - 2];
                uint32_t moved_sz = left->prefix[lcnt - 1] - left->prefix[lcnt - 2];

                left->keys[lcnt - 2] = OSBT_EMPTY;
                left->prefix[lcnt - 1] = OSBT_EMPTY;
                left->children[lcnt - 1] = 0;

                // Prepend to node
                __m512i nk = _mm512_load_si512(node->keys);
                nk = _mm512_mask_expand_epi32(_mm512_set1_epi32((int)moved_key), 0xFFFEu, nk);
                _mm512_store_si512(node->keys, nk);

                __m512i nc = _mm512_load_si512(node->children);
                nc = _mm512_mask_expand_epi32(_mm512_set1_epi32((int)moved_child), 0xFFFEu, nc);
                _mm512_store_si512(node->children, nc);

                __m512i np = _mm512_load_si512(node->prefix);
                __mmask16 valid = _mm512_cmpneq_epu32_mask(np, vmax);
                np = _mm512_mask_add_epi32(np, valid, np, _mm512_set1_epi32((int)moved_sz));
                np = _mm512_mask_expand_epi32(_mm512_set1_epi32((int)moved_sz), 0xFFFEu, np);
                _mm512_store_si512(node->prefix, np);

                par->keys[pidx - 1] = new_par_key;
                par->prefix[pidx - 1] -= moved_sz;
                return true;
            } else {
                // Merge node into left
                uint32_t left_total = left->prefix[lcnt - 1];
                left->keys[lcnt - 1] = par->keys[pidx - 1];
                for (uint32_t i = 0; i + 1 < ncnt; ++i) left->keys[lcnt + i] = node->keys[i];
                for (uint32_t i = 0; i < ncnt; ++i) {
                    left->children[lcnt + i] = node->children[i];
                    left->prefix[lcnt + i] = left_total + node->prefix[i];
                }
                par->prefix[pidx - 1] = par->prefix[pidx];
                osbt_free_internal(t, nid);
                osbt_internal_remove_child(par, pidx - 1, pidx);
            }
        } else if (pidx + 1 < pcnt) {
            uint32_t rid = par->children[pidx + 1];
            OSBTInternal *right = &t->internals[rid];
            uint32_t rcnt = osbt_internal_count(right);
            if (rcnt > OSBT_MIN_CHILDREN) {
                // Borrow leftmost child from right sibling
                uint32_t moved_child = right->children[0];
                uint32_t moved_key = par->keys[pidx];
                uint32_t new_par_key = right->keys[0];
                uint32_t moved_sz = right->prefix[0];

                // Append to node
                node->keys[ncnt - 1] = moved_key;
                node->children[ncnt] = moved_child;
                node->prefix[ncnt] = node->prefix[ncnt - 1] + moved_sz;

                // Remove slot 0 from right
                __m512i rk = _mm512_load_si512(right->keys);
                rk = _mm512_mask_compress_epi32(vmax, 0xFFFEu, rk);
                _mm512_store_si512(right->keys, rk);

                __m512i rc = _mm512_load_si512(right->children);
                rc = _mm512_mask_compress_epi32(_mm512_setzero_si512(), 0xFFFEu, rc);
                _mm512_store_si512(right->children, rc);

                __m512i rp = _mm512_load_si512(right->prefix);
                rp = _mm512_mask_compress_epi32(vmax, 0xFFFEu, rp);
                __mmask16 rvalid = _mm512_cmpneq_epu32_mask(rp, vmax);
                rp = _mm512_mask_sub_epi32(rp, rvalid, rp, _mm512_set1_epi32((int)moved_sz));
                _mm512_store_si512(right->prefix, rp);

                par->keys[pidx] = new_par_key;
                par->prefix[pidx] += moved_sz;
                return true;
            } else {
                // Merge right into node
                uint32_t node_total = node->prefix[ncnt - 1];
                node->keys[ncnt - 1] = par->keys[pidx];
                for (uint32_t i = 0; i + 1 < rcnt; ++i) node->keys[ncnt + i] = right->keys[i];
                for (uint32_t i = 0; i < rcnt; ++i) {
                    node->children[ncnt + i] = right->children[i];
                    node->prefix[ncnt + i] = node_total + right->prefix[i];
                }
                par->prefix[pidx] = par->prefix[pidx + 1];
                osbt_free_internal(t, rid);
                osbt_internal_remove_child(par, pidx, pidx + 1);
            }
        }
    }

    // Collapse root if it now has only 1 child
    if (t->height > 0 && t->internals[t->root].prefix[1] == OSBT_EMPTY) {
        uint32_t old_root = t->root;
        t->root = t->internals[old_root].children[0];
        t->height--;
        osbt_free_internal(t, old_root);
    }
    return true;
}

// Interleaved Batched Prefetch Traversal (B = 16) for 16-wide AVX-512 B+Tree
static inline void osbt_contains_batch(const OSBTAVX512 *t, const uint32_t *keys, uint8_t *out, uint32_t count) {
    const uint32_t H = t->height;
    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t cur[16];
        __m512i vk[16];
        for (int b = 0; b < 16; ++b) { cur[b] = t->root; vk[b] = _mm512_set1_epi32((int)keys[i + b]); }
        for (uint32_t d = 0; d < H; ++d) {
            bool next_is_leaf = (d + 1 == H);
            for (int b = 0; b < 16; ++b) {
                const OSBTInternal *node = &t->internals[cur[b]];
                __mmask16 m = _mm512_cmple_epu32_mask(_mm512_load_si512(node->keys), vk[b]);
                uint32_t nxt = node->children[(uint32_t)_mm_popcnt_u32(m)];
                cur[b] = nxt;
                if (next_is_leaf) {
                    _mm_prefetch((const char *)&t->leaves[nxt], _MM_HINT_T0);
                } else {
                    const char *p = (const char *)&t->internals[nxt];
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                }
            }
        }
        for (int b = 0; b < 16; ++b) {
            out[i + b] = (_mm512_cmpeq_epu32_mask(_mm512_load_si512(t->leaves[cur[b]].keys), vk[b]) != 0);
        }
    }
    for (; i < count; ++i) out[i] = (uint8_t)osbt_contains(t, keys[i]);
}

static inline void osbt_rank_batch(const OSBTAVX512 *t, const uint32_t *keys, uint32_t *out, uint32_t count) {
    const uint32_t H = t->height;
    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t cur[16], r[16];
        __m512i vk[16];
        for (int b = 0; b < 16; ++b) { cur[b] = t->root; r[b] = 0; vk[b] = _mm512_set1_epi32((int)keys[i + b]); }
        for (uint32_t d = 0; d < H; ++d) {
            bool next_is_leaf = (d + 1 == H);
            for (int b = 0; b < 16; ++b) {
                const OSBTInternal *node = &t->internals[cur[b]];
                __mmask16 m = _mm512_cmple_epu32_mask(_mm512_load_si512(node->keys), vk[b]);
                uint32_t idx = (uint32_t)_mm_popcnt_u32(m);
                uint32_t prev = node->prefix[(idx - 1u) & 15u];
                r[b] += idx ? prev : 0u;
                uint32_t nxt = node->children[idx];
                cur[b] = nxt;
                if (next_is_leaf) {
                    _mm_prefetch((const char *)&t->leaves[nxt], _MM_HINT_T0);
                } else {
                    const char *p = (const char *)&t->internals[nxt];
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64, _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                }
            }
        }
        for (int b = 0; b < 16; ++b) {
            out[i + b] = r[b] + (uint32_t)_mm_popcnt_u32(_mm512_cmplt_epu32_mask(_mm512_load_si512(t->leaves[cur[b]].keys), vk[b]));
        }
    }
    for (; i < count; ++i) out[i] = osbt_rank(t, keys[i]);
}

static inline void osbt_select_batch(const OSBTAVX512 *t, const uint32_t *ks, uint32_t *out, uint32_t count) {
    const uint32_t H = t->height;
    const uint32_t sz = t->size;
    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint32_t cur[16], rem[16];
        for (int b = 0; b < 16; ++b) { cur[b] = t->root; rem[b] = ks[i + b]; }
        for (uint32_t d = 0; d < H; ++d) {
            bool next_is_leaf = (d + 1 == H);
            for (int b = 0; b < 16; ++b) {
                const OSBTInternal *node = &t->internals[cur[b]];
                __mmask16 m = _mm512_cmple_epu32_mask(_mm512_load_si512(node->prefix), _mm512_set1_epi32((int)rem[b]));
                uint32_t idx = (uint32_t)_mm_popcnt_u32(m);
                uint32_t prev = node->prefix[(idx - 1u) & 15u];
                rem[b] -= idx ? prev : 0u;
                uint32_t nxt = node->children[idx];
                cur[b] = nxt;
                if (next_is_leaf) {
                    _mm_prefetch((const char *)&t->leaves[nxt], _MM_HINT_T0);
                } else {
                    const char *p = (const char *)&t->internals[nxt];
                    _mm_prefetch(p + 64, _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                }
            }
        }
        for (int b = 0; b < 16; ++b) {
            out[i + b] = (ks[i + b] < sz) ? t->leaves[cur[b]].keys[rem[b]] : OSBT_EMPTY;
        }
    }
    for (; i < count; ++i) out[i] = osbt_select(t, ks[i]);
}
