#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

// Tuned Scalar 16-wide Order-Statistic B+Tree (same cache-line-aligned node layout & 32-bit pool indices)
// Uses scalar branchless/binary search & scalar loops/memmove to isolate the pure AVX-512 speedup.

#define SCBT_EMPTY UINT32_MAX
#define SCBT_MAX_LEAF 16
#define SCBT_MIN_LEAF 6
#define SCBT_MAX_CHILDREN 16
#define SCBT_MIN_CHILDREN 6
#define SCBT_MAX_HEIGHT 16

typedef struct __attribute__((aligned(64))) {
    uint32_t keys[16];
} SCBTLeaf;

typedef struct __attribute__((aligned(64))) {
    uint32_t keys[16];
    uint32_t prefix[16];
    uint32_t children[16];
} SCBTInternal;

typedef struct {
    SCBTLeaf *leaves;
    uint32_t leaf_cap, leaf_used;
    uint32_t *leaf_free;
    uint32_t leaf_free_len, leaf_free_cap;

    SCBTInternal *internals;
    uint32_t internal_cap, internal_used;
    uint32_t *internal_free;
    uint32_t internal_free_len, internal_free_cap;

    uint32_t root;
    uint32_t height;
    uint32_t size;
} OSBTScalar;

static inline void *scbt_aligned_alloc64(size_t bytes) {
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (sz == 0) sz = 64;
    return aligned_alloc(64, sz);
}

static inline uint32_t scbt_alloc_leaf(OSBTScalar *t) {
    uint32_t id;
    if (t->leaf_free_len > 0) {
        id = t->leaf_free[--t->leaf_free_len];
    } else {
        if (t->leaf_used == t->leaf_cap) {
            uint32_t nc = t->leaf_cap ? t->leaf_cap * 2 : 64;
            SCBTLeaf *nl = (SCBTLeaf *)scbt_aligned_alloc64((size_t)nc * sizeof(SCBTLeaf));
            if (t->leaves) { memcpy(nl, t->leaves, (size_t)t->leaf_cap * sizeof(SCBTLeaf)); free(t->leaves); }
            t->leaves = nl;
            t->leaf_cap = nc;
        }
        id = t->leaf_used++;
    }
    for (int i = 0; i < 16; ++i) t->leaves[id].keys[i] = SCBT_EMPTY;
    return id;
}

static inline void scbt_free_leaf(OSBTScalar *t, uint32_t id) {
    if (t->leaf_free_len == t->leaf_free_cap) {
        uint32_t nc = t->leaf_free_cap ? t->leaf_free_cap * 2 : 64;
        t->leaf_free = (uint32_t *)realloc(t->leaf_free, (size_t)nc * sizeof(uint32_t));
        t->leaf_free_cap = nc;
    }
    t->leaf_free[t->leaf_free_len++] = id;
}

static inline uint32_t scbt_alloc_internal(OSBTScalar *t) {
    uint32_t id;
    if (t->internal_free_len > 0) {
        id = t->internal_free[--t->internal_free_len];
    } else {
        if (t->internal_used == t->internal_cap) {
            uint32_t nc = t->internal_cap ? t->internal_cap * 2 : 16;
            SCBTInternal *ni = (SCBTInternal *)scbt_aligned_alloc64((size_t)nc * sizeof(SCBTInternal));
            if (t->internals) { memcpy(ni, t->internals, (size_t)t->internal_cap * sizeof(SCBTInternal)); free(t->internals); }
            t->internals = ni;
            t->internal_cap = nc;
        }
        id = t->internal_used++;
    }
    for (int i = 0; i < 16; ++i) {
        t->internals[id].keys[i] = SCBT_EMPTY;
        t->internals[id].prefix[i] = SCBT_EMPTY;
        t->internals[id].children[i] = 0;
    }
    return id;
}

static inline void scbt_free_internal(OSBTScalar *t, uint32_t id) {
    if (t->internal_free_len == t->internal_free_cap) {
        uint32_t nc = t->internal_free_cap ? t->internal_free_cap * 2 : 16;
        t->internal_free = (uint32_t *)realloc(t->internal_free, (size_t)nc * sizeof(uint32_t));
        t->internal_free_cap = nc;
    }
    t->internal_free[t->internal_free_len++] = id;
}

static inline void scbt_init(OSBTScalar *t) {
    memset(t, 0, sizeof(*t));
    t->root = scbt_alloc_leaf(t);
}

static inline void scbt_destroy(OSBTScalar *t) {
    free(t->leaves); free(t->leaf_free);
    free(t->internals); free(t->internal_free);
    memset(t, 0, sizeof(*t));
}

// Branchless scalar binary search over 16 sorted uint32_t (upper_bound: first > key, i.e. count of <= key)
static inline uint32_t scbt_upper_bound16(const uint32_t *a, uint32_t key) {
    uint32_t idx = 0;
    idx += (a[idx + 8] <= key) ? 8u : 0u;
    idx += (a[idx + 4] <= key) ? 4u : 0u;
    idx += (a[idx + 2] <= key) ? 2u : 0u;
    idx += (a[idx + 1] <= key) ? 1u : 0u;
    return idx + (a[idx] <= key ? 1u : 0u);
}

// Branchless scalar binary search over 16 sorted uint32_t (lower_bound: count of < key)
static inline uint32_t scbt_lower_bound16(const uint32_t *a, uint32_t key) {
    uint32_t idx = 0;
    idx += (a[idx + 8] < key) ? 8u : 0u;
    idx += (a[idx + 4] < key) ? 4u : 0u;
    idx += (a[idx + 2] < key) ? 2u : 0u;
    idx += (a[idx + 1] < key) ? 1u : 0u;
    return idx + (a[idx] < key ? 1u : 0u);
}

static inline uint32_t scbt_count16(const uint32_t *a) {
    return scbt_lower_bound16(a, SCBT_EMPTY);
}

static inline bool scbt_contains(const OSBTScalar *t, uint32_t key) {
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        const SCBTInternal *node = &t->internals[cur];
        uint32_t idx = scbt_upper_bound16(node->keys, key);
        cur = node->children[idx];
    }
    const SCBTLeaf *leaf = &t->leaves[cur];
    uint32_t pos = scbt_lower_bound16(leaf->keys, key);
    return pos < 16 && leaf->keys[pos] == key;
}

static inline uint32_t scbt_lower_bound(const OSBTScalar *t, uint32_t key) {
    uint32_t cur = t->root;
    uint32_t fb_node = SCBT_EMPTY, fb_child = 0, fb_depth = 0;
    for (uint32_t d = 0; d < t->height; ++d) {
        const SCBTInternal *node = &t->internals[cur];
        uint32_t idx = scbt_upper_bound16(node->keys, key);
        if (node->keys[idx] != SCBT_EMPTY) {
            fb_node = cur; fb_child = idx + 1; fb_depth = d;
        }
        cur = node->children[idx];
    }
    const SCBTLeaf *leaf = &t->leaves[cur];
    uint32_t pos = scbt_lower_bound16(leaf->keys, key);
    if (pos < 16 && leaf->keys[pos] != SCBT_EMPTY) return leaf->keys[pos];
    if (fb_node == SCBT_EMPTY) return SCBT_EMPTY;
    cur = t->internals[fb_node].children[fb_child];
    for (uint32_t d = fb_depth + 1; d < t->height; ++d) cur = t->internals[cur].children[0];
    return t->leaves[cur].keys[0];
}

static inline uint32_t scbt_rank(const OSBTScalar *t, uint32_t key) {
    uint32_t cur = t->root, r = 0;
    for (uint32_t d = 0; d < t->height; ++d) {
        const SCBTInternal *node = &t->internals[cur];
        uint32_t idx = scbt_upper_bound16(node->keys, key);
        uint32_t prev = node->prefix[(idx - 1u) & 15u];
        r += idx ? prev : 0u;
        cur = node->children[idx];
    }
    return r + scbt_lower_bound16(t->leaves[cur].keys, key);
}

static inline uint32_t scbt_select(const OSBTScalar *t, uint32_t k) {
    if (k >= t->size) return SCBT_EMPTY;
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        const SCBTInternal *node = &t->internals[cur];
        uint32_t idx = scbt_upper_bound16(node->prefix, k);
        uint32_t prev = node->prefix[(idx - 1u) & 15u];
        k -= idx ? prev : 0u;
        cur = node->children[idx];
    }
    return t->leaves[cur].keys[k];
}

static inline bool scbt_insert(OSBTScalar *t, uint32_t key) {
    uint32_t path_node[SCBT_MAX_HEIGHT], path_idx[SCBT_MAX_HEIGHT];
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        path_node[d] = cur;
        uint32_t idx = scbt_upper_bound16(t->internals[cur].keys, key);
        path_idx[d] = idx;
        cur = t->internals[cur].children[idx];
    }
    SCBTLeaf *leaf = &t->leaves[cur];
    uint32_t pos = scbt_lower_bound16(leaf->keys, key);
    if (pos < 16 && leaf->keys[pos] == key) return false;
    t->size++;

    if (leaf->keys[15] == SCBT_EMPTY) {
        if (pos < 15) memmove(&leaf->keys[pos + 1], &leaf->keys[pos], (15 - pos) * sizeof(uint32_t));
        leaf->keys[pos] = key;
        for (int d = (int)t->height - 1; d >= 0; --d) {
            SCBTInternal *node = &t->internals[path_node[d]];
            for (uint32_t i = path_idx[d]; i < 16 && node->prefix[i] != SCBT_EMPTY; ++i) {
                node->prefix[i]++;
            }
        }
        return true;
    }

    uint32_t tmp[17];
    memcpy(tmp, leaf->keys, 16 * sizeof(uint32_t));
    if (pos < 16) memmove(&tmp[pos + 1], &tmp[pos], (16 - pos) * sizeof(uint32_t));
    tmp[pos] = key;

    uint32_t right_id = scbt_alloc_leaf(t);
    leaf = &t->leaves[cur];
    SCBTLeaf *rleaf = &t->leaves[right_id];
    memcpy(leaf->keys, tmp, 8 * sizeof(uint32_t));
    for (int i = 8; i < 16; ++i) leaf->keys[i] = SCBT_EMPTY;
    memcpy(rleaf->keys, tmp + 8, 9 * sizeof(uint32_t));
    for (int i = 9; i < 16; ++i) rleaf->keys[i] = SCBT_EMPTY;

    uint32_t promote_key = tmp[8], new_right = right_id, left_sz = 8, right_sz = 9;
    for (int d = (int)t->height - 1; d >= 0; --d) {
        uint32_t nid = path_node[d], idx = path_idx[d];
        SCBTInternal *node = &t->internals[nid];
        if (node->prefix[15] == SCBT_EMPTY) {
            uint32_t prev = idx > 0 ? node->prefix[idx - 1] : 0;
            uint32_t cnt = scbt_count16(node->prefix);
            if (idx < cnt - 1) memmove(&node->keys[idx + 1], &node->keys[idx], (cnt - 1 - idx) * sizeof(uint32_t));
            node->keys[idx] = promote_key;
            if (idx + 1 < cnt) memmove(&node->children[idx + 2], &node->children[idx + 1], (cnt - (idx + 1)) * sizeof(uint32_t));
            node->children[idx + 1] = new_right;
            for (int i = (int)cnt - 1; i >= (int)idx; --i) node->prefix[i + 1] = node->prefix[i] + 1;
            node->prefix[idx] = prev + left_sz;
            for (int a = d - 1; a >= 0; --a) {
                SCBTInternal *anc = &t->internals[path_node[a]];
                for (uint32_t i = path_idx[a]; i < 16 && anc->prefix[i] != SCBT_EMPTY; ++i) anc->prefix[i]++;
            }
            return true;
        }
        uint32_t tkeys[16], tchild[17], tsz[17], prev_p = 0;
        for (uint32_t i = 0; i < 16; ++i) { tsz[i] = node->prefix[i] - prev_p; prev_p = node->prefix[i]; }
        memcpy(tkeys, node->keys, 15 * sizeof(uint32_t));
        memcpy(tchild, node->children, 16 * sizeof(uint32_t));
        if (idx < 15) memmove(&tkeys[idx + 1], &tkeys[idx], (15 - idx) * sizeof(uint32_t));
        tkeys[idx] = promote_key;
        if (idx + 1 < 16) memmove(&tchild[idx + 2], &tchild[idx + 1], (16 - (idx + 1)) * sizeof(uint32_t));
        tchild[idx + 1] = new_right;
        if (idx + 1 < 16) memmove(&tsz[idx + 2], &tsz[idx + 1], (16 - (idx + 1)) * sizeof(uint32_t));
        tsz[idx] = left_sz; tsz[idx + 1] = right_sz;

        uint32_t rid = scbt_alloc_internal(t);
        node = &t->internals[nid];
        SCBTInternal *rnode = &t->internals[rid];
        memcpy(node->keys, tkeys, 7 * sizeof(uint32_t));
        for (int i = 7; i < 16; ++i) node->keys[i] = SCBT_EMPTY;
        memcpy(node->children, tchild, 8 * sizeof(uint32_t));
        for (int i = 8; i < 16; ++i) node->children[i] = 0;
        uint32_t lp = 0;
        for (int i = 0; i < 8; ++i) { lp += tsz[i]; node->prefix[i] = lp; }
        for (int i = 8; i < 16; ++i) node->prefix[i] = SCBT_EMPTY;

        memcpy(rnode->keys, tkeys + 8, 8 * sizeof(uint32_t));
        for (int i = 8; i < 16; ++i) rnode->keys[i] = SCBT_EMPTY;
        memcpy(rnode->children, tchild + 8, 9 * sizeof(uint32_t));
        for (int i = 9; i < 16; ++i) rnode->children[i] = 0;
        uint32_t rp = 0;
        for (int i = 0; i < 9; ++i) { rp += tsz[8 + i]; rnode->prefix[i] = rp; }
        for (int i = 9; i < 16; ++i) rnode->prefix[i] = SCBT_EMPTY;

        promote_key = tkeys[7]; new_right = rid; left_sz = lp; right_sz = rp;
    }
    uint32_t nr_id = scbt_alloc_internal(t);
    SCBTInternal *nr = &t->internals[nr_id];
    nr->keys[0] = promote_key;
    nr->children[0] = t->root; nr->children[1] = new_right;
    nr->prefix[0] = left_sz; nr->prefix[1] = left_sz + right_sz;
    t->root = nr_id;
    t->height++;
    return true;
}

static inline void scbt_internal_remove_child(SCBTInternal *node, uint32_t key_idx, uint32_t del_idx) {
    memmove(&node->keys[key_idx], &node->keys[key_idx + 1], (15 - key_idx) * sizeof(uint32_t));
    node->keys[15] = SCBT_EMPTY;
    memmove(&node->children[del_idx], &node->children[del_idx + 1], (15 - del_idx) * sizeof(uint32_t));
    node->children[15] = 0;
    memmove(&node->prefix[del_idx], &node->prefix[del_idx + 1], (15 - del_idx) * sizeof(uint32_t));
    node->prefix[15] = SCBT_EMPTY;
}

static inline bool scbt_erase(OSBTScalar *t, uint32_t key) {
    uint32_t path_node[SCBT_MAX_HEIGHT], path_idx[SCBT_MAX_HEIGHT];
    uint32_t cur = t->root;
    for (uint32_t d = 0; d < t->height; ++d) {
        path_node[d] = cur;
        uint32_t idx = scbt_upper_bound16(t->internals[cur].keys, key);
        path_idx[d] = idx;
        cur = t->internals[cur].children[idx];
    }
    SCBTLeaf *leaf = &t->leaves[cur];
    uint32_t pos = scbt_lower_bound16(leaf->keys, key);
    if (pos >= 16 || leaf->keys[pos] != key) return false;
    memmove(&leaf->keys[pos], &leaf->keys[pos + 1], (15 - pos) * sizeof(uint32_t));
    leaf->keys[15] = SCBT_EMPTY;
    t->size--;

    for (int d = (int)t->height - 1; d >= 0; --d) {
        SCBTInternal *node = &t->internals[path_node[d]];
        for (uint32_t i = path_idx[d]; i < 16 && node->prefix[i] != SCBT_EMPTY; ++i) node->prefix[i]--;
    }
    if (t->height == 0 || leaf->keys[SCBT_MIN_LEAF - 1] != SCBT_EMPTY) return true;

    int d = (int)t->height - 1;
    SCBTInternal *parent = &t->internals[path_node[d]];
    uint32_t idx = path_idx[d], pcount = scbt_count16(parent->prefix), lcount = scbt_count16(leaf->keys);
    bool merged = false;

    if (idx > 0) {
        SCBTLeaf *left = &t->leaves[parent->children[idx - 1]];
        uint32_t left_cnt = scbt_count16(left->keys);
        if (left_cnt > SCBT_MIN_LEAF) {
            uint32_t borrowed = left->keys[left_cnt - 1];
            left->keys[left_cnt - 1] = SCBT_EMPTY;
            memmove(&leaf->keys[1], &leaf->keys[0], 15 * sizeof(uint32_t));
            leaf->keys[0] = borrowed;
            parent->keys[idx - 1] = borrowed;
            parent->prefix[idx - 1]--;
            return true;
        } else {
            for (uint32_t i = 0; i < lcount; ++i) left->keys[left_cnt + i] = leaf->keys[i];
            parent->prefix[idx - 1] = parent->prefix[idx];
            scbt_free_leaf(t, cur);
            scbt_internal_remove_child(parent, idx - 1, idx);
            merged = true;
        }
    } else if (idx + 1 < pcount) {
        SCBTLeaf *right = &t->leaves[parent->children[idx + 1]];
        uint32_t right_cnt = scbt_count16(right->keys);
        if (right_cnt > SCBT_MIN_LEAF) {
            uint32_t borrowed = right->keys[0];
            memmove(&right->keys[0], &right->keys[1], 15 * sizeof(uint32_t));
            right->keys[15] = SCBT_EMPTY;
            leaf->keys[lcount] = borrowed;
            parent->keys[idx] = right->keys[0];
            parent->prefix[idx]++;
            return true;
        } else {
            for (uint32_t i = 0; i < right_cnt; ++i) leaf->keys[lcount + i] = right->keys[i];
            parent->prefix[idx] = parent->prefix[idx + 1];
            scbt_free_leaf(t, parent->children[idx + 1]);
            scbt_internal_remove_child(parent, idx, idx + 1);
            merged = true;
        }
    }
    if (!merged) return true;

    for (; d > 0; --d) {
        uint32_t nid = path_node[d];
        SCBTInternal *node = &t->internals[nid];
        uint32_t ncnt = scbt_count16(node->prefix);
        if (ncnt >= SCBT_MIN_CHILDREN) return true;
        SCBTInternal *par = &t->internals[path_node[d - 1]];
        uint32_t pidx = path_idx[d - 1], pcnt = scbt_count16(par->prefix);
        if (pidx > 0) {
            uint32_t lid = par->children[pidx - 1];
            SCBTInternal *left = &t->internals[lid];
            uint32_t lcnt = scbt_count16(left->prefix);
            if (lcnt > SCBT_MIN_CHILDREN) {
                uint32_t mc = left->children[lcnt - 1], mk = par->keys[pidx - 1], npk = left->keys[lcnt - 2];
                uint32_t msz = left->prefix[lcnt - 1] - left->prefix[lcnt - 2];
                left->keys[lcnt - 2] = SCBT_EMPTY; left->prefix[lcnt - 1] = SCBT_EMPTY; left->children[lcnt - 1] = 0;
                memmove(&node->keys[1], &node->keys[0], 15 * sizeof(uint32_t)); node->keys[0] = mk;
                memmove(&node->children[1], &node->children[0], 15 * sizeof(uint32_t)); node->children[0] = mc;
                for (int i = (int)ncnt - 1; i >= 0; --i) node->prefix[i + 1] = node->prefix[i] + msz;
                node->prefix[0] = msz;
                par->keys[pidx - 1] = npk; par->prefix[pidx - 1] -= msz;
                return true;
            } else {
                uint32_t lt = left->prefix[lcnt - 1];
                left->keys[lcnt - 1] = par->keys[pidx - 1];
                for (uint32_t i = 0; i + 1 < ncnt; ++i) left->keys[lcnt + i] = node->keys[i];
                for (uint32_t i = 0; i < ncnt; ++i) { left->children[lcnt + i] = node->children[i]; left->prefix[lcnt + i] = lt + node->prefix[i]; }
                par->prefix[pidx - 1] = par->prefix[pidx];
                scbt_free_internal(t, nid);
                scbt_internal_remove_child(par, pidx - 1, pidx);
            }
        } else if (pidx + 1 < pcnt) {
            uint32_t rid = par->children[pidx + 1];
            SCBTInternal *right = &t->internals[rid];
            uint32_t rcnt = scbt_count16(right->prefix);
            if (rcnt > SCBT_MIN_CHILDREN) {
                uint32_t mc = right->children[0], mk = par->keys[pidx], npk = right->keys[0], msz = right->prefix[0];
                node->keys[ncnt - 1] = mk; node->children[ncnt] = mc; node->prefix[ncnt] = node->prefix[ncnt - 1] + msz;
                memmove(&right->keys[0], &right->keys[1], 15 * sizeof(uint32_t)); right->keys[15] = SCBT_EMPTY;
                memmove(&right->children[0], &right->children[1], 15 * sizeof(uint32_t)); right->children[15] = 0;
                for (uint32_t i = 0; i + 1 < rcnt; ++i) right->prefix[i] = right->prefix[i + 1] - msz;
                right->prefix[rcnt - 1] = SCBT_EMPTY;
                par->keys[pidx] = npk; par->prefix[pidx] += msz;
                return true;
            } else {
                uint32_t nt = node->prefix[ncnt - 1];
                node->keys[ncnt - 1] = par->keys[pidx];
                for (uint32_t i = 0; i + 1 < rcnt; ++i) node->keys[ncnt + i] = right->keys[i];
                for (uint32_t i = 0; i < rcnt; ++i) { node->children[ncnt + i] = right->children[i]; node->prefix[ncnt + i] = nt + right->prefix[i]; }
                par->prefix[pidx] = par->prefix[pidx + 1];
                scbt_free_internal(t, rid);
                scbt_internal_remove_child(par, pidx, pidx + 1);
            }
        }
    }
    if (t->height > 0 && t->internals[t->root].prefix[1] == SCBT_EMPTY) {
        uint32_t old_root = t->root;
        t->root = t->internals[old_root].children[0];
        t->height--;
        scbt_free_internal(t, old_root);
    }
    return true;
}
