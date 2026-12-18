#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <pthread.h>
#include <immintrin.h>

// Concurrent 32-Wide AVX-512 Order-Statistic B+Tree with Optimistic Lock Coupling (OLC)
// - Non-moving chunked slab allocator (4096 nodes/chunk) so node pointers never invalidate
// - Lock-free optimistic readers (ZERO atomic writes on read path, hand-over-hand seqlock validation)
// - Deadlock-free top-down writer locking maintaining exact prefix[] order statistics

#define OLC_EMPTY UINT32_MAX
#define OLC_MAX_LEAF 32
#define OLC_MIN_LEAF 12
#define OLC_MAX_CHILDREN 32
#define OLC_MIN_CHILDREN 12
#define OLC_MAX_HEIGHT 12

#define OLC_CHUNK_BITS 12
#define OLC_CHUNK_SIZE (1u << OLC_CHUNK_BITS)
#define OLC_CHUNK_MASK (OLC_CHUNK_SIZE - 1u)
#define OLC_MAX_CHUNKS 1024

typedef struct __attribute__((aligned(64))) {
    _Atomic uint64_t version;
    uint8_t pad[56];       // Separate version cache line from keys[32]
    uint32_t keys[32];     // 128B (2 cache lines), sorted ascending, padded with OLC_EMPTY
} OSBTOLCLeaf;

typedef struct __attribute__((aligned(64))) {
    _Atomic uint64_t version;
    uint8_t pad[56];       // Separate version cache line from hot read arrays
    uint32_t keys[32];     // 128B
    uint32_t prefix[32];   // 128B
    uint32_t children[32]; // 128B
} OSBTOLCInternal;

typedef struct __attribute__((aligned(64))) {
    OSBTOLCLeaf *leaf_chunks[OLC_MAX_CHUNKS];
    uint32_t leaf_num_chunks;
    uint32_t leaf_used;
    uint32_t *leaf_free;
    uint32_t leaf_free_len, leaf_free_cap;

    OSBTOLCInternal *int_chunks[OLC_MAX_CHUNKS];
    uint32_t int_num_chunks;
    uint32_t int_used;
    uint32_t *int_free;
    uint32_t int_free_len, int_free_cap;

    _Atomic uint64_t root_meta; // low 32 = root_id, high 32 = height
    _Atomic uint32_t size;
    _Atomic bool retired;
    pthread_mutex_t write_lock;
} OSBTOLC;

static inline uint64_t olc_pack_meta(uint32_t root, uint32_t height) {
    return ((uint64_t)height << 32) | (uint64_t)root;
}

static inline OSBTOLCLeaf *olc_leaf_ptr(const OSBTOLC *t, uint32_t id) {
    return &t->leaf_chunks[id >> OLC_CHUNK_BITS][id & OLC_CHUNK_MASK];
}

static inline OSBTOLCInternal *olc_int_ptr(const OSBTOLC *t, uint32_t id) {
    return &t->int_chunks[id >> OLC_CHUNK_BITS][id & OLC_CHUNK_MASK];
}

static inline void *olc_aligned_alloc64(size_t bytes) {
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (sz == 0) sz = 64;
    return aligned_alloc(64, sz);
}

static inline uint32_t olc_alloc_leaf(OSBTOLC *t) {
    uint32_t id;
    if (t->leaf_free_len > 0) {
        id = t->leaf_free[--t->leaf_free_len];
        // Keep monotonically increasing version!
    } else {
        uint32_t chunk_idx = t->leaf_used >> OLC_CHUNK_BITS;
        if (chunk_idx >= t->leaf_num_chunks) {
            t->leaf_chunks[chunk_idx] = (OSBTOLCLeaf *)olc_aligned_alloc64((size_t)OLC_CHUNK_SIZE * sizeof(OSBTOLCLeaf));
            memset(t->leaf_chunks[chunk_idx], 0, (size_t)OLC_CHUNK_SIZE * sizeof(OSBTOLCLeaf));
            t->leaf_num_chunks = chunk_idx + 1;
        }
        id = t->leaf_used++;
    }
    OSBTOLCLeaf *leaf = olc_leaf_ptr(t, id);
    __m512i vmax = _mm512_set1_epi32((int)OLC_EMPTY);
    _mm512_store_si512(leaf->keys, vmax);
    _mm512_store_si512(leaf->keys + 16, vmax);
    return id;
}

static inline void olc_free_leaf(OSBTOLC *t, uint32_t id) {
    if (t->leaf_free_len == t->leaf_free_cap) {
        uint32_t nc = t->leaf_free_cap ? t->leaf_free_cap * 2 : 256;
        t->leaf_free = (uint32_t *)realloc(t->leaf_free, (size_t)nc * sizeof(uint32_t));
        t->leaf_free_cap = nc;
    }
    t->leaf_free[t->leaf_free_len++] = id;
}

static inline uint32_t olc_alloc_internal(OSBTOLC *t) {
    uint32_t id;
    if (t->int_free_len > 0) {
        id = t->int_free[--t->int_free_len];
    } else {
        uint32_t chunk_idx = t->int_used >> OLC_CHUNK_BITS;
        if (chunk_idx >= t->int_num_chunks) {
            t->int_chunks[chunk_idx] = (OSBTOLCInternal *)olc_aligned_alloc64((size_t)OLC_CHUNK_SIZE * sizeof(OSBTOLCInternal));
            memset(t->int_chunks[chunk_idx], 0, (size_t)OLC_CHUNK_SIZE * sizeof(OSBTOLCInternal));
            t->int_num_chunks = chunk_idx + 1;
        }
        id = t->int_used++;
    }
    OSBTOLCInternal *node = olc_int_ptr(t, id);
    __m512i vmax = _mm512_set1_epi32((int)OLC_EMPTY);
    __m512i vz = _mm512_setzero_si512();
    _mm512_store_si512(node->keys, vmax);
    _mm512_store_si512(node->keys + 16, vmax);
    _mm512_store_si512(node->prefix, vmax);
    _mm512_store_si512(node->prefix + 16, vmax);
    _mm512_store_si512(node->children, vz);
    _mm512_store_si512(node->children + 16, vz);
    return id;
}

static inline void olc_free_internal(OSBTOLC *t, uint32_t id) {
    if (t->int_free_len == t->int_free_cap) {
        uint32_t nc = t->int_free_cap ? t->int_free_cap * 2 : 64;
        t->int_free = (uint32_t *)realloc(t->int_free, (size_t)nc * sizeof(uint32_t));
        t->int_free_cap = nc;
    }
    t->int_free[t->int_free_len++] = id;
}

static inline void olc_init(OSBTOLC *t) {
    memset(t, 0, sizeof(*t));
    pthread_mutex_init(&t->write_lock, NULL);
    uint32_t r = olc_alloc_leaf(t);
    atomic_init(&t->root_meta, olc_pack_meta(r, 0));
    atomic_init(&t->size, 0);
    atomic_init(&t->retired, false);
}

static inline void olc_destroy(OSBTOLC *t) {
    for (uint32_t i = 0; i < t->leaf_num_chunks; ++i) free(t->leaf_chunks[i]);
    for (uint32_t i = 0; i < t->int_num_chunks; ++i) free(t->int_chunks[i]);
    free(t->leaf_free);
    free(t->int_free);
    pthread_mutex_destroy(&t->write_lock);
    memset(t, 0, sizeof(*t));
}

// Seqlock helpers (called only while holding t->write_lock)
static inline uint64_t olc_ver_lock(_Atomic uint64_t *ver) {
    uint64_t v = atomic_fetch_add_explicit(ver, 1, memory_order_acq_rel);
    return v;
}
static inline void olc_ver_unlock(_Atomic uint64_t *ver, uint64_t old_v) {
    atomic_store_explicit(ver, old_v + 2, memory_order_release);
}

// AVX-512 32-lane helpers
static inline uint32_t olc_ub32(const uint32_t *a, __m512i vkey) {
    __mmask16 m0 = _mm512_cmple_epu32_mask(_mm512_load_si512(a), vkey);
    __mmask16 m1 = _mm512_cmple_epu32_mask(_mm512_load_si512(a + 16), vkey);
    return (uint32_t)_mm_popcnt_u32(((uint32_t)m1 << 16) | (uint32_t)m0);
}

static inline uint32_t olc_lb32(const uint32_t *a, __m512i vkey) {
    __mmask16 m0 = _mm512_cmplt_epu32_mask(_mm512_load_si512(a), vkey);
    __mmask16 m1 = _mm512_cmplt_epu32_mask(_mm512_load_si512(a + 16), vkey);
    return (uint32_t)_mm_popcnt_u32(((uint32_t)m1 << 16) | (uint32_t)m0);
}

static inline uint32_t olc_cnt32(const uint32_t *a) {
    __m512i vmax = _mm512_set1_epi32((int)OLC_EMPTY);
    __mmask16 m0 = _mm512_cmpneq_epu32_mask(_mm512_load_si512(a), vmax);
    __mmask16 m1 = _mm512_cmpneq_epu32_mask(_mm512_load_si512(a + 16), vmax);
    return (uint32_t)_mm_popcnt_u32(((uint32_t)m1 << 16) | (uint32_t)m0);
}

static inline void olc_insert_at32(uint32_t *a, uint32_t pos, uint32_t val) {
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

static inline void olc_erase_at32(uint32_t *a, uint32_t pos, uint32_t pad) {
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

static inline void olc_prefix_add_suf(uint32_t *prefix, uint32_t idx, uint32_t delta) {
    __m512i vmax = _mm512_set1_epi32((int)OLC_EMPTY);
    __m512i vdel = _mm512_set1_epi32((int)delta);
    uint32_t suf = 0xFFFFFFFFu << idx;
    __m512i p0 = _mm512_load_si512(prefix);
    __m512i p1 = _mm512_load_si512(prefix + 16);
    __mmask16 m0 = _mm512_cmpneq_epu32_mask(p0, vmax) & (__mmask16)(suf & 0xFFFFu);
    __mmask16 m1 = _mm512_cmpneq_epu32_mask(p1, vmax) & (__mmask16)(suf >> 16);
    _mm512_store_si512(prefix, _mm512_mask_add_epi32(p0, m0, p0, vdel));
    _mm512_store_si512(prefix + 16, _mm512_mask_add_epi32(p1, m1, p1, vdel));
}

static inline void olc_prefix_sub_suf(uint32_t *prefix, uint32_t idx, uint32_t delta) {
    __m512i vmax = _mm512_set1_epi32((int)OLC_EMPTY);
    __m512i vdel = _mm512_set1_epi32((int)delta);
    uint32_t suf = 0xFFFFFFFFu << idx;
    __m512i p0 = _mm512_load_si512(prefix);
    __m512i p1 = _mm512_load_si512(prefix + 16);
    __mmask16 m0 = _mm512_cmpneq_epu32_mask(p0, vmax) & (__mmask16)(suf & 0xFFFFu);
    __mmask16 m1 = _mm512_cmpneq_epu32_mask(p1, vmax) & (__mmask16)(suf >> 16);
    _mm512_store_si512(prefix, _mm512_mask_sub_epi32(p0, m0, p0, vdel));
    _mm512_store_si512(prefix + 16, _mm512_mask_sub_epi32(p1, m1, p1, vdel));
}

// ==================== LOCK-FREE OPTIMISTIC READERS ====================

static inline bool osbt_olc_contains(const OSBTOLC *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
restart:
    uint64_t meta = atomic_load_explicit(&t->root_meta, memory_order_acquire);
    uint32_t cur = (uint32_t)meta;
    uint32_t height = (uint32_t)(meta >> 32);

    if (height == 0) {
        const OSBTOLCLeaf *leaf = olc_leaf_ptr(t, cur);
        uint64_t v = atomic_load_explicit(&leaf->version, memory_order_acquire);
        if ((v & 1u) || atomic_load_explicit(&t->root_meta, memory_order_acquire) != meta) { _mm_pause(); goto restart; }
        __mmask16 e0 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys), vkey);
        __mmask16 e1 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys + 16), vkey);
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&leaf->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
        return (e0 | e1) != 0;
    }

    const OSBTOLCInternal *node = olc_int_ptr(t, cur);
    uint64_t v = atomic_load_explicit(&node->version, memory_order_acquire);
    if ((v & 1u) || atomic_load_explicit(&t->root_meta, memory_order_acquire) != meta) { _mm_pause(); goto restart; }

    for (uint32_t d = 0; d < height; ++d) {
        uint32_t idx = olc_ub32(node->keys, vkey);
        uint32_t nxt = node->children[idx];
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&node->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
        if (d + 1 < height) {
            const OSBTOLCInternal *cnode = olc_int_ptr(t, nxt);
            uint64_t cv = atomic_load_explicit(&cnode->version, memory_order_acquire);
            if ((cv & 1u) || atomic_load_explicit(&node->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
            node = cnode; v = cv;
        } else {
            const OSBTOLCLeaf *leaf = olc_leaf_ptr(t, nxt);
            uint64_t lv = atomic_load_explicit(&leaf->version, memory_order_acquire);
            if ((lv & 1u) || atomic_load_explicit(&node->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
            __mmask16 e0 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys), vkey);
            __mmask16 e1 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys + 16), vkey);
            atomic_thread_fence(memory_order_acquire);
            if (atomic_load_explicit(&leaf->version, memory_order_relaxed) != lv) { _mm_pause(); goto restart; }
            return (e0 | e1) != 0;
        }
    }
    return false;
}

static inline uint32_t osbt_olc_rank(const OSBTOLC *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
restart:
    uint64_t meta = atomic_load_explicit(&t->root_meta, memory_order_acquire);
    uint32_t cur = (uint32_t)meta;
    uint32_t height = (uint32_t)(meta >> 32);
    uint32_t r = 0;

    if (height == 0) {
        const OSBTOLCLeaf *leaf = olc_leaf_ptr(t, cur);
        uint64_t v = atomic_load_explicit(&leaf->version, memory_order_acquire);
        if ((v & 1u) || atomic_load_explicit(&t->root_meta, memory_order_acquire) != meta) { _mm_pause(); goto restart; }
        r = olc_lb32(leaf->keys, vkey);
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&leaf->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
        return r;
    }

    const OSBTOLCInternal *node = olc_int_ptr(t, cur);
    uint64_t v = atomic_load_explicit(&node->version, memory_order_acquire);
    if ((v & 1u) || atomic_load_explicit(&t->root_meta, memory_order_acquire) != meta) { _mm_pause(); goto restart; }

    for (uint32_t d = 0; d < height; ++d) {
        uint32_t idx = olc_ub32(node->keys, vkey);
        uint32_t prev = node->prefix[(idx - 1u) & 31u];
        uint32_t nxt = node->children[idx];
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&node->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
        r += idx ? prev : 0u;
        if (d + 1 < height) {
            const OSBTOLCInternal *cnode = olc_int_ptr(t, nxt);
            uint64_t cv = atomic_load_explicit(&cnode->version, memory_order_acquire);
            if ((cv & 1u) || atomic_load_explicit(&node->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
            node = cnode; v = cv;
        } else {
            const OSBTOLCLeaf *leaf = olc_leaf_ptr(t, nxt);
            uint64_t lv = atomic_load_explicit(&leaf->version, memory_order_acquire);
            if ((lv & 1u) || atomic_load_explicit(&node->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
            uint32_t lr = olc_lb32(leaf->keys, vkey);
            atomic_thread_fence(memory_order_acquire);
            if (atomic_load_explicit(&leaf->version, memory_order_relaxed) != lv) { _mm_pause(); goto restart; }
            return r + lr;
        }
    }
    return r;
}

static inline uint32_t osbt_olc_select(const OSBTOLC *t, uint32_t k_orig) {
restart:
    uint32_t k = k_orig;
    uint64_t meta = atomic_load_explicit(&t->root_meta, memory_order_acquire);
    uint32_t cur = (uint32_t)meta;
    uint32_t height = (uint32_t)(meta >> 32);

    if (height == 0) {
        const OSBTOLCLeaf *leaf = olc_leaf_ptr(t, cur);
        uint64_t v = atomic_load_explicit(&leaf->version, memory_order_acquire);
        if ((v & 1u) || atomic_load_explicit(&t->root_meta, memory_order_acquire) != meta) { _mm_pause(); goto restart; }
        uint32_t ans = (k < 32) ? leaf->keys[k] : OLC_EMPTY;
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&leaf->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
        return ans;
    }

    const OSBTOLCInternal *node = olc_int_ptr(t, cur);
    uint64_t v = atomic_load_explicit(&node->version, memory_order_acquire);
    if ((v & 1u) || atomic_load_explicit(&t->root_meta, memory_order_acquire) != meta) { _mm_pause(); goto restart; }

    for (uint32_t d = 0; d < height; ++d) {
        uint32_t idx = olc_ub32(node->prefix, _mm512_set1_epi32((int)k));
        if (idx >= 32 || node->prefix[idx] == OLC_EMPTY) {
            atomic_thread_fence(memory_order_acquire);
            if (atomic_load_explicit(&node->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
            return OLC_EMPTY; // k >= total size
        }
        uint32_t prev = node->prefix[(idx - 1u) & 31u];
        uint32_t nxt = node->children[idx];
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&node->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
        k -= idx ? prev : 0u;
        if (d + 1 < height) {
            const OSBTOLCInternal *cnode = olc_int_ptr(t, nxt);
            uint64_t cv = atomic_load_explicit(&cnode->version, memory_order_acquire);
            if ((cv & 1u) || atomic_load_explicit(&node->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
            node = cnode; v = cv;
        } else {
            const OSBTOLCLeaf *leaf = olc_leaf_ptr(t, nxt);
            uint64_t lv = atomic_load_explicit(&leaf->version, memory_order_acquire);
            if ((lv & 1u) || atomic_load_explicit(&node->version, memory_order_relaxed) != v) { _mm_pause(); goto restart; }
            uint32_t ans = (k < 32) ? leaf->keys[k] : OLC_EMPTY;
            atomic_thread_fence(memory_order_acquire);
            if (atomic_load_explicit(&leaf->version, memory_order_relaxed) != lv) { _mm_pause(); goto restart; }
            return ans;
        }
    }
    return OLC_EMPTY;
}

// Optimistic Batched Prefetch Select (B = 16); falls back per-item to osbt_olc_select if any version conflicts
static inline void osbt_olc_select_batch(const OSBTOLC *t, const uint32_t *ks, uint32_t *out, uint32_t count) {
    uint32_t i = 0;
    for (; i + 16 <= count; i += 16) {
        uint64_t meta = atomic_load_explicit(&t->root_meta, memory_order_acquire);
        uint32_t root = (uint32_t)meta, H = (uint32_t)(meta >> 32);
        if (H == 0) {
            for (int b = 0; b < 16; ++b) out[i + b] = osbt_olc_select(t, ks[i + b]);
            continue;
        }
        uint32_t cur[16], rem[16];
        uint64_t ver[16];
        uint16_t retry_mask = 0;
        const OSBTOLCInternal *rnode = olc_int_ptr(t, root);
        uint64_t rv = atomic_load_explicit(&rnode->version, memory_order_acquire);
        if ((rv & 1u) || atomic_load_explicit(&t->root_meta, memory_order_acquire) != meta) {
            for (int b = 0; b < 16; ++b) out[i + b] = osbt_olc_select(t, ks[i + b]);
            continue;
        }
        for (int b = 0; b < 16; ++b) { cur[b] = root; rem[b] = ks[i + b]; ver[b] = rv; }

        for (uint32_t d = 0; d < H; ++d) {
            bool next_is_leaf = (d + 1 == H);
            for (int b = 0; b < 16; ++b) {
                if (retry_mask & (1u << b)) continue;
                const OSBTOLCInternal *node = olc_int_ptr(t, cur[b]);
                uint32_t idx = olc_ub32(node->prefix, _mm512_set1_epi32((int)rem[b]));
                if (idx >= 32 || node->prefix[idx] == OLC_EMPTY) { retry_mask |= (uint16_t)(1u << b); continue; }
                uint32_t prev = node->prefix[(idx - 1u) & 31u];
                uint32_t nxt = node->children[idx];
                atomic_thread_fence(memory_order_acquire);
                if (atomic_load_explicit(&node->version, memory_order_relaxed) != ver[b]) { retry_mask |= (uint16_t)(1u << b); continue; }
                rem[b] -= idx ? prev : 0u;
                cur[b] = nxt;
                if (next_is_leaf) {
                    const char *p = (const char *)olc_leaf_ptr(t, nxt);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64 + (rem[b] >= 16 ? 64 : 0), _MM_HINT_T0);
                } else {
                    const char *p = (const char *)olc_int_ptr(t, nxt);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                    _mm_prefetch(p + 256, _MM_HINT_T0);
                    _mm_prefetch(p + 320, _MM_HINT_T0);
                }
            }
            if (!next_is_leaf) {
                for (int b = 0; b < 16; ++b) {
                    if (retry_mask & (1u << b)) continue;
                    const OSBTOLCInternal *cn = olc_int_ptr(t, cur[b]);
                    uint64_t cv = atomic_load_explicit(&cn->version, memory_order_acquire);
                    if (cv & 1u) retry_mask |= (uint16_t)(1u << b);
                    else ver[b] = cv;
                }
            }
        }
        for (int b = 0; b < 16; ++b) {
            if (retry_mask & (1u << b)) { out[i + b] = osbt_olc_select(t, ks[i + b]); continue; }
            const OSBTOLCLeaf *leaf = olc_leaf_ptr(t, cur[b]);
            uint64_t lv = atomic_load_explicit(&leaf->version, memory_order_acquire);
            if (lv & 1u) { out[i + b] = osbt_olc_select(t, ks[i + b]); continue; }
            uint32_t ans = (rem[b] < 32) ? leaf->keys[rem[b]] : OLC_EMPTY;
            atomic_thread_fence(memory_order_acquire);
            if (atomic_load_explicit(&leaf->version, memory_order_relaxed) != lv) out[i + b] = osbt_olc_select(t, ks[i + b]);
            else out[i + b] = ans;
        }
    }
    for (; i < count; ++i) out[i] = osbt_olc_select(t, ks[i]);
}

// ==================== SERIALIZED TOP-DOWN WRITERS (SEQLOCK-PROTECTED) ====================

static inline void olc_internal_insert_split(
    OSBTOLCInternal *node, uint32_t idx, uint32_t sep_key, uint32_t right_child, uint32_t left_sz
) {
    uint32_t prev = (idx > 0) ? node->prefix[idx - 1] : 0;
    olc_insert_at32(node->keys, idx, sep_key);
    olc_insert_at32(node->children, idx + 1, right_child);
    olc_prefix_add_suf(node->prefix, idx, 1);
    olc_insert_at32(node->prefix, idx, prev + left_sz);
}

static inline int osbt_olc_insert_ex(OSBTOLC *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    pthread_mutex_lock(&t->write_lock);
    if (atomic_load_explicit(&t->retired, memory_order_acquire)) { pthread_mutex_unlock(&t->write_lock); return -1; }

    uint64_t meta = atomic_load_explicit(&t->root_meta, memory_order_relaxed);
    uint32_t root = (uint32_t)meta, height = (uint32_t)(meta >> 32);

    uint32_t path_node[OLC_MAX_HEIGHT], path_idx[OLC_MAX_HEIGHT];
    uint64_t path_ver[OLC_MAX_HEIGHT];
    uint32_t cur = root;

    for (uint32_t d = 0; d < height; ++d) {
        path_node[d] = cur;
        OSBTOLCInternal *node = olc_int_ptr(t, cur);
        uint32_t idx = olc_ub32(node->keys, vkey);
        path_idx[d] = idx;
        cur = node->children[idx];
    }

    OSBTOLCLeaf *leaf = olc_leaf_ptr(t, cur);
    __mmask16 e0 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys), vkey);
    __mmask16 e1 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys + 16), vkey);
    if ((e0 | e1) != 0) {
        pthread_mutex_unlock(&t->write_lock);
        return false;
    }

    // Lock entire modified path top-down (root -> ... -> leaf)
    for (uint32_t d = 0; d < height; ++d) path_ver[d] = olc_ver_lock(&olc_int_ptr(t, path_node[d])->version);
    uint64_t leaf_ver = olc_ver_lock(&leaf->version);

    uint32_t pos = olc_lb32(leaf->keys, vkey);
    atomic_fetch_add_explicit(&t->size, 1, memory_order_relaxed);

    if (leaf->keys[31] == OLC_EMPTY) {
        olc_insert_at32(leaf->keys, pos, key);
        for (int d = (int)height - 1; d >= 0; --d) {
            olc_prefix_add_suf(olc_int_ptr(t, path_node[d])->prefix, path_idx[d], 1);
        }
        olc_ver_unlock(&leaf->version, leaf_ver);
        for (int d = (int)height - 1; d >= 0; --d) olc_ver_unlock(&olc_int_ptr(t, path_node[d])->version, path_ver[d]);
        pthread_mutex_unlock(&t->write_lock);
        return true;
    }

    // Leaf full (32 keys) -> split into 16 + 17
    uint32_t tmp[33];
    memcpy(tmp, leaf->keys, 32 * sizeof(uint32_t));
    if (pos < 32) memmove(&tmp[pos + 1], &tmp[pos], (32 - pos) * sizeof(uint32_t));
    tmp[pos] = key;

    uint32_t right_id = olc_alloc_leaf(t);
    OSBTOLCLeaf *rleaf = olc_leaf_ptr(t, right_id);
    __m512i vmax = _mm512_set1_epi32((int)OLC_EMPTY);
    _mm512_store_si512(leaf->keys, _mm512_loadu_si512(tmp));
    _mm512_store_si512(leaf->keys + 16, vmax);
    _mm512_store_si512(rleaf->keys, _mm512_loadu_si512(tmp + 16));
    _mm512_store_si512(rleaf->keys + 16, _mm512_mask_loadu_epi32(vmax, 0x0001u, tmp + 32));

    uint32_t promote_key = tmp[16], new_right = right_id, left_sz = 16, right_sz = 17;
    bool root_split = true;

    for (int d = (int)height - 1; d >= 0; --d) {
        uint32_t nid = path_node[d], idx = path_idx[d];
        OSBTOLCInternal *node = olc_int_ptr(t, nid);
        if (node->prefix[31] == OLC_EMPTY) {
            olc_internal_insert_split(node, idx, promote_key, new_right, left_sz);
            for (int a = d - 1; a >= 0; --a) {
                olc_prefix_add_suf(olc_int_ptr(t, path_node[a])->prefix, path_idx[a], 1);
            }
            root_split = false;
            break;
        }
        uint32_t tkeys[32], tchild[33], tsz[33], prev_p = 0;
        for (uint32_t i = 0; i < 32; ++i) { tsz[i] = node->prefix[i] - prev_p; prev_p = node->prefix[i]; }
        memcpy(tkeys, node->keys, 31 * sizeof(uint32_t));
        memcpy(tchild, node->children, 32 * sizeof(uint32_t));
        if (idx < 31) memmove(&tkeys[idx + 1], &tkeys[idx], (31 - idx) * sizeof(uint32_t));
        tkeys[idx] = promote_key;
        if (idx + 1 < 32) {
            memmove(&tchild[idx + 2], &tchild[idx + 1], (32 - (idx + 1)) * sizeof(uint32_t));
            memmove(&tsz[idx + 2], &tsz[idx + 1], (32 - (idx + 1)) * sizeof(uint32_t));
        }
        tchild[idx + 1] = new_right;
        tsz[idx] = left_sz; tsz[idx + 1] = right_sz;

        uint32_t rid = olc_alloc_internal(t);
        OSBTOLCInternal *rnode = olc_int_ptr(t, rid);
        __m512i vz = _mm512_setzero_si512();

        _mm512_store_si512(node->keys, _mm512_mask_loadu_epi32(vmax, 0x7FFFu, tkeys));
        _mm512_store_si512(node->keys + 16, vmax);
        _mm512_store_si512(node->children, _mm512_loadu_si512(tchild));
        _mm512_store_si512(node->children + 16, vz);
        uint32_t lp = 0;
        for (uint32_t i = 0; i < 16; ++i) { lp += tsz[i]; node->prefix[i] = lp; }
        _mm512_store_si512(node->prefix + 16, vmax);

        _mm512_store_si512(rnode->keys, _mm512_loadu_si512(tkeys + 16));
        _mm512_store_si512(rnode->keys + 16, vmax);
        _mm512_store_si512(rnode->children, _mm512_loadu_si512(tchild + 16));
        _mm512_store_si512(rnode->children + 16, _mm512_mask_loadu_epi32(vz, 0x0001u, tchild + 32));
        uint32_t rp = 0;
        for (uint32_t i = 0; i < 17; ++i) { rp += tsz[16 + i]; rnode->prefix[i] = rp; }
        for (uint32_t i = 17; i < 32; ++i) rnode->prefix[i] = OLC_EMPTY;

        promote_key = tkeys[15]; new_right = rid; left_sz = lp; right_sz = rp;
    }

    if (root_split) {
        uint32_t nr_id = olc_alloc_internal(t);
        OSBTOLCInternal *nr = olc_int_ptr(t, nr_id);
        nr->keys[0] = promote_key;
        nr->children[0] = root; nr->children[1] = new_right;
        nr->prefix[0] = left_sz; nr->prefix[1] = left_sz + right_sz;
        atomic_store_explicit(&t->root_meta, olc_pack_meta(nr_id, height + 1), memory_order_release);
    }

    olc_ver_unlock(&leaf->version, leaf_ver);
    for (int d = (int)height - 1; d >= 0; --d) olc_ver_unlock(&olc_int_ptr(t, path_node[d])->version, path_ver[d]);
    pthread_mutex_unlock(&t->write_lock);
    return true;
}

static inline void olc_internal_remove_child(OSBTOLCInternal *node, uint32_t key_idx, uint32_t del_idx) {
    olc_erase_at32(node->keys, key_idx, OLC_EMPTY);
    olc_erase_at32(node->children, del_idx, 0);
    olc_erase_at32(node->prefix, del_idx, OLC_EMPTY);
}

static inline bool osbt_olc_insert(OSBTOLC *t, uint32_t key) { return osbt_olc_insert_ex(t, key) == 1; }

static inline int osbt_olc_erase_ex(OSBTOLC *t, uint32_t key) {
    __m512i vkey = _mm512_set1_epi32((int)key);
    pthread_mutex_lock(&t->write_lock);
    if (atomic_load_explicit(&t->retired, memory_order_acquire)) { pthread_mutex_unlock(&t->write_lock); return -1; }

    uint64_t meta = atomic_load_explicit(&t->root_meta, memory_order_relaxed);
    uint32_t root = (uint32_t)meta, height = (uint32_t)(meta >> 32);

    uint32_t path_node[OLC_MAX_HEIGHT], path_idx[OLC_MAX_HEIGHT];
    uint64_t path_ver[OLC_MAX_HEIGHT];
    uint32_t cur = root;

    for (uint32_t d = 0; d < height; ++d) {
        path_node[d] = cur;
        OSBTOLCInternal *node = olc_int_ptr(t, cur);
        uint32_t idx = olc_ub32(node->keys, vkey);
        path_idx[d] = idx;
        cur = node->children[idx];
    }

    OSBTOLCLeaf *leaf = olc_leaf_ptr(t, cur);
    __mmask16 e0 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys), vkey);
    __mmask16 e1 = _mm512_cmpeq_epu32_mask(_mm512_load_si512(leaf->keys + 16), vkey);
    uint32_t em = ((uint32_t)e1 << 16) | (uint32_t)e0;
    if (em == 0) {
        pthread_mutex_unlock(&t->write_lock);
        return false;
    }

    // Lock path top-down
    for (uint32_t d = 0; d < height; ++d) path_ver[d] = olc_ver_lock(&olc_int_ptr(t, path_node[d])->version);
    uint64_t leaf_ver = olc_ver_lock(&leaf->version);

    uint32_t pos = (uint32_t)__builtin_ctz(em);
    olc_erase_at32(leaf->keys, pos, OLC_EMPTY);
    atomic_fetch_sub_explicit(&t->size, 1, memory_order_relaxed);

    for (int d = (int)height - 1; d >= 0; --d) {
        olc_prefix_sub_suf(olc_int_ptr(t, path_node[d])->prefix, path_idx[d], 1);
    }

    if (height == 0 || leaf->keys[OLC_MIN_LEAF - 1] != OLC_EMPTY) {
        olc_ver_unlock(&leaf->version, leaf_ver);
        for (int d = (int)height - 1; d >= 0; --d) olc_ver_unlock(&olc_int_ptr(t, path_node[d])->version, path_ver[d]);
        pthread_mutex_unlock(&t->write_lock);
        return true;
    }

    // Leaf underflow rebalance
    int d = (int)height - 1;
    OSBTOLCInternal *parent = olc_int_ptr(t, path_node[d]);
    uint32_t idx = path_idx[d], pcount = olc_cnt32(parent->prefix), lcount = olc_cnt32(leaf->keys);
    bool merged = false;

    if (idx > 0) {
        OSBTOLCLeaf *left = olc_leaf_ptr(t, parent->children[idx - 1]);
        uint64_t lv = olc_ver_lock(&left->version);
        uint32_t left_cnt = olc_cnt32(left->keys);
        if (left_cnt > OLC_MIN_LEAF) {
            uint32_t borrowed = left->keys[left_cnt - 1];
            left->keys[left_cnt - 1] = OLC_EMPTY;
            olc_insert_at32(leaf->keys, 0, borrowed);
            parent->keys[idx - 1] = borrowed;
            parent->prefix[idx - 1]--;
            olc_ver_unlock(&left->version, lv);
        } else {
            for (uint32_t i = 0; i < lcount; ++i) left->keys[left_cnt + i] = leaf->keys[i];
            parent->prefix[idx - 1] = parent->prefix[idx];
            olc_ver_unlock(&left->version, lv);
            olc_internal_remove_child(parent, idx - 1, idx);
            olc_free_leaf(t, cur);
            merged = true;
        }
    } else if (idx + 1 < pcount) {
        uint32_t rid = parent->children[idx + 1];
        OSBTOLCLeaf *right = olc_leaf_ptr(t, rid);
        uint64_t rv = olc_ver_lock(&right->version);
        uint32_t right_cnt = olc_cnt32(right->keys);
        if (right_cnt > OLC_MIN_LEAF) {
            uint32_t borrowed = right->keys[0];
            olc_erase_at32(right->keys, 0, OLC_EMPTY);
            leaf->keys[lcount] = borrowed;
            parent->keys[idx] = right->keys[0];
            parent->prefix[idx]++;
            olc_ver_unlock(&right->version, rv);
        } else {
            for (uint32_t i = 0; i < right_cnt; ++i) leaf->keys[lcount + i] = right->keys[i];
            parent->prefix[idx] = parent->prefix[idx + 1];
            olc_internal_remove_child(parent, idx, idx + 1);
            olc_ver_unlock(&right->version, rv);
            olc_free_leaf(t, rid);
            merged = true;
        }
    }

    if (merged) {
        for (; d > 0; --d) {
            uint32_t nid = path_node[d];
            OSBTOLCInternal *node = olc_int_ptr(t, nid);
            uint32_t ncnt = olc_cnt32(node->prefix);
            if (ncnt >= OLC_MIN_CHILDREN) break;

            OSBTOLCInternal *par = olc_int_ptr(t, path_node[d - 1]);
            uint32_t pidx = path_idx[d - 1], pcnt = olc_cnt32(par->prefix);
            if (pidx > 0) {
                uint32_t lid = par->children[pidx - 1];
                OSBTOLCInternal *left = olc_int_ptr(t, lid);
                uint64_t lv = olc_ver_lock(&left->version);
                uint32_t lcnt = olc_cnt32(left->prefix);
                if (lcnt > OLC_MIN_CHILDREN) {
                    uint32_t mc = left->children[lcnt - 1], mk = par->keys[pidx - 1], npk = left->keys[lcnt - 2];
                    uint32_t msz = left->prefix[lcnt - 1] - left->prefix[lcnt - 2];
                    left->keys[lcnt - 2] = OLC_EMPTY; left->prefix[lcnt - 1] = OLC_EMPTY; left->children[lcnt - 1] = 0;
                    olc_insert_at32(node->keys, 0, mk);
                    olc_insert_at32(node->children, 0, mc);
                    olc_prefix_add_suf(node->prefix, 0, msz);
                    olc_insert_at32(node->prefix, 0, msz);
                    par->keys[pidx - 1] = npk; par->prefix[pidx - 1] -= msz;
                    olc_ver_unlock(&left->version, lv);
                    break;
                } else {
                    uint32_t lt = left->prefix[lcnt - 1];
                    left->keys[lcnt - 1] = par->keys[pidx - 1];
                    for (uint32_t i = 0; i + 1 < ncnt; ++i) left->keys[lcnt + i] = node->keys[i];
                    for (uint32_t i = 0; i < ncnt; ++i) { left->children[lcnt + i] = node->children[i]; left->prefix[lcnt + i] = lt + node->prefix[i]; }
                    par->prefix[pidx - 1] = par->prefix[pidx];
                    olc_ver_unlock(&left->version, lv);
                    olc_internal_remove_child(par, pidx - 1, pidx);
                    olc_free_internal(t, nid);
                }
            } else if (pidx + 1 < pcnt) {
                uint32_t rid = par->children[pidx + 1];
                OSBTOLCInternal *right = olc_int_ptr(t, rid);
                uint64_t rv = olc_ver_lock(&right->version);
                uint32_t rcnt = olc_cnt32(right->prefix);
                if (rcnt > OLC_MIN_CHILDREN) {
                    uint32_t mc = right->children[0], mk = par->keys[pidx], npk = right->keys[0], msz = right->prefix[0];
                    node->keys[ncnt - 1] = mk; node->children[ncnt] = mc; node->prefix[ncnt] = node->prefix[ncnt - 1] + msz;
                    olc_erase_at32(right->keys, 0, OLC_EMPTY);
                    olc_erase_at32(right->children, 0, 0);
                    olc_erase_at32(right->prefix, 0, OLC_EMPTY);
                    olc_prefix_sub_suf(right->prefix, 0, msz);
                    par->keys[pidx] = npk; par->prefix[pidx] += msz;
                    olc_ver_unlock(&right->version, rv);
                    break;
                } else {
                    uint32_t nt = node->prefix[ncnt - 1];
                    node->keys[ncnt - 1] = par->keys[pidx];
                    for (uint32_t i = 0; i + 1 < rcnt; ++i) node->keys[ncnt + i] = right->keys[i];
                    for (uint32_t i = 0; i < rcnt; ++i) { node->children[ncnt + i] = right->children[i]; node->prefix[ncnt + i] = nt + right->prefix[i]; }
                    par->prefix[pidx] = par->prefix[pidx + 1];
                    olc_internal_remove_child(par, pidx, pidx + 1);
                    olc_ver_unlock(&right->version, rv);
                    olc_free_internal(t, rid);
                }
            }
        }
        if (height > 0 && olc_int_ptr(t, root)->prefix[1] == OLC_EMPTY) {
            uint32_t new_root = olc_int_ptr(t, root)->children[0];
            atomic_store_explicit(&t->root_meta, olc_pack_meta(new_root, height - 1), memory_order_release);
            olc_free_internal(t, root);
        }
    }

    olc_ver_unlock(&leaf->version, leaf_ver);
    for (int d = (int)height - 1; d >= 0; --d) olc_ver_unlock(&olc_int_ptr(t, path_node[d])->version, path_ver[d]);
    pthread_mutex_unlock(&t->write_lock);
    return true;
}

static inline bool osbt_olc_erase(OSBTOLC *t, uint32_t key) { return osbt_olc_erase_ex(t, key) == 1; }

static inline void olc_collect_rec(const OSBTOLC *t, uint32_t id, uint32_t depth, uint32_t height, uint32_t *out, uint32_t *pos) {
    if (depth == height) {
        const OSBTOLCLeaf *leaf = olc_leaf_ptr(t, id);
        uint32_t cnt = olc_cnt32(leaf->keys);
        memcpy(out + *pos, leaf->keys, cnt * sizeof(uint32_t));
        *pos += cnt;
        return;
    }
    const OSBTOLCInternal *node = olc_int_ptr(t, id);
    uint32_t cnt = olc_cnt32(node->prefix);
    for (uint32_t i = 0; i < cnt; ++i) {
        olc_collect_rec(t, node->children[i], depth + 1, height, out, pos);
    }
}
