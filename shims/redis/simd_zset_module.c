/* simd_zset_module.c — Redis / Valkey loadable module: SIMD.* numeric sorted set.
 *
 * Backed by the 16-wide uint64 AVX-512 order-statistic B+Tree (os_btree_avx512_u64.h).
 * Scores are IEEE-754 doubles. Each element is packed into one uint64 key:
 *     key = ((uint64)sortable(score) << 32) | member_id
 * where sortable() maps a double to an order-preserving uint32 (top 32 bits of the IEEE-754
 * total-order transform). Distinct scores sharing a 32-bit bucket or equal scores (ties) are
 * resolved locally in exact (double score, member bytes) order — identical to Redis ZSETs.
 *
 * Compact SoA + contiguous string arena memory layout:
 *   - htab[]:   4 bytes/slot open-addressing hash table storing (id + 1)
 *   - items[]:  16 bytes/elem (double score, uint32_t off, uint32_t len) indexed directly by id
 *   - arena[]:  contiguous string slab (zero per-member malloc overhead)
 *
 * Commands:
 *   SIMD.ZADD     key score member [score member ...]
 *   SIMD.ZREM     key member [member ...]
 *   SIMD.ZSCORE   key member
 *   SIMD.ZRANK    key member
 *   SIMD.ZREVRANK key member
 *   SIMD.ZCARD    key
 *   SIMD.ZRANGE   key start stop [WITHSCORES]
 *   SIMD.ZCOUNT   key min max          (inclusive; supports -inf / +inf / (exclusive prefix)
 *   SIMD.ZMRANK   key m1 [m2 ...]      (batched AVX-512 osbt64_rank_batch)
 *   SIMD.ZMSELECT key r1 [r2 ...]      (batched AVX-512 osbt64_select_batch)
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdio.h>
#include <math.h>

#include "os_btree_avx512_u64.h"

/* ============================ engine ============================ */

#define SZ_HTAB_EMPTY 0u
#define SZ_HTAB_TOMB  UINT32_MAX
#define SZ_ITEM_DEAD  UINT32_MAX

typedef struct {
    double score;
    uint32_t off;
    uint32_t len;       /* SZ_ITEM_DEAD when recycled */
} SZItem;

typedef struct {
    OSBT64AVX512 tree;      /* packed (sortable score, member_id) */
    uint32_t *htab;         /* open-addressing: 0=empty, UINT32_MAX=tomb, else id+1 */
    uint32_t htab_cap, htab_used, htab_tomb;
    SZItem *items;          /* indexed by member_id */
    uint32_t id_cap, id_next;
    uint32_t *free_ids;     /* recycled ids */
    uint32_t free_len, free_cap;
    char *arena;            /* contiguous member string slab */
    size_t arena_len, arena_cap, arena_dead;
} SimdZSet;

static inline uint64_t sz_hash(const char *s, uint32_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t i = 0; i < n; ++i) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
    return h;
}

/* Order-preserving map double -> uint32 (top 32 bits of the IEEE-754 total-order transform). */
static inline uint32_t sz_sortable(double d) {
    uint64_t u;
    if (d == 0.0) d = 0.0; /* -0 -> +0 */
    memcpy(&u, &d, sizeof(u));
    u = (u & 0x8000000000000000ULL) ? ~u : (u | 0x8000000000000000ULL);
    return (uint32_t)(u >> 32);
}

static inline uint64_t sz_pack(double score, uint32_t id) {
    return ((uint64_t)sz_sortable(score) << 32) | id;
}

void sz_init(SimdZSet *z);
void sz_free(SimdZSet *z);

size_t sz_memory_bytes(const SimdZSet *z) {
    return sizeof(SimdZSet)
         + osbt64_memory_bytes(&z->tree)
         + (size_t)z->htab_cap * sizeof(uint32_t)
         + (size_t)z->id_cap * sizeof(SZItem)
         + (size_t)z->free_cap * sizeof(uint32_t)
         + z->arena_cap;
}

static void sz_htab_rehash(SimdZSet *z, uint32_t ncap) {
    uint32_t *old = z->htab;
    uint32_t ocap = z->htab_cap;
    z->htab = (uint32_t *)calloc(ncap, sizeof(uint32_t));
    z->htab_cap = ncap;
    z->htab_used = 0;
    z->htab_tomb = 0;
    for (uint32_t i = 0; i < ocap; ++i) {
        uint32_t v = old[i];
        if (v != SZ_HTAB_EMPTY && v != SZ_HTAB_TOMB) {
            uint32_t id = v - 1u;
            const SZItem *it = &z->items[id];
            uint32_t j = (uint32_t)(sz_hash(z->arena + it->off, it->len) & (ncap - 1u));
            while (z->htab[j] != SZ_HTAB_EMPTY) j = (j + 1u) & (ncap - 1u);
            z->htab[j] = v;
            z->htab_used++;
        }
    }
    free(old);
}

static void sz_arena_compact(SimdZSet *z) {
    size_t live = z->arena_len - z->arena_dead;
    size_t ncap = live < 4096 ? 4096 : live + (live >> 2);
    char *na = (char *)malloc(ncap);
    size_t pos = 0;
    for (uint32_t id = 0; id < z->id_next; ++id) {
        SZItem *it = &z->items[id];
        if (it->len != SZ_ITEM_DEAD) {
            if (it->len) memcpy(na + pos, z->arena + it->off, it->len);
            it->off = (uint32_t)pos;
            pos += it->len;
        }
    }
    free(z->arena);
    z->arena = na;
    z->arena_len = pos;
    z->arena_cap = ncap;
    z->arena_dead = 0;
}

static uint32_t sz_arena_alloc(SimdZSet *z, const char *m, uint32_t n) {
    if (z->arena_len + n > z->arena_cap) {
        if (z->arena_dead > (z->arena_len >> 1) && z->arena_len > (1u << 20)) {
            sz_arena_compact(z);
        }
        if (z->arena_len + n > z->arena_cap) {
            size_t nc = z->arena_cap ? z->arena_cap + (z->arena_cap >> 1) : 4096;
            while (nc < z->arena_len + n) nc += (nc >> 1) + 4096;
            z->arena = (char *)realloc(z->arena, nc);
            z->arena_cap = nc;
        }
    }
    uint32_t off = (uint32_t)z->arena_len;
    if (n) memcpy(z->arena + off, m, n);
    z->arena_len += n;
    return off;
}

void sz_init(SimdZSet *z) {
    memset(z, 0, sizeof(*z));
    osbt64_init(&z->tree);
}

void sz_free(SimdZSet *z) {
    free(z->htab);
    free(z->items);
    free(z->free_ids);
    free(z->arena);
    osbt64_destroy(&z->tree);
    memset(z, 0, sizeof(*z));
}

uint32_t sz_card(const SimdZSet *z) { return z->tree.size; }

/* Returns hash-table slot index or UINT32_MAX; sets *tomb to first tombstone if not found. */
static inline uint32_t sz_find_slot(const SimdZSet *z, const char *m, uint32_t n, uint32_t *tomb) {
    if (tomb) *tomb = UINT32_MAX;
    if (z->htab_cap == 0) return UINT32_MAX;
    uint32_t mask = z->htab_cap - 1u;
    uint32_t j = (uint32_t)(sz_hash(m, n) & mask);
    for (;;) {
        uint32_t v = z->htab[j];
        if (v == SZ_HTAB_EMPTY) return UINT32_MAX;
        if (v == SZ_HTAB_TOMB) {
            if (tomb && *tomb == UINT32_MAX) *tomb = j;
        } else {
            const SZItem *it = &z->items[v - 1u];
            if (it->len == n && (n == 0 || memcmp(z->arena + it->off, m, n) == 0)) return j;
        }
        j = (j + 1u) & mask;
    }
}

int sz_score(const SimdZSet *z, const char *m, uint32_t n, double *out) {
    uint32_t s = sz_find_slot(z, m, n, NULL);
    if (s == UINT32_MAX) return 0;
    *out = z->items[z->htab[s] - 1u].score;
    return 1;
}

static uint32_t sz_new_id(SimdZSet *z) {
    if (z->free_len) return z->free_ids[--z->free_len];
    if (z->id_next == z->id_cap) {
        uint32_t nc = z->id_cap ? z->id_cap + (z->id_cap >> 1) : 64;
        if (nc <= z->id_cap) nc = z->id_cap + 64;
        z->items = (SZItem *)realloc(z->items, (size_t)nc * sizeof(SZItem));
        z->id_cap = nc;
    }
    return z->id_next++;
}

static void sz_release_id(SimdZSet *z, uint32_t id) {
    if (z->free_len == z->free_cap) {
        uint32_t nc = z->free_cap ? z->free_cap * 2 : 64;
        z->free_ids = (uint32_t *)realloc(z->free_ids, (size_t)nc * sizeof(uint32_t));
        z->free_cap = nc;
    }
    z->free_ids[z->free_len++] = id;
}

int sz_add(SimdZSet *z, double score, const char *m, uint32_t n) {
    uint32_t tomb;
    uint32_t s = sz_find_slot(z, m, n, &tomb);
    if (s != UINT32_MAX) {
        uint32_t id = z->htab[s] - 1u;
        SZItem *it = &z->items[id];
        if (it->score != score || (signbit(it->score) != signbit(score) && it->score == 0.0)) {
            osbt64_erase(&z->tree, sz_pack(it->score, id));
            it->score = score;
            osbt64_insert(&z->tree, sz_pack(score, id));
        }
        return 0;
    }
    if (z->htab_cap == 0 || (z->htab_used + z->htab_tomb + 1u) * 10u >= z->htab_cap * 7u) {
        uint32_t ncap = z->htab_cap ? ((z->htab_used * 10u >= z->htab_cap * 5u) ? z->htab_cap * 2u : z->htab_cap) : 64u;
        sz_htab_rehash(z, ncap);
        tomb = UINT32_MAX;
    }
    uint32_t mask = z->htab_cap - 1u;
    uint32_t dst;
    if (tomb != UINT32_MAX) {
        dst = tomb;
        z->htab_tomb--;
    } else {
        uint32_t j = (uint32_t)(sz_hash(m, n) & mask);
        while (z->htab[j] != SZ_HTAB_EMPTY) j = (j + 1u) & mask;
        dst = j;
    }
    uint32_t id = sz_new_id(z);
    uint32_t off = sz_arena_alloc(z, m, n);
    z->items[id].score = score;
    z->items[id].off = off;
    z->items[id].len = n;
    z->htab[dst] = id + 1u;
    z->htab_used++;
    osbt64_insert(&z->tree, sz_pack(score, id));
    return 1;
}

int sz_rem(SimdZSet *z, const char *m, uint32_t n) {
    uint32_t s = sz_find_slot(z, m, n, NULL);
    if (s == UINT32_MAX) return 0;
    uint32_t id = z->htab[s] - 1u;
    SZItem *it = &z->items[id];
    osbt64_erase(&z->tree, sz_pack(it->score, id));
    z->arena_dead += it->len;
    it->len = SZ_ITEM_DEAD;
    sz_release_id(z, id);
    z->htab[s] = SZ_HTAB_TOMB;
    z->htab_used--;
    z->htab_tomb++;
    return 1;
}

/* ---- exact tie-breaking by (double score, member bytes) ---- */

static inline int sz_cmp_ids(const SimdZSet *z, uint32_t ia, uint32_t ib) {
    if (ia == ib) return 0;
    const SZItem *ea = &z->items[ia];
    const SZItem *eb = &z->items[ib];
    if (ea->score < eb->score) return -1;
    if (ea->score > eb->score) return 1;
    uint32_t n = ea->len < eb->len ? ea->len : eb->len;
    int c = n ? memcmp(z->arena + ea->off, z->arena + eb->off, n) : 0;
    if (c) return c;
    return (ea->len > eb->len) - (ea->len < eb->len);
}

static const SimdZSet *g_sort_z;
static int sz_qsort_cmp_keys(const void *a, const void *b) {
    return sz_cmp_ids(g_sort_z, (uint32_t)(*(const uint64_t *)a), (uint32_t)(*(const uint64_t *)b));
}

static void sz_sort_tie_run(const SimdZSet *z, uint64_t *keys, uint32_t len) {
    if (len <= 1) return;
    if (len <= 32) {
        for (uint32_t a = 1; a < len; ++a) {
            uint64_t kv = keys[a];
            uint32_t idv = (uint32_t)kv;
            uint32_t b = a;
            while (b > 0 && sz_cmp_ids(z, idv, (uint32_t)keys[b - 1]) < 0) {
                keys[b] = keys[b - 1];
                b--;
            }
            keys[b] = kv;
        }
    } else {
        g_sort_z = z;
        qsort(keys, len, sizeof(uint64_t), sz_qsort_cmp_keys);
    }
}

static inline uint32_t sz_bucket_start(const SimdZSet *z, uint32_t bucket) {
    return osbt64_rank(&z->tree, (uint64_t)bucket << 32);
}

static inline uint32_t sz_bucket_end(const SimdZSet *z, uint32_t bucket) {
    return (bucket == 0xFFFFFFFFu) ? z->tree.size : osbt64_rank(&z->tree, (uint64_t)(bucket + 1u) << 32);
}

static void sz_fetch_slice(const SimdZSet *z, uint32_t lo, uint32_t cnt, uint64_t *out) {
    uint32_t ks_stack[64];
    uint32_t *ks = cnt <= 64 ? ks_stack : (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
    for (uint32_t i = 0; i < cnt; ++i) ks[i] = lo + i;
    osbt64_select_batch(&z->tree, ks, out, cnt);
    if (ks != ks_stack) free(ks);
}

/* Exact rank of a key known to be present, resolving any same-bucket ties locally. */
static long sz_rank_resolve_tie(const SimdZSet *z, uint64_t key) {
    uint32_t bucket = (uint32_t)(key >> 32);
    uint32_t bs = sz_bucket_start(z, bucket);
    uint32_t be = sz_bucket_end(z, bucket);
    uint32_t bcnt = be - bs;
    if (bcnt <= 1) return (long)bs;
    uint64_t buf_stack[64];
    uint64_t *buf = bcnt <= 64 ? buf_stack : (uint64_t *)malloc((size_t)bcnt * sizeof(uint64_t));
    sz_fetch_slice(z, bs, bcnt, buf);
    uint32_t id = (uint32_t)key;
    uint32_t less = 0;
    for (uint32_t i = 0; i < bcnt; ++i) {
        if (buf[i] != key && sz_cmp_ids(z, (uint32_t)buf[i], id) < 0) less++;
    }
    if (buf != buf_stack) free(buf);
    return (long)(bs + less);
}

/* 0-based rank in total order, or -1 if missing. Single tree walk when bucket is unique. */
long sz_rank(const SimdZSet *z, const char *m, uint32_t n) {
    uint32_t s = sz_find_slot(z, m, n, NULL);
    if (s == UINT32_MAX) return -1;
    uint32_t id = z->htab[s] - 1u;
    uint64_t key = sz_pack(z->items[id].score, id);
    uint8_t maybe_tie = 0;
    uint32_t rk = osbt64_rank_ex(&z->tree, key, &maybe_tie);
    if (!maybe_tie) return (long)rk;
    return sz_rank_resolve_tie(z, key);
}

/* Resolve exact key at global rank idx when its bucket may contain ties. */
static uint64_t sz_select_resolve_tie(const SimdZSet *z, uint32_t idx, uint64_t raw_key) {
    uint32_t bucket = (uint32_t)(raw_key >> 32);
    uint32_t bs = sz_bucket_start(z, bucket);
    uint32_t be = sz_bucket_end(z, bucket);
    uint32_t bcnt = be - bs;
    if (bcnt <= 1) return raw_key;
    uint64_t buf_stack[64];
    uint64_t *buf = bcnt <= 64 ? buf_stack : (uint64_t *)malloc((size_t)bcnt * sizeof(uint64_t));
    sz_fetch_slice(z, bs, bcnt, buf);
    sz_sort_tie_run(z, buf, bcnt);
    uint64_t ans = buf[idx - bs];
    if (buf != buf_stack) free(buf);
    return ans;
}

const char *sz_member_by_id(const SimdZSet *z, uint32_t id, uint32_t *len, double *score) {
    const SZItem *it = &z->items[id];
    if (len) *len = it->len;
    if (score) *score = it->score;
    return z->arena + it->off;
}

/* O(log N + k) ZRANGE with Redis index semantics (negative = from end).
 * Caller frees *ids_out. Returns count; *offset_out is always 0. */
uint32_t sz_range(SimdZSet *z, long start, long stop, uint32_t **ids_out, uint32_t *offset_out) {
    uint32_t n = z->tree.size;
    long ln = (long)n;
    if (start < 0) start += ln;
    if (stop < 0) stop += ln;
    if (start < 0) start = 0;
    if (stop >= ln) stop = ln - 1;
    if (n == 0 || start > stop || start >= ln) {
        *ids_out = NULL;
        *offset_out = 0;
        return 0;
    }
    uint32_t lo = (uint32_t)start;
    uint32_t hi = (uint32_t)stop;
    uint32_t cnt = hi - lo + 1u;

    uint64_t keys_stack[64];
    uint64_t *keys = cnt <= 64 ? keys_stack : (uint64_t *)malloc((size_t)cnt * sizeof(uint64_t));
    sz_fetch_slice(z, lo, cnt, keys);

    uint32_t b_first = (uint32_t)(keys[0] >> 32);
    uint32_t b_last = (uint32_t)(keys[cnt - 1u] >> 32);
    uint32_t ext_lo = lo;
    uint32_t ext_hi = hi + 1u;
    if (lo > 0 && (uint32_t)(osbt64_select(&z->tree, lo - 1u) >> 32) == b_first)
        ext_lo = sz_bucket_start(z, b_first);
    if (hi + 1u < n && (uint32_t)(osbt64_select(&z->tree, hi + 1u) >> 32) == b_last)
        ext_hi = sz_bucket_end(z, b_last);

    uint64_t *work = keys;
    uint32_t work_cnt = cnt;
    int work_heap = (keys != keys_stack);
    if (ext_lo < lo || ext_hi > hi + 1u) {
        work_cnt = ext_hi - ext_lo;
        work = (uint64_t *)malloc((size_t)work_cnt * sizeof(uint64_t));
        sz_fetch_slice(z, ext_lo, work_cnt, work);
        if (keys != keys_stack) free(keys);
        work_heap = 1;
    }

    /* Sort only contiguous tie runs sharing the same 32-bit bucket. */
    uint32_t i = 0;
    while (i < work_cnt) {
        uint32_t bkt = (uint32_t)(work[i] >> 32);
        uint32_t j = i + 1u;
        while (j < work_cnt && (uint32_t)(work[j] >> 32) == bkt) j++;
        if (j - i > 1u) sz_sort_tie_run(z, work + i, j - i);
        i = j;
    }

    uint32_t *ids = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
    uint32_t shift = lo - ext_lo;
    for (uint32_t t = 0; t < cnt; ++t) ids[t] = (uint32_t)work[shift + t];
    if (work_heap) free(work);
    *ids_out = ids;
    *offset_out = 0;
    return cnt;
}

/* O(log N) ZCOUNT: inclusive [min, max]; excl for '(' prefix; inf = -1 (-inf) / +1 (+inf). */
uint32_t sz_count(SimdZSet *z, double min, int min_excl, int min_inf, double max, int max_excl, int max_inf) {
    if (z->tree.size == 0) return 0;
    if (min_inf < 0) min = -INFINITY;
    else if (min_inf > 0) min = INFINITY;
    if (max_inf < 0) max = -INFINITY;
    else if (max_inf > 0) max = INFINITY;
    if (min > max || (min == max && (min_excl || max_excl))) return 0;

    uint32_t b_lo = sz_sortable(min);
    uint32_t b_hi = sz_sortable(max);
    if (b_lo == b_hi) {
        uint32_t lo = sz_bucket_start(z, b_lo);
        uint32_t hi = sz_bucket_end(z, b_lo);
        uint32_t cnt = hi - lo;
        if (cnt == 0) return 0;
        uint64_t buf_stack[64];
        uint64_t *buf = cnt <= 64 ? buf_stack : (uint64_t *)malloc((size_t)cnt * sizeof(uint64_t));
        sz_fetch_slice(z, lo, cnt, buf);
        uint32_t c = 0;
        for (uint32_t i = 0; i < cnt; ++i) {
            double sc = z->items[(uint32_t)buf[i]].score;
            int ge = min_excl ? (sc > min) : (sc >= min);
            int le = max_excl ? (sc < max) : (sc <= max);
            if (ge && le) c++;
        }
        if (buf != buf_stack) free(buf);
        return c;
    }

    uint32_t lo_s = sz_bucket_start(z, b_lo);
    uint32_t lo_e = sz_bucket_end(z, b_lo);
    uint32_t hi_s = sz_bucket_start(z, b_hi);
    uint32_t hi_e = sz_bucket_end(z, b_hi);

    uint32_t c = (hi_s > lo_e) ? (hi_s - lo_e) : 0u;

    if (lo_e > lo_s) {
        uint32_t cnt = lo_e - lo_s;
        uint64_t buf_stack[64];
        uint64_t *buf = cnt <= 64 ? buf_stack : (uint64_t *)malloc((size_t)cnt * sizeof(uint64_t));
        sz_fetch_slice(z, lo_s, cnt, buf);
        for (uint32_t i = 0; i < cnt; ++i) {
            double sc = z->items[(uint32_t)buf[i]].score;
            if (min_excl ? (sc > min) : (sc >= min)) c++;
        }
        if (buf != buf_stack) free(buf);
    }
    if (hi_e > hi_s) {
        uint32_t cnt = hi_e - hi_s;
        uint64_t buf_stack[64];
        uint64_t *buf = cnt <= 64 ? buf_stack : (uint64_t *)malloc((size_t)cnt * sizeof(uint64_t));
        sz_fetch_slice(z, hi_s, cnt, buf);
        for (uint32_t i = 0; i < cnt; ++i) {
            double sc = z->items[(uint32_t)buf[i]].score;
            if (max_excl ? (sc < max) : (sc <= max)) c++;
        }
        if (buf != buf_stack) free(buf);
    }
    return c;
}

/* Batched AVX-512 rank lookup: ranks_out[i] = 0-based rank or -1 if missing. */
void sz_mrank(const SimdZSet *z, const char *const *members, const uint32_t *lens, uint32_t count, long *ranks_out) {
    uint32_t idx_stack[64];
    uint64_t key_stack[64];
    uint32_t rk_stack[64];
    uint8_t tie_stack[64];

    uint32_t *pidx = count <= 64 ? idx_stack : (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    uint64_t *qkeys = count <= 64 ? key_stack : (uint64_t *)malloc((size_t)count * sizeof(uint64_t));
    uint32_t *qrks = count <= 64 ? rk_stack : (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    uint8_t *qtie = count <= 64 ? tie_stack : (uint8_t *)malloc((size_t)count);

    uint32_t np = 0;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t s = sz_find_slot(z, members[i], lens[i], NULL);
        if (s == UINT32_MAX) {
            ranks_out[i] = -1;
        } else {
            uint32_t id = z->htab[s] - 1u;
            pidx[np] = i;
            qkeys[np] = sz_pack(z->items[id].score, id);
            np++;
        }
    }
    if (np) {
        osbt64_rank_batch_ex(&z->tree, qkeys, qrks, qtie, np);
        for (uint32_t p = 0; p < np; ++p) {
            ranks_out[pidx[p]] = qtie[p] ? sz_rank_resolve_tie(z, qkeys[p]) : (long)qrks[p];
        }
    }
    if (pidx != idx_stack) { free(pidx); free(qkeys); free(qrks); free(qtie); }
}

/* Batched AVX-512 select lookup: ids_out[i] = member id or UINT32_MAX if out of range. */
void sz_mselect(const SimdZSet *z, const long *ranks, uint32_t count, uint32_t *ids_out) {
    uint32_t sz = z->tree.size;
    uint32_t idx_stack[64];
    uint32_t ks_stack[64];
    uint64_t out_stack[64];
    uint8_t tie_stack[64];

    uint32_t *vidx = count <= 64 ? idx_stack : (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    uint32_t *qks = count <= 64 ? ks_stack : (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    uint64_t *qout = count <= 64 ? out_stack : (uint64_t *)malloc((size_t)count * sizeof(uint64_t));
    uint8_t *qtie = count <= 64 ? tie_stack : (uint8_t *)malloc((size_t)count);

    uint32_t nv = 0;
    for (uint32_t i = 0; i < count; ++i) {
        long r = ranks[i];
        if (r < 0) r += (long)sz;
        if (r < 0 || r >= (long)sz) {
            ids_out[i] = UINT32_MAX;
        } else {
            vidx[nv] = i;
            qks[nv] = (uint32_t)r;
            nv++;
        }
    }
    if (nv) {
        osbt64_select_batch_ex(&z->tree, qks, qout, qtie, nv);
        for (uint32_t p = 0; p < nv; ++p) {
            uint64_t key = qtie[p] ? sz_select_resolve_tie(z, qks[p], qout[p]) : qout[p];
            ids_out[vidx[p]] = (uint32_t)key;
        }
    }
    if (vidx != idx_stack) { free(vidx); free(qks); free(qout); free(qtie); }
}

/* ============================ module glue ============================ */
#ifdef SIMD_ZSET_BUILD_MODULE
#include "redismodule_min.h"

static RedisModuleType *SimdZSetType = NULL;

static void *sz_rdb_load(RedisModuleIO *rdb, int encver) { (void)rdb; (void)encver; return NULL; }
static void sz_rdb_save(RedisModuleIO *rdb, void *value) { (void)rdb; (void)value; }
static void sz_type_free(void *value) { if (value) { sz_free((SimdZSet *)value); RedisModule_Free(value); } }
static size_t sz_type_mem_usage(const void *value) { return value ? sz_memory_bytes((const SimdZSet *)value) : 0; }

/* Open key; create if create && missing. Returns -1 and replies on WRONGTYPE. */
static int open_zset(RedisModuleCtx *ctx, RedisModuleString *name, int write, int create, SimdZSet **z, RedisModuleKey **kp) {
    RedisModuleKey *key = RedisModule_OpenKey(ctx, name, write ? REDISMODULE_WRITE : REDISMODULE_READ);
    int kt = RedisModule_KeyType(key);
    *kp = key; *z = NULL;
    if (kt == REDISMODULE_KEYTYPE_EMPTY) {
        if (!create) return 0;
        SimdZSet *nz = (SimdZSet *)RedisModule_Alloc(sizeof(SimdZSet));
        sz_init(nz);
        RedisModule_ModuleTypeSetValue(key, SimdZSetType, nz);
        *z = nz;
        return 1;
    }
    if (kt != REDISMODULE_KEYTYPE_MODULE) {
        RedisModule_ReplyWithError(ctx, "WRONGTYPE Operation against a key holding the wrong kind of value");
        return -1;
    }
    *z = (SimdZSet *)RedisModule_ModuleTypeGetValue(key);
    return 1;
}

static int parse_double(RedisModuleString *s, double *out) {
    size_t n; const char *p = RedisModule_StringPtrLen(s, &n);
    if (n == 0 || n > 63) return 0;
    char buf[64]; memcpy(buf, p, n); buf[n] = 0;
    if (!strcasecmp(buf, "+inf") || !strcasecmp(buf, "inf")) { *out = INFINITY; return 1; }
    if (!strcasecmp(buf, "-inf")) { *out = -INFINITY; return 1; }
    char *end; double d = strtod(buf, &end);
    if (end == buf || *end != 0 || isnan(d)) return 0;
    *out = d; return 1;
}

static int parse_long(RedisModuleString *s, long *out) {
    size_t n; const char *p = RedisModule_StringPtrLen(s, &n);
    if (n == 0 || n > 31) return 0;
    char buf[32]; memcpy(buf, p, n); buf[n] = 0;
    char *end; long v = strtol(buf, &end, 10);
    if (end == buf || *end != 0) return 0;
    *out = v; return 1;
}

int SimdZAdd_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) {
    if (argc < 4 || (argc % 2) != 0) { RedisModule_WrongArity(ctx); return REDISMODULE_OK; }
    for (int i = 2; i < argc; i += 2) {
        double d;
        if (!parse_double(argv[i], &d)) {
            RedisModule_ReplyWithError(ctx, "ERR value is not a valid float");
            return REDISMODULE_OK;
        }
    }
    SimdZSet *z; RedisModuleKey *kp;
    if (open_zset(ctx, argv[1], 1, 1, &z, &kp) < 0) { RedisModule_CloseKey(kp); return REDISMODULE_OK; }
    long long added = 0;
    for (int i = 2; i < argc; i += 2) {
        double d = 0.0; parse_double(argv[i], &d);
        size_t n; const char *m = RedisModule_StringPtrLen(argv[i + 1], &n);
        added += sz_add(z, d, m, (uint32_t)n);
    }
    RedisModule_CloseKey(kp);
    RedisModule_ReplyWithLongLong(ctx, added);
    return REDISMODULE_OK;
}

int SimdZRem_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) {
    if (argc < 3) { RedisModule_WrongArity(ctx); return REDISMODULE_OK; }
    SimdZSet *z; RedisModuleKey *kp;
    int r = open_zset(ctx, argv[1], 1, 0, &z, &kp);
    if (r < 0) { RedisModule_CloseKey(kp); return REDISMODULE_OK; }
    long long removed = 0;
    if (r > 0) {
        for (int i = 2; i < argc; ++i) {
            size_t n; const char *m = RedisModule_StringPtrLen(argv[i], &n);
            removed += sz_rem(z, m, (uint32_t)n);
        }
        if (sz_card(z) == 0) RedisModule_DeleteKey(kp);
    }
    RedisModule_CloseKey(kp);
    RedisModule_ReplyWithLongLong(ctx, removed);
    return REDISMODULE_OK;
}

int SimdZScore_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) {
    if (argc != 3) { RedisModule_WrongArity(ctx); return REDISMODULE_OK; }
    SimdZSet *z; RedisModuleKey *kp;
    int r = open_zset(ctx, argv[1], 0, 0, &z, &kp);
    if (r < 0) { RedisModule_CloseKey(kp); return REDISMODULE_OK; }
    double sc = 0; int found = 0;
    if (r > 0) { size_t n; const char *m = RedisModule_StringPtrLen(argv[2], &n); found = sz_score(z, m, (uint32_t)n, &sc); }
    RedisModule_CloseKey(kp);
    if (found) RedisModule_ReplyWithDouble(ctx, sc); else RedisModule_ReplyWithNull(ctx);
    return REDISMODULE_OK;
}

static int zrank_generic(RedisModuleCtx *ctx, RedisModuleString **argv, int argc, int rev) {
    if (argc != 3) { RedisModule_WrongArity(ctx); return REDISMODULE_OK; }
    SimdZSet *z; RedisModuleKey *kp;
    int r = open_zset(ctx, argv[1], 0, 0, &z, &kp);
    if (r < 0) { RedisModule_CloseKey(kp); return REDISMODULE_OK; }
    long rk = -1;
    long long card = 0;
    if (r > 0) {
        size_t n; const char *m = RedisModule_StringPtrLen(argv[2], &n);
        rk = sz_rank(z, m, (uint32_t)n);
        card = (long long)sz_card(z);
    }
    RedisModule_CloseKey(kp);
    if (rk < 0) RedisModule_ReplyWithNull(ctx);
    else RedisModule_ReplyWithLongLong(ctx, rev ? card - 1 - rk : rk);
    return REDISMODULE_OK;
}

int SimdZRank_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) { return zrank_generic(ctx, argv, argc, 0); }
int SimdZRevRank_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) { return zrank_generic(ctx, argv, argc, 1); }

int SimdZCard_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) {
    if (argc != 2) { RedisModule_WrongArity(ctx); return REDISMODULE_OK; }
    SimdZSet *z; RedisModuleKey *kp;
    int r = open_zset(ctx, argv[1], 0, 0, &z, &kp);
    if (r < 0) { RedisModule_CloseKey(kp); return REDISMODULE_OK; }
    long long c = r > 0 ? (long long)sz_card(z) : 0;
    RedisModule_CloseKey(kp);
    RedisModule_ReplyWithLongLong(ctx, c);
    return REDISMODULE_OK;
}

int SimdZRange_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) {
    if (argc != 4 && argc != 5) { RedisModule_WrongArity(ctx); return REDISMODULE_OK; }
    int withscores = 0;
    if (argc == 5) {
        size_t n; const char *p = RedisModule_StringPtrLen(argv[4], &n);
        if (n == 10 && !strncasecmp(p, "WITHSCORES", 10)) withscores = 1;
        else { RedisModule_ReplyWithError(ctx, "ERR syntax error"); return REDISMODULE_OK; }
    }
    long start, stop;
    if (!parse_long(argv[2], &start) || !parse_long(argv[3], &stop)) {
        RedisModule_ReplyWithError(ctx, "ERR value is not an integer or out of range");
        return REDISMODULE_OK;
    }
    SimdZSet *z; RedisModuleKey *kp;
    int r = open_zset(ctx, argv[1], 0, 0, &z, &kp);
    if (r < 0) { RedisModule_CloseKey(kp); return REDISMODULE_OK; }
    if (r == 0) { RedisModule_CloseKey(kp); RedisModule_ReplyWithArray(ctx, 0); return REDISMODULE_OK; }
    uint32_t *ids, off;
    uint32_t cnt = sz_range(z, start, stop, &ids, &off);
    RedisModule_ReplyWithArray(ctx, withscores ? (long)cnt * 2 : (long)cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t len; double sc;
        const char *m = sz_member_by_id(z, ids[off + i], &len, &sc);
        RedisModule_ReplyWithStringBuffer(ctx, m, len);
        if (withscores) RedisModule_ReplyWithDouble(ctx, sc);
    }
    free(ids);
    RedisModule_CloseKey(kp);
    return REDISMODULE_OK;
}

static int parse_bound(RedisModuleString *s, double *v, int *excl, int *inf) {
    size_t n; const char *p = RedisModule_StringPtrLen(s, &n);
    *excl = 0; *inf = 0; *v = 0.0;
    if (n && p[0] == '(') { *excl = 1; p++; n--; }
    if (n == 0 || n > 63) return 0;
    char buf[64]; memcpy(buf, p, n); buf[n] = 0;
    if (!strcasecmp(buf, "+inf") || !strcasecmp(buf, "inf")) { *inf = 1; return 1; }
    if (!strcasecmp(buf, "-inf")) { *inf = -1; return 1; }
    char *end; double d = strtod(buf, &end);
    if (end == buf || *end || isnan(d)) return 0;
    *v = d; return 1;
}

int SimdZCount_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) {
    if (argc != 4) { RedisModule_WrongArity(ctx); return REDISMODULE_OK; }
    double mn = 0, mx = 0; int mn_ex, mx_ex, mn_inf, mx_inf;
    if (!parse_bound(argv[2], &mn, &mn_ex, &mn_inf) || !parse_bound(argv[3], &mx, &mx_ex, &mx_inf)) {
        RedisModule_ReplyWithError(ctx, "ERR min or max is not a float");
        return REDISMODULE_OK;
    }
    SimdZSet *z; RedisModuleKey *kp;
    int r = open_zset(ctx, argv[1], 0, 0, &z, &kp);
    if (r < 0) { RedisModule_CloseKey(kp); return REDISMODULE_OK; }
    long long c = r > 0 ? sz_count(z, mn, mn_ex, mn_inf, mx, mx_ex, mx_inf) : 0;
    RedisModule_CloseKey(kp);
    RedisModule_ReplyWithLongLong(ctx, c);
    return REDISMODULE_OK;
}

int SimdZMRank_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) {
    if (argc < 3) { RedisModule_WrongArity(ctx); return REDISMODULE_OK; }
    uint32_t cnt = (uint32_t)(argc - 2);
    SimdZSet *z; RedisModuleKey *kp;
    int r = open_zset(ctx, argv[1], 0, 0, &z, &kp);
    if (r < 0) { RedisModule_CloseKey(kp); return REDISMODULE_OK; }
    if (r == 0) {
        RedisModule_CloseKey(kp);
        RedisModule_ReplyWithArray(ctx, (long)cnt);
        for (uint32_t i = 0; i < cnt; ++i) RedisModule_ReplyWithNull(ctx);
        return REDISMODULE_OK;
    }
    const char *m_stack[64];
    uint32_t l_stack[64];
    long r_stack[64];
    const char **ms = cnt <= 64 ? m_stack : (const char **)malloc((size_t)cnt * sizeof(const char *));
    uint32_t *ls = cnt <= 64 ? l_stack : (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
    long *rks = cnt <= 64 ? r_stack : (long *)malloc((size_t)cnt * sizeof(long));
    for (uint32_t i = 0; i < cnt; ++i) {
        size_t n; ms[i] = RedisModule_StringPtrLen(argv[i + 2], &n); ls[i] = (uint32_t)n;
    }
    sz_mrank(z, ms, ls, cnt, rks);
    RedisModule_CloseKey(kp);
    RedisModule_ReplyWithArray(ctx, (long)cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        if (rks[i] < 0) RedisModule_ReplyWithNull(ctx);
        else RedisModule_ReplyWithLongLong(ctx, (long long)rks[i]);
    }
    if (ms != m_stack) { free(ms); free(ls); free(rks); }
    return REDISMODULE_OK;
}

int SimdZMSelect_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) {
    if (argc < 3) { RedisModule_WrongArity(ctx); return REDISMODULE_OK; }
    uint32_t cnt = (uint32_t)(argc - 2);
    long r_stack[64];
    long *rks = cnt <= 64 ? r_stack : (long *)malloc((size_t)cnt * sizeof(long));
    for (uint32_t i = 0; i < cnt; ++i) {
        if (!parse_long(argv[i + 2], &rks[i])) {
            if (rks != r_stack) free(rks);
            RedisModule_ReplyWithError(ctx, "ERR value is not an integer or out of range");
            return REDISMODULE_OK;
        }
    }
    SimdZSet *z; RedisModuleKey *kp;
    int r = open_zset(ctx, argv[1], 0, 0, &z, &kp);
    if (r < 0) {
        if (rks != r_stack) free(rks);
        RedisModule_CloseKey(kp);
        return REDISMODULE_OK;
    }
    if (r == 0) {
        if (rks != r_stack) free(rks);
        RedisModule_CloseKey(kp);
        RedisModule_ReplyWithArray(ctx, (long)cnt);
        for (uint32_t i = 0; i < cnt; ++i) RedisModule_ReplyWithNull(ctx);
        return REDISMODULE_OK;
    }
    uint32_t id_stack[64];
    uint32_t *ids = cnt <= 64 ? id_stack : (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
    sz_mselect(z, rks, cnt, ids);
    RedisModule_ReplyWithArray(ctx, (long)cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        if (ids[i] == UINT32_MAX) {
            RedisModule_ReplyWithNull(ctx);
        } else {
            uint32_t len;
            const char *m = sz_member_by_id(z, ids[i], &len, NULL);
            RedisModule_ReplyWithStringBuffer(ctx, m, len);
        }
    }
    if (ids != id_stack) free(ids);
    if (rks != r_stack) free(rks);
    RedisModule_CloseKey(kp);
    return REDISMODULE_OK;
}

int RedisModule_OnLoad(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) {
    (void)argv; (void)argc;
    if (RedisModule_Init(ctx, "simd_zset", 1, REDISMODULE_APIVER_1) == REDISMODULE_ERR) return REDISMODULE_ERR;
    RedisModuleTypeMethods tm;
    memset(&tm, 0, sizeof(tm));
    tm.version = REDISMODULE_TYPE_METHOD_VERSION;
    tm.rdb_load = sz_rdb_load;
    tm.rdb_save = sz_rdb_save;
    tm.mem_usage = (void *)sz_type_mem_usage;
    tm.free = sz_type_free;
    SimdZSetType = RedisModule_CreateDataType(ctx, "simd_zset", 0, &tm);
    if (!SimdZSetType) return REDISMODULE_ERR;
    if (RedisModule_CreateCommand(ctx, "SIMD.ZADD",     SimdZAdd_RedisCommand,     "write",    1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZREM",     SimdZRem_RedisCommand,     "write",    1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZSCORE",   SimdZScore_RedisCommand,   "readonly", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZRANK",    SimdZRank_RedisCommand,    "readonly", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZREVRANK", SimdZRevRank_RedisCommand, "readonly", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZCARD",    SimdZCard_RedisCommand,    "readonly", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZRANGE",   SimdZRange_RedisCommand,   "readonly", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZCOUNT",   SimdZCount_RedisCommand,   "readonly", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZMRANK",   SimdZMRank_RedisCommand,   "readonly", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZMSELECT", SimdZMSelect_RedisCommand, "readonly", 1, 1, 1) == REDISMODULE_ERR)
        return REDISMODULE_ERR;
    return REDISMODULE_OK;
}
#endif

size_t sz_sizeof(void) { return sizeof(SimdZSet); }
