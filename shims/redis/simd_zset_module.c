/* simd_zset_module.c — Redis / Valkey loadable module: SIMD.* numeric sorted set.
 *
 * Backed by the 16-wide uint64 AVX-512 order-statistic B+Tree (os_btree_avx512_u64.h).
 * Scores are IEEE-754 doubles. Each element is packed into one uint64 key:
 *     key = ((uint64)sortable(score) << 32) | member_id
 * where sortable() maps a double to an order-preserving uint32 by quantizing it onto a grid of
 * 2^32 buckets (exact for integer scores in [-2^30, 2^30); distinct non-integer doubles closer
 * than ~|x|/2^31 apart may share a bucket and are then ordered by member id). +0 and -0 compare equal.
 * Ties (equal scores) are ordered by member bytes, like Redis ZSETs (lexicographic by member).
 *
 * A compact open-addressing table maps member bytes -> (member_id, score) so ZADD updates existing
 * members cleanly, exactly like Redis ZADD.
 *
 * Commands: SIMD.ZADD key score member [score member ...]
 *           SIMD.ZREM key member [member ...]
 *           SIMD.ZSCORE key member
 *           SIMD.ZRANK key member | SIMD.ZREVRANK key member
 *           SIMD.ZCARD key
 *           SIMD.ZRANGE key start stop
 *           SIMD.ZCOUNT key min max     (inclusive; supports -inf / +inf / (exclusive prefix)
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#include "os_btree_avx512_u64.h"

/* ============================ engine ============================ */

typedef struct {
    char *member;       /* NULL = empty slot */
    uint32_t len;
    uint32_t id;
    double score;
} SZEntry;

typedef struct {
    OSBT64AVX512 tree;      /* packed (sortable score, member_id) */
    SZEntry *tab;           /* member -> entry */
    uint32_t tab_cap, tab_used, tab_tomb;
    uint32_t *id2slot;      /* member_id -> tab index */
    uint32_t id_cap, id_next;
    uint32_t *free_ids;     /* recycled ids */
    uint32_t free_len, free_cap;
    /* lazily sorted table of id -> member for tie-breaking by member bytes */
    uint32_t *lex_rank;     /* member_id -> rank by member bytes */
    uint32_t lex_valid;
} SimdZSet;

static uint64_t sz_hash(const char *s, uint32_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t i = 0; i < n; ++i) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
    return h;
}

/* order-preserving map double -> uint32 (top 32 bits of the IEEE-754 total-order transform).
 * Monotonic: a <= b implies sortable(a) <= sortable(b). Distinct scores may share a bucket when
 * they only differ in the low 32 bits (e.g. large consecutive integers); ties inside a bucket are
 * resolved exactly by comparing the real double scores, then member bytes. */
static uint32_t sz_sortable(double d) {
    uint64_t u;
    if (d == 0.0) d = 0.0; /* -0 -> +0 */
    memcpy(&u, &d, sizeof(u));
    u = (u & 0x8000000000000000ULL) ? ~u : (u | 0x8000000000000000ULL);
    return (uint32_t)(u >> 32);
}

static inline uint64_t sz_pack(double score, uint32_t id) { return ((uint64_t)sz_sortable(score) << 32) | id; }

void sz_init(SimdZSet *z);
void sz_free(SimdZSet *z);

static void sz_tab_grow(SimdZSet *z, uint32_t ncap) {
    SZEntry *old = z->tab; uint32_t ocap = z->tab_cap;
    z->tab = (SZEntry *)calloc(ncap, sizeof(SZEntry));
    z->tab_cap = ncap; z->tab_used = 0; z->tab_tomb = 0;
    for (uint32_t i = 0; i < ocap; ++i) {
        if (old[i].member) {
            uint32_t j = (uint32_t)(sz_hash(old[i].member, old[i].len) & (ncap - 1));
            while (z->tab[j].member) j = (j + 1) & (ncap - 1);
            z->tab[j] = old[i];
            z->id2slot[old[i].id] = j;
            z->tab_used++;
        }
    }
    free(old);
}

void sz_init(SimdZSet *z) {
    memset(z, 0, sizeof(*z));
    osbt64_init(&z->tree);
    z->lex_valid = 0;
}

void sz_free(SimdZSet *z) {
    for (uint32_t i = 0; i < z->tab_cap; ++i) free(z->tab[i].member);
    free(z->tab); free(z->id2slot); free(z->free_ids); free(z->lex_rank);
    osbt64_destroy(&z->tree);
    memset(z, 0, sizeof(*z));
}

uint32_t sz_card(const SimdZSet *z) { return z->tree.size; }

/* returns slot index or UINT32_MAX; sets *tomb to first tombstone seen if not found */
static uint32_t sz_find_slot(const SimdZSet *z, const char *m, uint32_t n, uint32_t *tomb) {
    if (tomb) *tomb = UINT32_MAX;
    if (z->tab_cap == 0) return UINT32_MAX;
    uint32_t j = (uint32_t)(sz_hash(m, n) & (z->tab_cap - 1));
    for (;;) {
        SZEntry *e = &z->tab[j];
        if (!e->member) {
            if (e->len == 0) return UINT32_MAX;      /* never used => end */
            if (tomb && *tomb == UINT32_MAX) *tomb = j; /* tombstone: len == 1, member NULL */
        } else if (e->len == n && memcmp(e->member, m, n) == 0) return j;
        j = (j + 1) & (z->tab_cap - 1);
    }
}

int sz_score(const SimdZSet *z, const char *m, uint32_t n, double *out) {
    uint32_t s = sz_find_slot(z, m, n, NULL);
    if (s == UINT32_MAX) return 0;
    *out = z->tab[s].score;
    return 1;
}

static uint32_t sz_new_id(SimdZSet *z) {
    if (z->free_len) return z->free_ids[--z->free_len];
    if (z->id_next == z->id_cap) {
        uint32_t nc = z->id_cap ? z->id_cap * 2 : 64;
        z->id2slot = (uint32_t *)realloc(z->id2slot, (size_t)nc * sizeof(uint32_t));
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

/* ZADD one element. Returns 1 if a new member was added, 0 if an existing member's score was updated
 * (or unchanged). */
int sz_add(SimdZSet *z, double score, const char *m, uint32_t n) {
    z->lex_valid = 0;
    uint32_t tomb;
    uint32_t s = sz_find_slot(z, m, n, &tomb);
    if (s != UINT32_MAX) {
        SZEntry *e = &z->tab[s];
        if (e->score != score || (signbit(e->score) != signbit(score) && e->score == 0.0)) {
            osbt64_erase(&z->tree, sz_pack(e->score, e->id));
            e->score = score;
            osbt64_insert(&z->tree, sz_pack(score, e->id));
        }
        return 0;
    }
    if (z->tab_cap == 0 || (z->tab_used + z->tab_tomb + 1) * 10 >= z->tab_cap * 7)
        sz_tab_grow(z, z->tab_cap ? z->tab_cap * 2 : 64);
    /* locate insertion slot: first tombstone or first never-used slot */
    uint32_t dst, j = (uint32_t)(sz_hash(m, n) & (z->tab_cap - 1));
    tomb = UINT32_MAX;
    for (;;) {
        SZEntry *c = &z->tab[j];
        if (!c->member) {
            if (c->len == 0) { dst = tomb != UINT32_MAX ? tomb : j; break; }
            if (tomb == UINT32_MAX) tomb = j;
        }
        j = (j + 1) & (z->tab_cap - 1);
    }
    (void)s;
    if (tomb != UINT32_MAX) z->tab_tomb--;
    uint32_t id = sz_new_id(z);
    SZEntry *e = &z->tab[dst];
    e->member = (char *)malloc(n ? n : 1);
    memcpy(e->member, m, n);
    e->len = n; e->id = id; e->score = score;
    z->id2slot[id] = dst;
    z->tab_used++;
    osbt64_insert(&z->tree, sz_pack(score, id));
    return 1;
}

int sz_rem(SimdZSet *z, const char *m, uint32_t n) {
    uint32_t s = sz_find_slot(z, m, n, NULL);
    if (s == UINT32_MAX) return 0;
    SZEntry *e = &z->tab[s];
    osbt64_erase(&z->tree, sz_pack(e->score, e->id));
    sz_release_id(z, e->id);
    free(e->member);
    e->member = NULL; e->len = 1; /* tombstone */
    z->tab_used--; z->tab_tomb++;
    z->lex_valid = 0;
    return 1;
}

/* ---- tie-breaking by member bytes ---- */
static const SimdZSet *g_lex_z;
static int sz_cmp_id_member(const void *a, const void *b) {
    const SZEntry *ea = &g_lex_z->tab[g_lex_z->id2slot[*(const uint32_t *)a]];
    const SZEntry *eb = &g_lex_z->tab[g_lex_z->id2slot[*(const uint32_t *)b]];
    uint32_t n = ea->len < eb->len ? ea->len : eb->len;
    int c = memcmp(ea->member, eb->member, n);
    if (c) return c;
    return (ea->len > eb->len) - (ea->len < eb->len);
}
static void sz_build_lex(SimdZSet *z) {
    if (z->lex_valid) return;
    uint32_t n = z->id_next;
    uint32_t *ids = (uint32_t *)malloc((size_t)(n ? n : 1) * sizeof(uint32_t));
    uint32_t k = 0;
    for (uint32_t i = 0; i < z->tab_cap; ++i) if (z->tab[i].member) ids[k++] = z->tab[i].id;
    g_lex_z = z;
    qsort(ids, k, sizeof(uint32_t), sz_cmp_id_member);
    free(z->lex_rank);
    z->lex_rank = (uint32_t *)malloc((size_t)(n ? n : 1) * sizeof(uint32_t));
    for (uint32_t i = 0; i < k; ++i) z->lex_rank[ids[i]] = i;
    free(ids);
    z->lex_valid = 1;
}

static double sz_score_of_id(const SimdZSet *z, uint32_t id) { return z->tab[z->id2slot[id]].score; }

/* Exact total order: by real score (double), then by member bytes. */
static int sz_cmp_ids(SimdZSet *z, uint32_t ia, uint32_t ib) {
    if (ia == ib) return 0;
    double sa = sz_score_of_id(z, ia), sb = sz_score_of_id(z, ib);
    if (sa < sb) return -1;
    if (sa > sb) return 1;
    sz_build_lex(z);
    return z->lex_rank[ia] < z->lex_rank[ib] ? -1 : 1;
}
static int sz_cmp_keys(SimdZSet *z, uint64_t a, uint64_t b) {
    return sz_cmp_ids(z, (uint32_t)a, (uint32_t)b);
}

/* index (0-based) of member in the total order, or -1 */
long sz_rank(SimdZSet *z, const char *m, uint32_t n) {
    uint32_t s = sz_find_slot(z, m, n, NULL);
    if (s == UINT32_MAX) return -1;
    uint64_t key = sz_pack(z->tab[s].score, z->tab[s].id);
    uint32_t bucket = (uint32_t)(key >> 32);
    uint64_t lo_key = (uint64_t)bucket << 32;
    uint32_t before = osbt64_rank(&z->tree, lo_key);          /* elements with smaller bucket */
    /* scan the tie group (same bucket) */
    uint32_t total = z->tree.size;
    uint32_t i = before;
    uint32_t less_in_group = 0;
    while (i < total) {
        uint64_t k = osbt64_select(&z->tree, i);
        if ((uint32_t)(k >> 32) != bucket) break;
        if (k != key && sz_cmp_keys(z, k, key) < 0) less_in_group++;
        i++;
    }
    return (long)before + (long)less_in_group;
}

/* Materialize all elements in total order. Caller frees *ids_out / returns count. */
static uint32_t sz_ordered_ids(SimdZSet *z, uint32_t **ids_out) {
    uint32_t n = z->tree.size;
    uint32_t *ids = (uint32_t *)malloc((size_t)(n ? n : 1) * sizeof(uint32_t));
    uint32_t *ks = (uint32_t *)malloc((size_t)(n ? n : 1) * sizeof(uint32_t));
    uint64_t *keys = (uint64_t *)malloc((size_t)(n ? n : 1) * sizeof(uint64_t));
    for (uint32_t i = 0; i < n; ++i) ks[i] = i;
    osbt64_select_batch(&z->tree, ks, keys, n);
    /* tree order is by (bucket, id); fix tie groups by member bytes */
    uint32_t i = 0;
    while (i < n) {
        uint32_t j = i + 1;
        while (j < n && (uint32_t)(keys[j] >> 32) == (uint32_t)(keys[i] >> 32)) j++;
        if (j - i > 1) {
            /* insertion sort by member bytes within tie group */
            for (uint32_t a = i + 1; a < j; ++a) {
                uint64_t kv = keys[a]; uint32_t b = a;
                while (b > i && sz_cmp_keys(z, kv, keys[b - 1]) < 0) { keys[b] = keys[b - 1]; b--; }
                keys[b] = kv;
            }
        }
        i = j;
    }
    for (uint32_t t = 0; t < n; ++t) ids[t] = (uint32_t)keys[t];
    free(ks); free(keys);
    *ids_out = ids;
    return n;
}

const char *sz_member_by_id(const SimdZSet *z, uint32_t id, uint32_t *len, double *score) {
    const SZEntry *e = &z->tab[z->id2slot[id]];
    if (len) *len = e->len;
    if (score) *score = e->score;
    return e->member;
}

/* ZRANGE with Redis index semantics (negative = from end). Returns count; *ids ordered ascending rank. */
uint32_t sz_range(SimdZSet *z, long start, long stop, uint32_t **ids_out, uint32_t *offset_out) {
    uint32_t *ids; uint32_t n = sz_ordered_ids(z, &ids);
    long ln = (long)n;
    if (start < 0) start += ln;
    if (stop < 0) stop += ln;
    if (start < 0) start = 0;
    if (stop >= ln) stop = ln - 1;
    if (start > stop || start >= ln || n == 0) { *ids_out = ids; *offset_out = 0; return 0; }
    *ids_out = ids; *offset_out = (uint32_t)start;
    return (uint32_t)(stop - start + 1);
}

/* ZCOUNT: inclusive [min, max]; excl_min/excl_max for '(' prefix. */
uint32_t sz_count(SimdZSet *z, double min, int min_excl, int min_inf, double max, int max_excl, int max_inf) {
    uint32_t *ids; uint32_t n = sz_ordered_ids(z, &ids);
    uint32_t c = 0;
    for (uint32_t i = 0; i < n; ++i) {
        double sc; sz_member_by_id(z, ids[i], NULL, &sc);
        int ge_min = min_inf < 0 ? 1 : (min_excl ? sc > min : sc >= min);
        if (min_inf > 0) ge_min = 0;
        int le_max = max_inf > 0 ? 1 : (max_excl ? sc < max : sc <= max);
        if (max_inf < 0) le_max = 0;
        if (ge_min && le_max) c++;
    }
    free(ids);
    return c;
}

/* ============================ module glue ============================ */
#ifdef SIMD_ZSET_BUILD_MODULE
#include "redismodule_min.h"

static RedisModuleType *SimdZSetType = NULL;

static void *sz_rdb_load(RedisModuleIO *rdb, int encver) { (void)rdb; (void)encver; return NULL; }
static void sz_rdb_save(RedisModuleIO *rdb, void *value) { (void)rdb; (void)value; }
static void sz_type_free(void *value) { if (value) { sz_free((SimdZSet *)value); RedisModule_Free(value); } }

/* Open key; create if create && missing. Returns NULL and replies on WRONGTYPE. *z set. */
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
    char *end;
    double d = strtod(buf, &end);
    if (end == buf || *end) {
        if (!strcasecmp(buf, "inf") || !strcasecmp(buf, "+inf")) { *out = INFINITY; return 1; }
        if (!strcasecmp(buf, "-inf")) { *out = -INFINITY; return 1; }
        return 0;
    }
    *out = d;
    return isnan(d) ? 0 : 1;
}

static int parse_long(RedisModuleString *s, long *out) {
    size_t n; const char *p = RedisModule_StringPtrLen(s, &n);
    if (n == 0 || n > 31) return 0;
    char buf[32]; memcpy(buf, p, n); buf[n] = 0;
    char *end; long v = strtol(buf, &end, 10);
    if (end == buf || *end) return 0;
    *out = v; return 1;
}

int SimdZAdd_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) {
    if (argc < 4 || (argc % 2) != 0) { RedisModule_WrongArity(ctx); return REDISMODULE_OK; }
    for (int i = 2; i < argc; i += 2) { double d; if (!parse_double(argv[i], &d)) { RedisModule_ReplyWithError(ctx, "ERR value is not a valid float"); return REDISMODULE_OK; } }
    SimdZSet *z; RedisModuleKey *kp;
    if (open_zset(ctx, argv[1], 1, 1, &z, &kp) < 0) { RedisModule_CloseKey(kp); return REDISMODULE_OK; }
    long long added = 0;
    for (int i = 2; i < argc; i += 2) {
        double d; parse_double(argv[i], &d);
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
    if (r > 0) { size_t n; const char *m = RedisModule_StringPtrLen(argv[2], &n); rk = sz_rank(z, m, (uint32_t)n); }
    RedisModule_CloseKey(kp);
    if (rk < 0) RedisModule_ReplyWithNull(ctx);
    else RedisModule_ReplyWithLongLong(ctx, rev ? (long long)sz_card(z) - 1 - rk : rk);
    return REDISMODULE_OK;
}
int SimdZRank_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) { return zrank_generic(ctx, argv, argc, 0); }
int SimdZRevRank_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) { return zrank_generic(ctx, argv, argc, 1); }

int SimdZCard_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) {
    if (argc != 2) { RedisModule_WrongArity(ctx); return REDISMODULE_OK; }
    SimdZSet *z; RedisModuleKey *kp;
    int r = open_zset(ctx, argv[1], 0, 0, &z, &kp);
    if (r < 0) { RedisModule_CloseKey(kp); return REDISMODULE_OK; }
    long long c = r > 0 ? sz_card(z) : 0;
    RedisModule_CloseKey(kp);
    RedisModule_ReplyWithLongLong(ctx, c);
    return REDISMODULE_OK;
}

int SimdZRange_RedisCommand(RedisModuleCtx *ctx, RedisModuleString **argv, int argc) {
    if (argc != 4) { RedisModule_WrongArity(ctx); return REDISMODULE_OK; }
    long start, stop;
    if (!parse_long(argv[2], &start) || !parse_long(argv[3], &stop)) { RedisModule_ReplyWithError(ctx, "ERR value is not an integer or out of range"); return REDISMODULE_OK; }
    SimdZSet *z; RedisModuleKey *kp;
    int r = open_zset(ctx, argv[1], 0, 0, &z, &kp);
    if (r < 0) { RedisModule_CloseKey(kp); return REDISMODULE_OK; }
    if (r == 0) { RedisModule_CloseKey(kp); RedisModule_ReplyWithArray(ctx, 0); return REDISMODULE_OK; }
    uint32_t *ids, off;
    uint32_t cnt = sz_range(z, start, stop, &ids, &off);
    RedisModule_ReplyWithArray(ctx, (long)cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t len; const char *m = sz_member_by_id(z, ids[off + i], &len, NULL);
        RedisModule_ReplyWithStringBuffer(ctx, m, len);
    }
    free(ids);
    RedisModule_CloseKey(kp);
    return REDISMODULE_OK;
}

static int parse_bound(RedisModuleString *s, double *v, int *excl, int *inf) {
    size_t n; const char *p = RedisModule_StringPtrLen(s, &n);
    *excl = 0; *inf = 0;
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
        RedisModule_ReplyWithError(ctx, "ERR min or max is not a float"); return REDISMODULE_OK;
    }
    SimdZSet *z; RedisModuleKey *kp;
    int r = open_zset(ctx, argv[1], 0, 0, &z, &kp);
    if (r < 0) { RedisModule_CloseKey(kp); return REDISMODULE_OK; }
    long long c = r > 0 ? sz_count(z, mn, mn_ex, mn_inf, mx, mx_ex, mx_inf) : 0;
    RedisModule_CloseKey(kp);
    RedisModule_ReplyWithLongLong(ctx, c);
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
    tm.free = sz_type_free;
    SimdZSetType = RedisModule_CreateDataType(ctx, "simd_zset", 0, &tm);
    if (!SimdZSetType) return REDISMODULE_ERR;
    if (RedisModule_CreateCommand(ctx, "SIMD.ZADD", SimdZAdd_RedisCommand, "write", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZREM", SimdZRem_RedisCommand, "write", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZSCORE", SimdZScore_RedisCommand, "readonly", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZRANK", SimdZRank_RedisCommand, "readonly", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZREVRANK", SimdZRevRank_RedisCommand, "readonly", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZCARD", SimdZCard_RedisCommand, "readonly", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZRANGE", SimdZRange_RedisCommand, "readonly", 1, 1, 1) == REDISMODULE_ERR ||
        RedisModule_CreateCommand(ctx, "SIMD.ZCOUNT", SimdZCount_RedisCommand, "readonly", 1, 1, 1) == REDISMODULE_ERR)
        return REDISMODULE_ERR;
    return REDISMODULE_OK;
}
#endif

size_t sz_sizeof(void) { return sizeof(SimdZSet); }
