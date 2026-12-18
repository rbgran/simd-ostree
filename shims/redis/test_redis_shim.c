/* test_redis_shim.c — exercises the simd_zset engine and every SIMD.Z* command handler through a
 * mock Redis module API, comparing against an exact reference sorted set (score, member). */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "redismodule_min.h"

/* engine API (compiled in from simd_zset_module.c without module glue) */
typedef struct SimdZSet SimdZSet;
size_t sz_sizeof(void);
void sz_init(SimdZSet *z); void sz_free(SimdZSet *z);
uint32_t sz_card(const SimdZSet *z);
int sz_add(SimdZSet *z, double score, const char *m, uint32_t n);
int sz_rem(SimdZSet *z, const char *m, uint32_t n);
int sz_score(const SimdZSet *z, const char *m, uint32_t n, double *out);
long sz_rank(SimdZSet *z, const char *m, uint32_t n);
uint32_t sz_range(SimdZSet *z, long start, long stop, uint32_t **ids_out, uint32_t *offset_out);
uint32_t sz_count(SimdZSet *z, double min, int min_excl, int min_inf, double max, int max_excl, int max_inf);
const char *sz_member_by_id(const SimdZSet *z, uint32_t id, uint32_t *len, double *score);

static long g_checks = 0, g_ops = 0;
#define CHECK(c) do { g_checks++; if (!(c)) { fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

/* ---------------- reference ---------------- */
typedef struct { char *m; uint32_t len; double s; } RefE;
typedef struct { RefE *e; uint32_t n, cap; } Ref;
static int ref_cmp(const void *a, const void *b) {
    const RefE *x = a, *y = b;
    if (x->s < y->s) return -1;
    if (x->s > y->s) return 1;
    uint32_t n = x->len < y->len ? x->len : y->len;
    int c = memcmp(x->m, y->m, n);
    if (c) return c;
    return (x->len > y->len) - (x->len < y->len);
}
static void ref_sort(Ref *r) { qsort(r->e, r->n, sizeof(RefE), ref_cmp); }
static int ref_find(const Ref *r, const char *m, uint32_t n) {
    for (uint32_t i = 0; i < r->n; ++i) if (r->e[i].len == n && memcmp(r->e[i].m, m, n) == 0) return (int)i;
    return -1;
}
static int ref_add(Ref *r, double s, const char *m, uint32_t n) {
    if (s == 0.0) s = 0.0;
    int i = ref_find(r, m, n);
    int added = 0;
    if (i >= 0) r->e[i].s = s;
    else {
        if (r->n == r->cap) { r->cap = r->cap ? r->cap * 2 : 64; r->e = realloc(r->e, r->cap * sizeof(RefE)); }
        r->e[r->n].m = malloc(n ? n : 1); memcpy(r->e[r->n].m, m, n); r->e[r->n].len = n; r->e[r->n].s = s; r->n++;
        added = 1;
    }
    ref_sort(r);
    return added;
}
static int ref_rem(Ref *r, const char *m, uint32_t n) {
    int i = ref_find(r, m, n);
    if (i < 0) return 0;
    free(r->e[i].m);
    memmove(&r->e[i], &r->e[i + 1], (r->n - i - 1) * sizeof(RefE));
    r->n--;
    return 1;
}
static double ref_incrby(Ref *r, double inc, const char *m, uint32_t n) {
    int i = ref_find(r, m, n);
    double ns = (i >= 0) ? (r->e[i].s + inc) : inc;
    if (ns == 0.0) ns = 0.0;
    ref_add(r, ns, m, n);
    return ns;
}
static long ref_rank(const Ref *r, const char *m, uint32_t n) {
    for (uint32_t i = 0; i < r->n; ++i) if (r->e[i].len == n && memcmp(r->e[i].m, m, n) == 0) return (long)i;
    return -1;
}

/* ---------------- rng ---------------- */
static uint64_t rs = 0x243F6A8885A308D3ULL;
static uint64_t rnd(void) { rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27; return rs * 0x2545F4914F6CDD1DULL; }

static uint32_t member_name(uint64_t r, char *buf) {
    uint32_t id = (uint32_t)(r % 3000);
    if (id % 7 == 0) return (uint32_t)sprintf(buf, "m%u", id);
    return (uint32_t)sprintf(buf, "user:%04u", id);
}
static double gen_score(uint64_t r) {
    switch (r % 10) {
        case 0: case 1: case 2: return (double)(int)((r >> 8) % 21) - 10;
        case 3: return (double)(int64_t)((r >> 8) % 1000003);
        case 4: return (double)(1LL << 40) + (double)((r >> 8) % 5);
        case 5: return ((double)((r >> 8) % 1000)) / 4.0 - 100.0;
        case 6: return -0.0;
        case 7: return 0.0;
        default: return (double)(int)((r >> 8) % 200001) - 100000 + 0.5;
    }
}

/* ================= engine test ================= */
static void test_engine(uint32_t ops) {
    SimdZSet *z = calloc(1, sz_sizeof());
    sz_init(z);
    Ref ref = {0};
    char buf[32];
    for (uint32_t i = 0; i < ops; ++i) {
        uint64_t r = rnd();
        uint32_t ml = member_name(r >> 20, buf);
        uint32_t op = r % 10;
        g_ops++;
        if (op < 4) {
            double s = gen_score(r);
            CHECK(sz_add(z, s, buf, ml) == ref_add(&ref, s, buf, ml));
        } else if (op < 6) {
            CHECK(sz_rem(z, buf, ml) == ref_rem(&ref, buf, ml));
        } else if (op == 6) {
            double a = 0;
            int fa = sz_score(z, buf, ml, &a);
            int idx = ref_find(&ref, buf, ml);
            CHECK(fa == (idx >= 0));
            if (fa) CHECK(a == ref.e[idx].s);
        } else if (op == 7) {
            long a = sz_rank(z, buf, ml);
            CHECK(a == ref_rank(&ref, buf, ml));
        } else if (op == 8) {
            long n = ref.n;
            long st = (i % 2 == 0) ? 0 : ((long)(rnd() % (2 * n + 3)) - (n + 1));
            long sp = (i % 2 == 0) ? (long)(rnd() % 20) : ((long)(rnd() % (2 * n + 3)) - (n + 1));
            uint32_t *ids, off;
            uint32_t cnt = sz_range(z, st, sp, &ids, &off);
            long a = st, b = sp;
            if (a < 0) a += n;
            if (b < 0) b += n;
            if (a < 0) a = 0;
            if (b >= n) b = n - 1;
            uint32_t exp = (n == 0 || a > b || a >= n) ? 0 : (uint32_t)(b - a + 1);
            CHECK(cnt == exp);
            for (uint32_t k = 0; k < cnt; ++k) {
                uint32_t len; const char *m = sz_member_by_id(z, ids[off + k], &len, NULL);
                CHECK(len == ref.e[a + k].len && memcmp(m, ref.e[a + k].m, len) == 0);
            }
            free(ids);
        } else {
            double mn = gen_score(rnd()), mx = gen_score(rnd());
            if (mn > mx) { double t = mn; mn = mx; mx = t; }
            int mne = rnd() & 1, mxe = rnd() & 1;
            uint32_t c = sz_count(z, mn, mne, 0, mx, mxe, 0), e = 0;
            for (uint32_t k = 0; k < ref.n; ++k) {
                double sc = ref.e[k].s;
                if ((mne ? sc > mn : sc >= mn) && (mxe ? sc < mx : sc <= mx)) e++;
            }
            CHECK(c == e);
        }
        CHECK(sz_card(z) == ref.n);
        if (i % 1000 == 0) {
            for (uint32_t k = 0; k < ref.n; ++k) CHECK(sz_rank(z, ref.e[k].m, ref.e[k].len) == (long)k);
            uint32_t *ids, off;
            uint32_t cnt = sz_range(z, 0, -1, &ids, &off);
            CHECK(cnt == ref.n);
            for (uint32_t k = 0; k < cnt; ++k) {
                uint32_t len; double sc; const char *m = sz_member_by_id(z, ids[off + k], &len, &sc);
                CHECK(len == ref.e[k].len && memcmp(m, ref.e[k].m, len) == 0 && sc == ref.e[k].s);
            }
            free(ids);
            CHECK(sz_count(z, 0, 0, -1, 0, 0, 1) == ref.n);
        }
    }
    printf("ENGINE PASS: %u randomized engine ops, card=%u\n", ops, sz_card(z));
    sz_free(z); free(z);
    for (uint32_t i = 0; i < ref.n; ++i) free(ref.e[i].m);
    free(ref.e);
}

/* ================= mock Redis module API ================= */
typedef struct MStr { char *p; size_t n; int etype; long long ll; double d; } MStr;
typedef struct { int type; long long ll; double d; char *s; size_t slen; struct MStr *arr; long alen, acap; int is_array; } Reply;
typedef struct { char name[64]; int type; void *value; } MKey;

static MKey keys[8]; static int nkeys = 0;
static Reply reply;
static int freed_values = 0;
static int replicated_count = 0;

static void reply_reset(void) {
    if (reply.arr) { for (long i = 0; i < reply.alen; ++i) free(reply.arr[i].p); free(reply.arr); }
    free(reply.s);
    memset(&reply, 0, sizeof(reply));
    reply.type = -1;
}
enum { R_NONE = -1, R_LL, R_DBL, R_ERR, R_NULL, R_ARR, R_SIMPLE };

static void *mk_alloc(size_t b) { return malloc(b); }
static void *mk_realloc(void *p, size_t b) { return realloc(p, b); }
static void mk_free(void *p) { free(p); }
static int mk_create_cmd(RedisModuleCtx *c, const char *n, RedisModuleCmdFunc f, const char *fl, int a, int b, int s) {
    (void)c;(void)n;(void)f;(void)fl;(void)a;(void)b;(void)s; return 0;
}
static RedisModuleType *mk_create_type(RedisModuleCtx *c, const char *n, int e, RedisModuleTypeMethods *tm) { (void)c;(void)n;(void)e;(void)tm; return (RedisModuleType *)0x1; }
static MKey *find_key(const char *name, size_t n) {
    for (int i = 0; i < nkeys; ++i) if (strlen(keys[i].name) == n && !memcmp(keys[i].name, name, n)) return &keys[i];
    return NULL;
}
static RedisModuleKey *mk_open(RedisModuleCtx *c, RedisModuleString *name, int mode) {
    (void)c; (void)mode;
    MStr *s = (MStr *)name;
    MKey *k = find_key(s->p, s->n);
    if (!k) { k = &keys[nkeys++]; memset(k, 0, sizeof(*k)); memcpy(k->name, s->p, s->n); k->name[s->n] = 0; k->type = REDISMODULE_KEYTYPE_EMPTY; }
    return (RedisModuleKey *)k;
}
static void mk_close(RedisModuleKey *k) { (void)k; }
static int mk_keytype(RedisModuleKey *k) { return ((MKey *)k)->type; }
static void *mk_getval(RedisModuleKey *k) { return ((MKey *)k)->value; }
static int mk_setval(RedisModuleKey *k, RedisModuleType *mt, void *v) { (void)mt; ((MKey *)k)->type = REDISMODULE_KEYTYPE_MODULE; ((MKey *)k)->value = v; return 0; }
static void mk_delkey(RedisModuleKey *k) { MKey *m = (MKey *)k; m->type = REDISMODULE_KEYTYPE_EMPTY; m->value = NULL; freed_values++; }
static const char *mk_ptrlen(const RedisModuleString *s, size_t *len) { const MStr *m = (const MStr *)s; if (len) *len = m->n; return m->p; }
static MStr *arr_push(void) {
    if (reply.alen == reply.acap) { reply.acap = reply.acap ? reply.acap * 2 : 4; reply.arr = realloc(reply.arr, (size_t)reply.acap * sizeof(MStr)); }
    MStr *e = &reply.arr[reply.alen++]; memset(e, 0, sizeof(*e)); return e;
}
static int mk_ll(RedisModuleCtx *c, long long v) {
    (void)c;
    if (reply.is_array) { MStr *e = arr_push(); e->etype = R_LL; e->ll = v; return 0; }
    reply.type = R_LL; reply.ll = v; return 0;
}
static int mk_dbl(RedisModuleCtx *c, double v) {
    (void)c;
    if (reply.is_array) { MStr *e = arr_push(); e->etype = R_DBL; e->d = v; return 0; }
    reply.type = R_DBL; reply.d = v; return 0;
}
static int mk_err(RedisModuleCtx *c, const char *e) { (void)c; reply.type = R_ERR; reply.s = strdup(e); return 0; }
static int mk_simple(RedisModuleCtx *c, const char *e) { (void)c; reply.type = R_SIMPLE; reply.s = strdup(e); return 0; }
static int mk_null(RedisModuleCtx *c) {
    (void)c;
    if (reply.is_array) { MStr *e = arr_push(); e->etype = R_NULL; return 0; }
    reply.type = R_NULL; return 0;
}
/* Flattens nested ReplyWithArray calls into reply.arr (sufficient for ZSCAN's [cursor, [m, s, ...]]) */
static int mk_arr(RedisModuleCtx *c, long n) {
    (void)c;
    if (!reply.is_array) {
        reply.type = R_ARR; reply.is_array = 1; reply.alen = 0; reply.acap = n > 0 ? n : 1;
        reply.arr = calloc((size_t)reply.acap, sizeof(MStr));
    }
    return 0;
}
static int mk_setarrlen(RedisModuleCtx *c, long n) { (void)c; (void)n; return 0; }
static int mk_strbuf(RedisModuleCtx *c, const char *b, size_t n) {
    (void)c;
    MStr *e = arr_push(); e->etype = R_SIMPLE; e->p = malloc(n ? n : 1); memcpy(e->p, b, n); e->n = n;
    return 0;
}
static void mk_wrongarity(RedisModuleCtx *c) { (void)c; reply.type = R_ERR; reply.s = strdup("wrong arity"); }
static int mk_rep_verbatim(RedisModuleCtx *c) { (void)c; replicated_count++; return 0; }
static void mk_save_u(RedisModuleIO *io, uint64_t v) { (void)io; (void)v; }
static uint64_t mk_load_u(RedisModuleIO *io) { (void)io; return 0; }
static void mk_save_d(RedisModuleIO *io, double v) { (void)io; (void)v; }
static double mk_load_d(RedisModuleIO *io) { (void)io; return 0.0; }
static void mk_save_sb(RedisModuleIO *io, const char *s, size_t l) { (void)io; (void)s; (void)l; }
static char *mk_load_sb(RedisModuleIO *io, size_t *l) { (void)io; if (l) *l = 0; return NULL; }
static void mk_emit_aof(RedisModuleIO *io, const char *c, const char *f, ...) { (void)io; (void)c; (void)f; }

static int mock_getapi(const char *name, void **target) {
    struct { const char *n; void *f; } tab[] = {
        {"RedisModule_Alloc", (void *)mk_alloc}, {"RedisModule_Realloc", (void *)mk_realloc}, {"RedisModule_Free", (void *)mk_free},
        {"RedisModule_CreateCommand", (void *)mk_create_cmd}, {"RedisModule_CreateDataType", (void *)mk_create_type},
        {"RedisModule_OpenKey", (void *)mk_open}, {"RedisModule_CloseKey", (void *)mk_close}, {"RedisModule_KeyType", (void *)mk_keytype},
        {"RedisModule_ModuleTypeGetValue", (void *)mk_getval}, {"RedisModule_ModuleTypeSetValue", (void *)mk_setval},
        {"RedisModule_DeleteKey", (void *)mk_delkey}, {"RedisModule_StringPtrLen", (void *)mk_ptrlen},
        {"RedisModule_ReplyWithLongLong", (void *)mk_ll}, {"RedisModule_ReplyWithDouble", (void *)mk_dbl},
        {"RedisModule_ReplyWithError", (void *)mk_err}, {"RedisModule_ReplyWithSimpleString", (void *)mk_simple},
        {"RedisModule_ReplyWithNull", (void *)mk_null}, {"RedisModule_ReplyWithArray", (void *)mk_arr},
        {"RedisModule_ReplySetArrayLength", (void *)mk_setarrlen}, {"RedisModule_ReplyWithStringBuffer", (void *)mk_strbuf},
        {"RedisModule_WrongArity", (void *)mk_wrongarity},
        {"RedisModule_ReplicateVerbatim", (void *)mk_rep_verbatim},
        {"RedisModule_SaveUnsigned", (void *)mk_save_u}, {"RedisModule_LoadUnsigned", (void *)mk_load_u},
        {"RedisModule_SaveDouble", (void *)mk_save_d}, {"RedisModule_LoadDouble", (void *)mk_load_d},
        {"RedisModule_SaveStringBuffer", (void *)mk_save_sb}, {"RedisModule_LoadStringBuffer", (void *)mk_load_sb},
        {"RedisModule_EmitAOF", (void *)mk_emit_aof},
    };
    for (size_t i = 0; i < sizeof(tab) / sizeof(tab[0]); ++i) if (!strcmp(tab[i].n, name)) { *target = tab[i].f; return 0; }
    return 1;
}
int (*RedisModule_GetApi)(const char *, void **) = mock_getapi;

typedef int (*CmdFn)(RedisModuleCtx *, RedisModuleString **, int);
typedef int (*OnLoadFn)(RedisModuleCtx *, RedisModuleString **, int);
static CmdFn cmd_zadd, cmd_zrem, cmd_zincrby, cmd_zpopmin, cmd_zpopmax;
static CmdFn cmd_zscore, cmd_zrank, cmd_zrevrank, cmd_zcard, cmd_zrange, cmd_zcount, cmd_zscan, cmd_zmrank, cmd_zmselect;

static MStr *mstr(const char *s) { MStr *m = malloc(sizeof(MStr)); m->n = strlen(s); m->p = strdup(s); return m; }

static Reply *call(CmdFn f, int argc, ...) {
    RedisModuleString *argv[16];
    va_list ap; va_start(ap, argc);
    for (int i = 0; i < argc; ++i) argv[i] = (RedisModuleString *)mstr(va_arg(ap, const char *));
    va_end(ap);
    reply_reset();
    f(NULL, argv, argc);
    for (int i = 0; i < argc; ++i) { MStr *m = (MStr *)argv[i]; free(m->p); free(m); }
    return &reply;
}

static void test_commands(uint32_t ops) {
    void *h = dlopen("./simd_zset.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); exit(1); }
    OnLoadFn onload = (OnLoadFn)dlsym(h, "RedisModule_OnLoad");
    CHECK(onload != NULL);
    CHECK(onload(NULL, NULL, 0) == REDISMODULE_OK);
    cmd_zadd = (CmdFn)dlsym(h, "SimdZAdd_RedisCommand");
    cmd_zrem = (CmdFn)dlsym(h, "SimdZRem_RedisCommand");
    cmd_zincrby = (CmdFn)dlsym(h, "SimdZIncrBy_RedisCommand");
    cmd_zpopmin = (CmdFn)dlsym(h, "SimdZPopMin_RedisCommand");
    cmd_zpopmax = (CmdFn)dlsym(h, "SimdZPopMax_RedisCommand");
    cmd_zscore = (CmdFn)dlsym(h, "SimdZScore_RedisCommand");
    cmd_zrank = (CmdFn)dlsym(h, "SimdZRank_RedisCommand");
    cmd_zrevrank = (CmdFn)dlsym(h, "SimdZRevRank_RedisCommand");
    cmd_zcard = (CmdFn)dlsym(h, "SimdZCard_RedisCommand");
    cmd_zrange = (CmdFn)dlsym(h, "SimdZRange_RedisCommand");
    cmd_zcount = (CmdFn)dlsym(h, "SimdZCount_RedisCommand");
    cmd_zscan = (CmdFn)dlsym(h, "SimdZScan_RedisCommand");
    cmd_zmrank = (CmdFn)dlsym(h, "SimdZMRank_RedisCommand");
    cmd_zmselect = (CmdFn)dlsym(h, "SimdZMSelect_RedisCommand");
    CHECK(cmd_zadd && cmd_zrem && cmd_zincrby && cmd_zpopmin && cmd_zpopmax &&
          cmd_zscore && cmd_zrank && cmd_zrevrank && cmd_zcard && cmd_zrange &&
          cmd_zcount && cmd_zscan && cmd_zmrank && cmd_zmselect);

    Ref ref = {0};
    char buf[32], sb[64], sb2[64];
    for (uint32_t i = 0; i < ops; ++i) {
        uint64_t r = rnd();
        uint32_t ml = member_name(r >> 20, buf);
        uint32_t op = r % 13;
        g_ops++;
        Reply *rp;
        if (op < 4) {
            double s = gen_score(r);
            snprintf(sb, sizeof sb, "%.17g", s);
            if (i % 3 == 0) {
                char buf2[32]; uint32_t ml2 = member_name((r >> 33) ^ 0x55, buf2);
                double s2 = gen_score(rnd());
                snprintf(sb2, sizeof sb2, "%.17g", s2);
                long long exp = ref_add(&ref, s, buf, ml) + ref_add(&ref, s2, buf2, ml2);
                rp = call(cmd_zadd, 6, "SIMD.ZADD", "zk", sb, buf, sb2, buf2);
                CHECK(rp->type == R_LL && rp->ll == exp);
            } else {
                long long exp = ref_add(&ref, s, buf, ml);
                rp = call(cmd_zadd, 4, "SIMD.ZADD", "zk", sb, buf);
                CHECK(rp->type == R_LL && rp->ll == exp);
            }
        } else if (op == 4) {
            long long exp = ref_rem(&ref, buf, ml);
            rp = call(cmd_zrem, 3, "SIMD.ZREM", "zk", buf);
            CHECK(rp->type == R_LL && rp->ll == exp);
        } else if (op == 5) {
            double inc = ((double)(int)((r >> 8) % 41) - 20.0) * 0.5;
            snprintf(sb, sizeof sb, "%.17g", inc);
            double exp = ref_incrby(&ref, inc, buf, ml);
            rp = call(cmd_zincrby, 4, "SIMD.ZINCRBY", "zk", sb, buf);
            CHECK(rp->type == R_DBL && rp->d == exp);
        } else if (op == 6) {
            uint32_t cnt = (uint32_t)(1 + (r >> 8) % 4);
            snprintf(sb, sizeof sb, "%u", cnt);
            uint32_t exp = cnt > ref.n ? ref.n : cnt;
            rp = (r & 0x100) ? call(cmd_zpopmin, 3, "SIMD.ZPOPMIN", "zk", sb)
                             : call(cmd_zpopmax, 3, "SIMD.ZPOPMAX", "zk", sb);
            CHECK(rp->type == R_ARR && rp->alen == (long)exp * 2);
            if (r & 0x100) {
                for (uint32_t k = 0; k < exp; ++k) {
                    CHECK(rp->arr[2 * k].n == ref.e[0].len && memcmp(rp->arr[2 * k].p, ref.e[0].m, ref.e[0].len) == 0);
                    CHECK(rp->arr[2 * k + 1].etype == R_DBL && rp->arr[2 * k + 1].d == ref.e[0].s);
                    free(ref.e[0].m);
                    memmove(&ref.e[0], &ref.e[1], (ref.n - 1) * sizeof(RefE));
                    ref.n--;
                }
            } else {
                for (uint32_t k = 0; k < exp; ++k) {
                    uint32_t last = ref.n - 1;
                    CHECK(rp->arr[2 * k].n == ref.e[last].len && memcmp(rp->arr[2 * k].p, ref.e[last].m, ref.e[last].len) == 0);
                    CHECK(rp->arr[2 * k + 1].etype == R_DBL && rp->arr[2 * k + 1].d == ref.e[last].s);
                    free(ref.e[last].m);
                    ref.n--;
                }
            }
        } else if (op == 7) {
            rp = call(cmd_zscore, 3, "SIMD.ZSCORE", "zk", buf);
            int idx = ref_find(&ref, buf, ml);
            if (idx < 0) CHECK(rp->type == R_NULL);
            else CHECK(rp->type == R_DBL && rp->d == ref.e[idx].s);
        } else if (op == 8) {
            long rk = ref_rank(&ref, buf, ml);
            rp = call(cmd_zrank, 3, "SIMD.ZRANK", "zk", buf);
            if (rk < 0) CHECK(rp->type == R_NULL); else CHECK(rp->type == R_LL && rp->ll == rk);
            rp = call(cmd_zrevrank, 3, "SIMD.ZREVRANK", "zk", buf);
            if (rk < 0) CHECK(rp->type == R_NULL); else CHECK(rp->type == R_LL && rp->ll == (long long)ref.n - 1 - rk);
        } else if (op == 9) {
            rp = call(cmd_zcard, 2, "SIMD.ZCARD", "zk");
            CHECK(rp->type == R_LL && rp->ll == (long long)ref.n);
        } else if (op == 10 || op == 11) {
            long n = ref.n;
            long st = (op == 10) ? 0 : ((long)(rnd() % (2 * n + 3)) - (n + 1));
            long sp = (op == 10) ? (long)(rnd() % 16) : ((long)(rnd() % (2 * n + 3)) - (n + 1));
            snprintf(sb, sizeof sb, "%ld", st); snprintf(sb2, sizeof sb2, "%ld", sp);
            rp = call(cmd_zrange, 4, "SIMD.ZRANGE", "zk", sb, sb2);
            long a = st, b = sp;
            if (a < 0) a += n;
            if (b < 0) b += n;
            if (a < 0) a = 0;
            if (b >= n) b = n - 1;
            long exp = (n == 0 || a > b || a >= n) ? 0 : b - a + 1;
            CHECK(rp->type == R_ARR && rp->alen == exp);
            for (long k = 0; k < exp; ++k)
                CHECK(rp->arr[k].n == ref.e[a + k].len && memcmp(rp->arr[k].p, ref.e[a + k].m, rp->arr[k].n) == 0);
        } else {
            double mn = gen_score(rnd()), mx = gen_score(rnd());
            if (mn > mx) { double t = mn; mn = mx; mx = t; }
            int mne = rnd() & 1, mxe = rnd() & 1;
            int infmode = (int)(rnd() % 6);
            if (infmode == 0) snprintf(sb, sizeof sb, "-inf"); else snprintf(sb, sizeof sb, "%s%.17g", mne ? "(" : "", mn);
            if (infmode == 1) snprintf(sb2, sizeof sb2, "+inf"); else snprintf(sb2, sizeof sb2, "%s%.17g", mxe ? "(" : "", mx);
            rp = call(cmd_zcount, 4, "SIMD.ZCOUNT", "zk", sb, sb2);
            long e = 0;
            for (uint32_t k = 0; k < ref.n; ++k) {
                double sc = ref.e[k].s;
                int ge = infmode == 0 ? 1 : (mne ? sc > mn : sc >= mn);
                int le = infmode == 1 ? 1 : (mxe ? sc < mx : sc <= mx);
                if (ge && le) e++;
            }
            CHECK(rp->type == R_LL && rp->ll == e);
        }
        rp = call(cmd_zcard, 2, "SIMD.ZCARD", "zk");
        CHECK(rp->type == R_LL && rp->ll == (long long)ref.n);
        if (i % 1000 == 0) {
            rp = call(cmd_zrange, 5, "SIMD.ZRANGE", "zk", "0", "-1", "WITHSCORES");
            CHECK(rp->type == R_ARR && rp->alen == (long)ref.n * 2);
            for (uint32_t k = 0; k < ref.n; ++k) {
                CHECK(rp->arr[2 * k].n == ref.e[k].len && memcmp(rp->arr[2 * k].p, ref.e[k].m, rp->arr[2 * k].n) == 0);
                CHECK(rp->arr[2 * k + 1].etype == R_DBL && rp->arr[2 * k + 1].d == ref.e[k].s);
            }
            /* Test full SIMD.ZSCAN traversal */
            uint32_t scanned = 0;
            char curbuf[32] = "0";
            for (;;) {
                rp = call(cmd_zscan, 5, "SIMD.ZSCAN", "zk", curbuf, "COUNT", "25");
                CHECK(rp->type == R_ARR && rp->alen >= 1 && (rp->alen - 1) % 2 == 0);
                long pairs = (rp->alen - 1) / 2;
                for (long p = 0; p < pairs; ++p) {
                    int idx = ref_find(&ref, rp->arr[1 + 2 * p].p, (uint32_t)rp->arr[1 + 2 * p].n);
                    CHECK(idx >= 0 && rp->arr[1 + 2 * p + 1].etype == R_DBL && rp->arr[1 + 2 * p + 1].d == ref.e[idx].s);
                    scanned++;
                }
                size_t cl = rp->arr[0].n;
                CHECK(cl < sizeof(curbuf));
                memcpy(curbuf, rp->arr[0].p, cl); curbuf[cl] = 0;
                if (strcmp(curbuf, "0") == 0) break;
            }
            CHECK(scanned == ref.n);
            /* Test SIMD.ZMRANK & SIMD.ZMSELECT */
            char m0[32], m1[32], m2[32], m3[32];
            uint32_t l0 = member_name(rnd() >> 20, m0), l1 = member_name(rnd() >> 20, m1),
                     l2 = member_name(rnd() >> 20, m2), l3 = member_name(rnd() >> 20, m3);
            rp = call(cmd_zmrank, 7, "SIMD.ZMRANK", "zk", m0, m1, m2, m3, "__missing__");
            CHECK(rp->type == R_ARR && rp->alen == 5);
            const char *ms[5] = {m0, m1, m2, m3, "__missing__"};
            uint32_t ls[5] = {l0, l1, l2, l3, 11};
            for (int q = 0; q < 5; ++q) {
                long er = ref_rank(&ref, ms[q], ls[q]);
                if (er < 0) CHECK(rp->arr[q].etype == R_NULL);
                else CHECK(rp->arr[q].etype == R_LL && rp->arr[q].ll == er);
            }
            long n = (long)ref.n;
            long r0 = n ? (long)(rnd() % (uint64_t)n) : 0, r1 = -1, r2 = n + 5, r3 = n ? (long)(rnd() % (uint64_t)n) : -5;
            char s0[32], s1[32], s2[32], s3[32];
            snprintf(s0, sizeof s0, "%ld", r0); snprintf(s1, sizeof s1, "%ld", r1);
            snprintf(s2, sizeof s2, "%ld", r2); snprintf(s3, sizeof s3, "%ld", r3);
            rp = call(cmd_zmselect, 6, "SIMD.ZMSELECT", "zk", s0, s1, s2, s3);
            CHECK(rp->type == R_ARR && rp->alen == 4);
            long rs[4] = {r0, r1, r2, r3};
            for (int q = 0; q < 4; ++q) {
                long idx = rs[q] < 0 ? rs[q] + n : rs[q];
                if (idx < 0 || idx >= n) CHECK(rp->arr[q].etype == R_NULL);
                else CHECK(rp->arr[q].etype == R_SIMPLE && rp->arr[q].n == ref.e[idx].len && memcmp(rp->arr[q].p, ref.e[idx].m, rp->arr[q].n) == 0);
            }
        }
    }
    /* error paths */
    Reply *rp = call(cmd_zadd, 4, "SIMD.ZADD", "zk", "abc", "x");
    CHECK(rp->type == R_ERR);
    rp = call(cmd_zadd, 3, "SIMD.ZADD", "zk", "1");
    CHECK(rp->type == R_ERR);
    rp = call(cmd_zrange, 4, "SIMD.ZRANGE", "zk", "a", "1");
    CHECK(rp->type == R_ERR);
    rp = call(cmd_zincrby, 4, "SIMD.ZINCRBY", "zk", "notfloat", "x");
    CHECK(rp->type == R_ERR);
    rp = call(cmd_zpopmin, 3, "SIMD.ZPOPMIN", "zk", "-5");
    CHECK(rp->type == R_ERR);
    rp = call(cmd_zcard, 2, "SIMD.ZCARD", "missing");
    CHECK(rp->type == R_LL && rp->ll == 0);
    rp = call(cmd_zscore, 3, "SIMD.ZSCORE", "missing", "x");
    CHECK(rp->type == R_NULL);
    CHECK(replicated_count > 0);
    printf("COMMANDS PASS: %u randomized command ops via dlopen(simd_zset.so) (14 commands, %d replicated writes), final card=%u\n", ops, replicated_count, ref.n);
    reply_reset();
    dlclose(h);
    for (uint32_t i = 0; i < ref.n; ++i) free(ref.e[i].m);
    free(ref.e);
}

int main(void) {
    test_engine(20000);
    test_commands(40000);
    printf("REDIS SHIM PASS: %ld total randomized ops, %ld checks, 0 mismatches\n", g_ops, g_checks);
    return 0;
}
