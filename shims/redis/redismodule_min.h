/* redismodule_min.h — self-contained minimal subset of the Redis / Valkey module API.
 *
 * ABI-compatible with redismodule.h (REDISMODULE_APIVER_1): modules resolve API functions at load
 * time through RedisModule_GetApi(), which the server exports. Only the functions used by
 * simd_zset_module.c are declared here, so no Redis source tree or headers are required.
 */
#ifndef SIMD_REDISMODULE_MIN_H
#define SIMD_REDISMODULE_MIN_H

#include <stdint.h>
#include <stddef.h>
#include <sys/types.h>

typedef struct RedisModuleCtx RedisModuleCtx;
typedef struct RedisModuleKey RedisModuleKey;
typedef struct RedisModuleString RedisModuleString;
typedef struct RedisModuleCallReply RedisModuleCallReply;
typedef struct RedisModuleIO RedisModuleIO;
typedef struct RedisModuleType RedisModuleType;
typedef struct RedisModuleDigest RedisModuleDigest;
typedef struct RedisModuleBlockedClient RedisModuleBlockedClient;

typedef int (*RedisModuleCmdFunc)(RedisModuleCtx *ctx, RedisModuleString **argv, int argc);
typedef void *(*RedisModuleTypeLoadFunc)(RedisModuleIO *rdb, int encver);
typedef void (*RedisModuleTypeSaveFunc)(RedisModuleIO *rdb, void *value);
typedef void (*RedisModuleTypeRewriteFunc)(RedisModuleIO *aof, RedisModuleString *key, void *value);
typedef size_t (*RedisModuleTypeMemUsageFunc)(const void *value);
typedef void (*RedisModuleTypeFreeFunc)(void *value);

#define REDISMODULE_APIVER_1 1
#define REDISMODULE_OK 0
#define REDISMODULE_ERR 1

#define REDISMODULE_READ (1 << 0)
#define REDISMODULE_WRITE (1 << 1)

#define REDISMODULE_KEYTYPE_EMPTY 0
#define REDISMODULE_KEYTYPE_STRING 1
#define REDISMODULE_KEYTYPE_LIST 2
#define REDISMODULE_KEYTYPE_HASH 3
#define REDISMODULE_KEYTYPE_SET 4
#define REDISMODULE_KEYTYPE_ZSET 5
#define REDISMODULE_KEYTYPE_MODULE 6

typedef struct RedisModuleTypeMethods {
    uint64_t version;
    RedisModuleTypeLoadFunc rdb_load;
    RedisModuleTypeSaveFunc rdb_save;
    RedisModuleTypeRewriteFunc aof_rewrite;
    RedisModuleTypeMemUsageFunc mem_usage;
    void *digest;
    RedisModuleTypeFreeFunc free;
    void *aux_load;
    void *aux_save;
    int aux_save_triggers;
} RedisModuleTypeMethods;

#define REDISMODULE_TYPE_METHOD_VERSION 1

/* Function pointers (resolved in RedisModule_Init). Signatures match Redis 8.0.2 redismodule.h. */
static void *(*RedisModule_Alloc)(size_t bytes);
static void *(*RedisModule_Realloc)(void *ptr, size_t bytes);
static void (*RedisModule_Free)(void *ptr);
static int (*RedisModule_CreateCommand)(RedisModuleCtx *ctx, const char *name, RedisModuleCmdFunc cmdfunc,
                                        const char *strflags, int firstkey, int lastkey, int keystep);
static RedisModuleType *(*RedisModule_CreateDataType)(RedisModuleCtx *ctx, const char *name, int encver,
                                                      RedisModuleTypeMethods *typemethods);
static RedisModuleKey *(*RedisModule_OpenKey)(RedisModuleCtx *ctx, RedisModuleString *keyname, int mode);
static void (*RedisModule_CloseKey)(RedisModuleKey *kp);
static int (*RedisModule_KeyType)(RedisModuleKey *kp);
static void *(*RedisModule_ModuleTypeGetValue)(RedisModuleKey *kp);
static int (*RedisModule_ModuleTypeSetValue)(RedisModuleKey *kp, RedisModuleType *mt, void *value);
static int (*RedisModule_DeleteKey)(RedisModuleKey *kp);
static const char *(*RedisModule_StringPtrLen)(const RedisModuleString *str, size_t *len);
static int (*RedisModule_ReplyWithLongLong)(RedisModuleCtx *ctx, long long ll);
static int (*RedisModule_ReplyWithDouble)(RedisModuleCtx *ctx, double d);
static int (*RedisModule_ReplyWithError)(RedisModuleCtx *ctx, const char *err);
static int (*RedisModule_ReplyWithSimpleString)(RedisModuleCtx *ctx, const char *msg);
static int (*RedisModule_ReplyWithNull)(RedisModuleCtx *ctx);
static int (*RedisModule_ReplyWithArray)(RedisModuleCtx *ctx, long len);
static int (*RedisModule_ReplySetArrayLength)(RedisModuleCtx *ctx, long len);
static int (*RedisModule_ReplyWithStringBuffer)(RedisModuleCtx *ctx, const char *buf, size_t len);
static void (*RedisModule_WrongArity)(RedisModuleCtx *ctx);

/* RDB persistence, AOF rewrite, and replication */
static void (*RedisModule_SaveUnsigned)(RedisModuleIO *io, uint64_t value);
static uint64_t (*RedisModule_LoadUnsigned)(RedisModuleIO *io);
static void (*RedisModule_SaveDouble)(RedisModuleIO *io, double value);
static double (*RedisModule_LoadDouble)(RedisModuleIO *io);
static void (*RedisModule_SaveStringBuffer)(RedisModuleIO *io, const char *str, size_t len);
static char *(*RedisModule_LoadStringBuffer)(RedisModuleIO *io, size_t *lenptr);
static void (*RedisModule_EmitAOF)(RedisModuleIO *io, const char *cmdname, const char *fmt, ...);
static int (*RedisModule_ReplicateVerbatim)(RedisModuleCtx *ctx);

extern int (*RedisModule_GetApi)(const char *funcname, void **targetPtrPtr);
static void (*RedisModule_SetModuleAttribs)(RedisModuleCtx *ctx, const char *name, int ver, int apiver);
static int (*RedisModule_IsModuleNameBusy)(const char *name);

#define RM_GETAPI(name) RedisModule_GetApi("RedisModule_" #name, ((void **)&RedisModule_##name))

static inline int RedisModule_Init(RedisModuleCtx *ctx, const char *name, int ver, int apiver) {
    /* Real Redis passes RedisModule_GetApi as the first word of ctx; the exported symbol is a
     * fallback (older servers / the standalone test harness). */
    void *getapi = ctx ? ((void **)ctx)[0] : NULL;
    if (getapi) RedisModule_GetApi = (int (*)(const char *, void **))(uintptr_t)getapi;
    if (!RedisModule_GetApi) return REDISMODULE_ERR;
    if (RM_GETAPI(Alloc)) return REDISMODULE_ERR;
    RM_GETAPI(Realloc); RM_GETAPI(Free);
    RM_GETAPI(CreateCommand); RM_GETAPI(CreateDataType);
    RM_GETAPI(OpenKey); RM_GETAPI(CloseKey); RM_GETAPI(KeyType);
    RM_GETAPI(ModuleTypeGetValue); RM_GETAPI(ModuleTypeSetValue); RM_GETAPI(DeleteKey);
    RM_GETAPI(StringPtrLen);
    RM_GETAPI(ReplyWithLongLong); RM_GETAPI(ReplyWithDouble); RM_GETAPI(ReplyWithError);
    RM_GETAPI(ReplyWithSimpleString); RM_GETAPI(ReplyWithNull);
    RM_GETAPI(ReplyWithArray); RM_GETAPI(ReplySetArrayLength); RM_GETAPI(ReplyWithStringBuffer);
    RM_GETAPI(WrongArity);
    RM_GETAPI(SaveUnsigned); RM_GETAPI(LoadUnsigned);
    RM_GETAPI(SaveDouble); RM_GETAPI(LoadDouble);
    RM_GETAPI(SaveStringBuffer); RM_GETAPI(LoadStringBuffer);
    RM_GETAPI(EmitAOF); RM_GETAPI(ReplicateVerbatim);
    RM_GETAPI(SetModuleAttribs);
    RM_GETAPI(IsModuleNameBusy);
    /* Register the module with the server; without this ctx->module is NULL and
     * RedisModule_CreateDataType() crashes (segfault at load time in redis-server 8). */
    if (RedisModule_IsModuleNameBusy && RedisModule_IsModuleNameBusy(name)) return REDISMODULE_ERR;
    if (RedisModule_SetModuleAttribs) RedisModule_SetModuleAttribs(ctx, name, ver, apiver);
    else if (ctx) return REDISMODULE_ERR;
    return REDISMODULE_OK;
}
#endif
