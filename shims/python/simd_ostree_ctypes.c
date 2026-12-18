/* ctypes fallback shared library for the Python shim (built when the CPython extension is not used). */
#include <stdint.h>
#include <stdlib.h>
#include "simd_ostree.h"

typedef struct { OSBT64AVX512 t; int has_max; } S64;
typedef struct { OSBT32AVX512 t; int has_max; } S32;

void *s64_new(void) { S64 *s = calloc(1, sizeof(S64)); osbt64_init(&s->t); return s; }
void s64_free(void *p) { S64 *s = p; osbt64_destroy(&s->t); free(s); }
uint64_t s64_len(void *p) { S64 *s = p; return (uint64_t)s->t.size + (uint64_t)s->has_max; }
int s64_add(void *p, uint64_t v) { S64 *s = p; if (v == UINT64_MAX) { int w = s->has_max; s->has_max = 1; return !w; } return osbt64_insert(&s->t, v); }
int s64_discard(void *p, uint64_t v) { S64 *s = p; if (v == UINT64_MAX) { int w = s->has_max; s->has_max = 0; return w; } return osbt64_erase(&s->t, v); }
int s64_contains(void *p, uint64_t v) { S64 *s = p; return v == UINT64_MAX ? s->has_max : osbt64_contains(&s->t, v); }
uint64_t s64_rank(void *p, uint64_t v) { S64 *s = p; return v == UINT64_MAX ? s->t.size : osbt64_rank(&s->t, v); }
uint64_t s64_select(void *p, uint64_t k) { S64 *s = p; return k < s->t.size ? osbt64_select(&s->t, (uint32_t)k) : UINT64_MAX; }
void s64_clear(void *p) { S64 *s = p; osbt64_destroy(&s->t); osbt64_init(&s->t); s->has_max = 0; }

void *s32_new(void) { S32 *s = calloc(1, sizeof(S32)); osbt32_init(&s->t); return s; }
void s32_free(void *p) { S32 *s = p; osbt32_destroy(&s->t); free(s); }
uint64_t s32_len(void *p) { S32 *s = p; return (uint64_t)s->t.size + (uint64_t)s->has_max; }
int s32_add(void *p, uint32_t v) { S32 *s = p; if (v == UINT32_MAX) { int w = s->has_max; s->has_max = 1; return !w; } return osbt32_insert(&s->t, v); }
int s32_discard(void *p, uint32_t v) { S32 *s = p; if (v == UINT32_MAX) { int w = s->has_max; s->has_max = 0; return w; } return osbt32_erase(&s->t, v); }
int s32_contains(void *p, uint32_t v) { S32 *s = p; return v == UINT32_MAX ? s->has_max : osbt32_contains(&s->t, v); }
uint64_t s32_rank(void *p, uint32_t v) { S32 *s = p; return v == UINT32_MAX ? s->t.size : osbt32_rank(&s->t, v); }
uint32_t s32_select(void *p, uint64_t k) { S32 *s = p; return k < s->t.size ? osbt32_select(&s->t, (uint32_t)k) : UINT32_MAX; }
void s32_clear(void *p) { S32 *s = p; osbt32_destroy(&s->t); osbt32_init(&s->t); s->has_max = 0; }
