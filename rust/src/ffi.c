#include "simd_ostree.h"

// ---- SimdOsSet (32-wide AVX-512) ----
OSBT32AVX512 *ffi_osbt32_new(void) {
    OSBT32AVX512 *t = (OSBT32AVX512 *)malloc(sizeof(OSBT32AVX512));
    osbt32_init(t);
    return t;
}
void ffi_osbt32_free(OSBT32AVX512 *t) { osbt32_destroy(t); free(t); }
uint32_t ffi_osbt32_len(const OSBT32AVX512 *t) { return t->size; }
bool ffi_osbt32_insert(OSBT32AVX512 *t, uint32_t k) { return osbt32_insert(t, k); }
bool ffi_osbt32_erase(OSBT32AVX512 *t, uint32_t k) { return osbt32_erase(t, k); }
bool ffi_osbt32_contains(const OSBT32AVX512 *t, uint32_t k) { return osbt32_contains(t, k); }
uint32_t ffi_osbt32_rank(const OSBT32AVX512 *t, uint32_t k) { return osbt32_rank(t, k); }
uint32_t ffi_osbt32_select(const OSBT32AVX512 *t, uint32_t idx) { return osbt32_select(t, idx); }
void ffi_osbt32_select_batch(const OSBT32AVX512 *t, const uint32_t *ks, uint32_t *out, uint32_t n) {
    osbt32_select_batch(t, ks, out, n);
}

// ---- SimdAggMap (KV + 64-bit range_sum) ----
OSAggBTAVX512 *ffi_osagg_new(void) {
    OSAggBTAVX512 *t = (OSAggBTAVX512 *)malloc(sizeof(OSAggBTAVX512));
    osagg_init(t);
    return t;
}
void ffi_osagg_free(OSAggBTAVX512 *t) { osagg_destroy(t); free(t); }
uint32_t ffi_osagg_len(const OSAggBTAVX512 *t) { return t->size; }
bool ffi_osagg_insert(OSAggBTAVX512 *t, uint32_t k, int64_t v) { return osagg_insert(t, k, v); }
bool ffi_osagg_erase(OSAggBTAVX512 *t, uint32_t k) { return osagg_erase(t, k); }
bool ffi_osagg_update(OSAggBTAVX512 *t, uint32_t k, int64_t v) { return osagg_update(t, k, v); }
bool ffi_osagg_get(const OSAggBTAVX512 *t, uint32_t k, int64_t *out) { return osagg_get(t, k, out); }
uint32_t ffi_osagg_rank(const OSAggBTAVX512 *t, uint32_t k) { return osagg_rank(t, k); }
uint32_t ffi_osagg_select(const OSAggBTAVX512 *t, uint32_t idx) { return osagg_select(t, idx); }
int64_t ffi_osagg_prefix_sum(const OSAggBTAVX512 *t, uint32_t k) { return osagg_prefix_sum(t, k); }
int64_t ffi_osagg_range_sum(const OSAggBTAVX512 *t, uint32_t lo, uint32_t hi) { return osagg_range_sum(t, lo, hi); }

// ---- ConcurrentShardedOsSet (16-shard OLC) ----
OSBTShardedOLC *ffi_sharded_new(void) {
    OSBTShardedOLC *t = (OSBTShardedOLC *)aligned_alloc(64, (sizeof(OSBTShardedOLC) + 63u) & ~(size_t)63u);
    sharded_olc_init(t);
    return t;
}
void ffi_sharded_free(OSBTShardedOLC *t) { sharded_olc_destroy(t); free(t); }
uint32_t ffi_sharded_len(const OSBTShardedOLC *t) { return sharded_olc_size(t); }
bool ffi_sharded_insert(OSBTShardedOLC *t, uint32_t k) { return sharded_olc_insert(t, k); }
bool ffi_sharded_erase(OSBTShardedOLC *t, uint32_t k) { return sharded_olc_erase(t, k); }
bool ffi_sharded_contains(const OSBTShardedOLC *t, uint32_t k) { return sharded_olc_contains(t, k); }
uint32_t ffi_sharded_rank(const OSBTShardedOLC *t, uint32_t k) { return sharded_olc_rank(t, k); }
uint32_t ffi_sharded_select(const OSBTShardedOLC *t, uint32_t idx) { return sharded_olc_select(t, idx); }
void ffi_sharded_select_batch(const OSBTShardedOLC *t, const uint32_t *ks, uint32_t *out, uint32_t n) {
    sharded_olc_select_batch(t, ks, out, n);
}

// ---- SimdOsSet64 (16-wide 64-bit AVX-512) ----
OSBT64AVX512 *ffi_osbt64_new(void) {
    OSBT64AVX512 *t = (OSBT64AVX512 *)malloc(sizeof(OSBT64AVX512));
    osbt64_init(t);
    return t;
}
void ffi_osbt64_free(OSBT64AVX512 *t) { osbt64_destroy(t); free(t); }
uint32_t ffi_osbt64_len(const OSBT64AVX512 *t) { return t->size; }
bool ffi_osbt64_insert(OSBT64AVX512 *t, uint64_t k) { return osbt64_insert(t, k); }
bool ffi_osbt64_erase(OSBT64AVX512 *t, uint64_t k) { return osbt64_erase(t, k); }
bool ffi_osbt64_contains(const OSBT64AVX512 *t, uint64_t k) { return osbt64_contains(t, k); }
uint32_t ffi_osbt64_rank(const OSBT64AVX512 *t, uint64_t k) { return osbt64_rank(t, k); }
uint64_t ffi_osbt64_select(const OSBT64AVX512 *t, uint32_t idx) { return osbt64_select(t, idx); }
void ffi_osbt64_select_batch(const OSBT64AVX512 *t, const uint32_t *ks, uint64_t *out, uint32_t n) {
    osbt64_select_batch(t, ks, out, n);
}

// ---- ConcurrentDynShardedOsSet (Dynamic median-split OLC, up to 64 shards) ----
OSBTDynShard *ffi_dynshard_new(uint32_t split_threshold) {
    OSBTDynShard *t = (OSBTDynShard *)aligned_alloc(64, (sizeof(OSBTDynShard) + 63u) & ~(size_t)63u);
    dynshard_init(t, split_threshold);
    return t;
}
void ffi_dynshard_free(OSBTDynShard *t) { dynshard_destroy(t); free(t); }
uint32_t ffi_dynshard_len(const OSBTDynShard *t) { return dynshard_size(t); }
uint32_t ffi_dynshard_num_shards(const OSBTDynShard *t) { return t->num_shards; }
bool ffi_dynshard_insert(OSBTDynShard *t, uint32_t k) { return dynshard_insert(t, k); }
bool ffi_dynshard_erase(OSBTDynShard *t, uint32_t k) { return dynshard_erase(t, k); }
bool ffi_dynshard_contains(const OSBTDynShard *t, uint32_t k) { return dynshard_contains(t, k); }
uint32_t ffi_dynshard_rank(const OSBTDynShard *t, uint32_t k) { return dynshard_rank(t, k); }
uint32_t ffi_dynshard_select(const OSBTDynShard *t, uint32_t idx) { return dynshard_select(t, idx); }
void ffi_dynshard_select_batch(const OSBTDynShard *t, const uint32_t *ks, uint32_t *out, uint32_t n) {
    dynshard_select_batch(t, ks, out, n);
}
