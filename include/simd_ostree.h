#pragma once
/*
 * simd-ostree — Cache-Line-Native AVX-512 Dynamic Order-Statistic B+Trees
 *
 * Header-only C11 library (requires x86-64 AVX-512F; compile with -O3 -march=native).
 *
 * Included structures:
 *   - simd_ostree_alloc.h:                          2 MiB-aligned mmap + MADV_HUGEPAGE slab allocator
 *   - OSBTAVX512     (os_btree_avx512.h):           16-wide u32, 64B leaves (L1/L2 optimal)
 *   - OSBT32AVX512   (os_btree_avx512_w32.h):       32-wide u32, 128B leaves (L3/RAM optimal) + B=16 batch prefetch
 *   - OSBT64AVX512   (os_btree_avx512_u64.h):       16-wide u64, 128B leaves (native 64-bit keys) + B=16 batch prefetch
 *   - OSAggBTAVX512  (os_agg_btree_avx512.h):       KV (u32 -> i64) + 64-bit prefix_sum / range_sum + order stats
 *   - OSBTOLC        (os_btree_avx512_olc.h):       Single-tree multi-threaded Optimistic Lock Coupling (lock-free reads)
 *   - OSBTShardedOLC (os_btree_avx512_sharded.h):   16-shard static range-partitioned OLC + B=16 batch prefetch
 *   - OSBTDynShard   (os_btree_avx512_dynshard.h):  Dynamic median-split sharded OLC (up to 64 shards, skew-immune)
 */

#include "simd_ostree_alloc.h"
#include "os_btree_avx512.h"
#include "os_btree_avx512_w32.h"
#include "os_btree_avx512_u64.h"
#include "os_agg_btree_avx512.h"
#include "os_btree_avx512_olc.h"
#include "os_btree_avx512_sharded.h"
#include "os_btree_avx512_dynshard.h"
