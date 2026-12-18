#pragma once
/*
 * simd-ostree — Cache-Line-Native AVX-512 Dynamic Order-Statistic B+Trees
 *
 * Header-only C11 library (requires x86-64 AVX-512F; compile with -O3 -march=native).
 *
 * Included structures:
 *   - OSBTAVX512     (os_btree_avx512.h):         16-wide, 64B leaves (L1/L2 optimal)
 *   - OSBT32AVX512   (os_btree_avx512_w32.h):     32-wide, 128B leaves (L3/RAM optimal) + B=16 batch prefetch
 *   - OSAggBTAVX512  (os_agg_btree_avx512.h):     KV (u32 -> i64) + 64-bit prefix_sum / range_sum + order stats
 *   - OSBTOLC        (os_btree_avx512_olc.h):     Single-tree multi-threaded Optimistic Lock Coupling (lock-free reads)
 *   - OSBTShardedOLC (os_btree_avx512_sharded.h): 16-shard range-partitioned OLC + interleaved B=16 batch prefetch
 */

#include "os_btree_avx512.h"
#include "os_btree_avx512_w32.h"
#include "os_agg_btree_avx512.h"
#include "os_btree_avx512_olc.h"
#include "os_btree_avx512_sharded.h"
