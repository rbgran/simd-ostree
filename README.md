# simd-ostree

**Cache-Line-Native AVX-512 Dynamic Order-Statistic & Range-Aggregate B+Trees (C11 + Rust)**

`simd-ostree` reinvents textbook dynamic order-statistic trees (`std::set`, GNU PBDS RB-trees, Redis `zskiplist`) from the hardware up for modern 512-bit SIMD CPUs (Intel Xeon Sapphire/Emerald Rapids, AMD Zen 4/5).

![Benchmark Overview](assets/benchmark_overview.png)

## Why It's Fast
- **100% branchless 16/32-way node search:** `_mm512_cmple_epu32_mask` + `_mm_popcnt_u32` searches an entire 64-byte or 128-byte cache line in 2 instructions.
- **Single-instruction sorted insert & delete:** `vpexpandd` (`_mm512_mask_expand_epi32`) and `vpcompressd` (`_mm512_mask_compress_epi32`) replace scalar `memmove` loops in-register.
- **Single-instruction order-statistic & 64-bit aggregate maintenance:** masked `vpaddd`/`vpsubd` updates all subtree `prefix[]` counts and 2× masked `vpaddq` updates 64-bit `sum_prefix[]` aggregates per level.
- **Interleaved batched prefetch (`B=16`):** hides L3/DRAM pointer-chasing latency across 16 concurrent descents (**54.3 M ops/sec** on 8 cores at N=4M).
- **Lock-free optimistic readers + 16-shard OLC:** zero atomic writes on reads; range-sharding eliminates the single-root `prefix[]` write bottleneck on mixed workloads.

## Verified Real-World Drop-In Benchmarks (Intel Xeon Emerald Rapids, AVX-512)

### 1. Redis `ZSET` (`zskiplist`) Replacement — 1M-User Zipfian Leaderboard
*85% `ZRANK` / p50-p95-p99 `select` + 15% score updates; 100% exact checksum match.*

| Engine | Throughput | p50 Latency | p99 Latency | Memory |
|---|---:|---:|---:|---:|
| Redis `ZSET` (`zskiplist`, 1T) | 0.18 M/s | 1,959 ns | 6,870 ns | 31.79 MiB |
| **`simd-ostree` AVX32 (1T)** | **2.38 M/s (13.5×)** | **236 ns** | **730 ns (9.4×)** | **12.16 MiB (2.6× less)** |
| **`simd-ostree` Sharded-OLC (8T)** | **5.07 M/s (28.8×)** | — | — | — |

### 2. Live Limit Order Book — 200K Price Levels, 1M L3 Ticks + Cumulative Depth `range_sum`
*40% liquidity updates, 15% add/cancel level, 30% cumulative depth `range_sum`, 15% k-th level `select`; 100% exact volume checksum match.*

| Engine | Throughput | p50 Latency | p99 Latency | Memory |
|---|---:|---:|---:|---:|
| Standard Ordered LOB (Agg-RB) | 0.29 M/s | 1,205 ns | 2,199 ns | 10.68 MiB |
| **`simd-ostree` AVX512-Agg** | **3.32 M/s (11.3×)** | **188 ns** | **530 ns (4.1×)** | **5.67 MiB (1.9× less)** |

## Quickstart

### C11 (Header-Only)
```bash
make test       # Runs 1.3M+ differential fuzz ops + 4.8M-op 8-thread stress audit
make realworld  # Runs Redis ZSET & Limit Order Book drop-in benchmarks
```

### Rust
```bash
cd rust && cargo test --release
```

## License
MIT

---

## Production Hardening: 2 MiB Huge Pages, Native 64-Bit Keys & Dynamic Median-Split Sharding

### 1. 2 MiB Huge-Page Slab Allocator (`include/simd_ostree_alloc.h`)
Large pools (`>= 2 MiB`) allocate via 2 MiB-aligned `mmap` + `madvise(MADV_HUGEPAGE)` (host THP mode: `madvise`), toggleable at runtime via `simd_ostree_hugepages_mode` for exact A/B measurement:

| Size | Page Mode | `AnonHugePages` | `contains` | `rank` (dep) | `select` (dep) | `select_batch(16)` |
|---|---|---|---|---|---|---|
| **N = 4M** | 4 KiB (`MADV_NOHUGEPAGE`) | 0 KB | 117.8 ns | 574.4 ns | 504.1 ns | 73.9 ns |
| **N = 4M** | **2 MiB (`MADV_HUGEPAGE`)** | **26,624 KB** | **107.3 ns (-8.9%)** | **507.4 ns (-11.7%)** | **471.9 ns (-6.4%)** | **53.7 ns (-27.3%)** |
| **N = 16M** | 4 KiB (`MADV_NOHUGEPAGE`) | 0 KB | 203.7 ns | 1088.7 ns | 1035.4 ns | 106.1 ns |
| **N = 16M** | **2 MiB (`MADV_HUGEPAGE`)** | **61,440 KB** | **193.9 ns (-4.8%)** | **1040.9 ns (-4.4%)** | **1002.2 ns (-3.2%)** | **95.9 ns (-9.6%)** |

### 2. Native 64-Bit Key AVX-512 B+Tree (`include/os_btree_avx512_u64.h`, Rust `SimdOsSet64`)
16-wide 64-bit Order-Statistic B+Tree (`OSBT64Leaf` = 128 B / 2 cache lines, 0 metadata bytes; `OSBT64Internal` = 256 B / 4 cache lines) using `2x _mm512_cmple_epu64_mask`, native AVX-512F `vpexpandq` / `vpcompressq`, masked `vpaddd` / `vpsubd`, and `select_batch(16)`:

| Size | Workload | 64-Bit RB-Tree | Rust `BTreeSet<u64>` | **`OSBT64AVX512`** | Speedup vs RB64 |
|---|---|---|---|---|---|
| **16K** (13.15 vs 40.0 B/el) | `contains` / `select_batch(16)` / `churn` | 204.2 / 205.4 / 349.1 ns | 158.4 / — / 199.1 ns | **24.9 / 25.7 / 68.8 ns** | **8.2x / 8.0x / 5.1x** |
| **256K** (13.79 vs 40.0 B/el) | `contains` / `select_batch(16)` / `churn` | 912.3 / 966.6 / 1333.1 ns | 351.0 / — / 281.9 ns | **43.3 / 46.8 / 163.2 ns** | **21.1x / 20.7x / 8.2x** |
| **4M** (13.58 vs 40.0 B/el) | `contains` / `select_batch(16)` / `churn` | 3412.9 / 3258.2 / 2771.8 ns | 1027.3 / — / 960.6 ns | **226.6 / 92.2 / 619.7 ns** | **15.1x / 35.4x / 4.5x** |

### 3. Dynamic Median-Split Sharded OLC (`include/os_btree_avx512_dynshard.h`, Rust `ConcurrentDynShardedOsSet`)
Up to 64 OLC subtrees routed via 64-byte-aligned `split_keys[64]` (branchless 4x `_mm512_cmple_epu32_mask` + `popcnt`) under a directory seqlock. Under a **100%-clustered skewed workload** (N = 2M keys inside a 1% keyspace window `[0x40000000, 0x403D0900]`), static `key >> 28` sharding collapses to **1/16 active shards** while `DynShard-OLC` dynamically splits at exact medians into **61/64 balanced shards** (`min = 32,768`, `max = 33,920`):

| Skewed Workload (N = 2M, 1% window) | Structure | 1T | 4T | 8T | 8T Gain |
|---|---|---|---|---|---|
| **80% Read / 20% Write** | Static `Sharded-OLC` (1 active shard) | 2.63 M/s | 4.16 M/s | 3.56 M/s | 1.00x |
| **80% Read / 20% Write** | **`DynShard-OLC` (61 balanced shards)** | 2.04 M/s | 4.67 M/s | **6.18 M/s** | **1.73x** |
| **50% Read / 50% Write** | Static `Sharded-OLC` (1 active shard) | 2.23 M/s | 2.97 M/s | 2.57 M/s | 1.00x |
| **50% Read / 50% Write** | **`DynShard-OLC` (61 balanced shards)** | 2.12 M/s | 4.09 M/s | **5.13 M/s** | **2.00x** |

---

## Drop-In Shims

| Ecosystem | File | Replaces |
|---|---|---|
| Rust | `rust/src/shims.rs` (re-exported from `lib.rs`) | `std::collections::BTreeSet<u32>` / `BTreeSet<u64>` via `OrderedBTreeSet32` / `OrderedBTreeSet64` |
| Python | `shims/python/` | `sortedcontainers.SortedSet` / `SortedList` via `SortedIntSet` (u64) / `SortedIntSet32` |
| C++17 | `include/simd_ostree_cpp.hpp` | `std::set<T>` + `__gnu_pbds::tree` via `simd_ostree::ordered_set<uint32_t / uint64_t>` |
| Redis / Valkey | `shims/redis/simd_zset_module.c` (+ `redismodule_min.h`) | production sorted set (14 commands: `SIMD.ZADD/ZREM/ZINCRBY/ZPOPMIN/ZPOPMAX/ZSCORE/ZRANK/ZREVRANK/ZCARD/ZRANGE/ZCOUNT/ZSCAN/ZMRANK/ZMSELECT`) with full RDB/AOF/replication |

```rust
use simd_ostree::OrderedBTreeSet64;
let mut s: OrderedBTreeSet64 = (0..1000).collect();
s.insert(u64::MAX);                 // T::MAX is supported (stored out of line)
assert_eq!(s.rank(&500), 500);      // count of elements < 500
assert_eq!(s.select(0), Some(0));
let mid = s.range_vec(100..=110);
```

```bash
# Python (native CPython extension if Python.h is available; otherwise ctypes fallback, no pip deps)
cd shims/python
gcc -shared -fPIC -O3 -march=native $(python3-config --includes) -I../../include simd_ostree_module.c -o _simd_ostree$(python3-config --extension-suffix)
python3 -c "from simd_ostree import SortedIntSet; s = SortedIntSet([5, 1, 3]); print(s[-1], s.bisect_left(3), list(s.irange(1, 4)))"
python3 test_python_shim.py
```

```cpp
#include "simd_ostree_cpp.hpp"
simd_ostree::ordered_set<uint64_t> s;
s.insert(42);
size_t rank = s.order_of_key(42);          // pbds order_of_key
std::optional<uint64_t> kth = s.find_by_order(0);  // pbds find_by_order
```

```bash
g++ -std=c++17 -O3 -march=native -Iinclude tests/test_cpp_shim.cpp -o tests/test_cpp_shim && ./tests/test_cpp_shim

# Redis / Valkey module
gcc -shared -fPIC -O3 -march=native -DSIMD_ZSET_BUILD_MODULE -Ishims/redis -Iinclude shims/redis/simd_zset_module.c -o shims/redis/simd_zset.so -lm
redis-server --loadmodule ./shims/redis/simd_zset.so     # then: SIMD.ZADD myz 1.5 a 2.0 b ; SIMD.ZRANGE myz 0 -1
gcc -O2 -march=native -rdynamic -Ishims/redis -Iinclude shims/redis/test_redis_shim.c shims/redis/simd_zset_module.c -o shims/redis/test_redis_shim -ldl -lm && (cd shims/redis && ./test_redis_shim)
```

Notes: the Rust and C++ shims support the full `u32`/`u64` range (the tree's `T::MAX` sentinel is kept in a side flag). The Python sets hold unsigned integers only. The Redis module accepts arbitrary members and double scores; equal scores are ordered by member bytes like Redis. Members are stored in a contiguous string arena with double scores; full RDB persistence (`SAVE`/`BGSAVE`), AOF rewrite (`BGREWRITEAOF`), `ReplicateVerbatim` replication, `MEMORY USAGE` accounting, and zero-leak `DEL`/`FLUSHALL` are implemented (zero stubs). `make test-shims` builds and runs every shim test (or run the commands above; `make` itself is optional).
