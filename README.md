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
