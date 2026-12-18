# Redis 8 + `simd_zset` — Docker Setup & 1M-Player Live Leaderboard A/B Benchmark

This directory runs the `shims/redis` AVX-512 order-statistic B+Tree module inside a real
Redis 8 server and compares it head-to-head against vanilla Redis `ZSET` over real TCP/RESP.

### Supported Commands (14 total)
- **Drop-in Sorted Set:** `SIMD.ZADD`, `SIMD.ZREM`, `SIMD.ZINCRBY`, `SIMD.ZPOPMIN`, `SIMD.ZPOPMAX`, `SIMD.ZSCORE`, `SIMD.ZRANK`, `SIMD.ZREVRANK`, `SIMD.ZCARD`, `SIMD.ZRANGE ... [WITHSCORES]` ($O(1)$ `leftmost_leaf` fast-path for `0..k`), `SIMD.ZCOUNT`, `SIMD.ZSCAN`
- **Persistence & Replication:** Full RDB `SAVE`/`BGSAVE` & restart load, AOF append + `BGREWRITEAOF`, `ReplicateVerbatim` on all mutating commands, and zero-leak `DEL`/`FLUSHALL`
- **Batched AVX-512:** `SIMD.ZMRANK key m1 [m2 ...]` (interleaved B=16 `osbt64_rank_batch`), `SIMD.ZMSELECT key r1 [r2 ...]` (interleaved B=16 `osbt64_select_batch` for real-time percentiles & rank windows)
- **Memory Accounting:** Compact SoA + contiguous string arena (~59.7 B/elem `MEMORY USAGE`, ~63 MiB RSS at 1M players vs ~116 MiB for vanilla Redis `ZSET`)

| File | Purpose |
|---|---|
| `Dockerfile` | Multi-stage: `gcc:14` builds `simd_zset.so` (AVX-512), then `redis:8-bookworm` loads it |
| `docker-compose.yml` | `redis-native` (vanilla `redis:8`, port 6379) + `redis-simd` (Redis 8 + module, port 6380) + optional `stress-test` profile |
| `stress_test.py` | Live correctness (all 10 commands), 1M-player single-command & batched benchmarks, memory comparison, and 3-trial live leaderboard race |
| `render_race_video.py` | Renders `redis_race.mp4` (1280×720, 30 fps H.264) and `redis_race.gif` (960×540) strictly from `race_telemetry.json` |
| `race_telemetry.json` | Timestamped live race telemetry samples |

## Verified Live Results (Redis 8.0.2, N = 1,000,000 Players)

- **Correctness Equivalence:** 12,000 randomized live ops across all 10 commands (12,004 replies compared) — **0 mismatches**
- **Memory at N = 1,000,000 players:**
  - `MEMORY USAGE`: **56.96 MiB (59.7 B/elem)** vs Vanilla **107.18 MiB (112.4 B/elem)** (**1.88× smaller**)
  - Live server RSS: **62.8–65.0 MiB** vs Vanilla **116.3 MiB** (**1.85× smaller**)
- **Single-Command & Batched Benchmarks (N = 1,000,000, pipeline = 128):**
  - `ZADD` (live updates): **58,713 vs 26,370 ops/s (2.23×)**
  - `ZRANK` (Zipfian): **57,678 vs 45,691 ops/s (1.26×)**
  - `ZRANGE top-10`: **44,833 vs 46,418 ops/s (0.97×)**
  - `ZRANGE mid-100`: **14,121 vs 14,754 ops/s (0.96×)**
  - `ZCOUNT` (ELO tiers): **165,341 vs 178,280 ops/s (0.93×)**
  - `SIMD.ZMRANK` (64-player match lobby vs 64× pipelined `ZRANK`): **410,091 vs 97,107 ops/s (4.22×)**
  - `SIMD.ZMSELECT` (16× percentiles vs 16× pipelined `ZRANGE idx idx`): **471,470 vs 109,692 ops/s (4.30×)**
- **Live 1M-Player Leaderboard Race (200,000 logical ops across 2,000 game ticks, 3 alternating trials):**
  - Speedups: **3.11×, 2.69×, 2.93×** (median **2.93×**: **0.740 s / 270,117 ops/s** vs **2.170 s / 92,158 ops/s**, 0 errors)

## Run with Docker (any AVX-512 host)

```bash
docker compose -f examples/redis-docker/docker-compose.yml up --build -d
pip install -r examples/redis-docker/requirements.txt
python3 -u examples/redis-docker/stress_test.py --native-port 6379 --simd-port 6380
python3 examples/redis-docker/render_race_video.py
```

Or run the client inside Docker as well:

```bash
docker compose -f examples/redis-docker/docker-compose.yml --profile stress up --build
```

## Run Locally (without Docker)

```bash
gcc -shared -fPIC -O3 -march=native -funroll-loops -DSIMD_ZSET_BUILD_MODULE \
    -Ishims/redis -Iinclude shims/redis/simd_zset_module.c -o shims/redis/simd_zset.so -lm

redis-server --port 6398 --save "" --appendonly no --daemonize yes
redis-server --port 6399 --save "" --appendonly no --daemonize yes \
    --loadmodule "$PWD/shims/redis/simd_zset.so"

python3 -u examples/redis-docker/stress_test.py --native-port 6398 --simd-port 6399
python3 examples/redis-docker/render_race_video.py

redis-cli -p 6398 SHUTDOWN NOSAVE; redis-cli -p 6399 SHUTDOWN NOSAVE
```

## Official `redis-benchmark` A/B suite (no Python client in the measurement path)

`run_official_redis_bench.sh` preloads both servers with the same 1,000,000 players
(`player:000000000000` .. `player:000000999999`, matching `redis-benchmark -r 1000000`
`player:__rand_int__`), then runs the official `redis-benchmark` 8.0.2 against each server
(`-c 50 --threads 4 -n 200000`, median of 3 trials).

```bash
redis-server --port 6398 --save "" --appendonly no --daemonize yes
redis-server --port 6399 --save "" --appendonly no --daemonize yes \
    --loadmodule "$PWD/shims/redis/simd_zset.so"
examples/redis-docker/run_official_redis_bench.sh --native-port 6398 --simd-port 6399 --members 1000000
redis-cli -p 6398 SHUTDOWN NOSAVE; redis-cli -p 6399 SHUTDOWN NOSAVE
```

Options: `--native-port`, `--simd-port`, `--members` (default 1000000), `--requests`, `--clients`,
`--threads`, `--repeats`, `--skip-preload`. Full captured output: `official_redis_bench_output.txt`.

`memtier_benchmark` is not packaged in this host's apt repositories, so only `redis-benchmark` was run.

### Results (Redis 8.0.2, N = 1,000,000, host load average ~12 on 8 CPUs, so trials vary)

| Command | Pipeline | Vanilla req/s | Vanilla p50 / p99 ms | simd_zset req/s | simd p50 / p99 ms | simd/native |
|---|---|---:|---|---:|---|---:|
| ZADD (score update) | P=1 | 56,948 | 0.631 / 5.447 | 88,535 | 0.375 / 4.263 | 1.55x |
| ZRANK | P=1 | 49,801 | 0.439 / 6.615 | 72,516 | 0.327 / 5.487 | 1.46x |
| ZREVRANK | P=1 | 72,333 | 0.519 / 4.247 | 61,275 | 0.311 / 6.383 | 0.85x |
| ZRANGE 0 9 *(O(1) leftmost_leaf)* | P=1 | 72,385 | 0.255 / — | 66,335 (peak 99,256) | 0.271 / — | 0.92x |
| ZCOUNT 20000 50000 | P=1 | 72,333 | 0.279 / 5.479 | 88,417 | 0.343 / 4.479 | 1.22x |
| ZADD (score update) | P=32 | 88,456 | 14.607 / 39.903 | 263,158 | 4.103 / 15.063 | 2.98x |
| ZRANK | P=32 | 199,203 | 5.591 / 25.679 | 263,852 | 3.335 / 11.327 | 1.32x |
| ZREVRANK | P=32 | 158,856 | 6.423 / 26.783 | 264,550 | 5.759 / 12.911 | 1.67x |
| ZRANGE 0 9 *(O(1) leftmost_leaf)* | P=32 | 395,257 | 1.631 / — | 392,157 (peak 395,257) | 2.679 / — | 0.99x |
| ZCOUNT 20000 50000 | P=32 | 393,701 | 2.343 / 11.687 | 396,040 | 1.303 / 11.991 | 1.01x |

Pipelined latencies reported by `redis-benchmark` are per request and include time queued behind
the rest of the pipeline.

Batched commands (logical ops/s = requests/s x ops per request):

| Command | req/s | logical ops/s | p50 / p99 ms |
|---|---:|---:|---|
| native ZRANK (P=16) | 113,701 | 113,701 | 7.071 / 14.559 |
| native ZRANK (P=256) | 159,389 | 159,389 | 48.735 / 186.751 |
| SIMD.ZRANK (P=16) | 198,020 | 198,020 | 1.919 / 9.735 |
| SIMD.ZRANK (P=256) | 264,106 | 264,106 | 43.615 / 50.207 |
| SIMD.ZMRANK x16 (P=16) | 61,256 | 980,092 | 9.671 / 28.767 |
| native ZRANGE 500000 500000 (P=16) | 394,477 | 394,477 | 0.911 / 6.287 |
| native ZRANGE 500000 500000 (P=256) | 785,067 | 785,067 | 10.983 / 23.471 |
| SIMD.ZMSELECT x16 (P=16) | 88,261 | 1,412,180 | 7.327 / 18.335 |

`SIMD.ZMRANK x16` delivers 6.1x the logical rank lookups/s of native `ZRANK` at P=256 (8.6x at P=16).
`SIMD.ZMSELECT x16` delivers 1.8x the logical lookups/s of native `ZRANGE i i` at P=256 (3.6x at P=16).
`redis-benchmark` cannot send the same random index twice in one command, so the native single-index
baseline uses the fixed index `ZRANGE lb 500000 500000`; `SIMD.ZMSELECT` uses 16 random indices.

Memory at 1,000,000 members: `MEMORY USAGE lb` native 113.29 MiB (118.8 B/elem) vs simd_zset
56.83 MiB (59.6 B/elem), 1.99x smaller. Server RSS (including baseline): 135.88 vs 87.88 MiB.
