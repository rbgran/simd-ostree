# Redis 8 + `simd_zset` — Docker Setup & 1M-Player Live Leaderboard A/B Benchmark

This directory runs the `shims/redis` AVX-512 order-statistic B+Tree module inside a real
Redis 8 server and compares it head-to-head against vanilla Redis `ZSET` over real TCP/RESP.

### Supported Commands (10 total)
- **Drop-in Sorted Set:** `SIMD.ZADD`, `SIMD.ZREM`, `SIMD.ZSCORE`, `SIMD.ZRANK`, `SIMD.ZREVRANK`, `SIMD.ZCARD`, `SIMD.ZRANGE ... [WITHSCORES]`, `SIMD.ZCOUNT` (direct $O(\log N)$ B+Tree operations)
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
