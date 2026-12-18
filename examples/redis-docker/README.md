# Redis 8 + `simd_zset` — Docker setup and live A/B stress test

This directory runs the `shims/redis` module (`SIMD.ZADD`, `SIMD.ZREM`, `SIMD.ZSCORE`,
`SIMD.ZRANK`, `SIMD.ZREVRANK`, `SIMD.ZCARD`, `SIMD.ZRANGE`, `SIMD.ZCOUNT`) inside a real
Redis 8 server and compares it against vanilla Redis `ZSET` over TCP/RESP with a Python client.

| File | Purpose |
|---|---|
| `Dockerfile` | Multi-stage: `gcc:14` builds `simd_zset.so` (AVX-512), then `redis:8-bookworm` loads it |
| `docker-compose.yml` | `redis-native` (vanilla `redis:8`, host port 6379) + `redis-simd` (Redis 8 + module, host port 6380) + optional `stress-test` profile |
| `stress_test.py` | Live correctness, throughput/latency, multi-thread, memory and race phases |
| `render_race_video.py` | Renders `redis_race.mp4` (1280x720, 30 fps H.264) and `redis_race.gif` (960x540) from `race_telemetry.json` |
| `race_telemetry.json` | Timestamped progress samples of the recorded A/B race |

## Docker (any AVX-512 host)

```bash
docker compose -f examples/redis-docker/docker-compose.yml up --build -d
pip install -r examples/redis-docker/requirements.txt
python3 examples/redis-docker/stress_test.py --native-port 6379 --simd-port 6380
python3 examples/redis-docker/render_race_video.py
```

Or run the client in a container as well:

```bash
docker compose -f examples/redis-docker/docker-compose.yml --profile stress up --build
```

## Without Docker (local redis-server 8)

```bash
sudo apt-get install -y redis-server          # Redis 8.x
pip install -r examples/redis-docker/requirements.txt   # or: uv pip install --system redis

gcc -shared -fPIC -O3 -march=native -funroll-loops -DSIMD_ZSET_BUILD_MODULE \
    -Ishims/redis -Iinclude shims/redis/simd_zset_module.c -o shims/redis/simd_zset.so -lm

redis-server --port 6398 --save "" --appendonly no --daemonize yes                       # vanilla
redis-server --port 6399 --save "" --appendonly no --daemonize yes \
    --loadmodule "$PWD/shims/redis/simd_zset.so"                                        # with simd_zset

redis-cli -p 6399 MODULE LIST        # should list simd_zset
python3 -u examples/redis-docker/stress_test.py --native-port 6398 --simd-port 6399
python3 examples/redis-docker/render_race_video.py

redis-cli -p 6398 SHUTDOWN NOSAVE; redis-cli -p 6399 SHUTDOWN NOSAVE
```

## Client options

```
--mode native|simd|both     which side(s) to run (default both)
--port P                    one server that has the module loaded: native ZSET and SIMD.Z* on the same instance
--native-port / --simd-port separate servers (defaults 6398 / 6399; ignored-by-default when --port is given)
--host / --native-host / --simd-host
--keys N                    members preloaded for the benchmarks (default 200000)
--ops N                     randomized correctness operations (default 12000)
--threads T                 worker threads in the multi-threaded phase (default 8)
--pipeline D                pipeline depth (default 128)
--race-keys N               members in the race workload (default 300000)
--telemetry PATH            where to write race_telemetry.json
```

Phases:

1. **Correctness** — the same randomized command stream (inserts, score updates, removals, scores,
   ranks, reverse ranks, cardinality, ranges with negative indexes, counts with `(` exclusive and
   ±inf bounds) is sent to native `ZSET` and `SIMD.Z*`; every reply is compared.
2. **Throughput + latency** — unpipelined and pipelined (`--pipeline`) runs, ops/s and p50/p95/p99.
3. **Multi-threaded stress** — `--threads` clients with pipelined mixed traffic, then final
   `ZCARD` and rank/revrank spot checks against `ZRANGE` order.
4. **Memory** — redis-server RSS delta after loading one sorted set. (`simd_zset` allocates with
   libc `malloc`, which Redis `INFO memory` / `MEMORY USAGE` jemalloc accounting does not see,
   and the module has no `mem_usage` callback, so RSS is the comparable figure.)
5. **Race** — pipelined bulk `ZADD` load (1,000 score/member pairs per command) interleaved with
   `ZRANK`/`ZSCORE` lookups, sampled every 50 ms into `race_telemetry.json`.

## Known limitations (measured live)

- `SIMD.ZRANGE` and `SIMD.ZCOUNT` currently materialize and re-sort the full ordering on every
  call, so they are orders of magnitude slower than native Redis for large sets. Point lookups
  (`ZRANK`, `ZREVRANK`, `ZSCORE`) and writes are competitive or faster.
- The module's RDB/AOF callbacks are stubs: do not rely on persistence for `SIMD.Z*` keys.
- `SIMD.ZRANGE` returns members only (no `WITHSCORES`).
