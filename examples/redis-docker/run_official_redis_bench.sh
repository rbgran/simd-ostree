#!/usr/bin/env bash
# Official redis-benchmark A/B: Vanilla Redis 8 ZSET vs Redis 8 + simd_zset.so (SIMD.Z*)
# No Python client in the measurement path: redis-benchmark itself generates and parses traffic.
#
#   examples/redis-docker/run_official_redis_bench.sh [--native-port 6398] [--simd-port 6399] \
#       [--members 1000000] [--requests 200000] [--clients 50] [--threads 4] [--repeats 3] [--skip-preload]
#
# Preload (not timed by redis-benchmark) uses redis-cli --pipe with multi-pair ZADDs.
set -euo pipefail

NATIVE_PORT=6398
SIMD_PORT=6399
MEMBERS=1000000
REQUESTS=200000
CLIENTS=50
THREADS=4
REPEATS=3
SKIP_PRELOAD=0
HOST=127.0.0.1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --native-port) NATIVE_PORT="$2"; shift 2 ;;
    --simd-port) SIMD_PORT="$2"; shift 2 ;;
    --members) MEMBERS="$2"; shift 2 ;;
    --requests) REQUESTS="$2"; shift 2 ;;
    --clients) CLIENTS="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --skip-preload) SKIP_PRELOAD=1; shift ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

command -v redis-benchmark >/dev/null || { echo "redis-benchmark not found" >&2; exit 1; }
echo "redis-benchmark: $(redis-benchmark --version)"
echo "vanilla Redis:   $(redis-cli -h "$HOST" -p "$NATIVE_PORT" INFO server | awk -F: '/^redis_version/{gsub(/\r/,"");print $2}') on port $NATIVE_PORT"
echo "simd Redis:      $(redis-cli -h "$HOST" -p "$SIMD_PORT" INFO server | awk -F: '/^redis_version/{gsub(/\r/,"");print $2}') on port $SIMD_PORT, modules: $(redis-cli -h "$HOST" -p "$SIMD_PORT" MODULE LIST | awk '/^name$/{getline; printf "%s ", $0}')"
echo "system load: $(cut -d' ' -f1-3 /proc/loadavg)  cpus=$(nproc)"
if command -v memtier_benchmark >/dev/null; then
  echo "memtier_benchmark: $(memtier_benchmark --version | head -1)"
else
  echo "memtier_benchmark: not installed (not in apt on this host) -> redis-benchmark only"
fi

# ---------------------------------------------------------------- preload
# Score model (deterministic seed): 90% of players bell-shaped around 1500 in [0, 3000),
# 10% heavy top tail in [3000, 100000); 4-decimal scores.
gen_preload() {
  local cmd="$1"
  awk -v n="$MEMBERS" -v cmd="$cmd" 'BEGIN {
    srand(42); batch = 1000;
    for (b = 0; b < n; b += batch) {
      e = b + batch; if (e > n) e = n; cnt = e - b;
      printf "*%d\r\n$%d\r\n%s\r\n$2\r\nlb\r\n", 2 + 2 * cnt, length(cmd), cmd;
      for (i = b; i < e; i++) {
        if (i % 10 == 0) { u = rand(); if (u < 1e-9) u = 1e-9; sc = 3000 + 97000 * (1 - u) ^ 2.2; }
        else { g = 0; for (k = 0; k < 6; k++) g += rand(); sc = 1500 + (g - 3) * 260; if (sc < 0) sc = 0; }
        s = sprintf("%.4f", sc);
        printf "$%d\r\n%s\r\n$19\r\nplayer:%012d\r\n", length(s), s, i;
      }
    }
  }'
}

if [[ "$SKIP_PRELOAD" -eq 0 ]]; then
  echo
  printf '=== Preloading %d players (player:000000000000 .. player:%012d) into both servers ===\n' "$MEMBERS" "$((MEMBERS-1))"
  redis-cli -h "$HOST" -p "$NATIVE_PORT" FLUSHALL >/dev/null
  redis-cli -h "$HOST" -p "$SIMD_PORT" FLUSHALL >/dev/null
  t0=$(date +%s.%N); gen_preload ZADD | redis-cli -h "$HOST" -p "$NATIVE_PORT" --pipe >/dev/null; t1=$(date +%s.%N)
  gen_preload SIMD.ZADD | redis-cli -h "$HOST" -p "$SIMD_PORT" --pipe >/dev/null; t2=$(date +%s.%N)
  awk -v a="$t0" -v b="$t1" -v c="$t2" 'BEGIN {printf "  preload: native %.2fs, simd %.2fs\n", b-a, c-b}'
fi
NCARD=$(redis-cli -h "$HOST" -p "$NATIVE_PORT" ZCARD lb)
SCARD=$(redis-cli -h "$HOST" -p "$SIMD_PORT" SIMD.ZCARD lb)
echo "  ZCARD lb: native=$NCARD simd=$SCARD"
[[ "$NCARD" == "$MEMBERS" && "$SCARD" == "$MEMBERS" ]] || { echo "preload mismatch" >&2; exit 1; }
echo "  member format check: ZSCORE player:000000999999 native=$(redis-cli -h "$HOST" -p "$NATIVE_PORT" ZSCORE lb player:000000999999) simd=$(redis-cli -h "$HOST" -p "$SIMD_PORT" SIMD.ZSCORE lb player:000000999999)"

NMU=$(redis-cli -h "$HOST" -p "$NATIVE_PORT" MEMORY USAGE lb)
SMU=$(redis-cli -h "$HOST" -p "$SIMD_PORT" MEMORY USAGE lb)
rss_of() { local pid; pid=$(redis-cli -h "$HOST" -p "$1" INFO server | awk -F: '/^process_id/{gsub(/\r/,"");print $2}'); awk '/^VmRSS/{print $2*1024}' "/proc/$pid/status"; }
NRSS=$(rss_of "$NATIVE_PORT"); SRSS=$(rss_of "$SIMD_PORT")
echo "  ZCOUNT lb 20000 50000: native=$(redis-cli -h "$HOST" -p "$NATIVE_PORT" ZCOUNT lb 20000 50000) simd=$(redis-cli -h "$HOST" -p "$SIMD_PORT" SIMD.ZCOUNT lb 20000 50000)"

declare -A RES
RPS=0; P50=0; P99=0; ALL_RPS=""

# run_bench <port> <pipeline> <cmd...> ; median of REPEATS by requests/s
run_bench() {
  local port="$1" pipe="$2"; shift 2
  local rows=()
  for ((i = 0; i < REPEATS; i++)); do
    local line
    line=$(redis-benchmark -h "$HOST" -p "$port" -c "$CLIENTS" --threads "$THREADS" -n "$REQUESTS" \
             -P "$pipe" -r "$MEMBERS" --csv --precision 3 "$@" 2>/dev/null | tail -1)
    rows+=("$(echo "$line" | awk -F, '{gsub(/"/,""); print $2, $5, $7}')")
  done
  read -r RPS P50 P99 < <(printf '%s\n' "${rows[@]}" | sort -g -k1,1 | awk -v m=$(( (REPEATS + 1) / 2 )) 'NR==m')
  ALL_RPS=$(printf '%s\n' "${rows[@]}" | awk '{printf "%s%.0f", (NR>1?"/":""), $1}')
}

record() { # section name side pipeline
  RES["$1|$2|$3"]="$RPS $P50 $P99"
  printf "    %-6s %-30s P=%-3s %12.0f req/s  p50=%7.3f ms  p99=%7.3f ms   (trials %s)\n" "$3" "$2" "$4" "$RPS" "$P50" "$P99" "$ALL_RPS"
}

echo
echo "=== redis-benchmark -c $CLIENTS --threads $THREADS -n $REQUESTS -r $MEMBERS, median of $REPEATS trials ==="
for PP in 1 32; do
  if [[ $PP == 1 ]]; then SEC="unpipelined"; else SEC="pipelined"; fi
  echo "--- $SEC (-P $PP) ---"
  for side in native simd; do
    if [[ $side == native ]]; then PORT=$NATIVE_PORT; Z=Z; else PORT=$SIMD_PORT; Z=SIMD.Z; fi
    run_bench $PORT $PP ${Z}ADD lb __rand_int__ player:__rand_int__;     record $SEC "ZADD (score update)" $side $PP
    run_bench $PORT $PP ${Z}RANK lb player:__rand_int__;                 record $SEC "ZRANK" $side $PP
    run_bench $PORT $PP ${Z}REVRANK lb player:__rand_int__;              record $SEC "ZREVRANK" $side $PP
    run_bench $PORT $PP ${Z}RANGE lb 0 9;                                record $SEC "ZRANGE 0 9" $side $PP
    run_bench $PORT $PP ${Z}COUNT lb 20000 50000;                        record $SEC "ZCOUNT 20000 50000" $side $PP
  done
done

MRANK_ARGS=(); MSEL_ARGS=()
for ((k = 0; k < 16; k++)); do MRANK_ARGS+=("player:__rand_int__"); MSEL_ARGS+=("__rand_int__"); done

echo "--- batched AVX-512 commands vs native single-op commands ---"
# native single-op commands on the vanilla server; SIMD.* batches on the simd server.
# (Plain ZRANK/ZRANGE on the simd server would hit the module-typed key -> WRONGTYPE.)
for PP in 16 256; do
  run_bench $NATIVE_PORT $PP ZRANK lb player:__rand_int__;   record batched "ZRANK|P=$PP" native $PP
  run_bench $NATIVE_PORT $PP ZRANGE lb 500000 500000;        record batched "ZRANGE i i|P=$PP" native $PP
done
run_bench $SIMD_PORT 16 SIMD.ZMRANK lb "${MRANK_ARGS[@]}";    record batched "SIMD.ZMRANK x16" simd 16
run_bench $SIMD_PORT 16 SIMD.ZMSELECT lb "${MSEL_ARGS[@]}";   record batched "SIMD.ZMSELECT x16" simd 16
for PP in 16 256; do
  run_bench $SIMD_PORT $PP SIMD.ZRANK lb player:__rand_int__;  record batched "SIMD.ZRANK|P=$PP" simd $PP
done

# ---------------------------------------------------------------- summary
echo
echo "================ SUMMARY (median of $REPEATS trials, $MEMBERS members) ================"
printf "  %-24s | %-30s | %-30s | %s\n" "" "  Vanilla Redis 8 ZSET" "  Redis 8 + simd_zset" "simd/native"
printf "  %-24s | %11s %8s %8s | %11s %8s %8s |\n" "command" "req/s" "p50 ms" "p99 ms" "req/s" "p50 ms" "p99 ms"
for SEC in unpipelined pipelined; do
  if [[ $SEC == unpipelined ]]; then echo "-- Unpipelined -P 1 (latency) --"; else echo "-- Pipelined -P 32 (throughput) --"; fi
  for name in "ZADD (score update)" "ZRANK" "ZREVRANK" "ZRANGE 0 9" "ZCOUNT 20000 50000"; do
    n="${RES[$SEC|$name|native]}"; s="${RES[$SEC|$name|simd]}"
    awk -v name="$name" -v n="$n" -v s="$s" 'BEGIN { split(n,a," "); split(s,b," ");
      printf "  %-24s | %11.0f %8.3f %8.3f | %11.0f %8.3f %8.3f | %6.2fx\n", name, a[1], a[2], a[3], b[1], b[2], b[3], b[1]/a[1] }'
  done
done
echo "-- Batched AVX-512 vs native (logical ops/s = requests/s x ops per request) --"
printf "  %-40s | %11s %13s %8s %8s\n" "command" "req/s" "logical ops/s" "p50 ms" "p99 ms"
show() { awk -v lab="$1" -v v="$2" -v f="$3" 'BEGIN { split(v,a," "); printf "  %-40s | %11.0f %13.0f %8.3f %8.3f\n", lab, a[1], a[1]*f, a[2], a[3] }'; }
show "native ZRANK (P=16)" "${RES[batched|ZRANK|P=16|native]}" 1
show "native ZRANK (P=256)" "${RES[batched|ZRANK|P=256|native]}" 1
show "simd   SIMD.ZRANK (P=16)" "${RES[batched|SIMD.ZRANK|P=16|simd]}" 1
show "simd   SIMD.ZRANK (P=256)" "${RES[batched|SIMD.ZRANK|P=256|simd]}" 1
show "simd   SIMD.ZMRANK x16 (P=16)" "${RES[batched|SIMD.ZMRANK x16|simd]}" 16
show "native ZRANGE i i (P=16)" "${RES[batched|ZRANGE i i|P=16|native]}" 1
show "native ZRANGE i i (P=256)" "${RES[batched|ZRANGE i i|P=256|native]}" 1
show "simd   SIMD.ZMSELECT x16 (P=16)" "${RES[batched|SIMD.ZMSELECT x16|simd]}" 16
echo "-- Memory at $MEMBERS members --"
awk -v a="$NMU" -v b="$SMU" -v c="$NRSS" -v d="$SRSS" -v n="$MEMBERS" 'BEGIN {
  printf "  MEMORY USAGE lb : native %.2f MiB (%.1f B/elem) | simd %.2f MiB (%.1f B/elem) | native/simd %.2fx\n", a/1048576, a/n, b/1048576, b/n, a/b;
  printf "  server RSS      : native %.2f MiB            | simd %.2f MiB            | native/simd %.2fx  (includes server baseline)\n", c/1048576, d/1048576, c/d }'
