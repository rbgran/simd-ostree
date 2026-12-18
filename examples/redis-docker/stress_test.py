#!/usr/bin/env python3
"""Live A/B stress test: Vanilla Redis 8 ZSET  vs  Redis 8 + simd_zset.so (AVX-512).

Real-world 1,000,000-player live leaderboard workload over real TCP/RESP.

  # two separate live redis-server 8 instances (default):
  python3 -u examples/redis-docker/stress_test.py --native-port 6398 --simd-port 6399

  # single server with simd_zset.so loaded (uses db 0 for native, db 1 for simd):
  python3 -u examples/redis-docker/stress_test.py --port 6399

Phases:
  1  Live correctness equivalence (12,000+ randomized ops across all 10 commands)
  2  Preload N=1,000,000 players & Server Memory Comparison (RSS + MEMORY USAGE)
  3  Part A: Apples-to-apples single-command & batched benchmarks at N=1,000,000
  4  Part B: Live 1M-player leaderboard race (120,000 logical ops, 3 trials) -> race_telemetry.json
"""
import argparse
import json
import os
import random
import sys
import threading
import time

import redis

HERE = os.path.dirname(os.path.abspath(__file__))


def P(*a):
    print(*a, flush=True)


def pct(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[k]


def norm(x):
    if isinstance(x, bytes):
        x = x.decode()
    if isinstance(x, list):
        return [norm(v) for v in x]
    if isinstance(x, str):
        try:
            return float(x)
        except ValueError:
            return x
    return x


def mod_names(r):
    out = []
    for m in r.module_list():
        n = m.get("name", m.get(b"name"))
        out.append(n.decode() if isinstance(n, bytes) else n)
    return out


class Side:
    def __init__(self, name, label, host, port, prefix):
        self.name = name
        self.label = label
        self.host = host
        self.port = port
        self.prefix = prefix
        self.db = 0
        self.r = redis.Redis(host=host, port=port, db=0, socket_timeout=180)

    def use_db(self, db):
        self.db = db
        self.r = redis.Redis(host=self.host, port=self.port, db=db, socket_timeout=180)

    def cmd(self, op):
        return self.prefix + op

    def server_version(self):
        return self.r.info("server").get("redis_version")


def proc_rss_bytes(side):
    pid = int(side.r.info("server")["process_id"])
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return int(side.r.info("memory")["used_memory_rss"])


# ---------------------------------------------------------------------------
# Phase 1: Live correctness equivalence across all 10 commands
# ---------------------------------------------------------------------------
def phase1(sides, ops, seed=2026):
    P("\n=== Phase 1: Live Correctness Equivalence (%d randomized ops, all 10 commands) ===" % ops)
    rnd = random.Random(seed)
    for s in sides:
        s.r.flushdb()
    keys = ["eq:a", "eq:b"]
    members = ["player:%04d" % i for i in range(300)] + ["alpha", "beta", "zz", "a b"]
    mism = 0
    checks = 0
    counts = {}
    samples = []

    def eq_val(a, b):
        if a == b:
            return True
        if isinstance(a, float) and isinstance(b, float):
            return abs(a - b) <= 1e-11 * max(1.0, abs(a))
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            return all(eq_val(x, y) for x, y in zip(a, b))
        return False

    def record(op, args, replies):
        nonlocal mism, checks
        counts[op] = counts.get(op, 0) + 1
        checks += 1
        if len(replies) == 2:
            a, b = replies
            if a[0] != b[0] or (a[0] == "ok" and not eq_val(a[1], b[1])):
                mism += 1
                if len(samples) < 10:
                    samples.append((op, args, replies))

    def run_same(op, *args):
        reps = []
        for s in sides:
            try:
                reps.append(("ok", norm(s.r.execute_command(s.cmd(op), *args))))
            except redis.ResponseError as e:
                reps.append(("err", str(e)))
        record(op, args, reps)

    for i in range(ops):
        k = rnd.choice(keys)
        c = rnd.random()
        if c < 0.28:
            args = [k]
            for _ in range(rnd.randint(1, 4)):
                sc = rnd.choice([
                    rnd.randint(-50, 50),
                    round(rnd.uniform(-1000, 1000), 3),
                    1500.0 + rnd.randint(0, 3) * 1e-9,
                ])
                args += [sc, rnd.choice(members)]
            run_same("ADD", *args)
        elif c < 0.36:
            run_same("REM", k, *[rnd.choice(members) for _ in range(rnd.randint(1, 3))])
        elif c < 0.45:
            run_same("SCORE", k, rnd.choice(members))
        elif c < 0.54:
            run_same("RANK", k, rnd.choice(members))
        elif c < 0.61:
            run_same("REVRANK", k, rnd.choice(members))
        elif c < 0.65:
            run_same("CARD", k)
        elif c < 0.76:
            a, b = rnd.randint(-20, 320), rnd.randint(-20, 320)
            if rnd.random() < 0.15:
                a, b = 0, -1
            if rnd.random() < 0.35:
                run_same("RANGE", k, a, b, "WITHSCORES")
            else:
                run_same("RANGE", k, a, b)
        elif c < 0.85:
            def bound():
                x = rnd.random()
                if x < 0.1:
                    return "-inf"
                if x < 0.2:
                    return "+inf"
                v = rnd.choice([rnd.randint(-60, 60), 1500.0 + rnd.randint(0, 3) * 1e-9])
                return ("(%s" % v) if rnd.random() < 0.3 else str(v)
            run_same("COUNT", k, bound(), bound())
        elif c < 0.93:
            batch = [rnd.choice(members) for _ in range(rnd.randint(1, 16))] + ["__missing__"]
            reps = []
            for s in sides:
                if s.name == "simd":
                    reps.append(("ok", norm(s.r.execute_command("SIMD.ZMRANK", k, *batch))))
                else:
                    p = s.r.pipeline(transaction=False)
                    for m in batch:
                        p.execute_command("ZRANK", k, m)
                    reps.append(("ok", norm(p.execute())))
            record("MRANK", (k, len(batch)), reps)
        else:
            idxs = [rnd.randint(-10, 320) for _ in range(rnd.randint(1, 16))]
            reps = []
            for s in sides:
                if s.name == "simd":
                    reps.append(("ok", norm(s.r.execute_command("SIMD.ZMSELECT", k, *idxs))))
                else:
                    p = s.r.pipeline(transaction=False)
                    for idx in idxs:
                        p.execute_command("ZRANGE", k, idx, idx)
                    raw = p.execute()
                    reps.append(("ok", [norm(x[0]) if x else None for x in raw]))
            record("MSELECT", (k, len(idxs)), reps)

    for k in keys:
        run_same("RANGE", k, 0, -1, "WITHSCORES")
        run_same("CARD", k)

    P("  ops by type: " + ", ".join("%s=%d" % kv for kv in sorted(counts.items())))
    if len(sides) == 2:
        P("  compared replies: %d   mismatches: %d" % (checks, mism))
        for smp in samples:
            P("   MISMATCH:", smp)
    for s in sides:
        s.r.flushdb()
    return {"ops": ops, "checks": checks if len(sides) == 2 else 0, "mismatches": mism}


# ---------------------------------------------------------------------------
# Realistic 1,000,000-player leaderboard generator & fast loader
# ---------------------------------------------------------------------------
def gen_leaderboard(N, seed=42):
    """Generate realistic ELO/leaderboard scores: 90% Gaussian(1500,450) + 10% heavy top tail up to 100k."""
    rnd = random.Random(seed)
    members = ["player:%07d" % i for i in range(N)]
    scores = [0.0] * N
    for i in range(N):
        if i % 10 == 0:
            sc = 2500.0 + min(97500.0, rnd.paretovariate(1.6) * 800.0)
        else:
            sc = rnd.gauss(1500.0, 450.0)
            if sc < 100.0:
                sc = 100.0 + rnd.uniform(0.0, 100.0)
        scores[i] = float(int(sc)) if (i % 20 == 0) else round(sc, 4)
    return members, scores


def load_leaderboard(side, key, members, scores, batch=2000):
    t0 = time.perf_counter()
    p = side.r.pipeline(transaction=False)
    n_cmds = 0
    for b in range(0, len(members), batch):
        args = [side.cmd("ADD"), key]
        end = min(b + batch, len(members))
        for i in range(b, end):
            args.append(scores[i])
            args.append(members[i])
        p.execute_command(*args)
        n_cmds += 1
        if n_cmds % 25 == 0:
            p.execute()
    p.execute()
    dt = time.perf_counter() - t0
    card = int(side.r.execute_command(side.cmd("CARD"), key))
    assert card == len(members), (side.name, card, len(members))
    return dt


def pick_zipf_player(rnd, N):
    """80% hot active players (first 10% of N), 20% cold tail."""
    if rnd.random() < 0.80:
        return rnd.randrange(max(1, N // 10))
    return rnd.randrange(N)


# ---------------------------------------------------------------------------
# Phase 2 & 3: Part A Single-Command Benchmarks + Memory at N=1,000,000
# ---------------------------------------------------------------------------
def run_pipelined(side, cmds, pipe):
    p = side.r.pipeline(transaction=False)
    lat = []
    n = 0
    t0 = time.perf_counter()
    t = t0
    for a in cmds:
        p.execute_command(*a)
        n += 1
        if n == pipe:
            p.execute()
            now = time.perf_counter()
            lat.append((now - t) * 1e6 / n)
            t = now
            n = 0
    if n:
        p.execute()
        lat.append((time.perf_counter() - t) * 1e6 / n)
    dt = time.perf_counter() - t0
    return dt, lat


def phase2_and_3(sides, N, pipe, members, scores):
    P("\n=== Phase 2: Preloading N=%s Players & Server Memory Comparison ===" % format(N, ","))
    mem_info = {}
    for s in sides:
        s.r.flushdb()
        time.sleep(0.3)
        rss_before = proc_rss_bytes(s)
        dt = load_leaderboard(s, "lb", members, scores)
        time.sleep(0.3)
        rss_after = proc_rss_bytes(s)
        mu = s.r.memory_usage("lb") or 0
        rss_delta = max(0, rss_after - rss_before)
        mem_info[s.name] = {
            "rss_total_mb": rss_after / 2**20,
            "rss_delta_mb": rss_delta / 2**20,
            "rss_b_per_elem": rss_delta / N,
            "mem_usage_mb": mu / 2**20,
            "mem_usage_b_per_elem": mu / N,
        }
        P("  %-22s loaded %s players in %5.2fs (%9.0f/s) | RSS delta=%6.2f MiB (%5.1f B/el) | MEMORY USAGE=%6.2f MiB (%5.1f B/el)" % (
            s.label, format(N, ","), dt, N / dt,
            rss_delta / 2**20, rss_delta / N, mu / 2**20, mu / N))
    if len(sides) == 2:
        a, b = mem_info["native"], mem_info["simd"]
        P("  Memory savings: RSS %.2fx smaller (%.1f vs %.1f B/elem) | MEMORY USAGE %.2fx smaller (%.1f vs %.1f B/elem)" % (
            a["rss_delta_mb"] / max(1e-6, b["rss_delta_mb"]), b["rss_b_per_elem"], a["rss_b_per_elem"],
            a["mem_usage_mb"] / max(1e-6, b["mem_usage_mb"]), b["mem_usage_b_per_elem"], a["mem_usage_b_per_elem"]))

    P("\n=== Phase 3 (Part A): Apples-to-Apples Benchmarks on N=%s Leaderboard (pipeline=%d) ===" % (
        format(N, ","), pipe))

    def build_cmds(kind, s, cnt):
        r2 = random.Random(101)
        Q = s.prefix
        out = []
        brackets = [(0, 1200), (1200, 1800), (1800, 2500), (2500, 10000), (10000, 100000)]
        for i in range(cnt):
            idx = pick_zipf_player(r2, N)
            m = members[idx]
            if kind == "ZADD (live update)":
                sc = round(max(0.0, scores[idx] + r2.uniform(-25.0, 25.0)), 4)
                out.append((Q + "ADD", "lb", sc, m))
            elif kind == "ZRANK (Zipfian)":
                out.append((Q + "RANK", "lb", m))
            elif kind == "ZRANGE top-10":
                out.append((Q + "RANGE", "lb", 0, 9))
            elif kind == "ZRANGE mid-100":
                base = N // 2 + (i % 1000)
                out.append((Q + "RANGE", "lb", base, base + 99))
            elif kind == "ZCOUNT (ELO tier)":
                lo, hi = brackets[i % len(brackets)]
                out.append((Q + "COUNT", "lb", lo, hi))
        return out

    single_kinds = [
        ("ZADD (live update)", 30000),
        ("ZRANK (Zipfian)", 40000),
        ("ZRANGE top-10", 20000),
        ("ZRANGE mid-100", 8000),
        ("ZCOUNT (ELO tier)", 30000),
    ]

    res = {s.name: {} for s in sides}
    for kind, cnt in single_kinds:
        for s in sides:
            cmds = build_cmds(kind, s, cnt)
            run_pipelined(s, cmds[: min(512, cnt)], pipe)
            dt, lat = run_pipelined(s, cmds, pipe)
            res[s.name][kind] = (cnt / dt, pct(lat, 0.5), pct(lat, 0.99))

    # Batched commands: 64-player lobby rank lookup & 16-percentile select
    n_lobbies = 600
    r_bat = random.Random(202)
    lobbies = [[members[pick_zipf_player(r_bat, N)] for _ in range(64)] for _ in range(n_lobbies)]
    for s in sides:
        if s.name == "simd":
            cmds = [("SIMD.ZMRANK", "lb", *lob) for lob in lobbies]
            dt, lat = run_pipelined(s, cmds, 16)
        else:
            cmds = [("ZRANK", "lb", m) for lob in lobbies for m in lob]
            dt, lat = run_pipelined(s, cmds, 128)
        logical = n_lobbies * 64
        res[s.name]["Lobby 64x rank (ZMRANK)"] = (logical / dt, pct(lat, 0.5), pct(lat, 0.99))

    n_snaps = 1500
    pct_idxs = [int(N * q) for q in (0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999)] + [0, 1, 2, 9, N - 1]
    for s in sides:
        if s.name == "simd":
            cmds = [("SIMD.ZMSELECT", "lb", *pct_idxs) for _ in range(n_snaps)]
            dt, lat = run_pipelined(s, cmds, 16)
        else:
            cmds = [("ZRANGE", "lb", idx, idx) for _ in range(n_snaps) for idx in pct_idxs]
            dt, lat = run_pipelined(s, cmds, 128)
        logical = n_snaps * len(pct_idxs)
        res[s.name]["16x Percentiles (ZMSELECT)"] = (logical / dt, pct(lat, 0.5), pct(lat, 0.99))

    hdr = "  %-28s" % "workload (N=1,000,000)"
    for s in sides:
        hdr += " | %-30s" % (s.label + " (ops/s)")
    if len(sides) == 2:
        hdr += " | simd/native"
    P(hdr)
    for nm in [k for k, _ in single_kinds] + ["Lobby 64x rank (ZMRANK)", "16x Percentiles (ZMSELECT)"]:
        line = "  %-28s" % nm
        vals = []
        for s in sides:
            ops_s, p50, p99 = res[s.name][nm]
            vals.append(ops_s)
            line += " | %10.0f  (p50=%5.1f p99=%6.1f)" % (ops_s, p50, p99)
        if len(sides) == 2:
            line += " | %7.2fx" % (vals[1] / vals[0])
        P(line)
    return mem_info, res


# ---------------------------------------------------------------------------
# Phase 4 (Part B): Live 1M-Player Leaderboard Race (exact same logical work)
# ---------------------------------------------------------------------------
def build_race_ticks(N, members, scores, ticks, seed=777):
    """Build ticks game ticks, each = 100 logical ops:
       - 16 live ZADD score updates (Zipfian active players)
       - 64-player match-lobby rank lookup (64 logical ops)
       - 16-point percentile/rank snapshot (16 logical ops)
       - 4 ELO tier ZCOUNT queries (4 logical ops)
    """
    rnd = random.Random(seed)
    pct_idxs = [int(N * q) for q in (0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999)] + [0, 1, 2, 9, N - 1]
    brackets = [(0, 1200), (1200, 1800), (1800, 2500), (2500, 100000)]
    out = []
    for _ in range(ticks):
        updates = []
        for _ in range(16):
            idx = pick_zipf_player(rnd, N)
            sc = round(max(0.0, scores[idx] + rnd.uniform(-30.0, 30.0)), 4)
            updates.append((sc, members[idx]))
        lobby = [members[pick_zipf_player(rnd, N)] for _ in range(64)]
        out.append((updates, lobby, pct_idxs, brackets))
    return out


def run_race_side(side, tick_data, ticks_per_pipe=8):
    total_logical = len(tick_data) * 100
    samples = []
    stop = threading.Event()
    prog = {"done": 0, "lat": []}
    t0 = time.perf_counter()
    mem0 = proc_rss_bytes(side) / 2**20

    def sampler():
        last_t, last_done = 0.0, 0
        while not stop.is_set():
            time.sleep(0.03)
            el = time.perf_counter() - t0
            d = prog["done"]
            lat = list(prog["lat"])
            recent = lat[-24:]
            samples.append({
                "elapsed_s": round(el, 4),
                "ops_done": d,
                "ops_per_sec": round((d - last_done) / max(1e-9, el - last_t), 1),
                "p99_us": round(pct(recent, 0.99), 2) if recent else 0.0,
                "mem_mb": round(mem0, 2),
            })
            last_t, last_done = el, d

    th = threading.Thread(target=sampler)
    th.start()

    p = side.r.pipeline(transaction=False)
    errs = 0
    t_batch = time.perf_counter()
    batch_logical = 0
    Q = side.prefix
    for ti, (updates, lobby, pct_idxs, brackets) in enumerate(tick_data):
        for sc, m in updates:
            p.execute_command(Q + "ADD", "lb", sc, m)
        if side.name == "simd":
            p.execute_command("SIMD.ZMRANK", "lb", *lobby)
            p.execute_command("SIMD.ZMSELECT", "lb", *pct_idxs)
        else:
            for m in lobby:
                p.execute_command("ZRANK", "lb", m)
            for idx in pct_idxs:
                p.execute_command("ZRANGE", "lb", idx, idx)
        for lo, hi in brackets:
            p.execute_command(Q + "COUNT", "lb", lo, hi)
        batch_logical += 100
        if (ti + 1) % ticks_per_pipe == 0 or ti + 1 == len(tick_data):
            reps = p.execute()
            errs += sum(isinstance(x, redis.ResponseError) for x in reps)
            now = time.perf_counter()
            prog["lat"].append((now - t_batch) * 1e6 / batch_logical)
            t_batch = now
            prog["done"] += batch_logical
            batch_logical = 0

    elapsed = time.perf_counter() - t0
    stop.set()
    th.join()
    mem_end = proc_rss_bytes(side) / 2**20
    mu_end = (side.r.memory_usage("lb") or 0) / 2**20
    card = int(side.r.execute_command(Q + "CARD", "lb"))
    lat = prog["lat"]

    samples.insert(0, {"elapsed_s": 0.0, "ops_done": 0, "ops_per_sec": 0.0, "p99_us": 0.0, "mem_mb": round(mem0, 2)})
    samples.append({
        "elapsed_s": round(elapsed, 4),
        "ops_done": total_logical,
        "ops_per_sec": round(total_logical / elapsed, 1),
        "p99_us": round(pct(lat, 0.99), 2),
        "mem_mb": round(mem_end, 2),
    })
    return {
        "label": side.label,
        "port": side.port,
        "elapsed_s": round(elapsed, 4),
        "logical_ops": total_logical,
        "ops_per_sec": round(total_logical / elapsed, 1),
        "p50_us": round(pct(lat, 0.5), 2),
        "p99_us": round(pct(lat, 0.99), 2),
        "mem_mb": round(mem_end, 2),
        "mem_usage_mb": round(mu_end, 2),
        "final_card": card,
        "errors": errs,
        "samples": samples,
    }


def phase4_race(sides, N, members, scores, ticks, repeats, path):
    P("\n=== Phase 4 (Part B): Live 1M-Player Leaderboard Race (%d ticks = %s logical ops, %d trials) ===" % (
        ticks, format(ticks * 100, ","), repeats))
    tick_data = build_race_ticks(N, members, scores, ticks)
    trials = []
    for tr in range(repeats):
        order = list(sides) if tr % 2 == 0 else list(reversed(sides))
        res = {}
        for s in order:
            res[s.name] = run_race_side(s, tick_data, ticks_per_pipe=8)
        if len(sides) == 2:
            sp = res["native"]["elapsed_s"] / res["simd"]["elapsed_s"]
            P("  Trial %d (order %s): vanilla=%.3fs (%8.0f ops/s, RSS=%.1f MiB) | simd=%.3fs (%8.0f ops/s, RSS=%.1f MiB) | speedup=%.2fx" % (
                tr + 1, "->".join(s.name for s in order),
                res["native"]["elapsed_s"], res["native"]["ops_per_sec"], res["native"]["mem_mb"],
                res["simd"]["elapsed_s"], res["simd"]["ops_per_sec"], res["simd"]["mem_mb"], sp))
            trials.append((sp, res))
        else:
            s = sides[0]
            P("  Trial %d: %s=%.3fs (%8.0f ops/s)" % (tr + 1, s.name, res[s.name]["elapsed_s"], res[s.name]["ops_per_sec"]))
            trials.append((1.0, res))

    trials.sort(key=lambda x: x[0])
    chosen_sp, chosen_res = trials[len(trials) // 2]
    if len(sides) == 2:
        P("  Selected median trial for telemetry: %.2fx speedup (%.3fs vs %.3fs)" % (
            chosen_sp, chosen_res["simd"]["elapsed_s"], chosen_res["native"]["elapsed_s"]))

    tele = {
        "workload": "1M-Player Live Leaderboard: Score Updates + Lobby Rank Batches + Percentile/Tier Queries",
        "members": N,
        "ticks": ticks,
        "total_commands": ticks * 100,
        "pipeline": 8,
        "trials_speedups": [round(x[0], 3) for x in trials],
        "speedup_native_over_simd": round(chosen_sp, 3),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "sides": chosen_res,
    }
    with open(path, "w") as f:
        json.dump(tele, f, indent=1)
    P("  Wrote telemetry -> %s" % path)
    return tele


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--native-host", default=None)
    ap.add_argument("--simd-host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--native-port", type=int, default=None)
    ap.add_argument("--simd-port", type=int, default=None)
    ap.add_argument("--mode", choices=["native", "simd", "both"], default="both")
    ap.add_argument("--keys", type=int, default=1000000, help="leaderboard player count (default 1,000,000)")
    ap.add_argument("--ops", type=int, default=12000, help="correctness ops across all 10 commands (default 12,000)")
    ap.add_argument("--pipeline", type=int, default=128)
    ap.add_argument("--race-ticks", type=int, default=2000, help="live game ticks (100 logical ops/tick, default 2000)")
    ap.add_argument("--race-repeats", type=int, default=3)
    ap.add_argument("--telemetry", default=os.path.join(HERE, "race_telemetry.json"))
    ap.add_argument("--skip-race", action="store_true")
    a = ap.parse_args()

    if a.port is not None:
        nport = a.native_port or a.port
        sport = a.simd_port or a.port
    else:
        nport = a.native_port or 6398
        sport = a.simd_port or 6399
    nhost = a.native_host or a.host
    shost = a.simd_host or a.host

    native = Side("native", "Vanilla Redis ZSET", nhost, nport, "Z")
    simd = Side("simd", "Redis + simd_zset", shost, sport, "SIMD.Z")
    sides = {"both": [native, simd], "native": [native], "simd": [simd]}[a.mode]

    if a.mode == "both" and (nhost, nport) == (shost, sport):
        native.use_db(0)
        simd.use_db(1)

    P("Redis 8 A/B Stress Test  mode=%s  N=%s players" % (a.mode, format(a.keys, ",")))
    for s in sides:
        s.r.ping()
        P("  %-20s %s:%d  redis_version=%s  modules=%s" % (s.label, s.host, s.port, s.server_version(), mod_names(s.r)))
    if any(s is simd for s in sides) and "simd_zset" not in mod_names(simd.r):
        P("ERROR: simd_zset module is not loaded on %s:%d" % (shost, sport))
        sys.exit(2)

    t0 = time.perf_counter()
    r1 = phase1(sides, a.ops)
    members, scores = gen_leaderboard(a.keys)
    phase2_and_3(sides, a.keys, a.pipeline, members, scores)
    tele = None
    if not a.skip_race:
        tele = phase4_race(sides, a.keys, members, scores, a.race_ticks, a.race_repeats, a.telemetry)

    for s in sides:
        s.r.flushdb()

    race_errs = sum(v["errors"] for v in tele["sides"].values()) if tele else 0
    ok = r1["mismatches"] == 0 and race_errs == 0
    P("\n=== Summary: correctness mismatches=%d, race errors=%d, total %.1fs -> %s ===" % (
        r1["mismatches"], race_errs, time.perf_counter() - t0, "PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
