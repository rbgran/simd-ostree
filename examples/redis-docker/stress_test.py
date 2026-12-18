#!/usr/bin/env python3
"""Live A/B stress test: vanilla Redis 8 ZSET  vs  Redis 8 + simd_zset.so (SIMD.Z*).

Talks to real redis-server instances over TCP/RESP with redis-py.

  # two servers (default): vanilla on 6398, simd_zset loaded on 6399
  python3 examples/redis-docker/stress_test.py --native-port 6398 --simd-port 6399

  # one server that has the module loaded (native ZSET and SIMD.Z* side by side)
  python3 examples/redis-docker/stress_test.py --port 6399

Phases
  1  correctness equivalence (randomized ZADD/ZREM/ZSCORE/ZRANK/ZREVRANK/ZCARD/ZRANGE/ZCOUNT)
  2  single-client unpipelined + pipelined throughput and latency (p50/p95/p99)
  3  multi-threaded pipelined mixed stress + final consistency check
  4  server memory comparison (INFO memory deltas)
  5  A/B race (bulk ZADD load + ZRANK/ZSCORE lookups) -> race_telemetry.json
"""
import argparse
import json
import os
import platform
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
        return float("nan")
    s = sorted(xs)
    k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[k]


def norm(x):
    """Normalize replies so native ZSET and SIMD.Z* replies compare equal."""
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
        self.name, self.label, self.host, self.port, self.prefix = name, label, host, port, prefix
        self.r = redis.Redis(host=host, port=port, db=0, socket_timeout=120)
        self.db = 0

    def use_db(self, db):
        """When both sides share one server, keep them in separate logical DBs."""
        self.db = db
        self.r = redis.Redis(host=self.host, port=self.port, db=db, socket_timeout=120)

    def cmd(self, op):
        return self.prefix + op

    def server_version(self):
        return self.r.info("server").get("redis_version")


# ----------------------------------------------------------------------------- phase 1
def phase1(sides, ops, seed=1234):
    P("\n=== Phase 1: live correctness equivalence (%d randomized ops) ===" % ops)
    rnd = random.Random(seed)
    for s in sides:
        s.r.flushdb()
    keys = ["eq:a", "eq:b"]
    members = ["m%04d" % i for i in range(300)] + ["alpha", "beta", "zz", "a b"]
    mism = 0
    checks = 0
    counts = {}
    samples = []

    def run(op, *args):
        nonlocal mism, checks
        counts[op] = counts.get(op, 0) + 1
        replies = []
        for s in sides:
            try:
                replies.append(("ok", norm(s.r.execute_command(s.cmd(op), *args))))
            except redis.ResponseError as e:
                replies.append(("err", str(e)))
        checks += 1
        if len(replies) == 2 and replies[0] != replies[1]:
            a, b = replies
            same = False
            if a[0] == b[0] == "ok" and isinstance(a[1], float) and isinstance(b[1], float):
                same = abs(a[1] - b[1]) <= 1e-12 * max(1.0, abs(a[1]))
            if not same:
                mism += 1
                if len(samples) < 10:
                    samples.append((op, args, replies))

    for i in range(ops):
        k = rnd.choice(keys)
        c = rnd.random()
        if c < 0.30:
            args = [k]
            for _ in range(rnd.randint(1, 4)):
                sc = rnd.choice([rnd.randint(-50, 50), round(rnd.uniform(-1000, 1000), 3), rnd.uniform(-1, 1)])
                args += [sc, rnd.choice(members)]
            run("ADD", *args)
        elif c < 0.40:
            run("REM", k, *[rnd.choice(members) for _ in range(rnd.randint(1, 3))])
        elif c < 0.52:
            run("SCORE", k, rnd.choice(members))
        elif c < 0.66:
            run("RANK", k, rnd.choice(members))
        elif c < 0.76:
            run("REVRANK", k, rnd.choice(members))
        elif c < 0.80:
            run("CARD", k)
        elif c < 0.92:
            a, b = rnd.randint(-20, 320), rnd.randint(-20, 320)
            if rnd.random() < 0.2:
                a, b = 0, -1
            run("RANGE", k, a, b)
        else:
            def bound():
                x = rnd.random()
                if x < 0.1:
                    return "-inf"
                if x < 0.2:
                    return "+inf"
                v = rnd.randint(-60, 60)
                return ("(%d" % v) if rnd.random() < 0.3 else str(v)
            run("COUNT", k, bound(), bound())
    for k in keys:
        run("RANGE", k, 0, -1)
        run("CARD", k)
    P("  ops by type: " + ", ".join("%s=%d" % kv for kv in sorted(counts.items())))
    if len(sides) == 2:
        P("  compared replies: %d   mismatches: %d" % (checks, mism))
        for smp in samples:
            P("   MISMATCH", smp)
    else:
        P("  single mode (%s): %d ops executed" % (sides[0].name, ops))
    for s in sides:
        s.r.flushdb()
    return {"ops": ops, "checks": checks if len(sides) == 2 else 0, "mismatches": mism}


# ----------------------------------------------------------------------------- loading
def load(side, key, members, scores, batch=1000):
    p = side.r.pipeline(transaction=False)
    for b in range(0, len(members), batch):
        args = [side.cmd("ADD"), key]
        for i in range(b, min(b + batch, len(members))):
            args += [scores[i], members[i]]
        p.execute_command(*args)
    p.execute()
    return int(side.r.execute_command(side.cmd("CARD"), key))


# ----------------------------------------------------------------------------- phase 2
def run_ops(side, cmds, pipe, lat):
    r = side.r
    t0 = time.perf_counter()
    if pipe <= 1:
        for a in cmds:
            t = time.perf_counter()
            r.execute_command(*a)
            lat.append((time.perf_counter() - t) * 1e6)
    else:
        p = r.pipeline(transaction=False)
        n = 0
        t = time.perf_counter()
        for a in cmds:
            p.execute_command(*a)
            n += 1
            if n == pipe:
                p.execute()
                now = time.perf_counter()
                lat.append((now - t) * 1e6 / pipe)
                t = now
                n = 0
        if n:
            p.execute()
            lat.append((time.perf_counter() - t) * 1e6 / n)
    return time.perf_counter() - t0


SLOW = {"ZRANGE top-10", "ZRANGE mid-100", "ZCOUNT"}


def phase2(sides, N, pipe):
    P("\n=== Phase 2: single-client throughput + latency, N=%d members, pipeline=%d ===" % (N, pipe))
    rnd = random.Random(7)
    members = ["member:%08d" % i for i in range(N)]
    scores = [rnd.uniform(-1e6, 1e6) for _ in range(N)]
    results = {}
    for s in sides:
        s.r.flushdb()
        t = time.perf_counter()
        card = load(s, "bench", members, scores)
        dt = time.perf_counter() - t
        results.setdefault(s.name, {})["bulk_load"] = (N / dt, None, None, None)
        assert card == N, (s.name, card)

    def mk(kind, s, cnt):
        r2 = random.Random(99)
        Q = s.prefix
        out = []
        for i in range(cnt):
            m = members[r2.randrange(N)]
            if kind == "ZRANK":
                out.append((Q + "RANK", "bench", m))
            elif kind == "ZREVRANK":
                out.append((Q + "REVRANK", "bench", m))
            elif kind == "ZSCORE":
                out.append((Q + "SCORE", "bench", m))
            elif kind == "ZRANGE top-10":
                out.append((Q + "RANGE", "bench", 0, 9))
            elif kind == "ZRANGE mid-100":
                out.append((Q + "RANGE", "bench", N // 2, N // 2 + 99))
            elif kind == "ZCOUNT":
                lo = r2.uniform(-1e6, 5e5)
                out.append((Q + "COUNT", "bench", lo, lo + 5e5))
            elif kind == "mixed ZADD+ZRANK":
                if i % 2:
                    out.append((Q + "ADD", "bench", r2.uniform(-1e6, 1e6), m))
                else:
                    out.append((Q + "RANK", "bench", m))
            elif kind == "mixed ZADD/ZREM/ZRANK":
                j = i % 10
                if j < 2:
                    out.append((Q + "REM", "bench", m))
                elif j < 4:
                    out.append((Q + "ADD", "bench", r2.uniform(-1e6, 1e6), m))
                else:
                    out.append((Q + "RANK", "bench", m))
        return out

    plan = []
    for kind in ["ZRANK", "ZRANGE top-10", "mixed ZADD+ZRANK"]:
        plan.append(("unpipelined", kind, 1))
    for kind in ["ZRANK", "ZREVRANK", "ZSCORE", "ZRANGE top-10", "ZRANGE mid-100", "ZCOUNT",
                 "mixed ZADD+ZRANK", "mixed ZADD/ZREM/ZRANK"]:
        plan.append(("pipelined", kind, pipe))

    for mode, kind, pp in plan:
        for s in sides:
            if pp == 1:
                cnt = 200 if kind in SLOW else 3000
            else:
                cnt = 200 if (kind in SLOW and s.prefix) else 40000
            cmds = mk(kind, s, cnt)
            lat = []
            run_ops(s, cmds[: min(len(cmds), 200)], pp, [])
            dt = run_ops(s, cmds, pp, lat)
            results[s.name]["%s %s" % (mode, kind)] = (cnt / dt, pct(lat, .5), pct(lat, .95), pct(lat, .99))

    names = ["bulk_load"] + ["%s %s" % (m, k) for m, k, _ in plan]
    hdr = "  %-32s" % "workload"
    for s in sides:
        hdr += " | %-38s" % (s.label + ": ops/s   p50/p95/p99 us")
    if len(sides) == 2:
        hdr += " | simd/native"
    P(hdr)
    for nm in names:
        line = "  %-32s" % nm
        vals = []
        for s in sides:
            ops, p50, p95, p99 = results[s.name][nm]
            vals.append(ops)
            if p50 is None:
                line += " | %10.0f  (%.2fs for %d members)      " % (ops, N / ops, N)
            else:
                line += " | %10.0f   %7.1f/%7.1f/%7.1f      " % (ops, p50, p95, p99)
        if len(sides) == 2:
            line += " | %6.2fx" % (vals[1] / vals[0])
        P(line)
    P("  note: latency is per command (client round trip); pipelined latency = pipeline round trip / depth.")
    P("  note: SIMD.ZRANGE / SIMD.ZCOUNT counts are capped (200) because they currently materialize the full ordering.")
    for s in sides:
        s.r.flushdb()
    return results


# ----------------------------------------------------------------------------- phase 3
def phase3(sides, N, threads, pipe, ops_per_thread):
    P("\n=== Phase 3: multi-threaded stress: %d threads x %d pipelined (depth %d) mixed ops, N=%d ===" % (
        threads, ops_per_thread, pipe, N))
    rnd = random.Random(42)
    members = ["member:%08d" % i for i in range(N)]
    scores = [rnd.uniform(0, 1e6) for _ in range(N)]
    summary = {}
    for s in sides:
        s.r.flushdb()
        load(s, "mt", members, scores)
        errors = []
        done = [0] * threads

        def worker(tid):
            c = redis.Redis(host=s.host, port=s.port, db=s.db, socket_timeout=120)
            r3 = random.Random(1000 + tid)
            try:
                p = c.pipeline(transaction=False)
                n = 0
                for i in range(ops_per_thread):
                    m = members[r3.randrange(N)]
                    j = r3.random()
                    if j < 0.20:
                        p.execute_command(s.cmd("ADD"), "mt", r3.uniform(0, 1e6), m)
                    elif j < 0.25:
                        p.execute_command(s.cmd("REM"), "mt", m)
                    elif j < 0.65:
                        p.execute_command(s.cmd("RANK"), "mt", m)
                    elif j < 0.80:
                        p.execute_command(s.cmd("SCORE"), "mt", m)
                    elif j < 0.99:
                        p.execute_command(s.cmd("REVRANK"), "mt", m)
                    else:
                        # 1% ZRANGE 0 9 slices (SIMD.ZRANGE materializes the full ordering, ~3-5 ms each)
                        p.execute_command(s.cmd("RANGE"), "mt", 0, 9)
                    n += 1
                    if n == pipe:
                        for rep in p.execute():
                            if isinstance(rep, redis.ResponseError):
                                errors.append(str(rep))
                        n = 0
                    done[tid] += 1
                if n:
                    for rep in p.execute():
                        if isinstance(rep, redis.ResponseError):
                            errors.append(str(rep))
            except Exception as e:  # noqa
                errors.append(repr(e))

        ts = [threading.Thread(target=worker, args=(t,)) for t in range(threads)]
        t0 = time.perf_counter()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        dt = time.perf_counter() - t0
        total = sum(done)
        card = int(s.r.execute_command(s.cmd("CARD"), "mt"))
        allm = norm(s.r.execute_command(s.cmd("RANGE"), "mt", 0, -1))
        r4 = random.Random(5)
        bad = 0
        pos = {m: i for i, m in enumerate(allm)}
        spot = r4.sample(allm, min(500, len(allm))) if allm else []
        for m in spot:
            rk = s.r.execute_command(s.cmd("RANK"), "mt", m)
            rr = s.r.execute_command(s.cmd("REVRANK"), "mt", m)
            if int(rk) != pos[m] or int(rr) != card - 1 - pos[m]:
                bad += 1
        if len(allm) != card:
            bad += 1
        summary[s.name] = dict(ops=total, secs=dt, ops_per_sec=total / dt, errors=len(errors), card=card,
                               spot_checks=len(spot), spot_bad=bad)
        P("  %-22s %8d ops in %5.2fs = %10.0f ops/s | errors=%d | final ZCARD=%d | ZRANGE len=%d | rank spot-checks %d, bad=%d"
          % (s.label, total, dt, total / dt, len(errors), card, len(allm), len(spot), bad))
        s.r.flushdb()
    if len(sides) == 2:
        P("  note: 1% of ops are ZRANGE 0 9 slices; SIMD.ZRANGE materializes the whole ordering, which dominates its time.")
    return summary


# ----------------------------------------------------------------------------- phase 4
def proc_rss_bytes(side):
    pid = int(side.r.info("server")["process_id"])
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024, "RSS of redis-server pid %d (/proc)" % pid
    except OSError:
        pass
    return int(side.r.info("memory")["used_memory_rss"]), "used_memory_rss (INFO memory)"


def phase4(sides, sizes):
    P("\n=== Phase 4: server memory (redis-server process RSS delta after loading one sorted set) ===")
    out = {}
    P("  %-10s" % "members" + "".join(" | %-26s" % s.label for s in sides) + (" | simd/native" if len(sides) == 2 else ""))
    how = None
    for N in sizes:
        rnd = random.Random(N)
        members = ["member:%08d" % i for i in range(N)]
        scores = [rnd.uniform(-1e6, 1e6) for _ in range(N)]
        vals = []
        for s in sides:
            s.r.flushdb()
            time.sleep(0.8)
            base, how = proc_rss_bytes(s)
            load(s, "mem", members, scores)
            time.sleep(0.5)
            vals.append(proc_rss_bytes(s)[0] - base)
            s.r.flushdb()
        out[N] = {s.name: vals[i] for i, s in enumerate(sides)}
        line = "  %-10d" % N
        for d in vals:
            line += " | %9.2f MiB  (%6.1f B/elem)  " % (d / 2**20, d / N)
        if len(sides) == 2:
            line += " | %6.2fx" % (vals[1] / vals[0])
        P(line)
    P("  measured via %s. simd_zset allocates with libc malloc/calloc, which Redis INFO memory / MEMORY USAGE" % how)
    P("  (jemalloc stats) do not account for, and the module has no mem_usage callback, so process RSS is used.")
    return out


# ----------------------------------------------------------------------------- phase 5 race
def phase5(sides, N, pipe, path, per=200):
    P("\n=== Phase 5: A/B race -> %s ===" % path)
    rnd = random.Random(11)
    members = ["member:%08d" % i for i in range(N)]
    scores = [rnd.uniform(0, 1e6) for _ in range(N)]
    chunks = [list(range(b, min(b + 1000, N))) for b in range(0, N, 1000)]
    lookups = []
    for ch in chunks:
        upto = ch[-1] + 1
        for j in range(per):
            lookups.append((members[rnd.randrange(upto)], "RANK" if j % 2 == 0 else "SCORE"))
    total_cmds = len(chunks) + len(lookups)
    desc = ("Pipelined (depth %d) bulk ZADD load of N=%s members (1,000 score/member pairs per ZADD) "
            "interleaved with %s ZRANK/ZSCORE lookups (%d per load command)" % (
                pipe, format(N, ","), format(len(lookups), ","), per))
    P("  workload: " + desc)
    tele = {
        "workload": desc,
        "members": N,
        "pipeline": pipe,
        "total_commands": total_cmds,
        "load_commands": len(chunks),
        "lookup_commands": len(lookups),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "mem_metric": "redis-server process RSS (MiB); simd_zset uses libc malloc, which Redis INFO memory does not count",
        "timing": "each side runs the identical command stream sequentially from its own client; elapsed time is client-observed wall time",
        "sides": {},
    }
    for s in sides:
        s.r.flushdb()
        seq = []
        for ci, ch in enumerate(chunks):
            args = [s.cmd("ADD"), "race"]
            for i in ch:
                args += [scores[i], members[i]]
            seq.append(args)
            for m, op in lookups[ci * per:(ci + 1) * per]:
                seq.append((s.cmd(op), "race", m))
        samples = []
        stop = threading.Event()
        prog = {"done": 0, "lat": []}
        t0 = time.perf_counter()

        def sampler():
            mon = redis.Redis(host=s.host, port=s.port, db=s.db)
            last_t, last_done = 0.0, 0
            while not stop.is_set():
                time.sleep(0.05)
                el = time.perf_counter() - t0
                d = prog["done"]
                lat = list(prog["lat"])
                try:
                    mem = proc_rss_bytes(s)[0] / 2**20
                except Exception:
                    mem = 0.0
                recent = lat[-32:]
                samples.append({
                    "elapsed_s": round(el, 4),
                    "ops_done": d,
                    "ops_per_sec": round((d - last_done) / max(1e-9, el - last_t), 1),
                    "p99_us": round(pct(recent, 0.99), 2) if recent else 0.0,
                    "mem_mb": round(mem, 3),
                })
                last_t, last_done = el, d

        th = threading.Thread(target=sampler)
        th.start()
        p = s.r.pipeline(transaction=False)
        n = 0
        t = time.perf_counter()
        errs = 0
        for a in seq:
            p.execute_command(*a)
            n += 1
            if n == pipe:
                reps = p.execute()
                errs += sum(isinstance(x, redis.ResponseError) for x in reps)
                now = time.perf_counter()
                prog["lat"].append((now - t) * 1e6 / n)
                t = now
                prog["done"] += n
                n = 0
        if n:
            reps = p.execute()
            errs += sum(isinstance(x, redis.ResponseError) for x in reps)
            prog["lat"].append((time.perf_counter() - t) * 1e6 / n)
            prog["done"] += n
        elapsed = time.perf_counter() - t0
        stop.set()
        th.join()
        card = int(s.r.execute_command(s.cmd("CARD"), "race"))
        mem = proc_rss_bytes(s)[0] / 2**20
        lat = prog["lat"]
        samples.insert(0, {"elapsed_s": 0.0, "ops_done": 0, "ops_per_sec": 0.0, "p99_us": 0.0,
                           "mem_mb": samples[0]["mem_mb"] if samples else round(mem, 3)})
        samples.append({"elapsed_s": round(elapsed, 4), "ops_done": prog["done"],
                        "ops_per_sec": round(total_cmds / elapsed, 1),
                        "p99_us": round(pct(lat, .99), 2), "mem_mb": round(mem, 3)})
        tele["sides"][s.name] = {
            "label": s.label,
            "port": s.port,
            "elapsed_s": round(elapsed, 4),
            "commands": prog["done"],
            "ops_per_sec": round(total_cmds / elapsed, 1),
            "p50_us": round(pct(lat, .5), 2),
            "p99_us": round(pct(lat, .99), 2),
            "mem_mb": round(mem, 3),
            "final_card": card,
            "errors": errs,
            "samples": samples,
        }
        P("  %-22s %.3fs  %10.0f cmds/s  p50=%.1fus p99=%.1fus  mem=%.2f MiB  final card=%d  errors=%d  samples=%d"
          % (s.label, elapsed, total_cmds / elapsed, pct(lat, .5), pct(lat, .99), mem, card, errs, len(samples)))
        s.r.flushdb()
    if "native" in tele["sides"] and "simd" in tele["sides"]:
        a = tele["sides"]["native"]["elapsed_s"]
        b = tele["sides"]["simd"]["elapsed_s"]
        tele["speedup_native_over_simd"] = round(a / b, 3)
        P("  race result: simd_zset %.2fx vs vanilla Redis (%.3fs vs %.3fs)" % (a / b, b, a))
    with open(path, "w") as f:
        json.dump(tele, f, indent=1)
    return tele


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--native-host", default=None, help="host of the vanilla Redis (default: --host)")
    ap.add_argument("--simd-host", default=None, help="host of the Redis with simd_zset (default: --host)")
    ap.add_argument("--port", type=int, default=None,
                    help="single server (with simd_zset loaded) used for both native ZSET and SIMD.Z*")
    ap.add_argument("--native-port", type=int, default=None, help="vanilla Redis without the module (default 6398)")
    ap.add_argument("--simd-port", type=int, default=None, help="Redis with simd_zset.so loaded (default 6399)")
    ap.add_argument("--mode", choices=["native", "simd", "both"], default="both")
    ap.add_argument("--keys", type=int, default=200000, help="members preloaded for benchmarks (default 200000)")
    ap.add_argument("--ops", type=int, default=12000, help="randomized correctness ops (default 12000)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--thread-ops", type=int, default=20000, help="ops per thread in phase 3")
    ap.add_argument("--pipeline", type=int, default=128)
    ap.add_argument("--race-keys", type=int, default=300000)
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
    P("Redis A/B stress test  mode=%s" % a.mode)
    for s in sides:
        s.r.ping()
        P("  %-20s %s:%d  redis_version=%s  modules=%s" % (s.label, s.host, s.port, s.server_version(), mod_names(s.r)))
    if (native.host, native.port) == (simd.host, simd.port):
        native.use_db(0)
        simd.use_db(1)
        P("  both sides share one server -> native ZSET in db 0, SIMD.Z* in db 1")
    if any(s is simd for s in sides) and "simd_zset" not in mod_names(simd.r):
        P("ERROR: simd_zset module is not loaded on %s:%d" % (a.host, sport))
        sys.exit(2)

    t0 = time.perf_counter()
    r1 = phase1(sides, a.ops)
    phase2(sides, a.keys, a.pipeline)
    r3 = phase3(sides, a.keys, a.threads, a.pipeline, a.thread_ops)
    phase4(sides, sorted({a.keys // 2, a.keys}))
    if not a.skip_race and a.mode == "both":
        phase5(sides, a.race_keys, a.pipeline, a.telemetry)
    ok = r1["mismatches"] == 0 and all(v["errors"] == 0 and v["spot_bad"] == 0 for v in r3.values())
    P("\n=== Summary: correctness mismatches=%d, multithread errors=%d, total %.1fs -> %s ===" % (
        r1["mismatches"], sum(v["errors"] for v in r3.values()), time.perf_counter() - t0, "PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

