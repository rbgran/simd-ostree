"""Equivalence tests + microbenchmark for the simd_ostree Python shim vs a bisect/list reference."""
import bisect
import os
import random
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simd_ostree  # noqa: E402
from simd_ostree import SortedIntSet, SortedIntSet32  # noqa: E402

try:
    import sortedcontainers  # noqa: F401
    HAVE_SC = True
except ImportError:
    HAVE_SC = False

STATS = {"ops": 0, "checks": 0}


class Ref:
    """Reference sorted set implemented with a plain list + bisect."""

    def __init__(self):
        self.a = []

    def add(self, x):
        i = bisect.bisect_left(self.a, x)
        if i < len(self.a) and self.a[i] == x:
            return False
        self.a.insert(i, x)
        return True

    def discard(self, x):
        i = bisect.bisect_left(self.a, x)
        if i < len(self.a) and self.a[i] == x:
            del self.a[i]
            return True
        return False


def exc_of(fn, *args, **kw):
    try:
        return ("ok", fn(*args, **kw))
    except Exception as e:  # noqa: BLE001
        return (type(e).__name__, None)


def check_all(tc, s, ref):
    a = ref.a
    n = len(a)
    tc.assertEqual(len(s), n)
    tc.assertEqual(bool(s), n > 0)
    tc.assertEqual(list(s), a)
    tc.assertEqual(s.to_list(), a)
    for i in list(range(-n - 2, n + 2)):
        tc.assertEqual(exc_of(s.__getitem__, i), exc_of(a.__getitem__, i), "getitem %d" % i)
    for sl in (slice(None), slice(1, None), slice(None, -1), slice(None, None, -1), slice(2, -2, 3),
               slice(None, None, -2), slice(-3, None), slice(5, 2), slice(None, None, 0) if False else slice(0, 0)):
        tc.assertEqual(exc_of(s.__getitem__, sl), exc_of(a.__getitem__, sl), "slice %r" % (sl,))
    STATS["checks"] += 1


def fuzz(tc, T, vmax, ops, seed):
    rng = random.Random(seed)
    s = T()
    ref = Ref()
    for step in range(ops):
        r = rng.random()
        pick = rng.randrange(6)
        if pick == 0:
            x = 0
        elif pick == 1:
            x = vmax
        elif pick == 2:
            x = rng.randrange(0, 50)
        elif pick == 3 and ref.a:
            x = rng.choice(ref.a)
        else:
            x = rng.randrange(0, vmax + 1)
        if r < 0.40:
            s.add(x)
            ref.add(x)
        elif r < 0.62:
            s.discard(x)
            ref.discard(x)
        elif r < 0.72:
            present = x in ref.a
            if present:
                s.remove(x)
                ref.discard(x)
            else:
                with tc.assertRaises(KeyError):
                    s.remove(x)
        elif r < 0.80:
            tc.assertEqual(x in s, x in ref.a)
            tc.assertEqual(s.count(x), ref.a.count(x))
        elif r < 0.87:
            tc.assertEqual(s.bisect_left(x), bisect.bisect_left(ref.a, x))
            tc.assertEqual(s.bisect_right(x), bisect.bisect_right(ref.a, x))
            tc.assertEqual(s.rank(x), bisect.bisect_left(ref.a, x))
            e1 = exc_of(s.index, x)
            e2 = exc_of(ref.a.index, x)
            tc.assertEqual(e1, e2, "index(%d)" % x)
        elif r < 0.93:
            if ref.a and rng.random() < 0.8:
                i = rng.randrange(-len(ref.a) - 1, len(ref.a) + 1)
                tc.assertEqual(exc_of(s.pop, i), exc_of(ref.a.pop, i), "pop(%d)" % i)
            else:
                i = rng.randrange(-3, 3)
                tc.assertEqual(exc_of(s.pop, i)[0], exc_of(ref.a.pop, i)[0])
        else:
            lo = rng.choice([None, rng.randrange(0, vmax + 1), -5, vmax + 10])
            hi = rng.choice([None, rng.randrange(0, vmax + 1), -1, vmax + 3])
            inc = (rng.random() < 0.5, rng.random() < 0.5)
            rev = rng.random() < 0.5
            got = list(s.irange(lo, hi, inclusive=inc, reverse=rev))
            exp = [v for v in ref.a
                   if (lo is None or (v > lo if not inc[0] else v >= lo))
                   and (hi is None or (v < hi if not inc[1] else v <= hi))]
            if rev:
                exp.reverse()
            tc.assertEqual(got, exp, "irange(%r, %r, %r)" % (lo, hi, inc))
        STATS["ops"] += 1
        if step % 250 == 0:
            check_all(tc, s, ref)
            keys = [rng.randrange(0, vmax + 1) for _ in range(64)]
            tc.assertEqual(list(s.contains_batch(keys)), [k in ref.a for k in keys])
            if ref.a:
                ks = [rng.randrange(-len(ref.a), len(ref.a)) for _ in range(64)]
                tc.assertEqual(list(s.select_batch(ks)), [ref.a[k] for k in ks])
    check_all(tc, s, ref)
    # islice
    n = len(ref.a)
    tc.assertEqual(list(s.islice(1, max(1, n - 1))), ref.a[1:max(1, n - 1)])
    tc.assertEqual(list(s.islice(reverse=True)), ref.a[::-1])
    # drain with pop
    while ref.a:
        tc.assertEqual(s.pop(), ref.a.pop())
    tc.assertEqual(len(s), 0)
    with tc.assertRaises(IndexError):
        s.pop()
    # clear
    s.update([1, 2, 3])
    s.clear()
    tc.assertEqual(len(s), 0)
    tc.assertEqual(list(s), [])


class TestSortedIntSet(unittest.TestCase):
    def test_backend(self):
        print("\nPython shim backend:", simd_ostree.BACKEND)

    def test_empty_edges(self):
        for T in (SortedIntSet, SortedIntSet32):
            s = T()
            self.assertEqual(len(s), 0)
            self.assertFalse(s)
            self.assertEqual(list(s), [])
            self.assertNotIn(0, s)
            for i in (0, -1, 1):
                with self.assertRaises(IndexError):
                    s[i]
            with self.assertRaises(IndexError):
                s.pop()
            with self.assertRaises(KeyError):
                s.remove(1)
            with self.assertRaises(ValueError):
                s.index(1)
            s.discard(5)  # no error
            self.assertEqual(s[::-1], [])
            self.assertEqual(list(s.irange()), [])

    def test_invalid_values(self):
        s = SortedIntSet()
        with self.assertRaises(ValueError):
            s.add(-1)
        with self.assertRaises(OverflowError):
            s.add(1 << 64)
        with self.assertRaises(TypeError):
            s.add("x")
        self.assertNotIn(-1, s)
        self.assertNotIn(1 << 70, s)
        s32 = SortedIntSet32()
        with self.assertRaises(OverflowError):
            s32.add(1 << 32)
        s32.add((1 << 32) - 1)
        self.assertIn((1 << 32) - 1, s32)

    def test_max_values_and_constructor(self):
        s = SortedIntSet([2**64 - 1, 0, 5, 5])
        self.assertEqual(list(s), [0, 5, 2**64 - 1])
        self.assertEqual(s[-1], 2**64 - 1)
        self.assertEqual(s.index(2**64 - 1), 2)
        self.assertEqual(s.bisect_left(2**64 - 1), 2)
        self.assertTrue(s.remove(2**64 - 1) is None)
        self.assertEqual(list(s), [0, 5])
        self.assertEqual(SortedIntSet(range(10, 0, -1)).to_list(), list(range(1, 11)))
        self.assertEqual(SortedIntSet32([7, 3]).to_list(), [3, 7])

    def test_index_with_bounds(self):
        s = SortedIntSet([10, 20, 30])
        self.assertEqual(s.index(20), 1)
        with self.assertRaises(ValueError):
            s.index(20, 2)
        with self.assertRaises(ValueError):
            s.index(25)

    def test_fuzz_u64(self):
        fuzz(self, SortedIntSet, (1 << 64) - 1, 22000, 1234)
        fuzz(self, SortedIntSet, (1 << 64) - 1, 6000, 99)  # includes 2**64-1 via vmax

    def test_fuzz_u64_small_domain(self):
        fuzz(self, SortedIntSet, 40, 8000, 7)

    def test_fuzz_u32(self):
        fuzz(self, SortedIntSet32, (1 << 32) - 1, 22000, 4321)
        fuzz(self, SortedIntSet32, 60, 5000, 8)


def bench():
    for N in (100_000, 500_000):
        rng = random.Random(42)
        data = rng.sample(range(1 << 40), N)
        queries = [rng.randrange(1 << 40) for _ in range(20_000)]
        idx = [rng.randrange(N) for _ in range(20_000)]

        def timed(fn):
            t0 = time.perf_counter()
            fn()
            return time.perf_counter() - t0

        # Building a Python list with repeated insort is O(N^2) (memmove per insert); time it on a
        # capped prefix (LIST_BUILD_CAP) and report per-element cost. SortedIntSet builds all N.
        LIST_BUILD_CAP = 20_000
        def build_list():
            a = []
            for x in data[:LIST_BUILD_CAP]:
                bisect.insort(a, x)
            return a

        t_list_build = timed(build_list)
        a = sorted(data)
        t_simd_build = timed(lambda: SortedIntSet(data))
        s = SortedIntSet(data)
        assert list(s) == a

        t_list_bisect = timed(lambda: [a[i] == q for q, i in zip(queries, map(lambda q: min(bisect.bisect_left(a, q), N - 1), queries))])
        t_simd_in = timed(lambda: [q in s for q in queries])
        t_simd_in_batch = timed(lambda: s.contains_batch(queries))
        t_list_idx = timed(lambda: [a[i] for i in idx])
        t_simd_idx = timed(lambda: [s[i] for i in idx])
        t_simd_idx_batch = timed(lambda: s.select_batch(idx))
        t_list_rank = timed(lambda: [bisect.bisect_left(a, q) for q in queries])
        t_simd_rank = timed(lambda: [s.bisect_left(q) for q in queries])

        def churn_list():
            for q in queries[:5000]:
                i = bisect.bisect_left(a, q)
                if i < len(a) and a[i] == q:
                    del a[i]
                else:
                    a.insert(i, q)
        t_list_churn = timed(churn_list)
        a = sorted(data)
        def churn_simd():
            for q in queries[:5000]:
                if q in s:
                    s.discard(q)
                else:
                    s.add(q)
        t_simd_churn = timed(churn_simd)

        qn, inn = len(queries), 5000
        print("\nN = %d (per-op microseconds; list = Python sorted list + bisect)" % N)
        print("  %-28s %12s %12s %8s" % ("operation", "list+bisect", "SortedIntSet", "speedup"))
        rows = [
            ("build (add, list cap 20K)", t_list_build, t_simd_build, None),
            ("contains (bisect)", t_list_bisect, t_simd_in, qn),
            ("contains_batch", t_list_bisect, t_simd_in_batch, qn),
            ("bisect_left / rank", t_list_rank, t_simd_rank, qn),
            ("__getitem__ (index)", t_list_idx, t_simd_idx, qn),
            ("select_batch", t_list_idx, t_simd_idx_batch, qn),
            ("churn add/discard", t_list_churn, t_simd_churn, inn),
        ]
        for name, tl, ts, cnt in rows:
            if cnt is None:
                ul, us = tl / LIST_BUILD_CAP * 1e6, ts / N * 1e6
            else:
                ul, us = tl / cnt * 1e6, ts / cnt * 1e6
            print("  %-28s %9.3f us %9.3f us %7.2fx" % (name, ul, us, ul / us))
        if HAVE_SC:
            from sortedcontainers import SortedSet
            t_sc_build = timed(lambda: SortedSet(data))
            ss = SortedSet(data)
            t_sc_in = timed(lambda: [q in ss for q in queries])
            t_sc_idx = timed(lambda: [ss[i] for i in idx])
            print("  sortedcontainers.SortedSet: build %.3f us/op, contains %.3f us/op, index %.3f us/op" % (
                t_sc_build / N * 1e6, t_sc_in / qn * 1e6, t_sc_idx / qn * 1e6))
        else:
            print("  (sortedcontainers not installed; compared against list+bisect only)")


if __name__ == "__main__":
    res = unittest.main(exit=False, verbosity=2).result
    print("\nPYTHON SHIM: randomized ops = %d, full-state checks = %d, failures = %d, errors = %d" % (
        STATS["ops"], STATS["checks"], len(res.failures), len(res.errors)))
    if res.wasSuccessful() and not os.environ.get("SIMD_OSTREE_NO_BENCH"):
        bench()
    sys.exit(0 if res.wasSuccessful() else 1)
