"""simd_ostree Python shim.

SortedIntSet (64-bit unsigned) and SortedIntSet32 (32-bit unsigned) are drop-in replacements for
sortedcontainers.SortedSet / SortedList over unsigned integers, backed by the native AVX-512
order-statistic B+Trees. The native CPython extension is preferred; if it has not been built, a
ctypes wrapper around libsimd_ostree_py.so is used instead (zero external dependencies).
"""
try:
    from _simd_ostree import SortedIntSet, SortedIntSet32  # native CPython extension
    BACKEND = "cpython-extension"
except ImportError:  # pragma: no cover - fallback path
    import ctypes
    import os
    from bisect import bisect_left as _bl, bisect_right as _br  # noqa: F401

    _here = os.path.dirname(os.path.abspath(__file__))
    _lib = ctypes.CDLL(os.path.join(_here, "libsimd_ostree_py.so"))
    BACKEND = "ctypes"

    class _CtypesSet:
        _p = "s64"
        _max = (1 << 64) - 1

        def __init__(self, iterable=()):
            self._h = getattr(_lib, self._p + "_new")()
            self.update(iterable)

        def __del__(self):
            h = getattr(self, "_h", None)
            if h:
                getattr(_lib, self._p + "_free")(h)
                self._h = None

        def _chk(self, x):
            try:
                x = x.__index__()
            except AttributeError:
                raise TypeError("'%s' object cannot be interpreted as an integer" % type(x).__name__) from None
            if x < 0 or x > self._max:
                raise ValueError("value out of unsigned range") if x < 0 else OverflowError("value too large")
            return x

        def add(self, x):
            getattr(_lib, self._p + "_add")(self._h, self._chk(x))

        def update(self, it):
            for x in it:
                self.add(x)

        def discard(self, x):
            getattr(_lib, self._p + "_discard")(self._h, self._chk(x))

        def remove(self, x):
            if not getattr(_lib, self._p + "_discard")(self._h, self._chk(x)):
                raise KeyError(x)

        def __contains__(self, x):
            try:
                v = self._chk(x)
            except (ValueError, OverflowError, TypeError):
                return False
            return bool(getattr(_lib, self._p + "_contains")(self._h, v))

        def __len__(self):
            return getattr(_lib, self._p + "_len")(self._h)

        def __bool__(self):
            return len(self) > 0

        def _sel(self, i):
            return getattr(_lib, self._p + "_select")(self._h, i)

        def __getitem__(self, idx):
            n = len(self)
            if isinstance(idx, slice):
                return [self._sel(i) for i in range(*idx.indices(n))]
            i = idx.__index__()
            if i < 0:
                i += n
            if i < 0 or i >= n:
                raise IndexError("list index out of range")
            return self._sel(i)

        def __iter__(self):
            for i in range(len(self)):
                yield self._sel(i)

        def bisect_left(self, x):
            return getattr(_lib, self._p + "_rank")(self._h, self._chk(x))

        def bisect_right(self, x):
            return self.bisect_left(x) + (x in self)

        bisect = bisect_right
        rank = bisect_left

        def index(self, x, start=0, stop=None):
            n = len(self)
            r = self.bisect_left(x)
            if start < 0:
                start = max(0, start + n)
            if stop is None:
                stop = n
            elif stop < 0:
                stop = max(0, stop + n)
            if x not in self or r < start or r >= stop:
                raise ValueError("%r is not in list" % (x,))
            return r

        def count(self, x):
            return int(x in self)

        def pop(self, index=-1):
            n = len(self)
            j = index + n if index < 0 else index
            if j < 0 or j >= n:
                raise IndexError("pop index out of range")
            v = self._sel(j)
            self.discard(v)
            return v

        def clear(self):
            getattr(_lib, self._p + "_clear")(self._h)

        def irange(self, minimum=None, maximum=None, inclusive=(True, True), reverse=False):
            n = len(self)
            lo = 0 if minimum is None or minimum < 0 else (n if minimum > self._max else self.bisect_left(minimum) + (0 if inclusive[0] or minimum not in self else 1))
            hi = n if maximum is None or maximum > self._max else (0 if maximum < 0 else self.bisect_left(maximum) + (1 if inclusive[1] and maximum in self else 0))
            out = [self._sel(i) for i in range(lo, max(lo, hi))]
            return out[::-1] if reverse else out

        def islice(self, start=None, stop=None, reverse=False):
            out = self[slice(start, stop)]
            return out[::-1] if reverse else out

        def contains_batch(self, keys):
            return [k in self for k in keys]

        def select_batch(self, ks):
            return [self[k] for k in ks]

        def to_list(self):
            return list(self)

        def __repr__(self):
            return "%s(%r)" % (type(self).__name__, list(self))

        def __eq__(self, other):
            if isinstance(other, _CtypesSet):
                return list(self) == list(other)
            return NotImplemented

    def _setup(prefix, restype_key):
        g = getattr(_lib, prefix + "_new")
        g.restype = ctypes.c_void_p
        getattr(_lib, prefix + "_free").argtypes = [ctypes.c_void_p]
        for fn, args, res in (
            ("len", [], ctypes.c_uint64),
            ("add", [restype_key], ctypes.c_int),
            ("discard", [restype_key], ctypes.c_int),
            ("contains", [restype_key], ctypes.c_int),
            ("rank", [restype_key], ctypes.c_uint64),
            ("select", [ctypes.c_uint64], restype_key),
            ("clear", [], None),
        ):
            f = getattr(_lib, prefix + "_" + fn)
            f.argtypes = [ctypes.c_void_p] + args
            f.restype = res

    _setup("s64", ctypes.c_uint64)
    _setup("s32", ctypes.c_uint32)

    class SortedIntSet(_CtypesSet):
        _p = "s64"
        _max = (1 << 64) - 1

    class SortedIntSet32(_CtypesSet):
        _p = "s32"
        _max = (1 << 32) - 1

SortedList = SortedIntSet  # alias for sortedcontainers.SortedList-style usage

__all__ = ["SortedIntSet", "SortedIntSet32", "SortedList", "BACKEND"]
