/* simd-ostree Python C-extension: SortedIntSet (u64) and SortedIntSet32 (u32)
 * Drop-in for sortedcontainers.SortedSet / SortedList over unsigned integers. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "simd_ostree.h"

/* ---------------- generic helpers over the two trees ---------------- */
typedef struct { PyObject_HEAD OSBT64AVX512 t; int has_max; } PyS64;
typedef struct { PyObject_HEAD OSBT32AVX512 t; int has_max; } PyS32;

static inline Py_ssize_t s64_len(const PyS64 *s) { return (Py_ssize_t)s->t.size + s->has_max; }
static inline Py_ssize_t s32_len(const PyS32 *s) { return (Py_ssize_t)s->t.size + s->has_max; }

static inline uint64_t s64_select(const PyS64 *s, Py_ssize_t k) {
    if (k < (Py_ssize_t)s->t.size) return osbt64_select(&s->t, (uint32_t)k);
    return UINT64_MAX;
}
static inline uint32_t s32_select(const PyS32 *s, Py_ssize_t k) {
    if (k < (Py_ssize_t)s->t.size) return osbt32_select(&s->t, (uint32_t)k);
    return UINT32_MAX;
}
/* rank = count of elements < v ; v may be any u64 (incl MAX) */
static inline Py_ssize_t s64_rank(const PyS64 *s, uint64_t v) {
    if (v == UINT64_MAX) return (Py_ssize_t)s->t.size;
    return (Py_ssize_t)osbt64_rank(&s->t, v);
}
static inline Py_ssize_t s32_rank(const PyS32 *s, uint32_t v) {
    if (v == UINT32_MAX) return (Py_ssize_t)s->t.size;
    return (Py_ssize_t)osbt32_rank(&s->t, v);
}
static inline int s64_contains(const PyS64 *s, uint64_t v) {
    return v == UINT64_MAX ? s->has_max : osbt64_contains(&s->t, v);
}
static inline int s32_contains(const PyS32 *s, uint32_t v) {
    return v == UINT32_MAX ? s->has_max : osbt32_contains(&s->t, v);
}
static inline int s64_add(PyS64 *s, uint64_t v) {
    if (v == UINT64_MAX) { int w = s->has_max; s->has_max = 1; return !w; }
    return osbt64_insert(&s->t, v);
}
static inline int s32_add(PyS32 *s, uint32_t v) {
    if (v == UINT32_MAX) { int w = s->has_max; s->has_max = 1; return !w; }
    return osbt32_insert(&s->t, v);
}
static inline int s64_discard(PyS64 *s, uint64_t v) {
    if (v == UINT64_MAX) { int w = s->has_max; s->has_max = 0; return w; }
    return osbt64_erase(&s->t, v);
}
static inline int s32_discard(PyS32 *s, uint32_t v) {
    if (v == UINT32_MAX) { int w = s->has_max; s->has_max = 0; return w; }
    return osbt32_erase(&s->t, v);
}


static int is_negative_long(PyObject *o) {
    PyObject *zero = PyLong_FromLong(0);
    int r = PyObject_RichCompareBool(o, zero, Py_LT);
    Py_DECREF(zero);
    return r;
}

/* Convert a Python int to u64; returns 0 on success, -1 with exception on failure.
 * Non-ints that are not comparable raise TypeError lazily; here we require ints. */
static int to_u64(PyObject *o, uint64_t *out, int is32) {
    if (!PyLong_Check(o)) {
        /* Try index protocol (e.g. numpy ints, bool) */
        PyObject *idx = PyNumber_Index(o);
        if (!idx) return -1;
        int rc = to_u64(idx, out, is32);
        Py_DECREF(idx);
        return rc;
    }
    if (is_negative_long(o)) {
        PyErr_Format(PyExc_ValueError, "simd_ostree sets hold unsigned integers only (got negative value)");
        return -1;
    }
    int overflow = 0;
    unsigned long long v = PyLong_AsUnsignedLongLong(o);
    overflow = (v == (unsigned long long)-1 && PyErr_Occurred());
    if (overflow) PyErr_Clear();
    if (overflow || PyErr_Occurred()) {
        if (!PyErr_Occurred()) PyErr_Format(PyExc_OverflowError, "value does not fit in %s", is32 ? "uint32" : "uint64");
        return -1;
    }
    if (is32 && v > 0xFFFFFFFFULL) {
        PyErr_Format(PyExc_OverflowError, "value does not fit in uint32");
        return -1;
    }
    *out = (uint64_t)v;
    return 0;
}

/* Parse an optional bound: None -> not given. Out-of-range bounds are clamped semantically:
 * negative -> below everything; too large -> above everything. */
typedef struct { int given; int below_all; int above_all; uint64_t v; } Bound;
static int parse_bound(PyObject *o, Bound *b, int is32) {
    b->given = 0; b->below_all = 0; b->above_all = 0; b->v = 0;
    if (o == NULL || o == Py_None) return 0;
    b->given = 1;
    PyObject *idx = PyLong_Check(o) ? Py_NewRef(o) : PyNumber_Index(o);
    if (!idx) return -1;
    int rc = 0;
    if (is_negative_long(idx)) { b->below_all = 1; }
    else {
        int overflow = 0;
        unsigned long long v = PyLong_AsUnsignedLongLong(idx);
        overflow = (v == (unsigned long long)-1 && PyErr_Occurred());
        if (overflow) PyErr_Clear();
        if (PyErr_Occurred()) rc = -1;
        else if (overflow) b->above_all = 1;
        else if (is32 && v > 0xFFFFFFFFULL) b->above_all = 1;
        else b->v = (uint64_t)v;
    }
    Py_DECREF(idx);
    return rc;
}

/* ====================================================================== */
/* We implement methods with a macro per width to keep both types identical */
/* ====================================================================== */
#define DEFINE_SET_TYPE(SFX, PYT, KEYT, PYKEY, LEN, SEL, RANK, CONT, ADD, DISC, TREE, INIT, DESTROY, IS32, MAXV, NAME) \
\
static PyObject *SFX##_new(PyTypeObject *type, PyObject *args, PyObject *kwds) { \
    (void)args; (void)kwds; \
    PYT *self = (PYT *)type->tp_alloc(type, 0); \
    if (!self) return NULL; \
    INIT(&self->TREE); self->has_max = 0; \
    return (PyObject *)self; \
} \
static int SFX##_init(PyObject *self, PyObject *args, PyObject *kwds) { \
    PyObject *iterable = NULL; \
    static char *kw[] = {"iterable", NULL}; \
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|O", kw, &iterable)) return -1; \
    if (iterable && iterable != Py_None) { \
        PyObject *it = PyObject_GetIter(iterable); \
        if (!it) return -1; \
        PyObject *item; \
        while ((item = PyIter_Next(it))) { \
            uint64_t v; \
            if (to_u64(item, &v, IS32) < 0) { Py_DECREF(item); Py_DECREF(it); return -1; } \
            ADD((PYT *)self, (KEYT)v); \
            Py_DECREF(item); \
        } \
        Py_DECREF(it); \
        if (PyErr_Occurred()) return -1; \
    } \
    return 0; \
} \
static void SFX##_dealloc(PyObject *self) { \
    DESTROY(&((PYT *)self)->TREE); \
    Py_TYPE(self)->tp_free(self); \
} \
static Py_ssize_t SFX##_mp_len(PyObject *self) { return LEN((PYT *)self); } \
static int SFX##_sq_contains(PyObject *self, PyObject *o) { \
    uint64_t v; \
    if (to_u64(o, &v, IS32) < 0) { \
        if (PyErr_ExceptionMatches(PyExc_ValueError) || PyErr_ExceptionMatches(PyExc_OverflowError)) { PyErr_Clear(); return 0; } \
        return -1; \
    } \
    return CONT((PYT *)self, (KEYT)v); \
} \
static PyObject *SFX##_add(PyObject *self, PyObject *o) { \
    uint64_t v; if (to_u64(o, &v, IS32) < 0) return NULL; \
    ADD((PYT *)self, (KEYT)v); Py_RETURN_NONE; \
} \
static PyObject *SFX##_update(PyObject *self, PyObject *o) { \
    PyObject *it = PyObject_GetIter(o); if (!it) return NULL; \
    PyObject *item; \
    while ((item = PyIter_Next(it))) { \
        uint64_t v; \
        if (to_u64(item, &v, IS32) < 0) { Py_DECREF(item); Py_DECREF(it); return NULL; } \
        ADD((PYT *)self, (KEYT)v); Py_DECREF(item); \
    } \
    Py_DECREF(it); if (PyErr_Occurred()) return NULL; Py_RETURN_NONE; \
} \
static PyObject *SFX##_discard(PyObject *self, PyObject *o) { \
    uint64_t v; if (to_u64(o, &v, IS32) < 0) return NULL; \
    DISC((PYT *)self, (KEYT)v); Py_RETURN_NONE; \
} \
static PyObject *SFX##_remove(PyObject *self, PyObject *o) { \
    uint64_t v; if (to_u64(o, &v, IS32) < 0) return NULL; \
    if (!DISC((PYT *)self, (KEYT)v)) { PyErr_SetObject(PyExc_KeyError, o); return NULL; } \
    Py_RETURN_NONE; \
} \
static PyObject *SFX##_clear(PyObject *self, PyObject *Py_UNUSED(ig)) { \
    PYT *s = (PYT *)self; DESTROY(&s->TREE); INIT(&s->TREE); s->has_max = 0; Py_RETURN_NONE; \
} \
static PyObject *SFX##_getitem(PyObject *self, PyObject *idx) { \
    PYT *s = (PYT *)self; Py_ssize_t n = LEN(s); \
    if (PySlice_Check(idx)) { \
        Py_ssize_t start, stop, step, len; \
        if (PySlice_GetIndicesEx(idx, n, &start, &stop, &step, &len) < 0) return NULL; \
        PyObject *lst = PyList_New(len); if (!lst) return NULL; \
        for (Py_ssize_t i = 0, p = start; i < len; ++i, p += step) \
            PyList_SET_ITEM(lst, i, PYKEY((KEYT)SEL(s, p))); \
        return lst; \
    } \
    Py_ssize_t i = PyNumber_AsSsize_t(idx, PyExc_IndexError); \
    if (i == -1 && PyErr_Occurred()) return NULL; \
    if (i < 0) i += n; \
    if (i < 0 || i >= n) { PyErr_SetString(PyExc_IndexError, "list index out of range"); return NULL; } \
    return PYKEY((KEYT)SEL(s, i)); \
} \
static PyObject *SFX##_pop(PyObject *self, PyObject *args) { \
    PYT *s = (PYT *)self; Py_ssize_t n = LEN(s); Py_ssize_t i = -1; \
    if (!PyArg_ParseTuple(args, "|n", &i)) return NULL; \
    Py_ssize_t j = i < 0 ? i + n : i; \
    if (j < 0 || j >= n) { PyErr_SetString(PyExc_IndexError, "pop index out of range"); return NULL; } \
    KEYT v = (KEYT)SEL(s, j); DISC(s, v); return PYKEY(v); \
} \
static PyObject *SFX##_index(PyObject *self, PyObject *args) { \
    PYT *s = (PYT *)self; PyObject *o; Py_ssize_t start = 0; PyObject *stop_o = NULL; \
    if (!PyArg_ParseTuple(args, "O|nO", &o, &start, &stop_o)) return NULL; \
    uint64_t v; if (to_u64(o, &v, IS32) < 0) return NULL; \
    Py_ssize_t n = LEN(s); \
    Py_ssize_t r = RANK(s, (KEYT)v); \
    if (!CONT(s, (KEYT)v)) { PyErr_Format(PyExc_ValueError, "%R is not in list", o); return NULL; } \
    Py_ssize_t stop = n; \
    if (start < 0) { start += n; if (start < 0) start = 0; } \
    if (stop_o && stop_o != Py_None) { \
        stop = PyNumber_AsSsize_t(stop_o, PyExc_OverflowError); if (stop == -1 && PyErr_Occurred()) return NULL; \
        if (stop < 0) { stop += n; if (stop < 0) stop = 0; } \
    } \
    if (r < start || r >= stop) { PyErr_Format(PyExc_ValueError, "%R is not in list", o); return NULL; } \
    return PyLong_FromSsize_t(r); \
} \
static PyObject *SFX##_count(PyObject *self, PyObject *o) { \
    uint64_t v; if (to_u64(o, &v, IS32) < 0) { if (PyErr_ExceptionMatches(PyExc_ValueError) || PyErr_ExceptionMatches(PyExc_OverflowError)) { PyErr_Clear(); return PyLong_FromLong(0);} return NULL; } \
    return PyLong_FromLong(CONT((PYT *)self, (KEYT)v)); \
} \
static PyObject *SFX##_bisect_left(PyObject *self, PyObject *o) { \
    uint64_t v; if (to_u64(o, &v, IS32) < 0) return NULL; \
    return PyLong_FromSsize_t(RANK((PYT *)self, (KEYT)v)); \
} \
static PyObject *SFX##_bisect_right(PyObject *self, PyObject *o) { \
    uint64_t v; if (to_u64(o, &v, IS32) < 0) return NULL; \
    PYT *s = (PYT *)self; return PyLong_FromSsize_t(RANK(s, (KEYT)v) + CONT(s, (KEYT)v)); \
} \
static PyObject *SFX##_bisect(PyObject *self, PyObject *o) { return SFX##_bisect_right(self, o); } \
static PyObject *SFX##_rank(PyObject *self, PyObject *o) { return SFX##_bisect_left(self, o); } \
/* compute [lo, hi) index range for irange */ \
static int SFX##_irange_bounds(PYT *s, PyObject *mn, PyObject *mx, PyObject *incl, Py_ssize_t *lo, Py_ssize_t *hi) { \
    int inc_lo = 1, inc_hi = 1; \
    if (incl && incl != Py_None) { \
        PyObject *seq = PySequence_Fast(incl, "inclusive must be a sequence of two bools"); if (!seq) return -1; \
        if (PySequence_Fast_GET_SIZE(seq) != 2) { Py_DECREF(seq); PyErr_SetString(PyExc_ValueError, "inclusive must have length 2"); return -1; } \
        inc_lo = PyObject_IsTrue(PySequence_Fast_GET_ITEM(seq, 0)); \
        inc_hi = PyObject_IsTrue(PySequence_Fast_GET_ITEM(seq, 1)); \
        Py_DECREF(seq); \
    } \
    Bound a, b; \
    if (parse_bound(mn, &a, IS32) < 0 || parse_bound(mx, &b, IS32) < 0) return -1; \
    Py_ssize_t n = LEN(s); \
    if (!a.given || a.below_all) *lo = 0; \
    else if (a.above_all) *lo = n; \
    else *lo = RANK(s, (KEYT)a.v) + ((!inc_lo && CONT(s, (KEYT)a.v)) ? 1 : 0); \
    if (!b.given || b.above_all) *hi = n; \
    else if (b.below_all) *hi = 0; \
    else *hi = RANK(s, (KEYT)b.v) + ((inc_hi && CONT(s, (KEYT)b.v)) ? 1 : 0); \
    if (*hi < *lo) *hi = *lo; \
    return 0; \
} \
static PyObject *SFX##_irange(PyObject *self, PyObject *args, PyObject *kwds) { \
    PyObject *mn = Py_None, *mx = Py_None, *incl = Py_None; int reverse = 0; \
    static char *kw[] = {"minimum", "maximum", "inclusive", "reverse", NULL}; \
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|OOOp", kw, &mn, &mx, &incl, &reverse)) return NULL; \
    PYT *s = (PYT *)self; Py_ssize_t lo, hi; \
    if (SFX##_irange_bounds(s, mn, mx, incl, &lo, &hi) < 0) return NULL; \
    PyObject *lst = PyList_New(hi - lo); if (!lst) return NULL; \
    for (Py_ssize_t i = lo; i < hi; ++i) { \
        Py_ssize_t src = reverse ? (hi - 1 - (i - lo)) : i; \
        PyList_SET_ITEM(lst, i - lo, PYKEY((KEYT)SEL(s, src))); \
    } \
    return lst; \
} \
static PyObject *SFX##_islice(PyObject *self, PyObject *args, PyObject *kwds) { \
    PyObject *a = Py_None, *b = Py_None; int reverse = 0; \
    static char *kw[] = {"start", "stop", "reverse", NULL}; \
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|OOp", kw, &a, &b, &reverse)) return NULL; \
    PYT *s = (PYT *)self; Py_ssize_t n = LEN(s); \
    Py_ssize_t start, stop, step, len; \
    PyObject *sl = PySlice_New(a == Py_None ? NULL : a, b == Py_None ? NULL : b, NULL); if (!sl) return NULL; \
    int rc = PySlice_GetIndicesEx(sl, n, &start, &stop, &step, &len); Py_DECREF(sl); if (rc < 0) return NULL; \
    PyObject *lst = PyList_New(len); if (!lst) return NULL; \
    for (Py_ssize_t i = 0; i < len; ++i) { \
        Py_ssize_t src = reverse ? (start + (len - 1 - i)) : (start + i); \
        PyList_SET_ITEM(lst, i, PYKEY((KEYT)SEL(s, src))); \
    } \
    return lst; \
} \
static PyObject *SFX##_contains_batch(PyObject *self, PyObject *o) { \
    PyObject *seq = PySequence_Fast(o, "expected a sequence of ints"); if (!seq) return NULL; \
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq); PYT *s = (PYT *)self; \
    uint64_t *keys = (uint64_t *)PyMem_Malloc((size_t)(n ? n : 1) * sizeof(uint64_t)); \
    if (!keys) { Py_DECREF(seq); return PyErr_NoMemory(); } \
    for (Py_ssize_t i = 0; i < n; ++i) { \
        if (to_u64(PySequence_Fast_GET_ITEM(seq, i), &keys[i], IS32) < 0) { PyMem_Free(keys); Py_DECREF(seq); return NULL; } \
    } \
    Py_DECREF(seq); \
    PyObject *lst = PyList_New(n); \
    if (!lst) { PyMem_Free(keys); return NULL; } \
    for (Py_ssize_t i = 0; i < n; ++i) { \
        PyObject *b = CONT(s, (KEYT)keys[i]) ? Py_True : Py_False; PyList_SET_ITEM(lst, i, Py_NewRef(b)); \
    } \
    PyMem_Free(keys); return lst; \
} \
static PyObject *SFX##_select_batch(PyObject *self, PyObject *o) { \
    PyObject *seq = PySequence_Fast(o, "expected a sequence of indices"); if (!seq) return NULL; \
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq); PYT *s = (PYT *)self; Py_ssize_t len = LEN(s); \
    Py_ssize_t *ks = (Py_ssize_t *)PyMem_Malloc((size_t)(n ? n : 1) * sizeof(Py_ssize_t)); \
    if (!ks) { Py_DECREF(seq); return PyErr_NoMemory(); } \
    for (Py_ssize_t i = 0; i < n; ++i) { \
        Py_ssize_t k = PyNumber_AsSsize_t(PySequence_Fast_GET_ITEM(seq, i), PyExc_OverflowError); \
        if (k == -1 && PyErr_Occurred()) { PyMem_Free(ks); Py_DECREF(seq); return NULL; } \
        if (k < 0) k += len; \
        ks[i] = k; \
    } \
    Py_DECREF(seq); \
    PyObject *lst = PyList_New(n); \
    if (!lst) { PyMem_Free(ks); return NULL; } \
    Py_ssize_t i = 0; \
    for (; i < n; ++i) { \
        if (ks[i] < 0 || ks[i] >= len) { PyMem_Free(ks); Py_DECREF(lst); PyErr_SetString(PyExc_IndexError, "select index out of range"); return NULL; } \
        PyList_SET_ITEM(lst, i, PYKEY((KEYT)SEL(s, ks[i]))); \
    } \
    PyMem_Free(ks); return lst; \
} \
static PyObject *SFX##_tolist(PyObject *self, PyObject *Py_UNUSED(ig)) { \
    PYT *s = (PYT *)self; Py_ssize_t n = LEN(s); \
    PyObject *lst = PyList_New(n); if (!lst) return NULL; \
    for (Py_ssize_t i = 0; i < n; ++i) PyList_SET_ITEM(lst, i, PYKEY((KEYT)SEL(s, i))); \
    return lst; \
} \
static PyObject *SFX##_repr(PyObject *self) { \
    PyObject *lst = SFX##_tolist(self, NULL); if (!lst) return NULL; \
    PyObject *r = PyUnicode_FromFormat(NAME "(%R)", lst); Py_DECREF(lst); return r; \
} \
static PyObject *SFX##_richcompare(PyObject *a, PyObject *b, int op) { \
    if (!PyObject_TypeCheck(b, Py_TYPE(a))) Py_RETURN_NOTIMPLEMENTED; \
    PyObject *la = SFX##_tolist(a, NULL), *lb = SFX##_tolist(b, NULL); \
    if (!la || !lb) { Py_XDECREF(la); Py_XDECREF(lb); return NULL; } \
    PyObject *r = PyObject_RichCompare(la, lb, op); Py_DECREF(la); Py_DECREF(lb); return r; \
} \
\
/* iterator */ \
typedef struct { PyObject_HEAD Py_ssize_t pos; PyObject *owner; } SFX##Iter; \
static void SFX##Iter_dealloc(PyObject *self) { Py_XDECREF(((SFX##Iter *)self)->owner); Py_TYPE(self)->tp_free(self); } \
static PyObject *SFX##Iter_next(PyObject *self) { \
    SFX##Iter *it = (SFX##Iter *)self; PYT *s = (PYT *)it->owner; \
    if (it->pos >= LEN(s)) return NULL; \
    return PYKEY((KEYT)SEL(s, it->pos++)); \
} \
static PyTypeObject SFX##IterType = { \
    PyVarObject_HEAD_INIT(NULL, 0) .tp_name = "_simd_ostree." NAME "Iterator", .tp_basicsize = sizeof(SFX##Iter), \
    .tp_dealloc = SFX##Iter_dealloc, .tp_flags = Py_TPFLAGS_DEFAULT, .tp_iternext = SFX##Iter_next, \
}; \
static PyObject *SFX##_iter(PyObject *self) { \
    SFX##Iter *it = PyObject_New(SFX##Iter, &SFX##IterType); if (!it) return NULL; \
    it->pos = 0; it->owner = Py_NewRef(self); return (PyObject *)it; \
} \
\
static PyMethodDef SFX##_methods[] = { \
    {"add", SFX##_add, METH_O, "Add x to the set."}, \
    {"update", SFX##_update, METH_O, "Add all elements of iterable."}, \
    {"discard", SFX##_discard, METH_O, "Remove x if present."}, \
    {"remove", SFX##_remove, METH_O, "Remove x; raises KeyError if missing."}, \
    {"clear", SFX##_clear, METH_NOARGS, "Remove all elements."}, \
    {"pop", (PyCFunction)SFX##_pop, METH_VARARGS, "Remove and return element at index (default -1)."}, \
    {"index", SFX##_index, METH_VARARGS, "Return index of x; raises ValueError if missing."}, \
    {"count", SFX##_count, METH_O, "Return 1 if present else 0."}, \
    {"bisect_left", SFX##_bisect_left, METH_O, "Index of first element >= x."}, \
    {"bisect_right", SFX##_bisect_right, METH_O, "Index after last element <= x."}, \
    {"bisect", SFX##_bisect, METH_O, "Alias of bisect_right."}, \
    {"rank", SFX##_rank, METH_O, "Number of elements < x."}, \
    {"irange", (PyCFunction)(void *)SFX##_irange, METH_VARARGS | METH_KEYWORDS, "List of elements between minimum and maximum."}, \
    {"islice", (PyCFunction)(void *)SFX##_islice, METH_VARARGS | METH_KEYWORDS, "List of elements by index slice."}, \
    {"contains_batch", SFX##_contains_batch, METH_O, "Bulk membership test -> list[bool]."}, \
    {"select_batch", SFX##_select_batch, METH_O, "Bulk order-statistic lookup -> list[int]."}, \
    {"to_list", SFX##_tolist, METH_NOARGS, "Sorted list of all elements."}, \
    {NULL, NULL, 0, NULL} \
}; \
static PySequenceMethods SFX##_as_seq = { .sq_length = SFX##_mp_len, .sq_contains = SFX##_sq_contains }; \
static PyMappingMethods SFX##_as_map = { .mp_length = SFX##_mp_len, .mp_subscript = SFX##_getitem }; \
static int SFX##_nb_bool(PyObject *self) { return LEN((PYT *)self) != 0; } \
static PyNumberMethods SFX##_as_num = { .nb_bool = SFX##_nb_bool }; \
static PyTypeObject SFX##Type = { \
    PyVarObject_HEAD_INIT(NULL, 0) \
    .tp_name = "_simd_ostree." NAME, .tp_basicsize = sizeof(PYT), \
    .tp_dealloc = SFX##_dealloc, .tp_repr = SFX##_repr, \
    .tp_as_number = &SFX##_as_num, .tp_as_sequence = &SFX##_as_seq, .tp_as_mapping = &SFX##_as_map, \
    .tp_flags = Py_TPFLAGS_DEFAULT, .tp_doc = NAME " backed by simd-ostree AVX-512 order-statistic B+Tree", \
    .tp_richcompare = SFX##_richcompare, .tp_iter = SFX##_iter, .tp_methods = SFX##_methods, \
    .tp_init = SFX##_init, .tp_new = SFX##_new, \
};

DEFINE_SET_TYPE(S64, PyS64, uint64_t, PyLong_FromUnsignedLongLong, s64_len, s64_select, s64_rank, s64_contains, s64_add, s64_discard, t, osbt64_init, osbt64_destroy, 0, UINT64_MAX, "SortedIntSet")
DEFINE_SET_TYPE(S32, PyS32, uint32_t, PyLong_FromUnsignedLong, s32_len, s32_select, s32_rank, s32_contains, s32_add, s32_discard, t, osbt32_init, osbt32_destroy, 1, UINT32_MAX, "SortedIntSet32")

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_simd_ostree", "Native simd-ostree sorted integer sets", -1, NULL, NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__simd_ostree(void) {
    if (PyType_Ready(&S64Type) < 0 || PyType_Ready(&S32Type) < 0) return NULL;
    if (PyType_Ready(&S64IterType) < 0 || PyType_Ready(&S32IterType) < 0) return NULL;
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    Py_INCREF(&S64Type); PyModule_AddObject(m, "SortedIntSet", (PyObject *)&S64Type);
    Py_INCREF(&S32Type); PyModule_AddObject(m, "SortedIntSet32", (PyObject *)&S32Type);
    return m;
}
