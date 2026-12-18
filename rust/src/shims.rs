//! BTreeSet-compatible shims backed by simd-ostree AVX-512 order-statistic B+Trees.
//!
//! The underlying trees reserve T::MAX as an internal empty-slot sentinel, so the shim stores
//! T::MAX in a side flag. Every method therefore behaves exactly like BTreeSet<T> over the full
//! value range of u32 / u64.

use crate::{SimdOsSet, SimdOsSet64};
use std::iter::FromIterator;
use std::ops::{Bound, RangeBounds};

mod sealed {
    pub trait Sealed {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
}

/// Unsigned integer key types supported by the ordered-set shims.
pub trait ShimKey: sealed::Sealed + Copy + Ord + std::fmt::Debug {
    #[doc(hidden)]
    type Tree;
    #[doc(hidden)]
    fn t_new() -> Self::Tree;
    #[doc(hidden)]
    fn t_len(t: &Self::Tree) -> usize;
    #[doc(hidden)]
    fn t_insert(t: &mut Self::Tree, v: Self) -> bool;
    #[doc(hidden)]
    fn t_remove(t: &mut Self::Tree, v: Self) -> bool;
    #[doc(hidden)]
    fn t_contains(t: &Self::Tree, v: Self) -> bool;
    /// Number of stored (non-sentinel) keys strictly less than v.
    #[doc(hidden)]
    fn t_rank(t: &Self::Tree, v: Self) -> usize;
    #[doc(hidden)]
    fn t_select(t: &Self::Tree, k: usize) -> Option<Self>;
    #[doc(hidden)]
    fn is_sentinel(v: Self) -> bool;
    #[doc(hidden)]
    fn max_value() -> Self;
}

impl ShimKey for u32 {
    type Tree = SimdOsSet;
    fn t_new() -> Self::Tree { SimdOsSet::new() }
    fn t_len(t: &Self::Tree) -> usize { t.len() }
    fn t_insert(t: &mut Self::Tree, v: Self) -> bool { t.insert(v) }
    fn t_remove(t: &mut Self::Tree, v: Self) -> bool { t.remove(v) }
    fn t_contains(t: &Self::Tree, v: Self) -> bool { t.contains(v) }
    fn t_rank(t: &Self::Tree, v: Self) -> usize { t.rank(v) }
    fn t_select(t: &Self::Tree, k: usize) -> Option<Self> { t.select(k) }
    fn is_sentinel(v: Self) -> bool { v == u32::MAX }
    fn max_value() -> Self { u32::MAX }
}

impl ShimKey for u64 {
    type Tree = SimdOsSet64;
    fn t_new() -> Self::Tree { SimdOsSet64::new() }
    fn t_len(t: &Self::Tree) -> usize { t.len() }
    fn t_insert(t: &mut Self::Tree, v: Self) -> bool { t.insert(v) }
    fn t_remove(t: &mut Self::Tree, v: Self) -> bool { t.remove(v) }
    fn t_contains(t: &Self::Tree, v: Self) -> bool { t.contains(v) }
    fn t_rank(t: &Self::Tree, v: Self) -> usize { t.rank(v) }
    fn t_select(t: &Self::Tree, k: usize) -> Option<Self> { t.select(k) }
    fn is_sentinel(v: Self) -> bool { v == u64::MAX }
    fn max_value() -> Self { u64::MAX }
}

/// Ordered set with BTreeSet-compatible semantics plus O(log n) rank / select.
pub struct OrderedBTreeSet<T: ShimKey> {
    tree: T::Tree,
    has_max: bool,
}

/// BTreeSet<u32>-compatible ordered set backed by the 32-wide AVX-512 B+Tree.
pub type OrderedBTreeSet32 = OrderedBTreeSet<u32>;
/// BTreeSet<u64>-compatible ordered set backed by the 16-wide 64-bit AVX-512 B+Tree.
pub type OrderedBTreeSet64 = OrderedBTreeSet<u64>;

impl<T: ShimKey> OrderedBTreeSet<T> {
    pub fn new() -> Self { Self { tree: T::t_new(), has_max: false } }

    pub fn len(&self) -> usize { T::t_len(&self.tree) + self.has_max as usize }
    pub fn is_empty(&self) -> bool { self.len() == 0 }

    pub fn insert(&mut self, v: T) -> bool {
        if T::is_sentinel(v) {
            let was = self.has_max;
            self.has_max = true;
            return !was;
        }
        T::t_insert(&mut self.tree, v)
    }

    pub fn remove(&mut self, v: &T) -> bool {
        if T::is_sentinel(*v) {
            let was = self.has_max;
            self.has_max = false;
            return was;
        }
        T::t_remove(&mut self.tree, *v)
    }

    pub fn contains(&self, v: &T) -> bool {
        if T::is_sentinel(*v) { self.has_max } else { T::t_contains(&self.tree, *v) }
    }

    pub fn clear(&mut self) {
        self.tree = T::t_new();
        self.has_max = false;
    }

    /// Number of elements strictly less than v (equivalent to self.range(..v).count()).
    pub fn rank(&self, v: &T) -> usize {
        if T::is_sentinel(*v) { T::t_len(&self.tree) } else { T::t_rank(&self.tree, *v) }
    }

    /// The element at sorted position k (0-based), or None if k >= len().
    pub fn select(&self, k: usize) -> Option<T> {
        let n = T::t_len(&self.tree);
        if k < n {
            T::t_select(&self.tree, k)
        } else if k == n && self.has_max {
            Some(T::max_value())
        } else {
            None
        }
    }

    /// Alias of [select](Self::select).
    pub fn nth(&self, k: usize) -> Option<T> { self.select(k) }

    pub fn first(&self) -> Option<T> { self.select(0) }
    pub fn last(&self) -> Option<T> { self.len().checked_sub(1).and_then(|i| self.select(i)) }

    pub fn pop_first(&mut self) -> Option<T> {
        let v = self.first()?;
        self.remove(&v);
        Some(v)
    }

    pub fn pop_last(&mut self) -> Option<T> {
        let v = self.last()?;
        self.remove(&v);
        Some(v)
    }

    pub fn to_vec(&self) -> Vec<T> {
        (0..self.len()).map(|i| self.select(i).unwrap()).collect()
    }

    /// Sorted elements within bounds, like self.range(bounds).copied().collect::<Vec<_>>().
    pub fn range_vec<R: RangeBounds<T>>(&self, bounds: R) -> Vec<T> {
        let len = self.len();
        let start = match bounds.start_bound() {
            Bound::Included(v) => self.rank(v),
            Bound::Excluded(v) => self.rank(v) + self.contains(v) as usize,
            Bound::Unbounded => 0,
        };
        let end = match bounds.end_bound() {
            Bound::Included(v) => self.rank(v) + self.contains(v) as usize,
            Bound::Excluded(v) => self.rank(v),
            Bound::Unbounded => len,
        };
        if start >= end { return Vec::new(); }
        (start..end).map(|i| self.select(i).unwrap()).collect()
    }

    /// Bulk membership test.
    pub fn contains_batch(&self, keys: &[T]) -> Vec<bool> {
        keys.iter().map(|k| self.contains(k)).collect()
    }

    /// Bulk order-statistic lookup (None for out-of-range indices).
    pub fn select_batch(&self, ks: &[usize]) -> Vec<Option<T>> {
        ks.iter().map(|&k| self.select(k)).collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = T> + '_ {
        (0..self.len()).map(move |i| self.select(i).unwrap())
    }
}

impl<T: ShimKey> Default for OrderedBTreeSet<T> {
    fn default() -> Self { Self::new() }
}

impl<T: ShimKey> FromIterator<T> for OrderedBTreeSet<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut s = Self::new();
        s.extend(iter);
        s
    }
}

impl<T: ShimKey> Extend<T> for OrderedBTreeSet<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        for v in iter { self.insert(v); }
    }
}

impl<T: ShimKey> IntoIterator for OrderedBTreeSet<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;
    fn into_iter(self) -> Self::IntoIter { self.to_vec().into_iter() }
}

impl<'a, T: ShimKey> IntoIterator for &'a OrderedBTreeSet<T> {
    type Item = T;
    type IntoIter = Box<dyn Iterator<Item = T> + 'a>;
    fn into_iter(self) -> Self::IntoIter { Box::new(self.iter()) }
}

impl<T: ShimKey> Clone for OrderedBTreeSet<T> {
    fn clone(&self) -> Self { self.iter().collect() }
}

impl<T: ShimKey> PartialEq for OrderedBTreeSet<T> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}
impl<T: ShimKey> Eq for OrderedBTreeSet<T> {}

impl<T: ShimKey> std::fmt::Debug for OrderedBTreeSet<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.debug_set().entries(self.iter()).finish() }
}

#[cfg(test)]
mod shim_tests {
    use super::*;
    use std::collections::BTreeSet;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }
    }

    fn run<T>(seed: u64, ops: usize, mk: impl Fn(u64) -> T, range_hi: u64) -> (usize, usize)
    where
        T: ShimKey,
    {
        let mut rng = Rng(seed);
        let mut a: OrderedBTreeSet<T> = OrderedBTreeSet::new();
        let mut b: BTreeSet<T> = BTreeSet::new();
        let mut checked = 0usize;
        for i in 0..ops {
            let r = rng.next();
            let v = mk(match r % 16 {
                0 => 0,
                1 => u64::MAX,
                2..=5 => (r >> 8) % 64,
                6..=9 => (r >> 8) % range_hi,
                _ => r >> 8,
            });
            match r % 11 {
                0 | 1 | 2 | 3 => { assert_eq!(a.insert(v), b.insert(v)); }
                4 | 5 | 6 => { assert_eq!(a.remove(&v), b.remove(&v)); }
                7 => { assert_eq!(a.contains(&v), b.contains(&v)); }
                8 => { assert_eq!(a.rank(&v), b.range(..v).count()); }
                9 => {
                    let k = ((r >> 16) as usize) % (b.len() + 2);
                    assert_eq!(a.select(k), b.iter().nth(k).copied());
                    assert_eq!(a.nth(k), b.iter().nth(k).copied());
                }
                _ => {
                    match (r >> 20) % 6 {
                        0 => { assert_eq!(a.first(), b.first().copied()); }
                        1 => { assert_eq!(a.last(), b.last().copied()); }
                        2 => { assert_eq!(a.pop_first(), b.pop_first()); }
                        3 => { assert_eq!(a.pop_last(), b.pop_last()); }
                        4 => {
                            let lo = mk((r >> 24) % range_hi);
                            let hi = mk((r >> 40) % range_hi);
                            let bounds = if lo <= hi { lo..=hi } else { hi..=lo };
                            let expect: Vec<T> = b.range(bounds.clone()).copied().collect();
                            assert_eq!(a.range_vec(bounds), expect);
                        }
                        _ => {
                            if (r >> 30) % 50 == 0 { a.clear(); b.clear(); }
                            assert_eq!(a.to_vec(), b.iter().copied().collect::<Vec<T>>());
                        }
                    }
                }
            }
            assert_eq!(a.len(), b.len(), "len mismatch at op {}", i);
            assert_eq!(a.is_empty(), b.is_empty());
            if i % 500 == 0 {
                assert_eq!(a.to_vec(), b.iter().copied().collect::<Vec<T>>());
                let keys: Vec<T> = (0..64).map(|_| mk(rng.next() % range_hi)).collect();
                let expect: Vec<bool> = keys.iter().map(|k| b.contains(k)).collect();
                assert_eq!(a.contains_batch(&keys), expect);
                let ks: Vec<usize> = (0..64).map(|_| (rng.next() as usize) % (b.len() + 3)).collect();
                let expect: Vec<Option<T>> = ks.iter().map(|&k| b.iter().nth(k).copied()).collect();
                assert_eq!(a.select_batch(&ks), expect);
                checked += 1;
            }
        }
        assert_eq!(a.to_vec(), b.iter().copied().collect::<Vec<T>>());
        let collected: OrderedBTreeSet<T> = b.iter().copied().collect();
        assert_eq!(collected.to_vec(), b.iter().copied().collect::<Vec<T>>());
        let mut ext = OrderedBTreeSet::<T>::default();
        ext.extend(b.iter().copied());
        assert_eq!(ext, collected);
        assert_eq!(collected.clone(), ext);
        let owned: Vec<T> = ext.into_iter().collect();
        assert_eq!(owned, b.iter().copied().collect::<Vec<T>>());
        let by_ref: Vec<T> = (&collected).into_iter().collect();
        assert_eq!(by_ref, owned);
        let mut c = collected.clone();
        let mut popped = 0;
        while let Some(x) = c.pop_first() { assert!(b.contains(&x)); popped += 1; }
        assert_eq!(popped, b.len());
        assert!(c.is_empty());
        (ops, checked)
    }

    #[test]
    fn ordered_btree_set32_matches_std() {
        let (ops, snaps) = run::<u32>(0x1234_5678_9abc_def1, 60_000, |x| x as u32, 4096);
        let (ops2, _) = run::<u32>(0xfeed_beef_0000_0001, 20_000, |x| if x % 3 == 0 { u32::MAX } else { x as u32 }, 8);
        println!("OrderedBTreeSet32: {} + {} ops, {} full snapshots, 0 mismatches", ops, ops2, snaps);
    }

    #[test]
    fn ordered_btree_set64_matches_std() {
        let (ops, snaps) = run::<u64>(0x0f1e_2d3c_4b5a_6978, 60_000, |x| x, 4096);
        let (ops2, _) = run::<u64>(0xfeed_beef_0000_0002, 20_000, |x| if x % 3 == 0 { u64::MAX } else { (x << 32) | (x & 0xffff) }, 8);
        println!("OrderedBTreeSet64: {} + {} ops, {} full snapshots, 0 mismatches", ops, ops2, snaps);
    }
}
