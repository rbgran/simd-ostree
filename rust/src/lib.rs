//! Safe Rust bindings for `simd-ostree` — Cache-Line-Native AVX-512 Order-Statistic B+Trees.

use std::ffi::c_void;

const EMPTY_SENTINEL: u32 = u32::MAX;

extern "C" {
    fn ffi_osbt32_new() -> *mut c_void;
    fn ffi_osbt32_free(t: *mut c_void);
    fn ffi_osbt32_len(t: *const c_void) -> u32;
    fn ffi_osbt32_insert(t: *mut c_void, k: u32) -> bool;
    fn ffi_osbt32_erase(t: *mut c_void, k: u32) -> bool;
    fn ffi_osbt32_contains(t: *const c_void, k: u32) -> bool;
    fn ffi_osbt32_rank(t: *const c_void, k: u32) -> u32;
    fn ffi_osbt32_select(t: *const c_void, idx: u32) -> u32;
    fn ffi_osbt32_select_batch(t: *const c_void, ks: *const u32, out: *mut u32, n: u32);

    fn ffi_osagg_new() -> *mut c_void;
    fn ffi_osagg_free(t: *mut c_void);
    fn ffi_osagg_len(t: *const c_void) -> u32;
    fn ffi_osagg_insert(t: *mut c_void, k: u32, v: i64) -> bool;
    fn ffi_osagg_erase(t: *mut c_void, k: u32) -> bool;
    fn ffi_osagg_update(t: *mut c_void, k: u32, v: i64) -> bool;
    fn ffi_osagg_get(t: *const c_void, k: u32, out: *mut i64) -> bool;
    fn ffi_osagg_rank(t: *const c_void, k: u32) -> u32;
    fn ffi_osagg_select(t: *const c_void, idx: u32) -> u32;
    fn ffi_osagg_prefix_sum(t: *const c_void, k: u32) -> i64;
    fn ffi_osagg_range_sum(t: *const c_void, lo: u32, hi: u32) -> i64;

    fn ffi_sharded_new() -> *mut c_void;
    fn ffi_sharded_free(t: *mut c_void);
    fn ffi_sharded_len(t: *const c_void) -> u32;
    fn ffi_sharded_insert(t: *mut c_void, k: u32) -> bool;
    fn ffi_sharded_erase(t: *mut c_void, k: u32) -> bool;
    fn ffi_sharded_contains(t: *const c_void, k: u32) -> bool;
    fn ffi_sharded_rank(t: *const c_void, k: u32) -> u32;
    fn ffi_sharded_select(t: *const c_void, idx: u32) -> u32;
    fn ffi_sharded_select_batch(t: *const c_void, ks: *const u32, out: *mut u32, n: u32);
}

/// Single-threaded 32-wide AVX-512 Order-Statistic Set (`u32` keys in `0..u32::MAX`).
pub struct SimdOsSet {
    ptr: *mut c_void,
}

impl SimdOsSet {
    pub fn new() -> Self { Self { ptr: unsafe { ffi_osbt32_new() } } }
    pub fn len(&self) -> usize { unsafe { ffi_osbt32_len(self.ptr) as usize } }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn insert(&mut self, key: u32) -> bool { assert!(key != EMPTY_SENTINEL); unsafe { ffi_osbt32_insert(self.ptr, key) } }
    pub fn remove(&mut self, key: u32) -> bool { assert!(key != EMPTY_SENTINEL); unsafe { ffi_osbt32_erase(self.ptr, key) } }
    pub fn contains(&self, key: u32) -> bool { assert!(key != EMPTY_SENTINEL); unsafe { ffi_osbt32_contains(self.ptr, key) } }
    pub fn rank(&self, key: u32) -> usize { assert!(key != EMPTY_SENTINEL); unsafe { ffi_osbt32_rank(self.ptr, key) as usize } }
    pub fn select(&self, idx: usize) -> Option<u32> {
        let v = unsafe { ffi_osbt32_select(self.ptr, idx as u32) };
        if v == EMPTY_SENTINEL { None } else { Some(v) }
    }
    pub fn select_batch(&self, indices: &[u32], out: &mut [u32]) {
        assert_eq!(indices.len(), out.len());
        unsafe { ffi_osbt32_select_batch(self.ptr, indices.as_ptr(), out.as_mut_ptr(), indices.len() as u32) }
    }
}
impl Default for SimdOsSet { fn default() -> Self { Self::new() } }
impl Drop for SimdOsSet { fn drop(&mut self) { unsafe { ffi_osbt32_free(self.ptr) } } }

/// Key-Value (`u32 -> i64`) AVX-512 Order-Statistic & 64-bit Range-Sum B+Tree.
pub struct SimdAggMap {
    ptr: *mut c_void,
}

impl SimdAggMap {
    pub fn new() -> Self { Self { ptr: unsafe { ffi_osagg_new() } } }
    pub fn len(&self) -> usize { unsafe { ffi_osagg_len(self.ptr) as usize } }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn insert(&mut self, key: u32, val: i64) -> bool { assert!(key != EMPTY_SENTINEL); unsafe { ffi_osagg_insert(self.ptr, key, val) } }
    pub fn remove(&mut self, key: u32) -> bool { assert!(key != EMPTY_SENTINEL); unsafe { ffi_osagg_erase(self.ptr, key) } }
    pub fn update(&mut self, key: u32, new_val: i64) -> bool { assert!(key != EMPTY_SENTINEL); unsafe { ffi_osagg_update(self.ptr, key, new_val) } }
    pub fn get(&self, key: u32) -> Option<i64> {
        assert!(key != EMPTY_SENTINEL);
        let mut out = 0i64;
        if unsafe { ffi_osagg_get(self.ptr, key, &mut out) } { Some(out) } else { None }
    }
    pub fn rank(&self, key: u32) -> usize { assert!(key != EMPTY_SENTINEL); unsafe { ffi_osagg_rank(self.ptr, key) as usize } }
    pub fn select(&self, idx: usize) -> Option<u32> {
        let v = unsafe { ffi_osagg_select(self.ptr, idx as u32) };
        if v == EMPTY_SENTINEL { None } else { Some(v) }
    }
    pub fn prefix_sum(&self, key: u32) -> i64 { assert!(key != EMPTY_SENTINEL); unsafe { ffi_osagg_prefix_sum(self.ptr, key) } }
    pub fn range_sum(&self, lo: u32, hi: u32) -> i64 { unsafe { ffi_osagg_range_sum(self.ptr, lo, hi) } }
}
impl Default for SimdAggMap { fn default() -> Self { Self::new() } }
impl Drop for SimdAggMap { fn drop(&mut self) { unsafe { ffi_osagg_free(self.ptr) } } }

/// 16-Shard Range-Partitioned Concurrent AVX-512 OLC Order-Statistic Set (`Send + Sync`).
pub struct ConcurrentShardedOsSet {
    ptr: *mut c_void,
}

unsafe impl Send for ConcurrentShardedOsSet {}
unsafe impl Sync for ConcurrentShardedOsSet {}

impl ConcurrentShardedOsSet {
    pub fn new() -> Self { Self { ptr: unsafe { ffi_sharded_new() } } }
    pub fn len(&self) -> usize { unsafe { ffi_sharded_len(self.ptr) as usize } }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn insert(&self, key: u32) -> bool { assert!(key != EMPTY_SENTINEL); unsafe { ffi_sharded_insert(self.ptr, key) } }
    pub fn remove(&self, key: u32) -> bool { assert!(key != EMPTY_SENTINEL); unsafe { ffi_sharded_erase(self.ptr, key) } }
    pub fn contains(&self, key: u32) -> bool { assert!(key != EMPTY_SENTINEL); unsafe { ffi_sharded_contains(self.ptr, key) } }
    pub fn rank(&self, key: u32) -> usize { assert!(key != EMPTY_SENTINEL); unsafe { ffi_sharded_rank(self.ptr, key) as usize } }
    pub fn select(&self, idx: usize) -> Option<u32> {
        let v = unsafe { ffi_sharded_select(self.ptr, idx as u32) };
        if v == EMPTY_SENTINEL { None } else { Some(v) }
    }
    pub fn select_batch(&self, indices: &[u32], out: &mut [u32]) {
        assert_eq!(indices.len(), out.len());
        unsafe { ffi_sharded_select_batch(self.ptr, indices.as_ptr(), out.as_mut_ptr(), indices.len() as u32) }
    }
}
impl Default for ConcurrentShardedOsSet { fn default() -> Self { Self::new() } }
impl Drop for ConcurrentShardedOsSet { fn drop(&mut self) { unsafe { ffi_sharded_free(self.ptr) } } }

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn test_simd_os_set_basic_and_batch() {
        let mut s = SimdOsSet::new();
        for i in 0..5000u32 { assert!(s.insert(i * 3)); }
        assert_eq!(s.len(), 5000);
        assert_eq!(s.rank(300), 100);
        assert_eq!(s.select(100), Some(300));
        let ks: Vec<u32> = (0..64).map(|i| i * 50).collect();
        let mut out = vec![0u32; 64];
        s.select_batch(&ks, &mut out);
        for (i, &v) in out.iter().enumerate() { assert_eq!(v, (i as u32) * 50 * 3); }
        for i in 0..2500u32 { assert!(s.remove(i * 6)); }
        assert_eq!(s.len(), 2500);
    }

    #[test]
    fn test_simd_agg_map_range_sum() {
        let mut m = SimdAggMap::new();
        for i in 0..1000u32 { assert!(m.insert(i * 10, (i as i64) - 500)); }
        assert_eq!(m.get(500), Some(-450));
        assert!(m.update(500, 1000));
        assert_eq!(m.get(500), Some(1000));
        let expected: i64 = (10..50).map(|i| if i == 50 { 1000 } else { (i as i64) - 500 }).sum();
        assert_eq!(m.range_sum(100, 500), expected);
    }

    #[test]
    fn test_concurrent_sharded_8_threads() {
        let set = Arc::new(ConcurrentShardedOsSet::new());
        let mut handles = Vec::new();
        for tid in 0..8u32 {
            let s = Arc::clone(&set);
            handles.push(thread::spawn(move || {
                for i in 0..2000u32 {
                    let key = ((i & 15) << 28) | ((i * 8) + tid);
                    assert!(s.insert(key));
                }
                for i in 0..1000u32 {
                    let key = ((i & 15) << 28) | ((i * 8) + tid);
                    assert!(s.contains(key));
                }
            }));
        }
        for h in handles { h.join().unwrap(); }
        assert_eq!(set.len(), 16000);
        let ks = [0u32, 100, 5000, 15999];
        let mut out = [0u32; 4];
        set.select_batch(&ks, &mut out);
        for (&k, &v) in ks.iter().zip(out.iter()) {
            assert_eq!(set.rank(v), k as usize);
        }
    }
}
