#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <sys/mman.h>

// Shared 64B / 2 MiB Huge-Page allocator for simd-ostree pools.
// Set simd_ostree_hugepages_mode = 1 (default, MADV_HUGEPAGE) or 0 (MADV_NOHUGEPAGE) for A/B testing.

static int simd_ostree_hugepages_mode = 1;

static inline void *simd_ostree_alloc_pool(size_t bytes, size_t *out_mapped_bytes) {
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (sz == 0) sz = 64;
    if (sz >= (2u << 20)) {
        // Round up to 2 MiB multiple and mmap so MADV_HUGEPAGE / MADV_NOHUGEPAGE applies cleanly
        size_t hp_align = (2u << 20);
        size_t map_sz = (sz + hp_align - 1u) & ~(hp_align - 1u);
        // Over-allocate by 2 MiB to guarantee exact 2 MiB virtual alignment (optimal for THP promotion!)
        void *raw = mmap(NULL, map_sz + hp_align, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
            uintptr_t base = (uintptr_t)raw;
            uintptr_t aligned = (base + hp_align - 1u) & ~(hp_align - 1u);
            size_t prefix = aligned - base;
            size_t suffix = hp_align - prefix;
            if (prefix > 0) munmap(raw, prefix);
            if (suffix > 0) munmap((void *)(aligned + map_sz), suffix);
            void *ptr = (void *)aligned;
#ifdef MADV_HUGEPAGE
            madvise(ptr, map_sz, simd_ostree_hugepages_mode ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#endif
            if (out_mapped_bytes) *out_mapped_bytes = map_sz;
            return ptr;
        }
    }
    if (out_mapped_bytes) *out_mapped_bytes = 0; // indicates heap aligned_alloc
    return aligned_alloc(64, sz);
}

static inline void simd_ostree_free_pool(void *ptr, size_t mapped_bytes) {
    if (!ptr) return;
    if (mapped_bytes > 0) munmap(ptr, mapped_bytes);
    else free(ptr);
}
