CC      := gcc
CFLAGS  := -O3 -march=native -funroll-loops -Wall -Wextra -Wno-unused-function -Iinclude -Ibenchmarks
LDFLAGS := -pthread

.PHONY: all test bench realworld rust-test clean

all: test

test: tests/fuzz_test tests/fuzz_w32 tests/fuzz_u64 tests/fuzz_agg tests/stress_mt tests/stress_dynshard
	./tests/fuzz_test
	./tests/fuzz_w32
	./tests/fuzz_agg
	./tests/fuzz_u64
	./tests/stress_mt
	./tests/stress_dynshard

tests/fuzz_test: tests/fuzz_test.c include/os_btree_avx512.h benchmarks/os_btree_scalar.h benchmarks/os_rbtree.h
	$(CC) $(CFLAGS) $< -o $@

tests/fuzz_w32: tests/fuzz_w32.c include/os_btree_avx512.h include/os_btree_avx512_w32.h benchmarks/os_rbtree.h
	$(CC) $(CFLAGS) $< -o $@

tests/fuzz_agg: tests/fuzz_agg.c include/os_agg_btree_avx512.h benchmarks/os_agg_rbtree.h
	$(CC) $(CFLAGS) $< -o $@

tests/stress_mt: tests/stress_mt.c include/os_btree_avx512_olc.h include/os_btree_avx512_sharded.h benchmarks/os_rbtree.h
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@

realworld: benchmarks/realworld_redis_zset benchmarks/realworld_lob
	./benchmarks/realworld_redis_zset
	./benchmarks/realworld_lob

benchmarks/realworld_redis_zset: benchmarks/realworld_redis_zset.c include/os_btree_avx512_w32.h include/os_btree_avx512_sharded.h
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@

benchmarks/realworld_lob: benchmarks/realworld_lob.c include/os_agg_btree_avx512.h benchmarks/os_agg_rbtree.h
	$(CC) $(CFLAGS) $< -o $@

bench: benchmarks/bench_v2 benchmarks/bench_agg benchmarks/bench_mt benchmarks/bench_sharded_batch
	./benchmarks/bench_v2
	./benchmarks/bench_agg
	./benchmarks/bench_mt
	./benchmarks/bench_sharded_batch

benchmarks/bench_v2: benchmarks/bench_v2.c include/os_btree_avx512.h include/os_btree_avx512_w32.h
	$(CC) $(CFLAGS) $< -o $@

benchmarks/bench_agg: benchmarks/bench_agg.c include/os_agg_btree_avx512.h
	$(CC) $(CFLAGS) $< -o $@

benchmarks/bench_mt: benchmarks/bench_mt.c include/os_btree_avx512_olc.h include/os_btree_avx512_sharded.h
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@

benchmarks/bench_sharded_batch: benchmarks/bench_sharded_batch.c include/os_btree_avx512_sharded.h
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@

rust-test:
	cd rust && cargo test --release

clean:
	rm -f tests/fuzz_test tests/fuzz_w32 tests/fuzz_agg tests/stress_mt \
	      benchmarks/bench benchmarks/bench_v2 benchmarks/bench_agg benchmarks/bench_mt \
	      benchmarks/bench_sharded_batch benchmarks/realworld_redis_zset benchmarks/realworld_lob

tests/fuzz_u64: tests/fuzz_u64.c include/os_btree_avx512_u64.h benchmarks/os_rbtree_u64.h
	$(CC) $(CFLAGS) $< -o $@

tests/stress_dynshard: tests/stress_dynshard.c include/os_btree_avx512_dynshard.h include/os_btree_avx512_olc.h benchmarks/os_rbtree.h
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@

benchmarks/bench_prod: benchmarks/bench_prod.c include/os_btree_avx512_w32.h include/os_btree_avx512_u64.h include/os_btree_avx512_dynshard.h
	$(CC) $(CFLAGS) $(LDFLAGS) $< -o $@

# ---- Drop-in shims (Rust / Python / C++ / Redis-Valkey) ----
PY_EXT := $(shell python3-config --extension-suffix 2>/dev/null || echo .so)
PY_INC := $(shell python3-config --includes 2>/dev/null)

.PHONY: shims test-shims
shims:
	@if [ -n "$(PY_INC)" ]; then \
	  $(CC) -shared -fPIC $(CFLAGS) $(PY_INC) shims/python/simd_ostree_module.c -o shims/python/_simd_ostree$(PY_EXT); \
	else echo "Python.h not found: skipping CPython extension (ctypes fallback still built)"; fi
	$(CC) -shared -fPIC $(CFLAGS) shims/python/simd_ostree_ctypes.c -o shims/python/libsimd_ostree_py.so
	$(CC) -shared -fPIC $(CFLAGS) -DSIMD_ZSET_BUILD_MODULE -Ishims/redis shims/redis/simd_zset_module.c -o shims/redis/simd_zset.so -lm

test-shims: shims
	cd rust && cargo test --release
	cd shims/python && python3 test_python_shim.py
	@if command -v g++ >/dev/null 2>&1; then \
	  g++ -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude tests/test_cpp_shim.cpp -o tests/test_cpp_shim && ./tests/test_cpp_shim; \
	else echo "g++ not installed: C++ shim test skipped"; fi
	$(CC) -O2 -march=native -Wall -Wextra -Wno-unused-function -rdynamic -Ishims/redis -Iinclude shims/redis/test_redis_shim.c shims/redis/simd_zset_module.c -o shims/redis/test_redis_shim -ldl -lm
	cd shims/redis && ./test_redis_shim
