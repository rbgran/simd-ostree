# Build from the repository root:
#   docker build -f examples/redis-docker/Dockerfile -t redis-simd .
#
# Stage 1 compiles shims/redis/simd_zset.so with AVX-512; stage 2 is Redis 8 with the module loaded.
FROM gcc:14 AS builder
ARG BUILD_ARCH="-mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vbmi2"
WORKDIR /src
COPY include/ include/
COPY shims/redis/ shims/redis/
RUN gcc -shared -fPIC -O3 -funroll-loops ${BUILD_ARCH} -Wall -Wextra -Wno-unused-function \
        -DSIMD_ZSET_BUILD_MODULE -Ishims/redis -Iinclude \
        shims/redis/simd_zset_module.c -o /simd_zset.so -lm

FROM redis:8-bookworm
COPY --from=builder /simd_zset.so /usr/lib/redis/modules/simd_zset.so
EXPOSE 6379
CMD ["redis-server", "--loadmodule", "/usr/lib/redis/modules/simd_zset.so", "--save", "", "--appendonly", "no"]
