#ifndef MCELIECE_SIMD_SHIM_CRYPTO_INT64_H
#define MCELIECE_SIMD_SHIM_CRYPTO_INT64_H
#include <stdint.h>
typedef int64_t crypto_int64;

static inline crypto_int64 crypto_int64_bitmod_01(crypto_int64 x, int64_t k) {
    return (crypto_int64)(((uint64_t)x >> ((uint64_t)k & 63u)) & 1ULL);
}

static inline crypto_int64 crypto_int64_bottombit_01(crypto_int64 x) {
    return (crypto_int64)((uint64_t)x & 1ULL);
}

static inline crypto_int64 crypto_int64_negative_01(crypto_int64 x) {
    return (crypto_int64)((uint64_t)x >> 63);
}
#endif
