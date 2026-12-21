#ifndef MCELIECE_SIMD_SHIM_CRYPTO_UINT64_H
#define MCELIECE_SIMD_SHIM_CRYPTO_UINT64_H
#include <stdint.h>
typedef uint64_t crypto_uint64;
extern volatile uint64_t mceliece_simd_internal_optblocker_64;

static inline crypto_uint64 crypto_uint64_nonzero_mask(crypto_uint64 x) {
    uint64_t nz = (x | (0ULL - x)) >> 63;
    return 0ULL - (nz ^ mceliece_simd_internal_optblocker_64);
}

static inline crypto_uint64 crypto_uint64_zero_mask(crypto_uint64 x) {
    return ~crypto_uint64_nonzero_mask(x);
}

static inline crypto_uint64 crypto_uint64_equal_mask(crypto_uint64 x, crypto_uint64 y) {
    return crypto_uint64_zero_mask(x ^ y);
}

static inline crypto_uint64 crypto_uint64_leq_mask(crypto_uint64 x, crypto_uint64 y) {
    uint64_t diff = y - x;
    uint64_t gt = ((x & ~y) | (~(x ^ y) & diff)) >> 63;
    return 0ULL - ((1ULL ^ gt) ^ mceliece_simd_internal_optblocker_64);
}

static inline crypto_uint64 crypto_uint64_bitmod_mask(crypto_uint64 x, int64_t k) {
    uint64_t b = (x >> ((uint64_t)k & 63u)) & 1ULL;
    return 0ULL - (b ^ mceliece_simd_internal_optblocker_64);
}

static inline crypto_uint64 crypto_uint64_bottombit_01(crypto_uint64 x) {
    return x & 1ULL;
}

static inline crypto_uint64 crypto_uint64_topbit_01(crypto_uint64 x) {
    return x >> 63;
}

static inline crypto_uint64 crypto_uint64_bottomzeros_num(crypto_uint64 x) {
    uint64_t tz = ~x & (x - 1ULL);
    tz -= (tz >> 1) & 0x5555555555555555ULL;
    tz = (tz & 0x3333333333333333ULL) + ((tz >> 2) & 0x3333333333333333ULL);
    tz = (tz + (tz >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (tz * 0x0101010101010101ULL) >> 56;
}
#endif
