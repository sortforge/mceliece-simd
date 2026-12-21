#ifndef MCELIECE_SIMD_SHIM_CRYPTO_UINT32_H
#define MCELIECE_SIMD_SHIM_CRYPTO_UINT32_H
#include <stdint.h>
typedef uint32_t crypto_uint32;
extern volatile uint64_t mceliece_simd_internal_optblocker_64;

static inline crypto_uint32 crypto_uint32_equal_mask(crypto_uint32 x, crypto_uint32 y) {
    uint64_t d = (uint64_t)(x ^ y);
    uint64_t nz = (d | (0ULL - d)) >> 63;
    uint64_t eq = 1ULL ^ nz ^ mceliece_simd_internal_optblocker_64;
    return (crypto_uint32)(0ULL - eq);
}

static inline crypto_uint32 crypto_uint32_zero_01(crypto_uint32 x) {
    return crypto_uint32_equal_mask(x, 0u) & 1u;
}
#endif
