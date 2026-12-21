#ifndef MCELIECE_SIMD_SHIM_CRYPTO_UINT16_H
#define MCELIECE_SIMD_SHIM_CRYPTO_UINT16_H
#include <stdint.h>
typedef uint16_t crypto_uint16;
extern volatile uint64_t mceliece_simd_internal_optblocker_64;

static inline crypto_uint16 crypto_uint16_nonzero_mask(crypto_uint16 x) {
    uint32_t v = (uint32_t)x;
    uint32_t nz = (v | (0u - v)) >> 31;
    return (crypto_uint16)(0u - (nz ^ (uint32_t)mceliece_simd_internal_optblocker_64));
}

static inline crypto_uint16 crypto_uint16_zero_mask(crypto_uint16 x) {
    return (crypto_uint16)~crypto_uint16_nonzero_mask(x);
}

static inline crypto_uint16 crypto_uint16_zero_01(crypto_uint16 x) {
    return (crypto_uint16)(crypto_uint16_zero_mask(x) & 1u);
}

static inline crypto_uint16 crypto_uint16_smaller_mask(crypto_uint16 x, crypto_uint16 y) {
    uint32_t lt = ((uint32_t)x - (uint32_t)y) >> 31;
    return (crypto_uint16)(0u - (lt ^ (uint32_t)mceliece_simd_internal_optblocker_64));
}
#endif
