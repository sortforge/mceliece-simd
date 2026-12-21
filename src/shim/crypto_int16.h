#ifndef MCELIECE_SIMD_SHIM_CRYPTO_INT16_H
#define MCELIECE_SIMD_SHIM_CRYPTO_INT16_H
#include <stdint.h>
typedef int16_t crypto_int16;
extern volatile uint64_t mceliece_simd_internal_optblocker_64;

static inline crypto_int16 crypto_int16_equal_mask(crypto_int16 a, crypto_int16 b) {
    uint32_t d = (uint32_t)(uint16_t)a ^ (uint32_t)(uint16_t)b;
    uint32_t nz = (d | (0u - d)) >> 31;
    uint32_t eq = 1u ^ nz ^ (uint32_t)mceliece_simd_internal_optblocker_64;
    return (crypto_int16)(0u - eq);
}
#endif
