/*
 * Common SUPERCOP Classic McEliece KEM operations (keypair, enc, dec) for AVX-512.
 * Supports overlap safety (c == key or sk == key in dec) and unaligned pointers.
 */
#ifndef MCELIECE_KEM_COMMON_H
#define MCELIECE_KEM_COMMON_H

#include <stdint.h>
#include <string.h>
#include "params.h"
#include "hash.h"
#include "randombytes.h"
#include "operations.h"

static inline uint32_t mc512_load4_le(const unsigned char *src) {
    uint32_t v;
    memcpy(&v, src, 4);
    return v;
}

static inline void mc512_store8_le(unsigned char *dst, uint64_t v) {
    memcpy(dst, &v, 8);
}

static inline uint16_t mc512_load_gf_le(const unsigned char *src) {
    uint16_t v;
    memcpy(&v, src, 2);
    return (uint16_t)(v & GFMASK);
}

static inline void mc512_store_gf_le(unsigned char *dst, uint16_t v) {
    dst[0] = (unsigned char)(v & 0xFFu);
    dst[1] = (unsigned char)(v >> 8);
}

#endif /* MCELIECE_KEM_COMMON_H */
