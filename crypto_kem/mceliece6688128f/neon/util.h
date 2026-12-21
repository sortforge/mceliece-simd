/*
 * Little-endian load/store helpers with NEON unaligned 128-bit load/store (mceliece6688128{,f}).
 */
#ifndef UTIL_H
#define UTIL_H

#include "vec128_gf.h"
#include "crypto_int64.h"
#include <stdint.h>

static inline void store_i(unsigned char *out, uint64_t in, int i)
{
    int j;
    for (j = 0; j < i; j++)
        out[j] = (unsigned char)((in >> (j * 8)) & 0xFF);
}

static inline void store_gf(unsigned char *dest, uint16_t a)
{
    dest[0] = (unsigned char)(a & 0xFF);
    dest[1] = (unsigned char)(a >> 8);
}

static inline uint16_t load_gf(const unsigned char *src)
{
    uint16_t a = src[1];
    a <<= 8;
    a |= src[0];
    return a & GFMASK;
}

static inline uint32_t load4(const unsigned char *src)
{
    uint32_t a;
    a  = src[3]; a <<= 8;
    a |= src[2]; a <<= 8;
    a |= src[1]; a <<= 8;
    a |= src[0];
    return a;
}

static inline void irr_load(vec128 *out, const unsigned char *in)
{
    int i, j;
    uint64_t v0, v1;
    uint16_t irr[SYS_T + 1];

    for (i = 0; i < SYS_T; i++)
        irr[i] = load_gf(in + i * 2);
    irr[SYS_T] = 1;

    for (i = 0; i < GFBITS; i++) {
        v0 = 0;
        v1 = 0;
        for (j = 63; j >= 0; j--) {
            v0 <<= 1;
            v0 |= (uint64_t)crypto_int64_bitmod_01(irr[j], i);
        }
        for (j = SYS_T; j >= 64; j--) {
            v1 <<= 1;
            v1 |= (uint64_t)crypto_int64_bitmod_01(irr[j], i);
        }
        out[i] = vec128_set2x(v0, v1);
    }
}

static inline void store8(unsigned char *out, uint64_t in)
{
    out[0] = (unsigned char)((in >> 0x00) & 0xFF);
    out[1] = (unsigned char)((in >> 0x08) & 0xFF);
    out[2] = (unsigned char)((in >> 0x10) & 0xFF);
    out[3] = (unsigned char)((in >> 0x18) & 0xFF);
    out[4] = (unsigned char)((in >> 0x20) & 0xFF);
    out[5] = (unsigned char)((in >> 0x28) & 0xFF);
    out[6] = (unsigned char)((in >> 0x30) & 0xFF);
    out[7] = (unsigned char)((in >> 0x38) & 0xFF);
}

static inline uint64_t load8(const unsigned char *in)
{
    int i;
    uint64_t ret = in[7];
    for (i = 6; i >= 0; i--) {
        ret <<= 8;
        ret |= in[i];
    }
    return ret;
}

static inline vec128 load16(const unsigned char *in)
{
    return vec128_load_unaligned(in);
}

static inline void store16(unsigned char *out, vec128 in)
{
    vec128_store_unaligned(out, in);
}

#endif
