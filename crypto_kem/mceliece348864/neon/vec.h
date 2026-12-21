/*
 * 64-bit bitsliced GF(2^12) helpers for mceliece348864{,f}.
 */
#ifndef VEC_H
#define VEC_H

#include "params.h"
#include "gf.h"
#include "crypto_int64.h"
#include <stdint.h>

#define vec_mul    CRYPTO_NAMESPACE(vec_mul)
#define vec_GF_mul CRYPTO_NAMESPACE(vec_GF_mul)

typedef uint64_t vec;

void vec_mul(vec *h, const vec *f, const vec *g);
void vec_GF_mul(vec out[GFBITS], vec v[GFBITS], gf a[SYS_T]);

static inline void vec_add(vec *h, const vec *f, const vec *g)
{
    int b;
    for (b = 0; b < GFBITS; b++)
        h[b] = f[b] ^ g[b];
}

static inline void vec_mul_gf_using_64(vec out[GFBITS], const vec v[GFBITS], gf a)
{
    int i;
    vec bits[GFBITS];
    for (i = 0; i < GFBITS; i++)
        bits[i] = -(vec)crypto_int64_bitmod_01(a, i);
    vec_mul(out, v, bits);
}

#endif
