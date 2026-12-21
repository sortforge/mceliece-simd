/*
 * 128-bit NEON bitsliced GF(2^13) algebra (mceliece6688128{,f}).
 */
#ifndef VEC128_GF_H
#define VEC128_GF_H

#include "params.h"
#include "gf.h"
#include "vec128.h"
#include "crypto_int64.h"

#define vec128_mul    CRYPTO_NAMESPACE(vec128_mul)
#define vec128_sq     CRYPTO_NAMESPACE(vec128_sq)
#define vec128_inv    CRYPTO_NAMESPACE(vec128_inv)
#define vec128_mul_GF CRYPTO_NAMESPACE(vec128_mul_GF)

void vec128_mul(vec128 *h, const vec128 *f, const vec128 *g);
void vec128_sq(vec128 *out, const vec128 *in);
void vec128_inv(vec128 *out, const vec128 *in);
void vec128_mul_GF(vec128 out[GFBITS], vec128 v[GFBITS], gf a[SYS_T]);

static inline void vec128_copy(vec128 *dest, const vec128 *src)
{
    int i;
    for (i = 0; i < GFBITS; i++)
        dest[i] = src[i];
}

static inline void vec128_add(vec128 *c, const vec128 *a, const vec128 *b)
{
    int i;
    for (i = 0; i < GFBITS; i++)
        c[i] = vec128_xor(a[i], b[i]);
}

static inline vec128 vec128_or_reduce(const vec128 *a)
{
    vec128 r0 = vec128_or(a[0], a[1]);
    vec128 r1 = vec128_or(a[2], a[3]);
    vec128 r2 = vec128_or(a[4], a[5]);
    vec128 r3 = vec128_or(a[6], a[7]);
    vec128 r4 = vec128_or(a[8], a[9]);
    vec128 r5 = vec128_or(a[10], a[11]);
    return vec128_or(vec128_or(vec128_or(r0, r1), vec128_or(r2, r3)),
                     vec128_or(vec128_or(r4, r5), a[12]));
}

static inline void vec128_mul_gf(vec128 out[GFBITS], const vec128 v[GFBITS], gf a)
{
    int i;
    vec128 bits[GFBITS];
    for (i = 0; i < GFBITS; i++)
        bits[i] = vec128_setbits((uint64_t)crypto_int64_bitmod_01(a, i));
    vec128_mul(out, v, bits);
}

#endif
