/*
 * 64-bit bitsliced GF(2^12) multiplication and GF(2^12)[y]/(y^64+y^3+y+z) multiplication
 * for mceliece348864{,f}.
 */
#include "vec.h"
#include "crypto_int64.h"

void vec_mul(vec *h, const vec *f, const vec *g)
{
    vec h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11;
    vec a0, a1, a2, a3, a4, a5;
    vec b0, b1, b2, b3, b4, b5;
    vec d;

    /* 6+6 Diagonal Karatsuba modulo x^12 + x^3 + 1 */
    a0 = f[0]; a1 = f[1]; a2 = f[2]; a3 = f[3]; a4 = f[4]; a5 = f[5];
    b0 = g[0]; b1 = g[1]; b2 = g[2]; b3 = g[3]; b4 = g[4]; b5 = g[5];

    d = a0 & b0; h0 = d; h6 = d;
    d = (a0 & b1) ^ (a1 & b0); h1 = d; h7 = d;
    d = (a0 & b2) ^ (a1 & b1) ^ (a2 & b0); h2 = d; h8 = d;
    d = (a0 & b3) ^ (a1 & b2) ^ (a2 & b1) ^ (a3 & b0); h3 = d; h9 = d;
    d = (a0 & b4) ^ (a1 & b3) ^ (a2 & b2) ^ (a3 & b1) ^ (a4 & b0); h4 = d; h10 = d;
    d = (a0 & b5) ^ (a1 & b4) ^ (a2 & b3) ^ (a3 & b2) ^ (a4 & b1) ^ (a5 & b0); h5 = d; h11 = d;
    d = (a1 & b5) ^ (a2 & b4) ^ (a3 & b3) ^ (a4 & b2) ^ (a5 & b1); h0 ^= d; h3 ^= d; h6 ^= d;
    d = (a2 & b5) ^ (a3 & b4) ^ (a4 & b3) ^ (a5 & b2); h1 ^= d; h4 ^= d; h7 ^= d;
    d = (a3 & b5) ^ (a4 & b4) ^ (a5 & b3); h2 ^= d; h5 ^= d; h8 ^= d;
    d = (a4 & b5) ^ (a5 & b4); h3 ^= d; h6 ^= d; h9 ^= d;
    d = a5 & b5; h4 ^= d; h7 ^= d; h10 ^= d;

    a0 = f[6]; a1 = f[7]; a2 = f[8]; a3 = f[9]; a4 = f[10]; a5 = f[11];
    b0 = g[6]; b1 = g[7]; b2 = g[8]; b3 = g[9]; b4 = g[10]; b5 = g[11];

    d = a0 & b0; h0 ^= d; h3 ^= d; h6 ^= d;
    d = (a0 & b1) ^ (a1 & b0); h1 ^= d; h4 ^= d; h7 ^= d;
    d = (a0 & b2) ^ (a1 & b1) ^ (a2 & b0); h2 ^= d; h5 ^= d; h8 ^= d;
    d = (a0 & b3) ^ (a1 & b2) ^ (a2 & b1) ^ (a3 & b0); h3 ^= d; h6 ^= d; h9 ^= d;
    d = (a0 & b4) ^ (a1 & b3) ^ (a2 & b2) ^ (a3 & b1) ^ (a4 & b0); h4 ^= d; h7 ^= d; h10 ^= d;
    d = (a0 & b5) ^ (a1 & b4) ^ (a2 & b3) ^ (a3 & b2) ^ (a4 & b1) ^ (a5 & b0); h5 ^= d; h8 ^= d; h11 ^= d;
    d = (a1 & b5) ^ (a2 & b4) ^ (a3 & b3) ^ (a4 & b2) ^ (a5 & b1); h0 ^= d; h3 ^= d; h6 ^= d; h9 ^= d;
    d = (a2 & b5) ^ (a3 & b4) ^ (a4 & b3) ^ (a5 & b2); h1 ^= d; h4 ^= d; h7 ^= d; h10 ^= d;
    d = (a3 & b5) ^ (a4 & b4) ^ (a5 & b3); h2 ^= d; h5 ^= d; h8 ^= d; h11 ^= d;
    d = (a4 & b5) ^ (a5 & b4); h0 ^= d; h6 ^= d; h9 ^= d;
    d = a5 & b5; h1 ^= d; h7 ^= d; h10 ^= d;

    a0 ^= f[0]; a1 ^= f[1]; a2 ^= f[2]; a3 ^= f[3]; a4 ^= f[4]; a5 ^= f[5];
    b0 ^= g[0]; b1 ^= g[1]; b2 ^= g[2]; b3 ^= g[3]; b4 ^= g[4]; b5 ^= g[5];

    h6  ^= a0 & b0;
    h7  ^= (a0 & b1) ^ (a1 & b0);
    h8  ^= (a0 & b2) ^ (a1 & b1) ^ (a2 & b0);
    h9  ^= (a0 & b3) ^ (a1 & b2) ^ (a2 & b1) ^ (a3 & b0);
    h10 ^= (a0 & b4) ^ (a1 & b3) ^ (a2 & b2) ^ (a3 & b1) ^ (a4 & b0);
    h11 ^= (a0 & b5) ^ (a1 & b4) ^ (a2 & b3) ^ (a3 & b2) ^ (a4 & b1) ^ (a5 & b0);
    d = (a1 & b5) ^ (a2 & b4) ^ (a3 & b3) ^ (a4 & b2) ^ (a5 & b1); h0 ^= d; h3 ^= d;
    d = (a2 & b5) ^ (a3 & b4) ^ (a4 & b3) ^ (a5 & b2); h1 ^= d; h4 ^= d;
    d = (a3 & b5) ^ (a4 & b4) ^ (a5 & b3); h2 ^= d; h5 ^= d;
    d = (a4 & b5) ^ (a5 & b4); h3 ^= d; h6 ^= d;
    d = a5 & b5; h4 ^= d; h7 ^= d;

    h[0]  = h0;  h[1]  = h1;  h[2]  = h2;  h[3]  = h3;
    h[4]  = h4;  h[5]  = h5;  h[6]  = h6;  h[7]  = h7;
    h[8]  = h8;  h[9]  = h9;  h[10] = h10; h[11] = h11;
}

void vec_GF_mul(vec out[GFBITS], vec v[GFBITS], gf a[SYS_T])
{
    int i, j;
    vec buf[GFBITS][2], prod[GFBITS], tmp[GFBITS];
    const vec allone = ~(vec)0;

    for (i = 0; i < GFBITS; i++) {
        buf[i][0] = 0;
        buf[i][1] = 0;
    }

    for (i = SYS_T - 1; i >= 0; i--) {
        for (j = 0; j < GFBITS; j++) {
            buf[j][1] <<= 1;
            buf[j][1] |= (vec)crypto_int64_negative_01((int64_t)buf[j][0]);
            buf[j][0] <<= 1;
        }
        vec_mul_gf_using_64(prod, v, a[i]);
        for (j = 0; j < GFBITS; j++)
            buf[j][0] ^= prod[j];
    }

    for (i = 0; i < GFBITS; i++)
        prod[i] = buf[i][1] & (allone << 3);

    vec_mul_gf_using_64(tmp, prod, 2);

    for (i = 0; i < GFBITS; i++) {
        buf[i][1] ^= prod[i] >> (SYS_T - 3);
        buf[i][0] ^= prod[i] << (64 - (SYS_T - 3));
        buf[i][1] ^= prod[i] >> (SYS_T - 1);
        buf[i][0] ^= prod[i] << (64 - (SYS_T - 1));
        buf[i][0] ^= tmp[i];
    }

    for (i = 0; i < GFBITS; i++)
        prod[i] = buf[i][1] & 0x7;

    vec_mul_gf_using_64(tmp, prod, 2);

    for (i = 0; i < GFBITS; i++) {
        buf[i][0] ^= prod[i] << (64 - (SYS_T - 3));
        buf[i][0] ^= prod[i] << (64 - (SYS_T - 1));
        buf[i][0] ^= tmp[i];
    }

    for (i = 0; i < GFBITS; i++)
        out[i] = buf[i][0];
}
