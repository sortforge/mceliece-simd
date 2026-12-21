#include "gf.h"
#include "params.h"
#include "crypto_int64.h"

gf gf_iszero(gf a)
{
    uint32_t t = a;
    t -= 1;
    t >>= 20;
    return (gf)t;
}

gf gf_add(gf in0, gf in1)
{
    return in0 ^ in1;
}

gf gf_mul(gf in0, gf in1)
{
    int i;
    uint32_t tmp;
    uint32_t t0 = in0;
    uint32_t t1 = in1;
    uint32_t t;

    tmp = t0 * (uint32_t)crypto_int64_bottombit_01(t1);
    for (i = 1; i < GFBITS; i++)
        tmp ^= t0 * (t1 & (1u << i));

    t = tmp & 0x7FC000u;
    tmp ^= (t >> 9) ^ (t >> 12);

    t = tmp & 0x3000u;
    tmp ^= (t >> 9) ^ (t >> 12);

    return (gf)(tmp & ((1u << GFBITS) - 1u));
}

static inline gf gf_sq(gf in)
{
    const uint32_t B[4] = { 0x55555555u, 0x33333333u, 0x0F0F0F0Fu, 0x00FF00FFu };
    uint32_t x = in;
    uint32_t t;

    x = (x | (x << 8)) & B[3];
    x = (x | (x << 4)) & B[2];
    x = (x | (x << 2)) & B[1];
    x = (x | (x << 1)) & B[0];

    t = x & 0x7FC000u;
    x ^= (t >> 9) ^ (t >> 12);

    t = x & 0x3000u;
    x ^= (t >> 9) ^ (t >> 12);

    return (gf)(x & ((1u << GFBITS) - 1u));
}

gf gf_inv(gf in)
{
    gf tmp_11, tmp_1111;
    gf out = in;

    out = gf_sq(out);
    tmp_11 = gf_mul(out, in);

    out = gf_sq(tmp_11);
    out = gf_sq(out);
    tmp_1111 = gf_mul(out, tmp_11);

    out = gf_sq(tmp_1111);
    out = gf_sq(out);
    out = gf_sq(out);
    out = gf_sq(out);
    out = gf_mul(out, tmp_1111);

    out = gf_sq(out);
    out = gf_sq(out);
    out = gf_mul(out, tmp_11);

    out = gf_sq(out);
    out = gf_mul(out, in);

    return gf_sq(out);
}

gf gf_frac(gf den, gf num)
{
    return gf_mul(gf_inv(den), num);
}

void GF_mul(gf *out, const gf *in0, const gf *in1)
{
    int i, j;
    gf prod[SYS_T * 2 - 1];

    for (i = 0; i < SYS_T * 2 - 1; i++)
        prod[i] = 0;

    for (i = 0; i < SYS_T; i++)
        for (j = 0; j < SYS_T; j++)
            prod[i + j] ^= gf_mul(in0[i], in1[j]);

    for (i = (SYS_T - 1) * 2; i >= SYS_T; i--) {
        prod[i - SYS_T + 9] ^= gf_mul(prod[i], (gf)877);
        prod[i - SYS_T + 7] ^= gf_mul(prod[i], (gf)2888);
        prod[i - SYS_T + 5] ^= gf_mul(prod[i], (gf)1781);
        prod[i - SYS_T + 0] ^= gf_mul(prod[i], (gf)373);
    }

    for (i = 0; i < SYS_T; i++)
        out[i] = prod[i];
}
