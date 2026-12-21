#include "gf.h"
#include "params.h"
#include "crypto_int64.h"

gf gf_mul(gf in0, gf in1)
{
    int i;
    uint64_t tmp;
    uint64_t t0 = in0;
    uint64_t t1 = in1;
    uint64_t t;

    tmp = t0 * (uint64_t)crypto_int64_bottombit_01(t1);
    for (i = 1; i < GFBITS; i++)
        tmp ^= t0 * (t1 & (1ULL << i));

    t = tmp & 0x1FF0000ULL;
    tmp ^= (t >> 9) ^ (t >> 10) ^ (t >> 12) ^ (t >> 13);

    t = tmp & 0x000E000ULL;
    tmp ^= (t >> 9) ^ (t >> 10) ^ (t >> 12) ^ (t >> 13);

    return (gf)(tmp & GFMASK);
}

static inline gf gf_sq2(gf in)
{
    int i;
    static const uint64_t B[4] = {
        0x1111111111111111ULL,
        0x0303030303030303ULL,
        0x000F000F000F000FULL,
        0x000000FF000000FFULL
    };
    static const uint64_t M[4] = {
        0x0001FF0000000000ULL,
        0x000000FF80000000ULL,
        0x000000007FC00000ULL,
        0x00000000003FE000ULL
    };

    uint64_t x = in;
    uint64_t t;

    x = (x | (x << 24)) & B[3];
    x = (x | (x << 12)) & B[2];
    x = (x | (x <<  6)) & B[1];
    x = (x | (x <<  3)) & B[0];

    for (i = 0; i < 4; i++) {
        t = x & M[i];
        x ^= (t >> 9) ^ (t >> 10) ^ (t >> 12) ^ (t >> 13);
    }

    return (gf)(x & GFMASK);
}

static inline gf gf_sqmul(gf in, gf m)
{
    int i;
    static const uint64_t M[3] = {
        0x0000001FF0000000ULL,
        0x000000000FF80000ULL,
        0x000000000007E000ULL
    };
    uint64_t t0 = in;
    uint64_t t1 = m;
    uint64_t x, t;

    x = (t1 << 6) * (t0 & (1ULL << 6));
    t0 ^= (t0 << 7);

    x ^= (t1 * (t0 & 0x04001ULL));
    x ^= (t1 * (t0 & 0x08002ULL)) << 1;
    x ^= (t1 * (t0 & 0x10004ULL)) << 2;
    x ^= (t1 * (t0 & 0x20008ULL)) << 3;
    x ^= (t1 * (t0 & 0x40010ULL)) << 4;
    x ^= (t1 * (t0 & 0x80020ULL)) << 5;

    for (i = 0; i < 3; i++) {
        t = x & M[i];
        x ^= (t >> 9) ^ (t >> 10) ^ (t >> 12) ^ (t >> 13);
    }

    return (gf)(x & GFMASK);
}

static inline gf gf_sq2mul(gf in, gf m)
{
    int i;
    static const uint64_t M[6] = {
        0x1FF0000000000000ULL,
        0x000FF80000000000ULL,
        0x000007FC00000000ULL,
        0x00000003FE000000ULL,
        0x0000000001FE0000ULL,
        0x000000000001E000ULL
    };
    uint64_t t0 = in;
    uint64_t t1 = m;
    uint64_t x, t;

    x = (t1 << 18) * (t0 & (1ULL << 6));
    t0 ^= (t0 << 21);

    x ^= (t1 * (t0 & 0x010000001ULL));
    x ^= (t1 * (t0 & 0x020000002ULL)) << 3;
    x ^= (t1 * (t0 & 0x040000004ULL)) << 6;
    x ^= (t1 * (t0 & 0x080000008ULL)) << 9;
    x ^= (t1 * (t0 & 0x100000010ULL)) << 12;
    x ^= (t1 * (t0 & 0x200000020ULL)) << 15;

    for (i = 0; i < 6; i++) {
        t = x & M[i];
        x ^= (t >> 9) ^ (t >> 10) ^ (t >> 12) ^ (t >> 13);
    }

    return (gf)(x & GFMASK);
}

gf gf_frac(gf den, gf num)
{
    gf tmp_11 = gf_sqmul(den, den);
    gf tmp_1111 = gf_sq2mul(tmp_11, tmp_11);
    gf out = gf_sq2(tmp_1111);
    out = gf_sq2mul(out, tmp_1111);
    out = gf_sq2(out);
    out = gf_sq2mul(out, tmp_1111);
    return gf_sqmul(out, num);
}

gf gf_inv(gf den)
{
    return gf_frac(den, (gf)1);
}

gf gf_iszero(gf a)
{
    uint32_t t = a;
    t -= 1;
    t >>= 19;
    return (gf)t;
}

void GF_mul(gf *out, const gf *in0, const gf *in1)
{
    int i, j;
    gf prod[255];

    for (i = 0; i < 255; i++)
        prod[i] = 0;

    for (i = 0; i < 128; i++)
        for (j = 0; j < 128; j++)
            prod[i + j] ^= gf_mul(in0[i], in1[j]);

    for (i = 254; i >= 128; i--) {
        prod[i - 123] ^= gf_mul(prod[i], (gf)7682);
        prod[i - 125] ^= gf_mul(prod[i], (gf)2159);
        prod[i - 128] ^= gf_mul(prod[i], (gf)3597);
    }

    for (i = 0; i < 128; i++)
        out[i] = prod[i];
}
