/*
 * Secret-key Goppa polynomial generation for mceliece6688128{,f}.
 */
#include "sk_gen.h"
#include "transpose.h"
#include "params.h"
#include "vec128_gf.h"
#include "util.h"
#include "gf.h"
#include "crypto_declassify.h"
#include "crypto_uint16.h"
#include "crypto_int64.h"

static inline crypto_uint16 gf_is_zero_declassify(gf t)
{
    crypto_uint16 mask = crypto_uint16_zero_mask(t);
    crypto_declassify(&mask, sizeof mask);
    return mask;
}

static inline gf extract_gf(const uint64_t v[GFBITS][2], int idx)
{
    int i;
    gf ret = 0;
    for (i = GFBITS - 1; i >= 0; i--) {
        ret <<= 1;
        ret |= (gf)crypto_int64_bitmod_01((int64_t)v[i][idx / 64], idx);
    }
    return ret;
}

static inline uint64_t extract_bit(const uint64_t v[GFBITS][2], int idx)
{
    int i;
    uint64_t ret = 0;
    for (i = GFBITS - 1; i >= 0; i--)
        ret |= v[i][idx / 64];
    return (uint64_t)crypto_int64_bitmod_01((int64_t)ret, idx);
}

static void transpose_128x128(vec128 in[128])
{
    int k;
    /* Transpose top 64x128 (two 64x64 blocks) and bottom 64x128 in place via NEON */
    transpose_64x128_sp(in);
    transpose_64x128_sp(in + 64);

    /* Swap top-right 64x64 block (lane 1 of in[0..63]) with bottom-left (lane 0 of in[64..127]) */
    for (k = 0; k < 64; k++) {
        vec128 top = in[k];
        vec128 bot = in[64 + k];
        in[k]      = vtrn1q_u64(top, bot);
        in[64 + k] = vtrn2q_u64(top, bot);
    }
}

int genpoly_gen(gf *out, gf *f)
{
    int i, j, k;
    gf t, inv;
    uint64_t m;
    vec128 mask;

    union {
        uint64_t d[GFBITS][128][2];
        vec128   v[GFBITS][128];
    } buf;

    union {
        uint64_t d[GFBITS][2];
        vec128   v[GFBITS];
    } v;

    union {
        uint64_t d[SYS_T][GFBITS][2];
        vec128   v[SYS_T][GFBITS];
    } mat;

    buf.v[0][0] = vec128_set2x(1, 0);
    for (i = 1; i < GFBITS; i++)
        buf.v[i][0] = vec128_setzero();

    for (j = 0; j < GFBITS; j++) {
        v.v[j] = vec128_setzero();
        for (i = SYS_T - 1; i >= 0; i--) {
            v.d[j][1] <<= 1;
            v.d[j][1] |= (uint64_t)crypto_int64_negative_01((int64_t)v.d[j][0]);
            v.d[j][0] <<= 1;
            v.d[j][0] |= (uint64_t)crypto_int64_bitmod_01(f[i], j);
        }
    }

    for (i = 0; i < GFBITS; i++)
        buf.v[i][1] = v.v[i];

    for (k = 2; k <= SYS_T; k++) {
        vec128_mul_GF(v.v, v.v, f);
        if (k < SYS_T) {
            for (i = 0; i < GFBITS; i++)
                buf.v[i][k] = v.v[i];
        } else {
            for (i = 0; i < SYS_T; i++)
                out[i] = extract_gf(v.d, i);
        }
    }

    for (i = 0; i < GFBITS; i++)
        transpose_128x128(buf.v[i]);

    for (j = 0; j < SYS_T; j++)
        for (i = 0; i < GFBITS; i++)
            mat.v[j][i] = buf.v[i][j];

    for (i = 0; i < SYS_T; i++) {
        for (j = i + 1; j < SYS_T; j++) {
            m = extract_bit(mat.d[i], i);
            m -= 1;
            mask = vdupq_n_u64(m);
            for (k = 0; k < GFBITS; k++)
                mat.v[i][k] = veorq_u64(mat.v[i][k], vandq_u64(mat.v[j][k], mask));
            out[i] ^= (gf)(out[j] & m);
        }

        t = extract_gf(mat.d[i], i);
        if (gf_is_zero_declassify(t))
            return -1;

        inv = gf_inv(t);
        vec128_mul_gf(mat.v[i], mat.v[i], inv);
        out[i] = gf_mul(out[i], inv);

        for (j = 0; j < SYS_T; j++) {
            if (j != i) {
                t = extract_gf(mat.d[j], i);
                vec128_mul_gf(v.v, mat.v[i], t);
                vec128_add(mat.v[j], mat.v[j], v.v);
                out[j] ^= gf_mul(out[i], t);
            }
        }
    }

    return 0;
}
