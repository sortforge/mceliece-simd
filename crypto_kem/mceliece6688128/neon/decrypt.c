/*
 * 128-bit ARM64 NEON Niederreiter decryption for mceliece6688128{,f}.
 */
#include "decrypt.h"
#include "vec128_gf.h"
#include "params.h"
#include "fft_tr.h"
#include "benes.h"
#include "util.h"
#include "fft.h"
#include "bm.h"
#include "crypto_uint16.h"
#include <string.h>

static void scaling(vec128 out[][GFBITS], vec128 inv[][GFBITS],
                    const unsigned char *sk, const vec128 *recv)
{
    int i, j;
    vec128 irr_int[GFBITS];
    vec128 eval[64][GFBITS];
    vec128 tmp[GFBITS];

    irr_load(irr_int, sk);
    fft(eval, irr_int);

    for (i = 0; i < 64; i++)
        vec128_sq(eval[i], eval[i]);

    vec128_copy(inv[0], eval[0]);
    for (i = 1; i < 64; i++)
        vec128_mul(inv[i], inv[i - 1], eval[i]);

    vec128_inv(tmp, inv[63]);
    for (i = 62; i >= 0; i--) {
        vec128_mul(inv[i + 1], tmp, inv[i]);
        vec128_mul(tmp, tmp, eval[i + 1]);
    }
    vec128_copy(inv[0], tmp);

    for (i = 0; i < 64; i++)
        for (j = 0; j < GFBITS; j++)
            out[i][j] = vandq_u64(inv[i][j], recv[i]);
}

static void preprocess(vec128 *recv, const unsigned char *s)
{
    int i;
    unsigned char r[1024];

    memcpy(r, s, SYND_BYTES);
    memset(r + SYND_BYTES, 0, sizeof(r) - SYND_BYTES);

    for (i = 0; i < 64; i++)
        recv[i] = load16(r + i * 16);
}

static void postprocess(unsigned char *e, const vec128 *err)
{
    int i;
    unsigned char error8[(1 << GFBITS) / 8];

    for (i = 0; i < 64; i++)
        store16(error8 + i * 16, err[i]);

    memcpy(e, error8, SYS_N / 8);
}

static void scaling_inv(vec128 out[][GFBITS], vec128 inv[][GFBITS], const vec128 *recv)
{
    int i, j;
    for (i = 0; i < 64; i++)
        for (j = 0; j < GFBITS; j++)
            out[i][j] = vandq_u64(inv[i][j], recv[i]);
}

static int weight_check(const unsigned char *e, const vec128 *error)
{
    int i;
    uint16x8_t acc0 = vdupq_n_u16(0);
    uint16x8_t acc1 = vdupq_n_u16(0);
    uint16_t w0, w1, check;

    for (i = 0; i < 64; i++)
        acc0 = vpadalq_u8(acc0, vcntq_u8(vreinterpretq_u8_u64(error[i])));
    w0 = (uint16_t)vaddlvq_u16(acc0);

    for (i = 0; i < (SYS_N / 8) - 15; i += 16)
        acc1 = vpadalq_u8(acc1, vcntq_u8(vld1q_u8(e + i)));
    w1 = (uint16_t)vaddlvq_u16(acc1);
    for (; i < SYS_N / 8; i++)
        w1 += (uint16_t)__builtin_popcount((unsigned int)e[i]);

    check = (uint16_t)((w0 ^ SYS_T) | (w1 ^ SYS_T));
    return (int)crypto_uint16_zero_01(check);
}

static uint64_t synd_cmp(const vec128 s0[][GFBITS], const vec128 s1[][GFBITS])
{
    int i, j;
    vec128 diff = vorrq_u64(veorq_u64(s0[0][0], s1[0][0]),
                            veorq_u64(s0[1][0], s1[1][0]));
    for (i = 0; i < 2; i++)
        for (j = 1; j < GFBITS; j++)
            diff = vorrq_u64(diff, veorq_u64(s0[i][j], s1[i][j]));
    return (uint64_t)vec128_testz(diff);
}

int decrypt(unsigned char *e, const unsigned char *sk, const unsigned char *s)
{
    int i;
    uint16_t check_synd, check_weight;

    vec128 inv[64][GFBITS];
    vec128 scaled[64][GFBITS];
    vec128 eval[64][GFBITS];
    vec128 error[64];
    vec128 s_priv[2][GFBITS];
    vec128 s_priv_cmp[2][GFBITS];
    vec128 locator[GFBITS];
    vec128 recv[64];
    vec128 allone;

    preprocess(recv, s);

    benes(recv, sk + IRR_BYTES, 1);

    scaling(scaled, inv, sk, recv);
    fft_tr(s_priv, scaled);
    bm(locator, s_priv);
    fft(eval, locator);

    allone = vec128_setbits(1);
    for (i = 0; i < 64; i++) {
        error[i] = vec128_or_reduce(eval[i]);
        error[i] = veorq_u64(error[i], allone);
    }

    scaling_inv(scaled, inv, error);
    fft_tr(s_priv_cmp, scaled);

    check_synd = (uint16_t)synd_cmp(s_priv, s_priv_cmp);

    benes(error, sk + IRR_BYTES, 0);
    postprocess(e, error);
    check_weight = (uint16_t)weight_check(e, error);

    return 1 - (int)(check_synd & check_weight);
}
