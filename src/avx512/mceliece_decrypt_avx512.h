/*
 * Full AVX-512 Niederreiter Decryption Pipeline:
 *  - Zero-transpose register-fused apply_benes (inverse + forward)
 *  - 512-bit ZMM scaling (FFT + squaring + Montgomery batch inverse)
 *  - 512-bit ZMM additive FFT & FFT_tr
 *  - Non-bitsliced pure-register vpshufb 4-bit nibble-LUT Berlekamp-Massey
 */
#ifndef MCELIECE_DECRYPT_AVX512_H
#define MCELIECE_DECRYPT_AVX512_H

#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include "params.h"
#include "mceliece_gf_vec512.h"
#include "mceliece_benes_avx512.h"
#include "mceliece_fft_avx512.h"
#include "mceliece_bm_avx512.h"

static MC512_NOINLINE void mc512_decrypt_apply_benes(__m512i z[MC512_BENES_NZMM], const unsigned char *cb, int rev) {
    mc512_apply_benes_zmm(z, cb, rev);
}

static MC512_NOINLINE void mc512_scaling(__m512i out[MC512_FFT_NZMM][GFBITS],
                                         __m512i inv[MC512_FFT_NZMM][GFBITS],
                                         const unsigned char *sk,
                                         const __m512i recv[MC512_FFT_NZMM]) {
    __m512i eval[MC512_FFT_NZMM][GFBITS];
    __m512i tmp[GFBITS];
    int i, j;

#if GFBITS == 12
    uint64_t sk_int[12];
    {
        uint16_t irr16[SYS_T + 1];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (i = 0; i < SYS_T; i++) irr16[i] = (uint16_t)(((uint16_t)sk[2 * i + 1] << 8) | sk[2 * i]) & GFMASK;
        irr16[SYS_T] = 1;
        for (j = 0; j < 12; j++) sk_int[j] = 0;
        for (i = SYS_T; i >= 0; i--) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (j = 0; j < 12; j++)
                sk_int[j] = (sk_int[j] << 1) | ((uint64_t)(irr16[i] >> j) & 1ULL);
        }
    }
    mc512_fft(eval, sk_int);
#elif GFBITS == 13
    uint64_t sk_int[13][2];
    {
        uint16_t irr16[SYS_T + 1];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (i = 0; i < SYS_T; i++) irr16[i] = (uint16_t)(((uint16_t)sk[2 * i + 1] << 8) | sk[2 * i]) & GFMASK;
        irr16[SYS_T] = 1;
        for (j = 0; j < 13; j++) {
            uint64_t v0 = 0, v1 = 0;
            for (i = 63; i >= 0; i--)      v0 = (v0 << 1) | ((uint64_t)(irr16[i] >> j) & 1ULL);
            for (i = SYS_T; i >= 64; i--)  v1 = (v1 << 1) | ((uint64_t)(irr16[i] >> j) & 1ULL);
            sk_int[j][0] = v0;
            sk_int[j][1] = v1;
        }
    }
    mc512_fft(eval, sk_int);
#endif

    for (i = 0; i < MC512_FFT_NZMM; i++) mc512_vec512_sq(eval[i], eval[i]);

    mc512_vec512_copy(inv[0], eval[0]);
    for (i = 1; i < MC512_FFT_NZMM; i++) {
        mc512_vec512_mul(inv[i], inv[i - 1], eval[i]);
    }
    mc512_vec512_inv(tmp, inv[MC512_FFT_NZMM - 1]);
    for (i = MC512_FFT_NZMM - 2; i >= 0; i--) {
        mc512_vec512_mul(inv[i + 1], tmp, inv[i]);
        mc512_vec512_mul(tmp, tmp, eval[i + 1]);
    }
    mc512_vec512_copy(inv[0], tmp);

    for (i = 0; i < MC512_FFT_NZMM; i++)
        for (j = 0; j < GFBITS; j++)
            out[i][j] = _mm512_and_si512(inv[i][j], recv[i]);
}

static MC512_NOINLINE void mc512_decrypt_extract_err(__m512i error[MC512_FFT_NZMM], const __m512i eval[MC512_FFT_NZMM][GFBITS]) {
    const __m512i allone = _mm512_set1_epi64(-1LL);
    int i, j;
    for (i = 0; i < MC512_FFT_NZMM; i++) {
        __m512i acc = eval[i][0];
        for (j = 1; j < GFBITS; j++) acc = _mm512_or_si512(acc, eval[i][j]);
        error[i] = _mm512_xor_si512(acc, allone);
    }
}

static MC512_NOINLINE void mc512_decrypt_mask_inv(__m512i scaled[MC512_FFT_NZMM][GFBITS],
                                                  const __m512i inv[MC512_FFT_NZMM][GFBITS],
                                                  const __m512i error[MC512_FFT_NZMM]) {
    int i, j;
    for (i = 0; i < MC512_FFT_NZMM; i++)
        for (j = 0; j < GFBITS; j++)
            scaled[i][j] = _mm512_and_si512(inv[i][j], error[i]);
}

static MC512_NOINLINE uint16_t mc512_decrypt_check_synd(
    const uint64_t s_priv[GFBITS][2 * SYS_T / 64],
    const uint64_t s_priv_cmp[GFBITS][2 * SYS_T / 64])
{
    int i, j;
    uint64_t synd_diff = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (i = 0; i < GFBITS; i++) {
        for (j = 0; j < (2 * SYS_T) / 64; j++) {
            uint64_t d = s_priv[i][j] ^ s_priv_cmp[i][j];
            __asm__ __volatile__("" : "+r"(d));
            synd_diff |= d;
        }
    }
    return (uint16_t)(mc_ct_mask_u64_zero(synd_diff) & 1ULL);
}

static MC512_NOINLINE uint16_t mc512_decrypt_check_weight(
    unsigned char *e,
    const uint64_t words[(1 << GFBITS) / 64])
{
    int i;
    memcpy(e, words, SYS_N / 8);
    uint16_t w0 = 0, w1 = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (i = 0; i < (1 << GFBITS) / 64; i++) w0 += (uint16_t)__builtin_popcountll(words[i]);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (i = 0; i < SYS_N / 8; i++) w1 += (uint16_t)__builtin_popcount((unsigned int)e[i]);
    uint16_t wcheck = (uint16_t)((w0 ^ SYS_T) | (w1 ^ SYS_T));
    return (uint16_t)(mc_ct_mask_u16_zero(wcheck) & 1u);
}

static MC512_NOINLINE int mc512_decrypt(unsigned char *e, const unsigned char *sk, const unsigned char *s) {
    int i;
    union {
        unsigned char bytes[(1 << GFBITS) / 8];
        __m512i zmm[MC512_FFT_NZMM];
    } recv_u __attribute__((aligned(64)));
    union {
        uint64_t words[(1 << GFBITS) / 64];
        __m512i zmm[MC512_FFT_NZMM];
    } err_u __attribute__((aligned(64)));
    __m512i inv[MC512_FFT_NZMM][GFBITS];
    __m512i scaled[MC512_FFT_NZMM][GFBITS];
    __m512i eval[MC512_FFT_NZMM][GFBITS];
    uint64_t s_priv[GFBITS][2 * SYS_T / 64];
    uint64_t s_priv_cmp[GFBITS][2 * SYS_T / 64];
    uint64_t locator[GFBITS][SYS_T / 64];

    /* 1. Preprocess syndrome and apply inverse zero-transpose Benes */
    memset(recv_u.bytes, 0, sizeof(recv_u.bytes));
    memcpy(recv_u.bytes, s, SYND_BYTES);
    mc512_decrypt_apply_benes(recv_u.zmm, sk + IRR_BYTES, 1);

    /* 2. Scaling + transpose FFT + pure-register nibble-LUT Berlekamp-Massey + FFT */
    mc512_scaling(scaled, inv, sk, recv_u.zmm);
    mc512_fft_tr(s_priv, scaled);
    mc512_bm(locator, s_priv);

#if GFBITS == 12
    {
        uint64_t loc64[12];
        for (i = 0; i < 12; i++) loc64[i] = locator[i][0];
        mc512_fft(eval, loc64);
    }
#elif GFBITS == 13
    (void)i;
    mc512_fft(eval, locator);
#endif

    /* 3. Extract error bits & re-encryption check */
    mc512_decrypt_extract_err(err_u.zmm, eval);
    mc512_decrypt_mask_inv(scaled, inv, err_u.zmm);
    mc512_fft_tr(s_priv_cmp, scaled);

    uint16_t check_synd = mc512_decrypt_check_synd(s_priv, s_priv_cmp);

    /* 5. Forward zero-transpose Benes + postprocess + weight check */
    mc512_decrypt_apply_benes(err_u.zmm, sk + IRR_BYTES, 0);
    uint16_t check_weight = mc512_decrypt_check_weight(e, err_u.words);

    return (int)(1u - (check_synd & check_weight));
}

#endif /* MCELIECE_DECRYPT_AVX512_H */
