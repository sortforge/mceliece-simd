/*
 * 512-bit ZMM Additive Gao-Mateer FFT and Transpose FFT (fft_tr) for Classic McEliece.
 * Supports mceliece348864{,f} (GF(2^12), 8 ZMMs = 4096 evals)
 * and mceliece6688128{,f} (GF(2^13), 16 ZMMs = 8192 evals).
 */
#ifndef MCELIECE_FFT_AVX512_H
#define MCELIECE_FFT_AVX512_H

#include <immintrin.h>
#include <stdint.h>
#include "params.h"
#include "mceliece_gf_vec512.h"

#if GFBITS == 12
#include "fft_tables_348864.h"
#define MC512_FFT_NZMM 8
#elif GFBITS == 13
#include "fft_tables_6688128.h"
#define MC512_FFT_NZMM 16
#else
#error "Unsupported GFBITS"
#endif

/* ---- Fast AVX-512 bit-transpose helpers ---- */

/* Transpose 16x16 matrix of uint32_t in 16 ZMM registers (in-place) */
static MC512_NOINLINE void mc512_transpose_16x16_u32(__m512i r[16]) {
    __m512i t[16];
    int i;
    for (i = 0; i < 8; i++) {
        t[2 * i + 0] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    for (i = 0; i < 4; i++) {
        r[4 * i + 0] = _mm512_unpacklo_epi64(t[4 * i + 0], t[4 * i + 2]);
        r[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i + 0], t[4 * i + 2]);
        r[4 * i + 2] = _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
        r[4 * i + 3] = _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    for (i = 0; i < 4; i++) {
        t[0 + i]  = _mm512_shuffle_i32x4(r[0 + i],  r[4 + i],  0x88);
        t[4 + i]  = _mm512_shuffle_i32x4(r[0 + i],  r[4 + i],  0xDD);
        t[8 + i]  = _mm512_shuffle_i32x4(r[8 + i],  r[12 + i], 0x88);
        t[12 + i] = _mm512_shuffle_i32x4(r[8 + i],  r[12 + i], 0xDD);
    }
    for (i = 0; i < 4; i++) {
        r[0 + i]  = _mm512_shuffle_i32x4(t[0 + i],  t[8 + i],  0x88);
        r[4 + i]  = _mm512_shuffle_i32x4(t[4 + i],  t[12 + i], 0x88);
        r[8 + i]  = _mm512_shuffle_i32x4(t[0 + i],  t[8 + i],  0xDD);
        r[12 + i] = _mm512_shuffle_i32x4(t[4 + i],  t[12 + i], 0xDD);
    }
}

/* Standard 64x64 bit transpose using 8 ZMMs (8 rows per ZMM, 64 bits per row) */
static inline void mc512_transpose_64x64(uint64_t a[64]) {
    int i, j;
    const uint64_t masks[6] = {
        0x5555555555555555ULL,
        0x3333333333333333ULL,
        0x0F0F0F0F0F0F0F0FULL,
        0x00FF00FF00FF00FFULL,
        0x0000FFFF0000FFFFULL,
        0x00000000FFFFFFFFULL
    };
    int d;
    /* Stage d = 32, 16, 8 (inter-ZMM on 8 ZMMs of 8 qwords each) */
    __m512i z[8];
    for (i = 0; i < 8; i++) z[i] = _mm512_loadu_si512((const __m512i *)(a + 8 * i));

    for (d = 5; d >= 3; d--) {
        int step = 1 << (d - 3); /* 4, 2, 1 in ZMMs */
        int sh = 1 << d;         /* 32, 16, 8 bits */
        __m512i m = _mm512_set1_epi64((long long)masks[d]);
        for (i = 0; i < 8; i += 2 * step) {
            for (j = 0; j < step; j++) {
                __m512i x = z[i + j];
                __m512i y = z[i + j + step];
                __m512i t = _mm512_and_si512(_mm512_xor_si512(_mm512_srli_epi64(x, sh), y), m);
                z[i + j]        = _mm512_xor_si512(x, _mm512_slli_epi64(t, sh));
                z[i + j + step] = _mm512_xor_si512(y, t);
            }
        }
    }
    /* Intra-ZMM stages d = 2, 1, 0 (row distance 4, 2, 1 inside 8-qword ZMM) */
    const __m512i idx4 = _mm512_setr_epi64(4, 5, 6, 7, 0, 1, 2, 3);
    const __m512i idx2 = _mm512_setr_epi64(2, 3, 0, 1, 6, 7, 4, 5);
    const __m512i idx1 = _mm512_setr_epi64(1, 0, 3, 2, 5, 4, 7, 6);
    const __m512i m4 = _mm512_set1_epi64((long long)masks[2]);
    const __m512i m2 = _mm512_set1_epi64((long long)masks[1]);
    const __m512i m1 = _mm512_set1_epi64((long long)masks[0]);

    for (i = 0; i < 8; i++) {
        __m512i v = z[i], p, t;
        /* d = 2 (shift 4, row dist 4): even group=0..3, odd group=4..7 */
        p = _mm512_permutexvar_epi64(idx4, v);
        t = _mm512_and_si512(_mm512_xor_si512(_mm512_srli_epi64(p, 4), v), m4);
        __m512i lo4 = _mm512_xor_si512(v, _mm512_slli_epi64(_mm512_permutexvar_epi64(idx4, t), 4));
        __m512i hi4 = _mm512_xor_si512(v, t);
        v = _mm512_mask_blend_epi64(0xF0u, lo4, hi4);

        /* d = 1 (shift 2, row dist 2) */
        p = _mm512_permutexvar_epi64(idx2, v);
        t = _mm512_and_si512(_mm512_xor_si512(_mm512_srli_epi64(p, 2), v), m2);
        __m512i lo2 = _mm512_xor_si512(v, _mm512_slli_epi64(_mm512_permutexvar_epi64(idx2, t), 2));
        __m512i hi2 = _mm512_xor_si512(v, t);
        v = _mm512_mask_blend_epi64(0xCCu, lo2, hi2);

        /* d = 0 (shift 1, row dist 1) */
        p = _mm512_permutexvar_epi64(idx1, v);
        t = _mm512_and_si512(_mm512_xor_si512(_mm512_srli_epi64(p, 1), v), m1);
        __m512i lo1 = _mm512_xor_si512(v, _mm512_slli_epi64(_mm512_permutexvar_epi64(idx1, t), 1));
        __m512i hi1 = _mm512_xor_si512(v, t);
        v = _mm512_mask_blend_epi64(0xAAu, lo1, hi1);

        _mm512_storeu_si512((__m512i *)(a + 8 * i), v);
    }
}

/* Transpose 64x256_sp: 64 vec256s -> 4 independent 64x64 bit-transposes in parallel */
static MC512_NOINLINE void mc512_transpose_64x256_sp(__m256i buf[64]) {
    /* Each pair of vec256s fits in 1 ZMM? Even cleaner: process 4 columns of 64 u64s in 256-bit YMMs
     * (4 lanes = 4 parallel 64x64 transposes in 64 YMMs, using 32 ZMMs? No: pair buf[2*r] and buf[2*r+1]
     * or simply run the 6 butterfly stages directly on 64 YMMs!). */
    const uint64_t masks[6] = {
        0x5555555555555555ULL,
        0x3333333333333333ULL,
        0x0F0F0F0F0F0F0F0FULL,
        0x00FF00FF00FF00FFULL,
        0x0000FFFF0000FFFFULL,
        0x00000000FFFFFFFFULL
    };
    int d, i, j;
    for (d = 5; d >= 0; d--) {
        int step = 1 << d;
        __m256i m = _mm256_set1_epi64x((long long)masks[d]);
        for (i = 0; i < 64; i += 2 * step) {
            for (j = 0; j < step; j++) {
                __m256i x = buf[i + j];
                __m256i y = buf[i + j + step];
                __m256i t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi64(x, step), y), m);
                buf[i + j]        = _mm256_xor_si256(x, _mm256_slli_epi64(t, step));
                buf[i + j + step] = _mm256_xor_si256(y, t);
            }
        }
    }
}

/* Helper: load pair of 256-bit fft_consts into one 512-bit ZMM array */
static MC512_NOINLINE void mc512_load_const_pair(__m512i out[GFBITS],
                                                 const uint64_t c0[GFBITS][4],
                                                 const uint64_t c1[GFBITS][4]) {
    int b;
    for (b = 0; b < GFBITS; b++) {
        __m256i lo = _mm256_loadu_si256((const __m256i *)c0[b]);
        __m256i hi = _mm256_loadu_si256((const __m256i *)c1[b]);
        out[b] = mc512_concat_256(lo, hi);
    }
}

/* Helper: pack two 512-bit vectors into (all low 256b halves, all high 256b halves) */
static inline void mc512_split_lh(__m512i a, __m512i b, __m512i *lo_out, __m512i *hi_out) {
    *lo_out = _mm512_shuffle_i64x2(a, b, 0x44); /* [a_lo, b_lo] */
    *hi_out = _mm512_shuffle_i64x2(a, b, 0xEE); /* [a_hi, b_hi] */
}

static inline void mc512_merge_lh(__m512i lo, __m512i hi, __m512i *a_out, __m512i *b_out) {
    *a_out = _mm512_shuffle_i64x2(lo, hi, 0x44); /* [lo_lo, hi_lo] = [a_lo, a_hi] */
    *b_out = _mm512_shuffle_i64x2(lo, hi, 0xEE); /* [lo_hi, hi_hi] = [b_lo, b_hi] */
}

static MC512_NOINLINE void mc512_split_lh_arr(__m512i lo[GFBITS], __m512i hi[GFBITS],
                                              const __m512i a[GFBITS], const __m512i b[GFBITS]) {
    int i;
    for (i = 0; i < GFBITS; i++) mc512_split_lh(a[i], b[i], &lo[i], &hi[i]);
}

static MC512_NOINLINE void mc512_merge_lh_arr(__m512i a[GFBITS], __m512i b[GFBITS],
                                              const __m512i lo[GFBITS], const __m512i hi[GFBITS]) {
    int i;
    for (i = 0; i < GFBITS; i++) mc512_merge_lh(lo[i], hi[i], &a[i], &b[i]);
}

static MC512_NOINLINE void mc512_perm_arr(__m512i a[GFBITS], __m512i b[GFBITS],
                                          const uint64_t perm_idx[8]) {
    __m512i idx = _mm512_loadu_si512((const __m512i *)perm_idx);
    int i;
    for (i = 0; i < GFBITS; i++) {
        a[i] = _mm512_permutexvar_epi64(idx, a[i]);
        b[i] = _mm512_permutexvar_epi64(idx, b[i]);
    }
}

static MC512_NOINLINE void mc512_xor_arr(__m512i dst[GFBITS], const __m512i src[GFBITS]) {
    int i;
    for (i = 0; i < GFBITS; i++) dst[i] = _mm512_xor_si512(dst[i], src[i]);
}

/* Compact 7-YMM loop Gray-code reduction (identical to unrolled fft_tr.c tree, 0 spills!) */
static MC512_NOINLINE void mc512_gray64_reduce(__m256i p2[6], __m256i *out0, const __m256i buf[64]) {
    static const uint8_t order[64] = {
        32,33,35,34,38,39,37,36, 44,45,47,46,42,43,41,40,
        56,57,59,58,62,63,61,60, 52,53,55,54,50,51,49,48,
        16,17,19,18,22,23,21,20, 28,29,31,30,26,27,25,24,
         8, 9,11,10,14,15,13,12,  4, 5, 7, 6, 2, 3, 1, 0
    };
    static const uint8_t gbit[63] = {
        0,1,0,2,0,1,0,3, 0,1,0,2,0,1,0,4,
        0,1,0,2,0,1,0,3, 0,1,0,2,0,1,0,5,
        0,1,0,2,0,1,0,3, 0,1,0,2,0,1,0,4,
        0,1,0,2,0,1,0,3, 0,1,0,2,0,1,0
    };
    __m256i g0 = _mm256_setzero_si256(), g1 = _mm256_setzero_si256();
    __m256i g2 = _mm256_setzero_si256(), g3 = _mm256_setzero_si256();
    __m256i g4 = _mm256_setzero_si256(), g5 = _mm256_setzero_si256();
    __m256i cur = _mm256_setzero_si256();
    int t;
    for (t = 0; t < 63; t++) {
        cur = _mm256_xor_si256(cur, buf[order[t]]);
        switch (gbit[t]) {
            case 0: g0 = _mm256_xor_si256(g0, cur); break;
            case 1: g1 = _mm256_xor_si256(g1, cur); break;
            case 2: g2 = _mm256_xor_si256(g2, cur); break;
            case 3: g3 = _mm256_xor_si256(g3, cur); break;
            case 4: g4 = _mm256_xor_si256(g4, cur); break;
            default: g5 = _mm256_xor_si256(g5, cur); break;
        }
    }
    *out0 = _mm256_xor_si256(cur, buf[0]);
    p2[0] = g0; p2[1] = g1; p2[2] = g2; p2[3] = g3; p2[4] = g4; p2[5] = g5;
}

#if GFBITS == 12
/* ============================================================================
 * mceliece348864{,f}: GF(2^12), 4096 evals = 8 ZMMs
 * ============================================================================ */

static MC512_NOINLINE void mc512_fft_3488( __m512i out[8][12], uint64_t in[12] ) {
    static const uint64_t rmask[5][2] = {
        {0x8888888888888888ULL, 0x4444444444444444ULL},
        {0xC0C0C0C0C0C0C0C0ULL, 0x3030303030303030ULL},
        {0xF000F000F000F000ULL, 0x0F000F000F000F00ULL},
        {0xFF000000FF000000ULL, 0x00FF000000FF0000ULL},
        {0xFFFF000000000000ULL, 0x0000FFFF00000000ULL}
    };
    static const unsigned char reversal[64] = {
         0, 32, 16, 48,  8, 40, 24, 56,
         4, 36, 20, 52, 12, 44, 28, 60,
         2, 34, 18, 50, 10, 42, 26, 58,
         6, 38, 22, 54, 14, 46, 30, 62,
         1, 33, 17, 49,  9, 41, 25, 57,
         5, 37, 21, 53, 13, 45, 29, 61,
         3, 35, 19, 51, 11, 43, 27, 59,
         7, 39, 23, 55, 15, 47, 31, 63
    };
    int i, j, k, b, s;

    /* 1. Radix conversions on uint64_t[12] */
    for (j = 0; j <= 4; j++) {
        for (i = 0; i < 12; i++) {
            for (k = 4; k >= j; k--) {
                in[i] ^= (in[i] & rmask[k][0]) >> (1 << k);
                in[i] ^= (in[i] & rmask[k][1]) >> (1 << k);
            }
        }
        mc512_vec64_mul(in, in, fft3488_scalars[j]);
    }

    /* 2. Broadcast bit-reversed bits of in[0..11] into out[0..7][0..11] */
    for (j = 0; j < 64; j += 8) {
        int z = j >> 3; /* 0..7 */
        for (b = 0; b < 12; b++) {
            uint64_t w = in[b];
            uint64_t w8[8];
            w8[0] = 0ULL - ((w >> reversal[j + 0]) & 1ULL);
            w8[1] = 0ULL - ((w >> reversal[j + 2]) & 1ULL);
            w8[2] = 0ULL - ((w >> reversal[j + 4]) & 1ULL);
            w8[3] = 0ULL - ((w >> reversal[j + 6]) & 1ULL);
            w8[4] = 0ULL - ((w >> reversal[j + 1]) & 1ULL);
            w8[5] = 0ULL - ((w >> reversal[j + 3]) & 1ULL);
            w8[6] = 0ULL - ((w >> reversal[j + 5]) & 1ULL);
            w8[7] = 0ULL - ((w >> reversal[j + 7]) & 1ULL);
            out[z][b] = _mm512_loadu_si512((const __m512i *)w8);
        }
    }

    __m512i lo[12], hi[12], tmp[12], cpair[12];

    /* 3. Butterfly stage 0 (consts[0] between low 256b and high 256b of each ZMM) */
    for (i = 0; i < 8; i += 2) {
        for (b = 0; b < 12; b++) mc512_split_lh(out[i][b], out[i + 1][b], &lo[b], &hi[b]);
        mc512_vec512_bfly_fwd_c256(lo, hi, fft3488_consts256[0]);
        for (b = 0; b < 12; b++) mc512_merge_lh(lo[b], hi[b], &out[i][b], &out[i + 1][b]);
    }

    /* 4. Butterfly stage 1 (consts[1]: unpack_low_2x/high_2x -> mul -> unpack_low/high) */
    for (i = 0; i < 8; i += 2) {
        for (b = 0; b < 12; b++) {
            __m512i x0 = _mm512_permutexvar_epi64(_mm512_setr_epi64(0,4,2,6, 1,5,3,7), out[i][b]);
            __m512i x1 = _mm512_permutexvar_epi64(_mm512_setr_epi64(0,4,2,6, 1,5,3,7), out[i + 1][b]);
            mc512_split_lh(x0, x1, &lo[b], &hi[b]);
        }
        mc512_vec512_bfly_fwd_c256(lo, hi, fft3488_consts256[1]);
        for (b = 0; b < 12; b++) {
            __m512i y0, y1;
            mc512_merge_lh(lo[b], hi[b], &y0, &y1);
            out[i][b]     = _mm512_permutexvar_epi64(_mm512_setr_epi64(0,1,4,5, 2,3,6,7), y0);
            out[i + 1][b] = _mm512_permutexvar_epi64(_mm512_setr_epi64(0,1,4,5, 2,3,6,7), y1);
        }
    }

    /* 5. Butterfly stage i=0 (s=1 in vec256 -> between low/high halves of each ZMM, consts[2]) */
    for (i = 0; i < 8; i += 2) {
        for (b = 0; b < 12; b++) mc512_split_lh(out[i][b], out[i + 1][b], &lo[b], &hi[b]);
        mc512_vec512_bfly_fwd_c256(lo, hi, fft3488_consts256[2]);
        for (b = 0; b < 12; b++) mc512_merge_lh(lo[b], hi[b], &out[i][b], &out[i + 1][b]);
    }

    /* 6. Butterfly stages i=1,2,3 (s512 = 1, 2, 4 in ZMMs!) */
    int cptr = 3;
    for (i = 0; i <= 2; i++) {
        s = 1 << i; /* 1, 2, 4 in ZMMs (2, 4, 8 in vec256s) */
        for (k = 0; k < s; k++) {
            mc512_load_const_pair(cpair, fft3488_consts256[cptr + 2 * k], fft3488_consts256[cptr + 2 * k + 1]);
            for (j = 0; j < 8; j += 2 * s) {
                mc512_vec512_mul(tmp, out[j + k + s], cpair);
                for (b = 0; b < 12; b++) {
                    out[j + k][b]     = _mm512_xor_si512(out[j + k][b], tmp[b]);
                    out[j + k + s][b] = _mm512_xor_si512(out[j + k + s][b], out[j + k][b]);
                }
            }
        }
        cptr += 2 * s;
    }

    /* 7. Add x^64 powers */
    for (i = 0; i < 8; i++) {
        for (b = 0; b < 12; b++) {
            out[i][b] = _mm512_xor_si512(out[i][b], _mm512_loadu_si512((const __m512i *)fft3488_powers512[i][b]));
        }
    }
}

static MC512_NOINLINE void mc512_fft_tr_3488_gray(uint64_t pre[6][12], uint64_t out64[2][12], const uint64_t in_w[8][12][8]) {
    static const unsigned char reversal[64] = {
         0, 32, 16, 48,  8, 40, 24, 56,
         4, 36, 20, 52, 12, 44, 28, 60,
         2, 34, 18, 50, 10, 42, 26, 58,
         6, 38, 22, 54, 14, 46, 30, 62,
         1, 33, 17, 49,  9, 41, 25, 57,
         5, 37, 21, 53, 13, 45, 29, 61,
         3, 35, 19, 51, 11, 43, 27, 59,
         7, 39, 23, 55, 15, 47, 31, 63
    };
    int i, j;
    __m256i buf[64];
    __m256i p2[6];
    __m256i b0;

    for (i = 0; i < 12; i += 4) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (j = 0; j < 64; j += 8) {
            int z = j >> 3;
            buf[reversal[j + 0]] = _mm256_setr_epi64x((long long)in_w[z][i+0][0], (long long)in_w[z][i+1][0], (long long)in_w[z][i+2][0], (long long)in_w[z][i+3][0]);
            buf[reversal[j + 1]] = _mm256_setr_epi64x((long long)in_w[z][i+0][4], (long long)in_w[z][i+1][4], (long long)in_w[z][i+2][4], (long long)in_w[z][i+3][4]);
            buf[reversal[j + 2]] = _mm256_setr_epi64x((long long)in_w[z][i+0][1], (long long)in_w[z][i+1][1], (long long)in_w[z][i+2][1], (long long)in_w[z][i+3][1]);
            buf[reversal[j + 3]] = _mm256_setr_epi64x((long long)in_w[z][i+0][5], (long long)in_w[z][i+1][5], (long long)in_w[z][i+2][5], (long long)in_w[z][i+3][5]);
            buf[reversal[j + 4]] = _mm256_setr_epi64x((long long)in_w[z][i+0][2], (long long)in_w[z][i+1][2], (long long)in_w[z][i+2][2], (long long)in_w[z][i+3][2]);
            buf[reversal[j + 5]] = _mm256_setr_epi64x((long long)in_w[z][i+0][6], (long long)in_w[z][i+1][6], (long long)in_w[z][i+2][6], (long long)in_w[z][i+3][6]);
            buf[reversal[j + 6]] = _mm256_setr_epi64x((long long)in_w[z][i+0][3], (long long)in_w[z][i+1][3], (long long)in_w[z][i+2][3], (long long)in_w[z][i+3][3]);
            buf[reversal[j + 7]] = _mm256_setr_epi64x((long long)in_w[z][i+0][7], (long long)in_w[z][i+1][7], (long long)in_w[z][i+2][7], (long long)in_w[z][i+3][7]);
        }
        mc512_transpose_64x256_sp(buf);
        mc512_gray64_reduce(p2, &b0, buf);

        for (j = 0; j < 6; j++) {
            uint64_t q[4];
            _mm256_storeu_si256((__m256i *)q, p2[j]);
            pre[j][i+0] = q[0]; pre[j][i+1] = q[1]; pre[j][i+2] = q[2]; pre[j][i+3] = q[3];
        }
        uint64_t q0[4];
        _mm256_storeu_si256((__m256i *)q0, b0);
        out64[0][i+0] = q0[0]; out64[0][i+1] = q0[1]; out64[0][i+2] = q0[2]; out64[0][i+3] = q0[3];
    }
}

static MC512_NOINLINE void mc512_fft_tr_3488_bfly(__m512i in[8][12]) {
    int i, j, k, s;
    __m512i lo[12], hi[12], tmp[12], cpair[12];

    /* 1. Transpose butterflies: stages i=2,1,0 (s512 = 4, 2, 1) */
    int cptr = 17;
    for (i = 2; i >= 0; i--) {
        s = 1 << i;
        cptr -= 2 * s;
        for (k = 0; k < s; k++) {
            mc512_load_const_pair(cpair, fft3488_consts256[cptr + 2 * k], fft3488_consts256[cptr + 2 * k + 1]);
            for (j = 0; j < 8; j += 2 * s) {
                mc512_xor_arr(in[j + k], in[j + k + s]);
                mc512_vec512_mul(tmp, in[j + k], cpair);
                mc512_xor_arr(in[j + k + s], tmp);
            }
        }
    }

    /* 2. Stage consts[2] (between low/high halves of each ZMM) */
    for (i = 0; i < 8; i += 2) {
        mc512_split_lh_arr(lo, hi, in[i], in[i + 1]);
        mc512_vec512_bfly_tr_c256(lo, hi, fft3488_consts256[2]);
        mc512_merge_lh_arr(in[i], in[i + 1], lo, hi);
    }

    /* 3. Stage consts[1] */
    static const uint64_t p_0145[8] = {0, 1, 4, 5, 2, 3, 6, 7};
    static const uint64_t p_0426[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    for (i = 0; i < 8; i += 2) {
        mc512_perm_arr(in[i], in[i + 1], p_0145);
        mc512_split_lh_arr(lo, hi, in[i], in[i + 1]);
        mc512_vec512_bfly_tr_c256(lo, hi, fft3488_consts256[1]);
        mc512_merge_lh_arr(in[i], in[i + 1], lo, hi);
        mc512_perm_arr(in[i], in[i + 1], p_0426);
    }

    /* 4. Stage consts[0] */
    for (i = 0; i < 8; i += 2) {
        mc512_split_lh_arr(lo, hi, in[i], in[i + 1]);
        mc512_vec512_bfly_tr_c256(lo, hi, fft3488_consts256[0]);
        mc512_merge_lh_arr(in[i], in[i + 1], lo, hi);
    }
}

static MC512_NOINLINE void mc512_fft_tr_3488_beta_acc(
    uint64_t acc[12], const uint64_t pre_row[12], uint16_t bval, int first)
{
    uint64_t tmp64[12], bvec[12];
    int b;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (b = 0; b < 12; b++) bvec[b] = 0ULL - (uint64_t)((bval >> b) & 1u);
    if (first) {
        mc512_vec64_mul(acc, pre_row, bvec);
    } else {
        mc512_vec64_mul(tmp64, pre_row, bvec);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (b = 0; b < 12; b++) acc[b] ^= tmp64[b];
    }
}

static MC512_NOINLINE void mc512_fft_tr_3488_beta(uint64_t out64[2][12], const uint64_t pre[6][12]) {
    static const uint16_t beta[6] = {8, 1300, 3408, 1354, 2341, 1154};
    int i;
    for (i = 0; i < 6; i++) {
        mc512_fft_tr_3488_beta_acc(out64[1], pre[i], beta[i], i == 0);
    }
}

static MC512_NOINLINE void mc512_fft_tr_3488_mul_sc(uint64_t rw[12][2], int j) {
    __m128i r128[12], sc[12];
    int b;
    for (b = 0; b < 12; b++) {
        r128[b] = _mm_loadu_si128((const __m128i *)rw[b]);
        sc[b] = _mm_loadu_si128((const __m128i *)fft3488_scalars_2x[j][b]);
    }
    mc512_vec128_mul(r128, r128, sc);
    for (b = 0; b < 12; b++) _mm_storeu_si128((__m128i *)rw[b], r128[b]);
}

static MC512_NOINLINE void mc512_fft_tr_3488_step(uint64_t rw[12][2], int j) {
    static const uint64_t trm[5][2] = {
        {0x2222222222222222ULL, 0x4444444444444444ULL},
        {0x0C0C0C0C0C0C0C0CULL, 0x3030303030303030ULL},
        {0x00F000F000F000F0ULL, 0x0F000F000F000F00ULL},
        {0x0000FF000000FF00ULL, 0x00FF000000FF0000ULL},
        {0x00000000FFFF0000ULL, 0x0000FFFF00000000ULL}
    };
    int b, k;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (b = 0; b < 12; b++) {
        uint64_t v0 = rw[b][0], v1 = rw[b][1];
        for (k = j; k <= 4; k++) {
            v0 ^= (v0 & trm[k][0]) << (1 << k);
            v0 ^= (v0 & trm[k][1]) << (1 << k);
            v1 ^= (v1 & trm[k][0]) << (1 << k);
            v1 ^= (v1 & trm[k][1]) << (1 << k);
        }
        v1 ^= v0 >> 32;
        v1 ^= v1 << 32;
        rw[b][0] = v0;
        rw[b][1] = v1;
    }
}

static MC512_NOINLINE void mc512_fft_tr_3488_radix(uint64_t out[12][2], uint64_t out64[2][12], const uint64_t pre[6][12]) {
    int j, b;
    mc512_fft_tr_3488_beta(out64, pre);

    uint64_t rw[12][2] __attribute__((aligned(16)));
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (b = 0; b < 12; b++) {
        rw[b][0] = out64[0][b];
        rw[b][1] = out64[1][b];
    }

    for (j = 5; j >= 0; j--) {
        if (j < 5) mc512_fft_tr_3488_mul_sc(rw, j);
        mc512_fft_tr_3488_step(rw, j);
    }
    memcpy(out, rw, sizeof(rw));
}

static MC512_NOINLINE void mc512_fft_tr_3488(uint64_t out[12][2], __m512i in[8][12]) {
    int i, b;
    mc512_fft_tr_3488_bfly(in);

    uint64_t in_w[8][12][8];
    for (i = 0; i < 8; i++)
        for (b = 0; b < 12; b++)
            _mm512_storeu_si512((__m512i *)in_w[i][b], in[i][b]);

    uint64_t pre[6][12];
    uint64_t out64[2][12];
    mc512_fft_tr_3488_gray(pre, out64, in_w);
    mc512_fft_tr_3488_radix(out, out64, pre);
}

#define mc512_fft    mc512_fft_3488
#define mc512_fft_tr mc512_fft_tr_3488

#elif GFBITS == 13
/* ============================================================================
 * mceliece6688128{,f}: GF(2^13), 8192 evals = 16 ZMMs
 * ============================================================================ */

static MC512_NOINLINE void mc512_fft_6688_beta_pair(
    __m128i pre_a[14], __m128i pre_b[14], const __m128i t128[13], uint16_t b0, uint16_t b1)
{
    __m128i tmp128[13];
    int b;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (b = 0; b < 13; b++) {
        uint64_t v0 = 0ULL - (uint64_t)((b0 >> b) & 1u);
        uint64_t v1 = 0ULL - (uint64_t)((b1 >> b) & 1u);
        tmp128[b] = _mm_set_epi64x((long long)v1, (long long)v0);
    }
    mc512_vec128_mul(tmp128, t128, tmp128);
    for (b = 0; b < 13; b++) {
        pre_a[b] = _mm_unpacklo_epi64(tmp128[b], tmp128[b]);
        pre_b[b] = _mm_unpackhi_epi64(tmp128[b], tmp128[b]);
    }
    memset(&pre_a[13], 0, sizeof(__m128i));
    memset(&pre_b[13], 0, sizeof(__m128i));
}

static MC512_NOINLINE void mc512_fft_6688_beta(__m128i pre_v[8][14], const __m128i in[13]) {
    static const uint16_t beta[8] = {2522, 7827, 7801, 8035, 6897, 8167, 3476, 0};
    __m128i t128[13];
    int i, b;
    for (b = 0; b < 13; b++) t128[b] = _mm_unpackhi_epi64(in[b], in[b]);

    for (i = 0; i < 8; i += 2) {
        mc512_fft_6688_beta_pair(pre_v[i + 0], pre_v[i + 1], t128, beta[i + 0], beta[i + 1]);
    }
}

static MC512_NOINLINE void mc512_fft_6688(__m512i out[16][13], uint64_t in_w[13][2]) {
    static const uint64_t rmask[5][2] = {
        {0x8888888888888888ULL, 0x4444444444444444ULL},
        {0xC0C0C0C0C0C0C0C0ULL, 0x3030303030303030ULL},
        {0xF000F000F000F000ULL, 0x0F000F000F000F00ULL},
        {0xFF000000FF000000ULL, 0x00FF000000FF0000ULL},
        {0xFFFF000000000000ULL, 0x0000FFFF00000000ULL}
    };
    static const unsigned char reversal[64] = {
         0, 32, 16, 48,  8, 40, 24, 56,
         4, 36, 20, 52, 12, 44, 28, 60,
         2, 34, 18, 50, 10, 42, 26, 58,
         6, 38, 22, 54, 14, 46, 30, 62,
         1, 33, 17, 49,  9, 41, 25, 57,
         5, 37, 21, 53, 13, 45, 29, 61,
         3, 35, 19, 51, 11, 43, 27, 59,
         7, 39, 23, 55, 15, 47, 31, 63
    };
    int i, j, k, b, s;

    __m128i in[13];
    for (b = 0; b < 13; b++) in[b] = _mm_set_epi64x((long long)in_w[b][1], (long long)in_w[b][0]);

    /* 1. Radix conversions on 128-bit vector (scalar u64 avoids Clang XMM spills across vec128_mul) */
    for (j = 0; j <= 5; j++) {
        uint64_t iw[13][2];
        for (b = 0; b < 13; b++) _mm_storeu_si128((__m128i *)iw[b], in[b]);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (b = 0; b < 13; b++) {
            uint64_t v0 = iw[b][0];
            uint64_t v1 = iw[b][1];
            v1 ^= v1 >> 32;
            v0 ^= v1 << 32;
            for (k = 4; k >= j; k--) {
                v0 ^= (v0 & rmask[k][0]) >> (1 << k);
                v0 ^= (v0 & rmask[k][1]) >> (1 << k);
                v1 ^= (v1 & rmask[k][0]) >> (1 << k);
                v1 ^= (v1 & rmask[k][1]) >> (1 << k);
            }
            iw[b][0] = v0;
            iw[b][1] = v1;
        }
        for (b = 0; b < 13; b++) in[b] = _mm_loadu_si128((const __m128i *)iw[b]);
        if (j < 5) {
            __m128i sc[13];
            for (b = 0; b < 13; b++) sc[b] = _mm_loadu_si128((const __m128i *)fft6688_scalars_2x[j][b]);
            mc512_vec128_mul(in, in, sc);
        }
    }

    /* 2. Precompute beta multiples and broadcast + transpose */
    union {
        __m128i v[8][14];
        __m256i V[8][7];
    } pre;
    union {
        __m128i v[64][2];
        __m256i V[64];
    } buf;

    mc512_fft_6688_beta(pre.v, in);

    __m256i out256[32][13];
    for (i = 0; i < 13; i += 2) {
        if (i != 12)
            buf.v[0][1] = _mm_unpacklo_epi64(in[i + 1], _mm_xor_si128(in[i + 1], pre.v[6][i + 1]));
        else
            buf.v[0][1] = _mm_setzero_si128();
        buf.v[0][0] = _mm_unpacklo_epi64(in[i + 0], _mm_xor_si128(in[i + 0], pre.v[6][i + 0]));

        #define X256(a, b) _mm256_xor_si256((a), (b))
        int p = i >> 1;
        buf.V[1]  = X256(buf.V[0],  pre.V[0][p]);   buf.V[16] = X256(buf.V[0],  pre.V[4][p]);
        buf.V[3]  = X256(buf.V[1],  pre.V[1][p]);   buf.V[48] = X256(buf.V[16], pre.V[5][p]);
                                                     buf.V[49] = X256(buf.V[48], pre.V[0][p]);
        buf.V[2]  = X256(buf.V[0],  pre.V[1][p]);   buf.V[51] = X256(buf.V[49], pre.V[1][p]);
        buf.V[6]  = X256(buf.V[2],  pre.V[2][p]);   buf.V[50] = X256(buf.V[51], pre.V[0][p]);
        buf.V[7]  = X256(buf.V[6],  pre.V[0][p]);   buf.V[54] = X256(buf.V[50], pre.V[2][p]);
        buf.V[5]  = X256(buf.V[7],  pre.V[1][p]);   buf.V[55] = X256(buf.V[54], pre.V[0][p]);
                                                     buf.V[53] = X256(buf.V[55], pre.V[1][p]);
        buf.V[4]  = X256(buf.V[0],  pre.V[2][p]);   buf.V[52] = X256(buf.V[53], pre.V[0][p]);
        buf.V[12] = X256(buf.V[4],  pre.V[3][p]);   buf.V[60] = X256(buf.V[52], pre.V[3][p]);
        buf.V[13] = X256(buf.V[12], pre.V[0][p]);   buf.V[61] = X256(buf.V[60], pre.V[0][p]);
        buf.V[15] = X256(buf.V[13], pre.V[1][p]);   buf.V[63] = X256(buf.V[61], pre.V[1][p]);
        buf.V[14] = X256(buf.V[15], pre.V[0][p]);   buf.V[62] = X256(buf.V[63], pre.V[0][p]);
        buf.V[10] = X256(buf.V[14], pre.V[2][p]);   buf.V[58] = X256(buf.V[62], pre.V[2][p]);
        buf.V[11] = X256(buf.V[10], pre.V[0][p]);   buf.V[59] = X256(buf.V[58], pre.V[0][p]);
        buf.V[9]  = X256(buf.V[11], pre.V[1][p]);   buf.V[57] = X256(buf.V[59], pre.V[1][p]);
                                                     buf.V[56] = X256(buf.V[57], pre.V[0][p]);
        buf.V[8]  = X256(buf.V[0],  pre.V[3][p]);   buf.V[40] = X256(buf.V[56], pre.V[4][p]);
        buf.V[24] = X256(buf.V[8],  pre.V[4][p]);   buf.V[41] = X256(buf.V[40], pre.V[0][p]);
        buf.V[25] = X256(buf.V[24], pre.V[0][p]);   buf.V[43] = X256(buf.V[41], pre.V[1][p]);
        buf.V[27] = X256(buf.V[25], pre.V[1][p]);   buf.V[42] = X256(buf.V[43], pre.V[0][p]);
        buf.V[26] = X256(buf.V[27], pre.V[0][p]);   buf.V[46] = X256(buf.V[42], pre.V[2][p]);
        buf.V[30] = X256(buf.V[26], pre.V[2][p]);   buf.V[47] = X256(buf.V[46], pre.V[0][p]);
        buf.V[31] = X256(buf.V[30], pre.V[0][p]);   buf.V[45] = X256(buf.V[47], pre.V[1][p]);
        buf.V[29] = X256(buf.V[31], pre.V[1][p]);   buf.V[44] = X256(buf.V[45], pre.V[0][p]);
        buf.V[28] = X256(buf.V[29], pre.V[0][p]);   buf.V[36] = X256(buf.V[44], pre.V[3][p]);
        buf.V[20] = X256(buf.V[28], pre.V[3][p]);   buf.V[37] = X256(buf.V[36], pre.V[0][p]);
        buf.V[21] = X256(buf.V[20], pre.V[0][p]);   buf.V[39] = X256(buf.V[37], pre.V[1][p]);
        buf.V[23] = X256(buf.V[21], pre.V[1][p]);   buf.V[38] = X256(buf.V[39], pre.V[0][p]);
        buf.V[22] = X256(buf.V[23], pre.V[0][p]);   buf.V[34] = X256(buf.V[38], pre.V[2][p]);
        buf.V[18] = X256(buf.V[22], pre.V[2][p]);   buf.V[35] = X256(buf.V[34], pre.V[0][p]);
        buf.V[19] = X256(buf.V[18], pre.V[0][p]);   buf.V[33] = X256(buf.V[35], pre.V[1][p]);
        buf.V[17] = X256(buf.V[19], pre.V[1][p]);   buf.V[32] = X256(buf.V[33], pre.V[0][p]);
        #undef X256

        mc512_transpose_64x256_sp(buf.V);

        for (j = 0; j < 32; j++) {
            __m256i r0 = buf.V[reversal[2 * j + 0]];
            __m256i r1 = buf.V[reversal[2 * j + 1]];
            if (i != 12) out256[j][i + 1] = _mm256_permute2x128_si256(r0, r1, 0x31);
            out256[j][i + 0] = _mm256_permute2x128_si256(r0, r1, 0x20);
        }
    }

    /* Pack into 16 ZMMs (mc512_concat_256 avoids Clang vinsertf64x4) */
    for (j = 0; j < 16; j++) {
        for (b = 0; b < 13; b++) {
            out[j][b] = mc512_concat_256(out256[2 * j][b], out256[2 * j + 1][b]);
        }
    }

    /* 3. Butterflies: first stage consts[1] */
    __m512i lo[13], hi[13], tmp[13], cpair[13];
    for (i = 0; i < 16; i += 2) {
        for (b = 0; b < 13; b++) {
            __m512i x0 = _mm512_permutexvar_epi64(_mm512_setr_epi64(0,1,4,5, 2,3,6,7), out[i][b]);
            __m512i x1 = _mm512_permutexvar_epi64(_mm512_setr_epi64(0,1,4,5, 2,3,6,7), out[i + 1][b]);
            mc512_split_lh(x0, x1, &lo[b], &hi[b]);
        }
        mc512_vec512_bfly_fwd_c256(lo, hi, fft6688_consts256[1]);
        for (b = 0; b < 13; b++) {
            __m512i y0, y1;
            mc512_merge_lh(lo[b], hi[b], &y0, &y1);
            out[i][b]     = _mm512_permutexvar_epi64(_mm512_setr_epi64(0,1,4,5, 2,3,6,7), y0);
            out[i + 1][b] = _mm512_permutexvar_epi64(_mm512_setr_epi64(0,1,4,5, 2,3,6,7), y1);
        }
    }

    /* Stage i=0 (s=1 in vec256 -> consts[2] between low/high halves of each ZMM) */
    for (i = 0; i < 16; i += 2) {
        for (b = 0; b < 13; b++) mc512_split_lh(out[i][b], out[i + 1][b], &lo[b], &hi[b]);
        mc512_vec512_bfly_fwd_c256(lo, hi, fft6688_consts256[2]);
        for (b = 0; b < 13; b++) mc512_merge_lh(lo[b], hi[b], &out[i][b], &out[i + 1][b]);
    }

    /* Stages i=1..4 (s512 = 1, 2, 4, 8 in ZMMs) */
    int cptr = 3;
    for (i = 0; i <= 3; i++) {
        s = 1 << i;
        for (k = 0; k < s; k++) {
            mc512_load_const_pair(cpair, fft6688_consts256[cptr + 2 * k], fft6688_consts256[cptr + 2 * k + 1]);
            for (j = 0; j < 16; j += 2 * s) {
                mc512_vec512_mul(tmp, out[j + k + s], cpair);
                for (b = 0; b < 13; b++) {
                    out[j + k][b]     = _mm512_xor_si512(out[j + k][b], tmp[b]);
                    out[j + k + s][b] = _mm512_xor_si512(out[j + k + s][b], out[j + k][b]);
                }
            }
        }
        cptr += 2 * s;
    }

    /* 4. Add x^128 powers */
    for (i = 0; i < 16; i++) {
        for (b = 0; b < 13; b++) {
            out[i][b] = _mm512_xor_si512(out[i][b], _mm512_loadu_si512((const __m512i *)fft6688_powers512[i][b]));
        }
    }
}

static MC512_NOINLINE void mc512_fft_tr_6688_bfly(__m512i in[16][13]) {
    int i, j, k, s;
    __m512i lo[13], hi[13], tmp[13], cpair[13];

    /* 1. Transpose butterflies: stages i=3..0 (s512 = 8, 4, 2, 1) */
    int cptr = 33;
    for (i = 3; i >= 0; i--) {
        s = 1 << i;
        cptr -= 2 * s;
        for (k = 0; k < s; k++) {
            mc512_load_const_pair(cpair, fft6688_consts256[cptr + 2 * k], fft6688_consts256[cptr + 2 * k + 1]);
            for (j = 0; j < 16; j += 2 * s) {
                mc512_xor_arr(in[j + k], in[j + k + s]);
                mc512_vec512_mul(tmp, in[j + k], cpair);
                mc512_xor_arr(in[j + k + s], tmp);
            }
        }
    }

    /* Stage consts[2] */
    for (i = 0; i < 16; i += 2) {
        mc512_split_lh_arr(lo, hi, in[i], in[i + 1]);
        mc512_vec512_bfly_tr_c256(lo, hi, fft6688_consts256[2]);
        mc512_merge_lh_arr(in[i], in[i + 1], lo, hi);
    }

    /* Stage consts[1] + consts[0] */
    static const uint64_t p_0145[8] = {0, 1, 4, 5, 2, 3, 6, 7};
    static const uint64_t p_0246[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    static const uint64_t p_0426[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    for (i = 0; i < 16; i += 2) {
        mc512_perm_arr(in[i], in[i + 1], p_0145);
        mc512_split_lh_arr(lo, hi, in[i], in[i + 1]);
        mc512_vec512_bfly_tr_c256(lo, hi, fft6688_consts256[1]);
        mc512_merge_lh_arr(in[i], in[i + 1], lo, hi);
        mc512_perm_arr(in[i], in[i + 1], p_0246);
        mc512_split_lh_arr(lo, hi, in[i], in[i + 1]);
        mc512_vec512_bfly_tr_c256(lo, hi, fft6688_consts256[0]);
        mc512_merge_lh_arr(in[i], in[i + 1], lo, hi);
        mc512_perm_arr(in[i], in[i + 1], p_0426);
    }
}

static MC512_NOINLINE void mc512_fft_tr_6688_unpack(
    __m128i buf_v[64][2], const __m512i in[16][13], int i)
{
    static const unsigned char reversal[64] = {
         0, 32, 16, 48,  8, 40, 24, 56,
         4, 36, 20, 52, 12, 44, 28, 60,
         2, 34, 18, 50, 10, 42, 26, 58,
         6, 38, 22, 54, 14, 46, 30, 62,
         1, 33, 17, 49,  9, 41, 25, 57,
         5, 37, 21, 53, 13, 45, 29, 61,
         3, 35, 19, 51, 11, 43, 27, 59,
         7, 39, 23, 55, 15, 47, 31, 63
    };
    int k;
    if (i != 12) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (k = 0; k < 32; k++) {
            const unsigned char *p0 = (const unsigned char *)&in[k >> 1][i + 0] + (size_t)(k & 1) * 32u;
            const unsigned char *p1 = (const unsigned char *)&in[k >> 1][i + 1] + (size_t)(k & 1) * 32u;
            int r0 = reversal[2 * k + 0];
            int r1 = reversal[2 * k + 1];
            buf_v[r0][0] = _mm_loadu_si128((const __m128i *)(p0 + 0));
            buf_v[r0][1] = _mm_loadu_si128((const __m128i *)(p1 + 0));
            buf_v[r1][0] = _mm_loadu_si128((const __m128i *)(p0 + 16));
            buf_v[r1][1] = _mm_loadu_si128((const __m128i *)(p1 + 16));
        }
    } else {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (k = 0; k < 32; k++) {
            const unsigned char *p0 = (const unsigned char *)&in[k >> 1][12] + (size_t)(k & 1) * 32u;
            int r0 = reversal[2 * k + 0];
            int r1 = reversal[2 * k + 1];
            buf_v[r0][0] = _mm_loadu_si128((const __m128i *)(p0 + 0));
            buf_v[r0][1] = _mm_setzero_si128();
            buf_v[r1][0] = _mm_loadu_si128((const __m128i *)(p0 + 16));
            buf_v[r1][1] = _mm_setzero_si128();
        }
    }
}

static MC512_NOINLINE void mc512_fft_tr_6688_gray(
    __m128i pre_v[6][14], uint64_t out64[13][4], const __m512i in[16][13])
{
    union {
        __m128i v[64][2];
        __m256i V[64];
    } buf;
    int i, k;

    for (i = 0; i < 13; i += 2) {
        mc512_fft_tr_6688_unpack(buf.v, in, i);
        mc512_transpose_64x256_sp(buf.V);

        __m256i p2[6], t;
        mc512_gray64_reduce(p2, &t, buf.V);
        for (k = 0; k < 6; k++) {
            _mm256_storeu_si256((__m256i *)&pre_v[k][i], p2[k]);
        }
        uint64_t tw[4];
        _mm256_storeu_si256((__m256i *)tw, t);
        out64[i + 0][0] = tw[0];
        out64[i + 0][1] = tw[1];
        if (i != 12) {
            out64[i + 1][0] = tw[2];
            out64[i + 1][1] = tw[3];
        }
    }
}

static MC512_NOINLINE void mc512_fft_tr_6688_beta_acc(
    uint64_t rw[13][4], const __m128i pre_row[14], uint16_t bval)
{
    __m128i tmp128[13];
    int b;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (b = 0; b < 13; b++) {
        uint64_t m = 0ULL - (uint64_t)((bval >> b) & 1u);
        tmp128[b] = _mm_set1_epi64x((long long)m);
    }
    mc512_vec128_mul(tmp128, pre_row, tmp128);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (b = 0; b < 13; b++) {
        uint64_t q[2];
        _mm_storeu_si128((__m128i *)q, tmp128[b]);
        rw[b][2] ^= q[0];
        rw[b][3] ^= q[1];
    }
}

static MC512_NOINLINE void mc512_fft_tr_6688_mul_sc(uint64_t rw[13][4], int j) {
    __m256i r256[13], sc[13];
    int b;
    for (b = 0; b < 13; b++) {
        r256[b] = _mm256_loadu_si256((const __m256i *)rw[b]);
        sc[b] = _mm256_loadu_si256((const __m256i *)fft6688_scalars_4x[j][b]);
    }
    mc512_vec256_mul(r256, r256, sc);
    for (b = 0; b < 13; b++) _mm256_storeu_si256((__m256i *)rw[b], r256[b]);
}

static MC512_NOINLINE void mc512_fft_tr_6688_step(uint64_t rw[13][4], int j) {
    static const uint64_t trm[5][2] = {
        {0x2222222222222222ULL, 0x4444444444444444ULL},
        {0x0C0C0C0C0C0C0C0CULL, 0x3030303030303030ULL},
        {0x00F000F000F000F0ULL, 0x0F000F000F000F00ULL},
        {0x0000FF000000FF00ULL, 0x00FF000000FF0000ULL},
        {0x00000000FFFF0000ULL, 0x0000FFFF00000000ULL}
    };
    int b, k, lane;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (b = 0; b < 13; b++) {
        for (k = j; k <= 4; k++) {
            for (lane = 0; lane < 4; lane++) {
                rw[b][lane] ^= (rw[b][lane] & trm[k][0]) << (1 << k);
                rw[b][lane] ^= (rw[b][lane] & trm[k][1]) << (1 << k);
            }
        }
        if (j <= 5) {
            rw[b][1] ^= rw[b][0] >> 32; rw[b][1] ^= rw[b][1] << 32;
            rw[b][3] ^= rw[b][2] >> 32; rw[b][3] ^= rw[b][3] << 32;
        }
        rw[b][2] ^= rw[b][1];
        rw[b][3] ^= rw[b][2];
    }
}

static MC512_NOINLINE void mc512_fft_tr_6688_radix(
    uint64_t out[13][4], uint64_t rw[13][4], const __m128i pre_v[6][14])
{
    static const uint16_t beta[6] = {5246, 5306, 6039, 6685, 4905, 6755};
    int i, j, b;

    for (b = 0; b < 13; b++) {
        rw[b][2] = 0;
        rw[b][3] = 0;
    }
    for (i = 0; i < 6; i++) {
        mc512_fft_tr_6688_beta_acc(rw, pre_v[i], beta[i]);
    }
    for (j = 6; j >= 0; j--) {
        if (j < 6) mc512_fft_tr_6688_mul_sc(rw, j);
        mc512_fft_tr_6688_step(rw, j);
    }
    memcpy(out, rw, sizeof(uint64_t) * 13 * 4);
}

static MC512_NOINLINE void mc512_fft_tr_6688(uint64_t out[13][4], __m512i in[16][13]) {
    __m128i pre_v[6][14] __attribute__((aligned(32)));
    uint64_t rw[13][4] __attribute__((aligned(32)));
    mc512_fft_tr_6688_bfly(in);
    mc512_fft_tr_6688_gray(pre_v, rw, in);
    mc512_fft_tr_6688_radix(out, rw, pre_v);
}

#define mc512_fft    mc512_fft_6688
#define mc512_fft_tr mc512_fft_tr_6688

#endif

#endif /* MCELIECE_FFT_AVX512_H */
