/*
 * Non-Bitsliced Pure-Register vpshufb 4-bit Nibble-LUT Berlekamp-Massey for GF(2^12) & GF(2^13).
 *
 * Packs 32 16-bit GF(2^m) elements per ZMM (2 ZMMs for mceliece348864 t=64; 4 ZMMs for mceliece6688128 t=128).
 * Scalar-vector multiplication uses pure-register 4-bit nibble vpshufb LUTs (3 tables + top-bit mask for m=13),
 * ZERO memory lookup tables, ZERO secret-dependent branches, ZERO stack spills.
 */
#ifndef MCELIECE_BM_AVX512_H
#define MCELIECE_BM_AVX512_H

#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include "params.h"
#include "avx512_sort.h"
#include "mceliece_gf_vec512.h"

#define MC512_BM_NZMM (SYS_T / 32) /* 2 for t=64, 4 for t=128 */

typedef struct {
    __m512i lo[3]; /* 3 x 16-byte low-byte LUTs broadcast to 4x128b lanes */
    __m512i hi[3]; /* 3 x 16-byte high-byte LUTs broadcast to 4x128b lanes */
#if GFBITS == 13
    __m512i top12; /* scalar * z^12 broadcast as uint16_t */
#endif
} mc512_nibble_lut_t;

/* Build pure-register 4-bit nibble vpshufb LUTs for scalar `a` in GF(2^m) (zero memory LUTs, zero masked-mem ops) */
static MC512_NOINLINE void mc512_build_nibble_lut(mc512_nibble_lut_t *lut, gf a) {
    const __m256i m_aaaa = _mm256_set1_epi32((int)0xFFFF0000u);
    const __m256i m_cccc = _mm256_set1_epi64x((long long)0xFFFFFFFF00000000ULL);
    const __m256i m_f0f0 = _mm256_set_epi64x(-1LL, 0LL, -1LL, 0LL);
    const __m256i m_ff00 = _mm256_set_epi64x(-1LL, -1LL, 0LL, 0LL);
    gf p[GFBITS];
    int k, g;
    p[0] = a;
    for (k = 1; k < GFBITS; k++) {
        p[k] = mc_gf_mul_z(p[k - 1]);
    }
    for (g = 0; g < 3; g++) {
        __m256i t0 = _mm256_and_si256(_mm256_set1_epi16((short)p[4 * g + 0]), m_aaaa);
        __m256i t1 = _mm256_and_si256(_mm256_set1_epi16((short)p[4 * g + 1]), m_cccc);
        __m256i t2 = _mm256_and_si256(_mm256_set1_epi16((short)p[4 * g + 2]), m_f0f0);
        __m256i t3 = _mm256_and_si256(_mm256_set1_epi16((short)p[4 * g + 3]), m_ff00);
        __m256i tbl = _mm256_xor_si256(_mm256_ternarylogic_epi32(t0, t1, t2, 0x96), t3);
        __m128i lo16 = _mm256_cvtepi16_epi8(tbl);
        __m128i hi16 = _mm256_cvtepi16_epi8(_mm256_srli_epi16(tbl, 8));
        lut->lo[g] = _mm512_broadcast_i32x4(lo16);
        lut->hi[g] = _mm512_broadcast_i32x4(hi16);
    }
#if GFBITS == 13
    lut->top12 = _mm512_set1_epi16((short)p[12]);
#endif
}

/* Multiply 32 packed 16-bit GF(2^m) elements in `v` by scalar using pure-register vpshufb nibble LUTs */
static inline __m512i mc512_gf_sv_mul(__m512i v, const mc512_nibble_lut_t *lut) {
    const __m512i m0f = _mm512_set1_epi16(0x000F);
    const __m512i mff = _mm512_set1_epi16(0x00FF);

    __m512i n0 = _mm512_and_si512(v, m0f);
    __m512i n1 = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0f);
    __m512i n2 = _mm512_and_si512(_mm512_srli_epi16(v, 8), m0f);

    __m512i r_lo = _mm512_ternarylogic_epi64(
        _mm512_shuffle_epi8(lut->lo[0], n0),
        _mm512_shuffle_epi8(lut->lo[1], n1),
        _mm512_shuffle_epi8(lut->lo[2], n2), 0x96);
    __m512i r_hi = _mm512_ternarylogic_epi64(
        _mm512_shuffle_epi8(lut->hi[0], n0),
        _mm512_shuffle_epi8(lut->hi[1], n1),
        _mm512_shuffle_epi8(lut->hi[2], n2), 0x96);

    __m512i res = _mm512_or_si512(_mm512_and_si512(r_lo, mff), _mm512_slli_epi16(r_hi, 8));

#if GFBITS == 13
    __m512i b12_vm = _mm512_movm_epi16(_mm512_test_epi16_mask(v, _mm512_set1_epi16(0x1000)));
    res = _mm512_ternarylogic_epi64(res, lut->top12, b12_vm, 0x78);
#endif
    return res;
}

/* Horizontal XOR of 32 uint16_t lanes in one ZMM -> gf */
static inline gf mc512_hxor_u16(__m512i v) {
    __m256i y = _mm256_xor_si256(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    __m128i x = _mm_xor_si128(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
    uint64_t q = (uint64_t)_mm_cvtsi128_si64(x) ^ (uint64_t)_mm_extract_epi64(x, 1);
    uint32_t d = (uint32_t)(q ^ (q >> 32));
    return (gf)((d ^ (d >> 16)) & GFMASK);
}

/* Vector-vector dot product sum_{j=0}^{SYS_T-1} C[j] * S[j] in GF(2^m) using single-ZMM Horner reduction */
static MC512_NOINLINE gf mc512_gf_dot(const __m512i C[MC512_BM_NZMM], const __m512i S[MC512_BM_NZMM]) {
#if GFBITS == 12
    const __m512i top_bit = _mm512_set1_epi16(0x0800);
    const __m512i red_poly = _mm512_set1_epi16(0x0009);
#elif GFBITS == 13
    const __m512i top_bit = _mm512_set1_epi16(0x1000);
    const __m512i red_poly = _mm512_set1_epi16(0x001B);
#endif
    __m512i c0 = C[0], c1 = C[1];
    __m512i s0 = S[0], s1 = S[1];
#if MC512_BM_NZMM == 4
    __m512i c2 = C[2], c3 = C[3];
    __m512i s2 = S[2], s3 = S[3];
#endif
    __m512i acc = _mm512_setzero_si512();
    int k;
    for (k = GFBITS - 1; k >= 0; k--) {
        __m512i bitk = _mm512_set1_epi16((short)(1u << k));
        __m512i top_vm = _mm512_movm_epi16(_mm512_test_epi16_mask(acc, top_bit));
        acc = _mm512_ternarylogic_epi64(_mm512_slli_epi16(acc, 1), red_poly, top_vm, 0x78);

        acc = _mm512_ternarylogic_epi64(acc, c0, _mm512_movm_epi16(_mm512_test_epi16_mask(s0, bitk)), 0x78);
        acc = _mm512_ternarylogic_epi64(acc, c1, _mm512_movm_epi16(_mm512_test_epi16_mask(s1, bitk)), 0x78);
#if MC512_BM_NZMM == 4
        acc = _mm512_ternarylogic_epi64(acc, c2, _mm512_movm_epi16(_mm512_test_epi16_mask(s2, bitk)), 0x78);
        acc = _mm512_ternarylogic_epi64(acc, c3, _mm512_movm_epi16(_mm512_test_epi16_mask(s3, bitk)), 0x78);
#endif
    }
    return mc512_hxor_u16(acc);
}

/* Shift SYS_T-element vector right by 1 lane (lane j -> lane j+1) and insert `val` at lane 0 */
static MC512_NOINLINE void mc512_shift_insert_u16(__m512i v[MC512_BM_NZMM], gf val) {
    const __m512i sh_idx = MC512_SETR_EPI16(
        31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
        47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62);
    __m512i newv = _mm512_set1_epi16((short)val);
#if MC512_BM_NZMM == 4
    v[3] = _mm512_permutex2var_epi16(v[2], sh_idx, v[3]);
    v[2] = _mm512_permutex2var_epi16(v[1], sh_idx, v[2]);
#endif
    v[1] = _mm512_permutex2var_epi16(v[0], sh_idx, v[1]);
    v[0] = _mm512_permutex2var_epi16(newv, sh_idx, v[0]);
}

/* Update C and B in-place using nibble LUTs (kept noinline so live ZMMs <= 20 -> 0 spills) */
static MC512_NOINLINE void mc512_bm_update_cb(__m512i C[MC512_BM_NZMM], __m512i B[MC512_BM_NZMM],
                                              const mc512_nibble_lut_t *lut_b,
                                              const mc512_nibble_lut_t *lut_d,
                                              uint16_t mask16) {
    const __m512i vm = _mm512_set1_epi16((short)mask16);
    int i;
    for (i = 0; i < MC512_BM_NZMM; i++) {
        __m512i ci = C[i];
        __m512i bi = B[i];
        __m512i c_new = _mm512_xor_si512(mc512_gf_sv_mul(ci, lut_b), mc512_gf_sv_mul(bi, lut_d));
        B[i] = _mm512_ternarylogic_epi64(bi, ci, vm, 0xD8);
        C[i] = c_new;
    }
}

/* Convert bitsliced syndrome s_priv (128 bits for t=64, 256 bits for t=128) to non-bitsliced gf[2*SYS_T] */
static MC512_NOINLINE void mc512_bm_extract_coefs(gf coefs[2 * SYS_T], const uint64_t s_words[GFBITS][2 * SYS_T / 64]) {
    int w, b;
    const int nwords = (2 * SYS_T) / 64;
    for (w = 0; w < nwords; w++) {
        __m512i v0 = _mm512_setzero_si512();
        __m512i v1 = _mm512_setzero_si512();
        for (b = GFBITS - 1; b >= 0; b--) {
            uint64_t x = s_words[b][w];
            __mmask32 m0 = (__mmask32)(x & 0xFFFFFFFFULL);
            __mmask32 m1 = (__mmask32)(x >> 32);
            v0 = _mm512_or_si512(_mm512_slli_epi16(v0, 1), _mm512_maskz_set1_epi16(m0, 1));
            v1 = _mm512_or_si512(_mm512_slli_epi16(v1, 1), _mm512_maskz_set1_epi16(m1, 1));
        }
        _mm512_storeu_si512((__m512i *)(coefs + 64 * w + 0), v0);
        _mm512_storeu_si512((__m512i *)(coefs + 64 * w + 32), v1);
    }
}

/* Convert non-bitsliced reversed locator C[0..SYS_T-1] (in ZMMs) to bitsliced uint64_t[GFBITS][SYS_T/64] */
static MC512_NOINLINE void mc512_bm_pack_locator(uint64_t out[GFBITS][SYS_T / 64], const __m512i C[MC512_BM_NZMM]) {
    const __m512i rev = MC512_SETR_EPI16(
        31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
        15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0);
    __m512i R[MC512_BM_NZMM];
    int i, b;
    for (i = 0; i < MC512_BM_NZMM; i++) {
        R[i] = _mm512_permutexvar_epi16(rev, C[MC512_BM_NZMM - 1 - i]);
    }
    for (b = 0; b < GFBITS; b++) {
        __m512i bitb = _mm512_set1_epi16((short)(1u << b));
        for (i = 0; i < MC512_BM_NZMM; i += 2) {
            uint64_t lo = (uint64_t)(uint32_t)_mm512_test_epi16_mask(R[i], bitb);
            uint64_t hi = (uint64_t)(uint32_t)_mm512_test_epi16_mask(R[i + 1], bitb);
            out[b][i >> 1] = lo | (hi << 32);
        }
    }
}

static MC512_NOINLINE void mc512_bm_scale(__m512i C[MC512_BM_NZMM], const mc512_nibble_lut_t *lut_inv) {
    int i;
    for (i = 0; i < MC512_BM_NZMM; i++) {
        C[i] = mc512_gf_sv_mul(C[i], lut_inv);
    }
}

/* Inversion-free Berlekamp-Massey with pure-register vpshufb 4-bit nibble LUTs */
static MC512_NOINLINE void mc512_bm(uint64_t out[GFBITS][SYS_T / 64], const uint64_t s_words[GFBITS][2 * SYS_T / 64]) {
    gf coefs[2 * SYS_T];
    __m512i C[MC512_BM_NZMM];
    __m512i B[MC512_BM_NZMM];
    __m512i S[MC512_BM_NZMM];
    gf b = 1, c0 = 1;
    uint16_t N, L = 0;

    mc512_bm_extract_coefs(coefs, s_words);
    memset(C, 0, sizeof(C));
    memset(B, 0, sizeof(B));
    memset(S, 0, sizeof(S));
    {
        uint16_t one16 = 1;
        memcpy(B, &one16, sizeof(one16));
    }

    for (N = 0; N < 2 * SYS_T; N++) {
        gf d = (gf)(mc512_gf_dot(C, S) ^ mc_gf_mul(c0, coefs[N]));
        mc512_shift_insert_u16(S, coefs[N]);

        uint64_t mask64 = mc_ct_mask_u64_nonzero(d) & mc_ct_mask_u64_leq((uint64_t)L * 2ULL, (uint64_t)N);
        uint16_t mask16 = (uint16_t)mask64;

        mc512_nibble_lut_t lut_b, lut_d;
        mc512_build_nibble_lut(&lut_b, b);
        mc512_build_nibble_lut(&lut_d, d);
        mc512_bm_update_cb(C, B, &lut_b, &lut_d, mask16);
        mc512_shift_insert_u16(B, (gf)(c0 & mask16));

        c0 = mc_gf_mul(c0, b);
        b = (gf)((d & mask16) | (b & ~mask16));
        L = (uint16_t)(((uint16_t)(N + 1 - L) & mask16) | (L & ~mask16));
    }

    gf c0_inv = mc_gf_inv(c0);
    mc512_nibble_lut_t lut_inv;
    mc512_build_nibble_lut(&lut_inv, c0_inv);
    mc512_bm_scale(C, &lut_inv);
    mc512_bm_pack_locator(out, C);
}

#endif /* MCELIECE_BM_AVX512_H */
