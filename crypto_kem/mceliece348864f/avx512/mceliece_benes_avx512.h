/*
 * Zero-Transpose Register-Fused AVX-512 Benes Network (apply_benes).
 * Supports n = 4096 (GFBITS = 12, 8 ZMMs, 23 layers) and n = 8192 (GFBITS = 13, 16 ZMMs, 25 layers).
 * Reads raw untransposed control bits directly from sk + IRR_BYTES; ZERO bit-transposes, ZERO stack spills.
 */
#ifndef MCELIECE_BENES_AVX512_H
#define MCELIECE_BENES_AVX512_H

#include <immintrin.h>
#include <stdint.h>
#include "params.h"
#include "avx512_sort.h"

#define MC512_BENES_NZMM ((1 << GFBITS) / 512)       /* 8 for 4096, 16 for 8192 */
#define MC512_BENES_LAYER_BYTES ((1 << GFBITS) / 16) /* 256 for 4096, 512 for 8192 */

static __attribute__((always_inline)) inline __m512i mc512_benes_expand_nibbles(__m256i c256) {
    const __m512i m_lo = _mm512_set1_epi16(0x000F);
    const __m512i m_hi = _mm512_set1_epi16(0x00F0);
    __m512i w = _mm512_cvtepu8_epi16(c256);
    __m512i lo = _mm512_and_si512(w, m_lo);
    __m512i hi = _mm512_slli_epi16(_mm512_and_si512(w, m_hi), 4);
    return _mm512_or_si512(lo, hi);
}

static __attribute__((always_inline)) inline __m512i mc512_benes_l0_one(__m512i v, const unsigned char *cb, __m512i lut0) {
    __m512i nib = mc512_benes_expand_nibbles(_mm256_loadu_si256((const __m256i *)cb));
    __m512i m = _mm512_shuffle_epi8(lut0, nib);
    __m512i d = _mm512_and_si512(_mm512_xor_si512(v, _mm512_srli_epi16(v, 1)), m);
    return _mm512_ternarylogic_epi64(v, d, _mm512_slli_epi16(d, 1), 0x96);
}

static __attribute__((always_inline)) inline __m512i mc512_benes_l1_one(__m512i v, const unsigned char *cb, __m512i lut1) {
    __m512i nib = mc512_benes_expand_nibbles(_mm256_loadu_si256((const __m256i *)cb));
    __m512i m = _mm512_shuffle_epi8(lut1, nib);
    __m512i d = _mm512_and_si512(_mm512_xor_si512(v, _mm512_srli_epi16(v, 2)), m);
    return _mm512_ternarylogic_epi64(v, d, _mm512_slli_epi16(d, 2), 0x96);
}

static __attribute__((always_inline)) inline __m512i mc512_benes_l2_one(__m512i v, const unsigned char *cb) {
    __m512i m = mc512_benes_expand_nibbles(_mm256_loadu_si256((const __m256i *)cb));
    __m512i d = _mm512_and_si512(_mm512_xor_si512(v, _mm512_srli_epi16(v, 4)), m);
    return _mm512_ternarylogic_epi64(v, d, _mm512_slli_epi16(d, 4), 0x96);
}

static __attribute__((always_inline)) inline __m512i mc512_benes_l3_one(__m512i v, const unsigned char *cb, __m512i sw8) {
    __m512i w = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)cb));
    __m512i m = _mm512_or_si512(w, _mm512_slli_epi16(w, 8));
    __m512i zs = _mm512_shuffle_epi8(v, sw8);
    return _mm512_ternarylogic_epi64(v, zs, m, 0xD8);
}

static __attribute__((always_inline)) inline __m512i mc512_benes_l4_one(__m512i v, const unsigned char *cb, __m512i dup16) {
    __m512i c = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)cb));
    __m512i m = _mm512_permutexvar_epi16(dup16, c);
    __m512i zs = _mm512_rol_epi32(v, 16);
    return _mm512_ternarylogic_epi64(v, zs, m, 0xD8);
}

static __attribute__((always_inline)) inline __m512i mc512_benes_l5_one(__m512i v, const unsigned char *cb, __m512i dup32) {
    __m512i c = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)cb));
    __m512i m = _mm512_permutexvar_epi32(dup32, c);
    __m512i zs = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    return _mm512_ternarylogic_epi64(v, zs, m, 0xD8);
}

static __attribute__((always_inline)) inline __m512i mc512_benes_l6_one(__m512i v, const unsigned char *cb, __m512i dup64) {
    __m512i c = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)cb));
    __m512i m = _mm512_permutexvar_epi64(dup64, c);
    __m512i zs = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    return _mm512_ternarylogic_epi64(v, zs, m, 0xD8);
}

static __attribute__((always_inline)) inline __m512i mc512_benes_l7_one(__m512i v, const unsigned char *cb, __m512i dup128) {
    __m512i c = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)cb));
    __m512i m = _mm512_permutexvar_epi64(dup128, c);
    __m512i zs = _mm512_shuffle_i64x2(v, v, 0xB1);
    return _mm512_ternarylogic_epi64(v, zs, m, 0xD8);
}

static __attribute__((always_inline)) inline __m512i mc512_benes_l8_one(__m512i v, const unsigned char *cb) {
    __m512i m = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)cb));
    __m512i zs = _mm512_shuffle_i64x2(v, v, 0x4E);
    return _mm512_ternarylogic_epi64(v, zs, m, 0xD8);
}

#define MC512_BENES_CSWAP(a, b, ptr) do { \
    __m512i _m = _mm512_loadu_si512((const __m512i *)(ptr)); \
    __m512i _a = (a), _b = (b); \
    (a) = _mm512_ternarylogic_epi64(_a, _b, _m, 0xD8); \
    (b) = _mm512_ternarylogic_epi64(_b, _a, _m, 0xD8); \
} while (0)

#if MC512_BENES_NZMM == 8
#define MC512_BENES_APPLY_UNARY(fn, p) do { \
    z0 = fn(z0, (p) + 0*32); z1 = fn(z1, (p) + 1*32); \
    z2 = fn(z2, (p) + 2*32); z3 = fn(z3, (p) + 3*32); \
    z4 = fn(z4, (p) + 4*32); z5 = fn(z5, (p) + 5*32); \
    z6 = fn(z6, (p) + 6*32); z7 = fn(z7, (p) + 7*32); \
} while (0)
#define MC512_BENES_APPLY_UNARY_K(fn, p, k) do { \
    z0 = fn(z0, (p) + 0*32, (k)); z1 = fn(z1, (p) + 1*32, (k)); \
    z2 = fn(z2, (p) + 2*32, (k)); z3 = fn(z3, (p) + 3*32, (k)); \
    z4 = fn(z4, (p) + 4*32, (k)); z5 = fn(z5, (p) + 5*32, (k)); \
    z6 = fn(z6, (p) + 6*32, (k)); z7 = fn(z7, (p) + 7*32, (k)); \
} while (0)
#else
#define MC512_BENES_APPLY_UNARY(fn, p) do { \
    z0  = fn(z0,  (p) +  0*32); z1  = fn(z1,  (p) +  1*32); \
    z2  = fn(z2,  (p) +  2*32); z3  = fn(z3,  (p) +  3*32); \
    z4  = fn(z4,  (p) +  4*32); z5  = fn(z5,  (p) +  5*32); \
    z6  = fn(z6,  (p) +  6*32); z7  = fn(z7,  (p) +  7*32); \
    z8  = fn(z8,  (p) +  8*32); z9  = fn(z9,  (p) +  9*32); \
    z10 = fn(z10, (p) + 10*32); z11 = fn(z11, (p) + 11*32); \
    z12 = fn(z12, (p) + 12*32); z13 = fn(z13, (p) + 13*32); \
    z14 = fn(z14, (p) + 14*32); z15 = fn(z15, (p) + 15*32); \
} while (0)
#define MC512_BENES_APPLY_UNARY_K(fn, p, k) do { \
    z0  = fn(z0,  (p) +  0*32, (k)); z1  = fn(z1,  (p) +  1*32, (k)); \
    z2  = fn(z2,  (p) +  2*32, (k)); z3  = fn(z3,  (p) +  3*32, (k)); \
    z4  = fn(z4,  (p) +  4*32, (k)); z5  = fn(z5,  (p) +  5*32, (k)); \
    z6  = fn(z6,  (p) +  6*32, (k)); z7  = fn(z7,  (p) +  7*32, (k)); \
    z8  = fn(z8,  (p) +  8*32, (k)); z9  = fn(z9,  (p) +  9*32, (k)); \
    z10 = fn(z10, (p) + 10*32, (k)); z11 = fn(z11, (p) + 11*32, (k)); \
    z12 = fn(z12, (p) + 12*32, (k)); z13 = fn(z13, (p) + 13*32, (k)); \
    z14 = fn(z14, (p) + 14*32, (k)); z15 = fn(z15, (p) + 15*32, (k)); \
} while (0)
#endif

static __attribute__((always_inline)) inline void mc512_apply_benes_zmm(
    __m512i z[MC512_BENES_NZMM], const unsigned char *cb, int rev)
{
    const __m512i lut0 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15,
        0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54, 0x55));
    const __m512i lut1 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13,
        0x20, 0x21, 0x22, 0x23, 0x30, 0x31, 0x32, 0x33));
    const __m512i sw8 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
    const __m512i dup16 = MC512_SETR_EPI16(
        0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
        8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
    const __m512i dup32 = _mm512_setr_epi32(
        0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i dup64 = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
    const __m512i dup128 = _mm512_setr_epi64(0, 1, 0, 1, 2, 3, 2, 3);

    const int L = MC512_BENES_LAYER_BYTES;
    const unsigned char *p = (rev == 0) ? cb : (cb + (2 * GFBITS - 2) * L);
    const int step = (rev == 0) ? L : -L;

    __m512i z0 = z[0], z1 = z[1], z2 = z[2], z3 = z[3];
    __m512i z4 = z[4], z5 = z[5], z6 = z[6], z7 = z[7];
#if MC512_BENES_NZMM == 16
    __m512i z8  = z[8],  z9  = z[9],  z10 = z[10], z11 = z[11];
    __m512i z12 = z[12], z13 = z[13], z14 = z[14], z15 = z[15];
#endif

    /* Layers 0..8 */
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l0_one, p, lut0);   p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l1_one, p, lut1);   p += step;
    MC512_BENES_APPLY_UNARY(mc512_benes_l2_one, p);           p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l3_one, p, sw8);    p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l4_one, p, dup16);  p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l5_one, p, dup32);  p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l6_one, p, dup64);  p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l7_one, p, dup128); p += step;
    MC512_BENES_APPLY_UNARY(mc512_benes_l8_one, p);           p += step;

    /* Layer 9 (zstride = 1) */
    MC512_BENES_CSWAP(z0, z1, p + 0*64); MC512_BENES_CSWAP(z2, z3, p + 1*64);
    MC512_BENES_CSWAP(z4, z5, p + 2*64); MC512_BENES_CSWAP(z6, z7, p + 3*64);
#if MC512_BENES_NZMM == 16
    MC512_BENES_CSWAP(z8,  z9,  p + 4*64); MC512_BENES_CSWAP(z10, z11, p + 5*64);
    MC512_BENES_CSWAP(z12, z13, p + 6*64); MC512_BENES_CSWAP(z14, z15, p + 7*64);
#endif
    p += step;

    /* Layer 10 (zstride = 2) */
    MC512_BENES_CSWAP(z0, z2, p + 0*64); MC512_BENES_CSWAP(z1, z3, p + 1*64);
    MC512_BENES_CSWAP(z4, z6, p + 2*64); MC512_BENES_CSWAP(z5, z7, p + 3*64);
#if MC512_BENES_NZMM == 16
    MC512_BENES_CSWAP(z8,  z10, p + 4*64); MC512_BENES_CSWAP(z9,  z11, p + 5*64);
    MC512_BENES_CSWAP(z12, z14, p + 6*64); MC512_BENES_CSWAP(z13, z15, p + 7*64);
#endif
    p += step;

    /* Layer 11 (zstride = 4) */
    MC512_BENES_CSWAP(z0, z4, p + 0*64); MC512_BENES_CSWAP(z1, z5, p + 1*64);
    MC512_BENES_CSWAP(z2, z6, p + 2*64); MC512_BENES_CSWAP(z3, z7, p + 3*64);
#if MC512_BENES_NZMM == 16
    MC512_BENES_CSWAP(z8,  z12, p + 4*64); MC512_BENES_CSWAP(z9,  z13, p + 5*64);
    MC512_BENES_CSWAP(z10, z14, p + 6*64); MC512_BENES_CSWAP(z11, z15, p + 7*64);
#endif
    p += step;

#if MC512_BENES_NZMM == 16
    /* Layer 12 (zstride = 8) */
    MC512_BENES_CSWAP(z0, z8,  p + 0*64); MC512_BENES_CSWAP(z1, z9,  p + 1*64);
    MC512_BENES_CSWAP(z2, z10, p + 2*64); MC512_BENES_CSWAP(z3, z11, p + 3*64);
    MC512_BENES_CSWAP(z4, z12, p + 4*64); MC512_BENES_CSWAP(z5, z13, p + 5*64);
    MC512_BENES_CSWAP(z6, z14, p + 6*64); MC512_BENES_CSWAP(z7, z15, p + 7*64);
    p += step;

    /* Layer 11 mirror (zstride = 4) */
    MC512_BENES_CSWAP(z0,  z4,  p + 0*64); MC512_BENES_CSWAP(z1,  z5,  p + 1*64);
    MC512_BENES_CSWAP(z2,  z6,  p + 2*64); MC512_BENES_CSWAP(z3,  z7,  p + 3*64);
    MC512_BENES_CSWAP(z8,  z12, p + 4*64); MC512_BENES_CSWAP(z9,  z13, p + 5*64);
    MC512_BENES_CSWAP(z10, z14, p + 6*64); MC512_BENES_CSWAP(z11, z15, p + 7*64);
    p += step;
#endif

    /* Layer 10 mirror (zstride = 2) */
    MC512_BENES_CSWAP(z0, z2, p + 0*64); MC512_BENES_CSWAP(z1, z3, p + 1*64);
    MC512_BENES_CSWAP(z4, z6, p + 2*64); MC512_BENES_CSWAP(z5, z7, p + 3*64);
#if MC512_BENES_NZMM == 16
    MC512_BENES_CSWAP(z8,  z10, p + 4*64); MC512_BENES_CSWAP(z9,  z11, p + 5*64);
    MC512_BENES_CSWAP(z12, z14, p + 6*64); MC512_BENES_CSWAP(z13, z15, p + 7*64);
#endif
    p += step;

    /* Layer 9 mirror (zstride = 1) */
    MC512_BENES_CSWAP(z0, z1, p + 0*64); MC512_BENES_CSWAP(z2, z3, p + 1*64);
    MC512_BENES_CSWAP(z4, z5, p + 2*64); MC512_BENES_CSWAP(z6, z7, p + 3*64);
#if MC512_BENES_NZMM == 16
    MC512_BENES_CSWAP(z8,  z9,  p + 4*64); MC512_BENES_CSWAP(z10, z11, p + 5*64);
    MC512_BENES_CSWAP(z12, z13, p + 6*64); MC512_BENES_CSWAP(z14, z15, p + 7*64);
#endif
    p += step;

    /* Layers 8..0 mirror */
    MC512_BENES_APPLY_UNARY(mc512_benes_l8_one, p);           p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l7_one, p, dup128); p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l6_one, p, dup64);  p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l5_one, p, dup32);  p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l4_one, p, dup16);  p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l3_one, p, sw8);    p += step;
    MC512_BENES_APPLY_UNARY(mc512_benes_l2_one, p);           p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l1_one, p, lut1);   p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l0_one, p, lut0);

    z[0] = z0; z[1] = z1; z[2] = z2; z[3] = z3;
    z[4] = z4; z[5] = z5; z[6] = z6; z[7] = z7;
#if MC512_BENES_NZMM == 16
    z[8]  = z8;  z[9]  = z9;  z[10] = z10; z[11] = z11;
    z[12] = z12; z[13] = z13; z[14] = z14; z[15] = z15;
#endif
}

static inline void mc512_apply_benes(unsigned char *r, const unsigned char *cb, int rev) {
    const __m512i lut0 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15,
        0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54, 0x55));
    const __m512i lut1 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x12, 0x13,
        0x20, 0x21, 0x22, 0x23, 0x30, 0x31, 0x32, 0x33));
    const __m512i sw8 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
    const __m512i dup16 = MC512_SETR_EPI16(
        0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
        8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
    const __m512i dup32 = _mm512_setr_epi32(
        0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i dup64 = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
    const __m512i dup128 = _mm512_setr_epi64(0, 1, 0, 1, 2, 3, 2, 3);

    const int L = MC512_BENES_LAYER_BYTES;
    const unsigned char *p = (rev == 0) ? cb : (cb + (2 * GFBITS - 2) * L);
    const int step = (rev == 0) ? L : -L;

    __m512i z0 = _mm512_loadu_si512((const __m512i *)(r +  0 * 64));
    __m512i z1 = _mm512_loadu_si512((const __m512i *)(r +  1 * 64));
    __m512i z2 = _mm512_loadu_si512((const __m512i *)(r +  2 * 64));
    __m512i z3 = _mm512_loadu_si512((const __m512i *)(r +  3 * 64));
    __m512i z4 = _mm512_loadu_si512((const __m512i *)(r +  4 * 64));
    __m512i z5 = _mm512_loadu_si512((const __m512i *)(r +  5 * 64));
    __m512i z6 = _mm512_loadu_si512((const __m512i *)(r +  6 * 64));
    __m512i z7 = _mm512_loadu_si512((const __m512i *)(r +  7 * 64));
#if MC512_BENES_NZMM == 16
    __m512i z8  = _mm512_loadu_si512((const __m512i *)(r +  8 * 64));
    __m512i z9  = _mm512_loadu_si512((const __m512i *)(r +  9 * 64));
    __m512i z10 = _mm512_loadu_si512((const __m512i *)(r + 10 * 64));
    __m512i z11 = _mm512_loadu_si512((const __m512i *)(r + 11 * 64));
    __m512i z12 = _mm512_loadu_si512((const __m512i *)(r + 12 * 64));
    __m512i z13 = _mm512_loadu_si512((const __m512i *)(r + 13 * 64));
    __m512i z14 = _mm512_loadu_si512((const __m512i *)(r + 14 * 64));
    __m512i z15 = _mm512_loadu_si512((const __m512i *)(r + 15 * 64));
#endif

    /* Layers 0..8 */
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l0_one, p, lut0);   p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l1_one, p, lut1);   p += step;
    MC512_BENES_APPLY_UNARY(mc512_benes_l2_one, p);           p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l3_one, p, sw8);    p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l4_one, p, dup16);  p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l5_one, p, dup32);  p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l6_one, p, dup64);  p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l7_one, p, dup128); p += step;
    MC512_BENES_APPLY_UNARY(mc512_benes_l8_one, p);           p += step;

    /* Layer 9 (zstride = 1) */
    MC512_BENES_CSWAP(z0, z1, p + 0*64); MC512_BENES_CSWAP(z2, z3, p + 1*64);
    MC512_BENES_CSWAP(z4, z5, p + 2*64); MC512_BENES_CSWAP(z6, z7, p + 3*64);
#if MC512_BENES_NZMM == 16
    MC512_BENES_CSWAP(z8,  z9,  p + 4*64); MC512_BENES_CSWAP(z10, z11, p + 5*64);
    MC512_BENES_CSWAP(z12, z13, p + 6*64); MC512_BENES_CSWAP(z14, z15, p + 7*64);
#endif
    p += step;

    /* Layer 10 (zstride = 2) */
    MC512_BENES_CSWAP(z0, z2, p + 0*64); MC512_BENES_CSWAP(z1, z3, p + 1*64);
    MC512_BENES_CSWAP(z4, z6, p + 2*64); MC512_BENES_CSWAP(z5, z7, p + 3*64);
#if MC512_BENES_NZMM == 16
    MC512_BENES_CSWAP(z8,  z10, p + 4*64); MC512_BENES_CSWAP(z9,  z11, p + 5*64);
    MC512_BENES_CSWAP(z12, z14, p + 6*64); MC512_BENES_CSWAP(z13, z15, p + 7*64);
#endif
    p += step;

    /* Layer 11 (zstride = 4) */
    MC512_BENES_CSWAP(z0, z4, p + 0*64); MC512_BENES_CSWAP(z1, z5, p + 1*64);
    MC512_BENES_CSWAP(z2, z6, p + 2*64); MC512_BENES_CSWAP(z3, z7, p + 3*64);
#if MC512_BENES_NZMM == 16
    MC512_BENES_CSWAP(z8,  z12, p + 4*64); MC512_BENES_CSWAP(z9,  z13, p + 5*64);
    MC512_BENES_CSWAP(z10, z14, p + 6*64); MC512_BENES_CSWAP(z11, z15, p + 7*64);
#endif
    p += step;

#if MC512_BENES_NZMM == 16
    /* Layer 12 (zstride = 8) */
    MC512_BENES_CSWAP(z0, z8,  p + 0*64); MC512_BENES_CSWAP(z1, z9,  p + 1*64);
    MC512_BENES_CSWAP(z2, z10, p + 2*64); MC512_BENES_CSWAP(z3, z11, p + 3*64);
    MC512_BENES_CSWAP(z4, z12, p + 4*64); MC512_BENES_CSWAP(z5, z13, p + 5*64);
    MC512_BENES_CSWAP(z6, z14, p + 6*64); MC512_BENES_CSWAP(z7, z15, p + 7*64);
    p += step;

    /* Layer 11 mirror (zstride = 4) */
    MC512_BENES_CSWAP(z0,  z4,  p + 0*64); MC512_BENES_CSWAP(z1,  z5,  p + 1*64);
    MC512_BENES_CSWAP(z2,  z6,  p + 2*64); MC512_BENES_CSWAP(z3,  z7,  p + 3*64);
    MC512_BENES_CSWAP(z8,  z12, p + 4*64); MC512_BENES_CSWAP(z9,  z13, p + 5*64);
    MC512_BENES_CSWAP(z10, z14, p + 6*64); MC512_BENES_CSWAP(z11, z15, p + 7*64);
    p += step;
#endif

    /* Layer 10 mirror (zstride = 2) */
    MC512_BENES_CSWAP(z0, z2, p + 0*64); MC512_BENES_CSWAP(z1, z3, p + 1*64);
    MC512_BENES_CSWAP(z4, z6, p + 2*64); MC512_BENES_CSWAP(z5, z7, p + 3*64);
#if MC512_BENES_NZMM == 16
    MC512_BENES_CSWAP(z8,  z10, p + 4*64); MC512_BENES_CSWAP(z9,  z11, p + 5*64);
    MC512_BENES_CSWAP(z12, z14, p + 6*64); MC512_BENES_CSWAP(z13, z15, p + 7*64);
#endif
    p += step;

    /* Layer 9 mirror (zstride = 1) */
    MC512_BENES_CSWAP(z0, z1, p + 0*64); MC512_BENES_CSWAP(z2, z3, p + 1*64);
    MC512_BENES_CSWAP(z4, z5, p + 2*64); MC512_BENES_CSWAP(z6, z7, p + 3*64);
#if MC512_BENES_NZMM == 16
    MC512_BENES_CSWAP(z8,  z9,  p + 4*64); MC512_BENES_CSWAP(z10, z11, p + 5*64);
    MC512_BENES_CSWAP(z12, z13, p + 6*64); MC512_BENES_CSWAP(z14, z15, p + 7*64);
#endif
    p += step;

    /* Layers 8..0 mirror */
    MC512_BENES_APPLY_UNARY(mc512_benes_l8_one, p);           p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l7_one, p, dup128); p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l6_one, p, dup64);  p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l5_one, p, dup32);  p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l4_one, p, dup16);  p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l3_one, p, sw8);    p += step;
    MC512_BENES_APPLY_UNARY(mc512_benes_l2_one, p);           p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l1_one, p, lut1);   p += step;
    MC512_BENES_APPLY_UNARY_K(mc512_benes_l0_one, p, lut0);

    _mm512_storeu_si512((__m512i *)(r +  0 * 64), z0);
    _mm512_storeu_si512((__m512i *)(r +  1 * 64), z1);
    _mm512_storeu_si512((__m512i *)(r +  2 * 64), z2);
    _mm512_storeu_si512((__m512i *)(r +  3 * 64), z3);
    _mm512_storeu_si512((__m512i *)(r +  4 * 64), z4);
    _mm512_storeu_si512((__m512i *)(r +  5 * 64), z5);
    _mm512_storeu_si512((__m512i *)(r +  6 * 64), z6);
    _mm512_storeu_si512((__m512i *)(r +  7 * 64), z7);
#if MC512_BENES_NZMM == 16
    _mm512_storeu_si512((__m512i *)(r +  8 * 64), z8);
    _mm512_storeu_si512((__m512i *)(r +  9 * 64), z9);
    _mm512_storeu_si512((__m512i *)(r + 10 * 64), z10);
    _mm512_storeu_si512((__m512i *)(r + 11 * 64), z11);
    _mm512_storeu_si512((__m512i *)(r + 12 * 64), z12);
    _mm512_storeu_si512((__m512i *)(r + 13 * 64), z13);
    _mm512_storeu_si512((__m512i *)(r + 14 * 64), z14);
    _mm512_storeu_si512((__m512i *)(r + 15 * 64), z15);
#endif
}

#undef MC512_BENES_CSWAP
#undef MC512_BENES_APPLY_UNARY
#undef MC512_BENES_APPLY_UNARY_K

#endif /* MCELIECE_BENES_AVX512_H */
