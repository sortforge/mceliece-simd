/*
 * Scalar and 512-bit bitsliced GF(2^m) arithmetic for Classic McEliece AVX-512.
 * Supports GF(2^12) = F2[z]/(z^12 + z^3 + 1) and GF(2^13) = F2[z]/(z^13 + z^4 + z^3 + z + 1).
 * Uses vpternlogq (0x78: A ^ (B & C), 0x96: A ^ B ^ C) with fused memory operands for
 * zero-spill 512-way field mul under both GCC and Clang at -O3 and -Os.
 */
#ifndef MCELIECE_GF_VEC512_H
#define MCELIECE_GF_VEC512_H

#include <immintrin.h>
#include <stdint.h>
#include "params.h"

typedef uint16_t gf;

#if defined(__GNUC__) || defined(__clang__)
#define MC512_NOINLINE __attribute__((noinline, unused))
#else
#define MC512_NOINLINE
#endif

/* Concatenate two 256-bit YMMs into one 512-bit ZMM using vshufi64x2 (avoids Clang vinsertf64x4) */
static inline __m512i mc512_concat_256(__m256i lo, __m256i hi) {
    const __m512i idx = _mm512_setr_epi64(0, 1, 2, 3, 8, 9, 10, 11);
    return _mm512_permutex2var_epi64(_mm512_castsi256_si512(lo), idx, _mm512_castsi256_si512(hi));
}

/* ---- Constant-time bit masks (zero branch, zero compiler value-range tricks) ---- */

static inline uint64_t mc_ct_mask_u64_zero(uint64_t x) {
    uint64_t nz = (x | (0ULL - x)) >> 63;
    return nz - 1ULL; /* ~0ULL if x == 0 else 0 */
}

static inline uint64_t mc_ct_mask_u64_nonzero(uint64_t x) {
    return ~mc_ct_mask_u64_zero(x);
}

static inline uint64_t mc_ct_mask_u64_leq(uint64_t a, uint64_t b) {
    return 0ULL - (((b - a) >> 63) ^ 1ULL);
}

static inline uint16_t mc_ct_mask_u16_zero(uint16_t x) {
    uint32_t t = x;
    t = (t - 1u) >> 31;
    return (uint16_t)(0u - t);
}

static inline uint16_t mc_ct_mask_u16_nonzero(uint16_t x) {
    return (uint16_t)(~mc_ct_mask_u16_zero(x));
}

static inline uint16_t mc_ct_mask_u16_lt(uint16_t a, uint16_t b) {
    uint32_t diff = (uint32_t)a - (uint32_t)b;
    return (uint16_t)(0u - (diff >> 31));
}

/* ---- Scalar GF(2^m) arithmetic ---- */

static inline gf mc_gf_mul_z(gf a) {
#if GFBITS == 12
    uint32_t hi = (uint32_t)(a >> 11);
    return (gf)(((uint32_t)(a << 1) & 0xFFFu) ^ ((0u - hi) & 0x009u));
#elif GFBITS == 13
    uint32_t hi = (uint32_t)(a >> 12);
    return (gf)(((uint32_t)(a << 1) & 0x1FFFu) ^ ((0u - hi) & 0x01Bu));
#else
#error "Unsupported GFBITS"
#endif
}

static inline gf mc_gf_mul(gf a, gf b) {
    uint32_t tmp = (uint32_t)a * (uint32_t)(b & 1u);
    int i;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#pragma clang loop unroll(disable)
#endif
    for (i = 1; i < GFBITS; i++) {
        tmp ^= (uint32_t)a * (uint32_t)(b & (1u << i));
    }
#if GFBITS == 12
    uint32_t t = tmp & 0x7FC000u;
    tmp ^= (t >> 9) ^ (t >> 12);
    t = tmp & 0x3000u;
    tmp ^= (t >> 9) ^ (t >> 12);
    return (gf)(tmp & 0xFFFu);
#elif GFBITS == 13
    uint32_t t = tmp & 0x1FF0000u;
    tmp ^= (t >> 9) ^ (t >> 10) ^ (t >> 12) ^ (t >> 13);
    t = tmp & 0x000E000u;
    tmp ^= (t >> 9) ^ (t >> 10) ^ (t >> 12) ^ (t >> 13);
    return (gf)(tmp & 0x1FFFu);
#endif
}

static inline gf mc_gf_sq(gf in) {
    return mc_gf_mul(in, in);
}

static inline gf mc_gf_inv(gf in) {
    gf out = in;
    gf tmp_11, tmp_1111;
    out = mc_gf_sq(out);
    tmp_11 = mc_gf_mul(out, in); /* ^3 */
    out = mc_gf_sq(tmp_11);
    out = mc_gf_sq(out);
    tmp_1111 = mc_gf_mul(out, tmp_11); /* ^15 */
    out = mc_gf_sq(tmp_1111);
    out = mc_gf_sq(out);
    out = mc_gf_sq(out);
    out = mc_gf_sq(out);
    out = mc_gf_mul(out, tmp_1111); /* ^255 */
#if GFBITS == 12
    out = mc_gf_sq(out);
    out = mc_gf_sq(out);
    out = mc_gf_mul(out, tmp_11); /* ^1023 */
    out = mc_gf_sq(out);
    out = mc_gf_mul(out, in);     /* ^2047 */
    return mc_gf_sq(out);         /* ^4094 */
#elif GFBITS == 13
    out = mc_gf_sq(out);
    out = mc_gf_sq(out);
    out = mc_gf_sq(out);
    out = mc_gf_sq(out);
    out = mc_gf_mul(out, tmp_1111); /* ^4095 */
    return mc_gf_sq(out);           /* ^8190 */
#endif
}

/* ---- 512-bit bitsliced GF(2^m) arithmetic (<= 15 live ZMMs -> 0 spills at -O3 & -Os) ---- */

static inline void mc512_vec512_copy(__m512i out[GFBITS], const __m512i in[GFBITS]) {
    int i;
    for (i = 0; i < GFBITS; i++) out[i] = in[i];
}

static MC512_NOINLINE void mc512_vec512_mul(__m512i out[GFBITS], const __m512i a[GFBITS], const __m512i b[GFBITS]) {
    int i;
    __m512i a_top = a[GFBITS - 1];
    __m512i r0  = _mm512_and_si512(a_top, b[0]);
    __m512i r1  = _mm512_and_si512(a_top, b[1]);
    __m512i r2  = _mm512_and_si512(a_top, b[2]);
    __m512i r3  = _mm512_and_si512(a_top, b[3]);
    __m512i r4  = _mm512_and_si512(a_top, b[4]);
    __m512i r5  = _mm512_and_si512(a_top, b[5]);
    __m512i r6  = _mm512_and_si512(a_top, b[6]);
    __m512i r7  = _mm512_and_si512(a_top, b[7]);
    __m512i r8  = _mm512_and_si512(a_top, b[8]);
    __m512i r9  = _mm512_and_si512(a_top, b[9]);
    __m512i r10 = _mm512_and_si512(a_top, b[10]);
    __m512i r11 = _mm512_and_si512(a_top, b[11]);
#if GFBITS == 13
    __m512i r12 = _mm512_and_si512(a_top, b[12]);
#endif

    for (i = GFBITS - 2; i >= 0; i--) {
#if GFBITS == 12
        __m512i top = r11;
        r11 = r10; r10 = r9; r9 = r8; r8 = r7; r7 = r6; r6 = r5;
        r5 = r4; r4 = r3; r3 = _mm512_xor_si512(r2, top); r2 = r1; r1 = r0; r0 = top;
#elif GFBITS == 13
        __m512i top = r12;
        r12 = r11; r11 = r10; r10 = r9; r9 = r8; r8 = r7; r7 = r6; r6 = r5;
        r5 = r4; r4 = _mm512_xor_si512(r3, top); r3 = _mm512_xor_si512(r2, top);
        r2 = r1; r1 = _mm512_xor_si512(r0, top); r0 = top;
#endif
        __m512i ai = a[i];
        r0  = _mm512_ternarylogic_epi64(r0,  ai, b[0],  0x78);
        r1  = _mm512_ternarylogic_epi64(r1,  ai, b[1],  0x78);
        r2  = _mm512_ternarylogic_epi64(r2,  ai, b[2],  0x78);
        r3  = _mm512_ternarylogic_epi64(r3,  ai, b[3],  0x78);
        r4  = _mm512_ternarylogic_epi64(r4,  ai, b[4],  0x78);
        r5  = _mm512_ternarylogic_epi64(r5,  ai, b[5],  0x78);
        r6  = _mm512_ternarylogic_epi64(r6,  ai, b[6],  0x78);
        r7  = _mm512_ternarylogic_epi64(r7,  ai, b[7],  0x78);
        r8  = _mm512_ternarylogic_epi64(r8,  ai, b[8],  0x78);
        r9  = _mm512_ternarylogic_epi64(r9,  ai, b[9],  0x78);
        r10 = _mm512_ternarylogic_epi64(r10, ai, b[10], 0x78);
        r11 = _mm512_ternarylogic_epi64(r11, ai, b[11], 0x78);
#if GFBITS == 13
        r12 = _mm512_ternarylogic_epi64(r12, ai, b[12], 0x78);
#endif
    }

    out[0]  = r0;  out[1]  = r1;  out[2]  = r2;  out[3]  = r3;
    out[4]  = r4;  out[5]  = r5;  out[6]  = r6;  out[7]  = r7;
    out[8]  = r8;  out[9]  = r9;  out[10] = r10; out[11] = r11;
#if GFBITS == 13
    out[12] = r12;
#endif
}

/* Fused forward FFT butterfly: lo ^= hi * c256; hi ^= lo; (keeps lo/hi in memory across mul -> 0 spills) */
static MC512_NOINLINE void mc512_vec512_bfly_fwd_c256(__m512i lo[GFBITS], __m512i hi[GFBITS], const uint64_t c256[GFBITS][4]) {
    __m512i bv[GFBITS];
    __m512i tmp[GFBITS];
    int j;
    for (j = 0; j < GFBITS; j++) {
        bv[j] = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)c256[j]));
    }
    mc512_vec512_mul(tmp, hi, bv);
    for (j = 0; j < GFBITS; j++) {
        __m512i l = _mm512_xor_si512(lo[j], tmp[j]);
        lo[j] = l;
        hi[j] = _mm512_xor_si512(hi[j], l);
    }
}

/* Fused transpose FFT butterfly: lo ^= hi; hi ^= lo * c256; (0 spills) */
static MC512_NOINLINE void mc512_vec512_bfly_tr_c256(__m512i lo[GFBITS], __m512i hi[GFBITS], const uint64_t c256[GFBITS][4]) {
    __m512i bv[GFBITS];
    __m512i tmp[GFBITS];
    int j;
    for (j = 0; j < GFBITS; j++) {
        lo[j] = _mm512_xor_si512(lo[j], hi[j]);
        bv[j] = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)c256[j]));
    }
    mc512_vec512_mul(tmp, lo, bv);
    for (j = 0; j < GFBITS; j++) {
        hi[j] = _mm512_xor_si512(hi[j], tmp[j]);
    }
}

static MC512_NOINLINE void mc512_vec512_sq(__m512i out[GFBITS], const __m512i in[GFBITS]) {
    __m512i x[GFBITS];
    __m512i r[GFBITS];
    int i;
    for (i = 0; i < GFBITS; i++) x[i] = in[i];
#if GFBITS == 12
    r[0]  = _mm512_xor_si512(x[0], x[6]);
    r[1]  = x[11];
    r[2]  = _mm512_xor_si512(x[1], x[7]);
    r[3]  = x[6];
    r[4]  = _mm512_ternarylogic_epi64(x[2], x[8], x[11], 0x96);
    r[5]  = x[7];
    r[6]  = _mm512_xor_si512(x[3], x[9]);
    r[7]  = x[8];
    r[8]  = _mm512_xor_si512(x[4], x[10]);
    r[9]  = x[9];
    r[10] = _mm512_xor_si512(x[5], x[11]);
    r[11] = x[10];
#elif GFBITS == 13
    __m512i t = _mm512_xor_si512(x[11], x[12]);
    r[0]  = _mm512_xor_si512(x[0], x[11]);
    r[1]  = _mm512_xor_si512(x[7], t);
    r[2]  = _mm512_xor_si512(x[1], x[7]);
    r[3]  = _mm512_xor_si512(x[8], t);
    r[4]  = _mm512_xor_si512(_mm512_ternarylogic_epi64(x[2], x[7], x[8], 0x96), t);
    r[5]  = _mm512_xor_si512(x[7], x[9]);
    r[6]  = _mm512_xor_si512(_mm512_ternarylogic_epi64(x[3], x[8], x[9], 0x96), x[12]);
    r[7]  = _mm512_xor_si512(x[8], x[10]);
    r[8]  = _mm512_ternarylogic_epi64(x[4], x[9], x[10], 0x96);
    r[9]  = _mm512_xor_si512(x[9], x[11]);
    r[10] = _mm512_ternarylogic_epi64(x[5], x[10], x[11], 0x96);
    r[11] = _mm512_xor_si512(x[10], x[12]);
    r[12] = _mm512_xor_si512(x[6], t);
#endif
    for (i = 0; i < GFBITS; i++) out[i] = r[i];
}

static MC512_NOINLINE void mc512_vec512_inv(__m512i out[GFBITS], const __m512i in[GFBITS]) {
    __m512i tmp_11[GFBITS];
    __m512i tmp_1111[GFBITS];

    mc512_vec512_sq(out, in);
    mc512_vec512_mul(tmp_11, out, in); /* ^3 */

    mc512_vec512_sq(out, tmp_11);
    mc512_vec512_sq(out, out);
    mc512_vec512_mul(tmp_1111, out, tmp_11); /* ^15 */

    mc512_vec512_sq(out, tmp_1111);
    mc512_vec512_sq(out, out);
    mc512_vec512_sq(out, out);
    mc512_vec512_sq(out, out);
    mc512_vec512_mul(out, out, tmp_1111); /* ^255 */

#if GFBITS == 12
    mc512_vec512_sq(out, out);
    mc512_vec512_sq(out, out);
    mc512_vec512_mul(out, out, tmp_11); /* ^1023 */
    mc512_vec512_sq(out, out);
    mc512_vec512_mul(out, out, in);     /* ^2047 */
    mc512_vec512_sq(out, out);         /* ^4094 */
#elif GFBITS == 13
    mc512_vec512_sq(out, out);
    mc512_vec512_sq(out, out);
    mc512_vec512_sq(out, out);
    mc512_vec512_sq(out, out);
    mc512_vec512_mul(out, out, tmp_1111); /* ^4095 */
    mc512_vec512_sq(out, out);           /* ^8190 */
#endif
}

/* ---- 64/128/256-bit bitsliced GF(2^m) mul (stream b[j] from memory -> 0 spills) ---- */

#if defined(__clang__)
static MC512_NOINLINE __attribute__((target("no-avx512f,no-avx2")))
#else
static MC512_NOINLINE
#endif
void mc512_vec64_mul(uint64_t out[GFBITS], const uint64_t a[GFBITS], const uint64_t b[GFBITS]) {
    uint64_t r[GFBITS];
    int i, j;
    uint64_t at = a[GFBITS - 1];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#pragma clang loop unroll(disable)
#endif
    for (j = 0; j < GFBITS; j++) r[j] = at & b[j];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#pragma clang loop unroll(disable)
#endif
    for (i = GFBITS - 2; i >= 0; i--) {
        uint64_t top = r[GFBITS - 1];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#pragma clang loop unroll(disable)
#endif
        for (j = GFBITS - 1; j >= 1; j--) r[j] = r[j - 1];
        r[0] = top;
#if GFBITS == 12
        r[3] ^= top;
#elif GFBITS == 13
        r[4] ^= top;
        r[3] ^= top;
        r[1] ^= top;
#endif
        uint64_t ai = a[i];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#pragma clang loop unroll(disable)
#endif
        for (j = 0; j < GFBITS; j++) r[j] ^= ai & b[j];
    }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#pragma clang loop unroll(disable)
#endif
    for (j = 0; j < GFBITS; j++) out[j] = r[j];
}

static MC512_NOINLINE void mc512_vec128_mul(__m128i out[GFBITS], const __m128i a[GFBITS], const __m128i b[GFBITS]) {
    int i;
    __m128i a_top = a[GFBITS - 1];
    __m128i r0  = _mm_and_si128(a_top, b[0]);
    __m128i r1  = _mm_and_si128(a_top, b[1]);
    __m128i r2  = _mm_and_si128(a_top, b[2]);
    __m128i r3  = _mm_and_si128(a_top, b[3]);
    __m128i r4  = _mm_and_si128(a_top, b[4]);
    __m128i r5  = _mm_and_si128(a_top, b[5]);
    __m128i r6  = _mm_and_si128(a_top, b[6]);
    __m128i r7  = _mm_and_si128(a_top, b[7]);
    __m128i r8  = _mm_and_si128(a_top, b[8]);
    __m128i r9  = _mm_and_si128(a_top, b[9]);
    __m128i r10 = _mm_and_si128(a_top, b[10]);
    __m128i r11 = _mm_and_si128(a_top, b[11]);
#if GFBITS == 13
    __m128i r12 = _mm_and_si128(a_top, b[12]);
#endif
    for (i = GFBITS - 2; i >= 0; i--) {
#if GFBITS == 12
        __m128i top = r11;
        r11 = r10; r10 = r9; r9 = r8; r8 = r7; r7 = r6; r6 = r5;
        r5 = r4; r4 = r3; r3 = _mm_xor_si128(r2, top); r2 = r1; r1 = r0; r0 = top;
#elif GFBITS == 13
        __m128i top = r12;
        r12 = r11; r11 = r10; r10 = r9; r9 = r8; r8 = r7; r7 = r6; r6 = r5;
        r5 = r4; r4 = _mm_xor_si128(r3, top); r3 = _mm_xor_si128(r2, top);
        r2 = r1; r1 = _mm_xor_si128(r0, top); r0 = top;
#endif
        __m128i ai = a[i];
        r0  = _mm_ternarylogic_epi64(r0,  ai, b[0],  0x78);
        r1  = _mm_ternarylogic_epi64(r1,  ai, b[1],  0x78);
        r2  = _mm_ternarylogic_epi64(r2,  ai, b[2],  0x78);
        r3  = _mm_ternarylogic_epi64(r3,  ai, b[3],  0x78);
        r4  = _mm_ternarylogic_epi64(r4,  ai, b[4],  0x78);
        r5  = _mm_ternarylogic_epi64(r5,  ai, b[5],  0x78);
        r6  = _mm_ternarylogic_epi64(r6,  ai, b[6],  0x78);
        r7  = _mm_ternarylogic_epi64(r7,  ai, b[7],  0x78);
        r8  = _mm_ternarylogic_epi64(r8,  ai, b[8],  0x78);
        r9  = _mm_ternarylogic_epi64(r9,  ai, b[9],  0x78);
        r10 = _mm_ternarylogic_epi64(r10, ai, b[10], 0x78);
        r11 = _mm_ternarylogic_epi64(r11, ai, b[11], 0x78);
#if GFBITS == 13
        r12 = _mm_ternarylogic_epi64(r12, ai, b[12], 0x78);
#endif
    }
    out[0]  = r0;  out[1]  = r1;  out[2]  = r2;  out[3]  = r3;
    out[4]  = r4;  out[5]  = r5;  out[6]  = r6;  out[7]  = r7;
    out[8]  = r8;  out[9]  = r9;  out[10] = r10; out[11] = r11;
#if GFBITS == 13
    out[12] = r12;
#endif
}

static MC512_NOINLINE void mc512_vec256_mul(__m256i out[GFBITS], const __m256i a[GFBITS], const __m256i b[GFBITS]) {
    int i;
    __m256i a_top = a[GFBITS - 1];
    __m256i r0  = _mm256_and_si256(a_top, b[0]);
    __m256i r1  = _mm256_and_si256(a_top, b[1]);
    __m256i r2  = _mm256_and_si256(a_top, b[2]);
    __m256i r3  = _mm256_and_si256(a_top, b[3]);
    __m256i r4  = _mm256_and_si256(a_top, b[4]);
    __m256i r5  = _mm256_and_si256(a_top, b[5]);
    __m256i r6  = _mm256_and_si256(a_top, b[6]);
    __m256i r7  = _mm256_and_si256(a_top, b[7]);
    __m256i r8  = _mm256_and_si256(a_top, b[8]);
    __m256i r9  = _mm256_and_si256(a_top, b[9]);
    __m256i r10 = _mm256_and_si256(a_top, b[10]);
    __m256i r11 = _mm256_and_si256(a_top, b[11]);
#if GFBITS == 13
    __m256i r12 = _mm256_and_si256(a_top, b[12]);
#endif
    for (i = GFBITS - 2; i >= 0; i--) {
#if GFBITS == 12
        __m256i top = r11;
        r11 = r10; r10 = r9; r9 = r8; r8 = r7; r7 = r6; r6 = r5;
        r5 = r4; r4 = r3; r3 = _mm256_xor_si256(r2, top); r2 = r1; r1 = r0; r0 = top;
#elif GFBITS == 13
        __m256i top = r12;
        r12 = r11; r11 = r10; r10 = r9; r9 = r8; r8 = r7; r7 = r6; r6 = r5;
        r5 = r4; r4 = _mm256_xor_si256(r3, top); r3 = _mm256_xor_si256(r2, top);
        r2 = r1; r1 = _mm256_xor_si256(r0, top); r0 = top;
#endif
        __m256i ai = a[i];
        r0  = _mm256_ternarylogic_epi64(r0,  ai, b[0],  0x78);
        r1  = _mm256_ternarylogic_epi64(r1,  ai, b[1],  0x78);
        r2  = _mm256_ternarylogic_epi64(r2,  ai, b[2],  0x78);
        r3  = _mm256_ternarylogic_epi64(r3,  ai, b[3],  0x78);
        r4  = _mm256_ternarylogic_epi64(r4,  ai, b[4],  0x78);
        r5  = _mm256_ternarylogic_epi64(r5,  ai, b[5],  0x78);
        r6  = _mm256_ternarylogic_epi64(r6,  ai, b[6],  0x78);
        r7  = _mm256_ternarylogic_epi64(r7,  ai, b[7],  0x78);
        r8  = _mm256_ternarylogic_epi64(r8,  ai, b[8],  0x78);
        r9  = _mm256_ternarylogic_epi64(r9,  ai, b[9],  0x78);
        r10 = _mm256_ternarylogic_epi64(r10, ai, b[10], 0x78);
        r11 = _mm256_ternarylogic_epi64(r11, ai, b[11], 0x78);
#if GFBITS == 13
        r12 = _mm256_ternarylogic_epi64(r12, ai, b[12], 0x78);
#endif
    }
    out[0]  = r0;  out[1]  = r1;  out[2]  = r2;  out[3]  = r3;
    out[4]  = r4;  out[5]  = r5;  out[6]  = r6;  out[7]  = r7;
    out[8]  = r8;  out[9]  = r9;  out[10] = r10; out[11] = r11;
#if GFBITS == 13
    out[12] = r12;
#endif
}

#endif /* MCELIECE_GF_VEC512_H */
