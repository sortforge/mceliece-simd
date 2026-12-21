/*
 * Constant-time AVX-512 (avx512f+vl+dq+bw) sorting primitives for Classic McEliece.
 * Zero secret-dependent branches, zero secret-dependent memory indices,
 * zero EVEX masked memory operands (all opmasks are strictly register-to-register).
 */
#ifndef MCELIECE_AVX512_SORT_H
#define MCELIECE_AVX512_SORT_H

#include <immintrin.h>
#include <stdint.h>

#ifndef MC512_SETR_EPI16
#define MC512_SETR_EPI16( \
    e0,e1,e2,e3,e4,e5,e6,e7,e8,e9,e10,e11,e12,e13,e14,e15, \
    e16,e17,e18,e19,e20,e21,e22,e23,e24,e25,e26,e27,e28,e29,e30,e31) \
    _mm512_set_epi16( \
    e31,e30,e29,e28,e27,e26,e25,e24,e23,e22,e21,e20,e19,e18,e17,e16, \
    e15,e14,e13,e12,e11,e10,e9,e8,e7,e6,e5,e4,e3,e2,e1,e0)
#endif

/* ---- In-register 16-bit unsigned bitonic sort (n=32, 64, 128) ---- */

static inline __m512i mc512_u16_cmm_perm(__m512i v, __m512i idx, __m512i hi_vec) {
    __m512i p = _mm512_permutexvar_epi16(idx, v);
    __m512i lo = _mm512_min_epu16(v, p);
    __m512i hi = _mm512_max_epu16(v, p);
    return _mm512_ternarylogic_epi64(lo, hi, hi_vec, 0xD8);
}

static inline __m512i mc512_u16_cmm_shufb(__m512i v, __m512i shuf, __m512i hi_vec) {
    __m512i p = _mm512_shuffle_epi8(v, shuf);
    __m512i lo = _mm512_min_epu16(v, p);
    __m512i hi = _mm512_max_epu16(v, p);
    return _mm512_ternarylogic_epi64(lo, hi, hi_vec, 0xD8);
}

static inline __m512i mc512_u16_merge32(__m512i v) {
    const __m512i shuf1 = _mm512_set4_epi32(
        0x0D0C0F0E, 0x09080B0A, 0x05040706, 0x01000302);
    const __m512i shuf2 = _mm512_set4_epi32(
        0x0B0A0908, 0x0F0E0D0C, 0x03020100, 0x07060504);
    const __m512i shuf4 = _mm512_set4_epi32(
        0x07060504, 0x03020100, 0x0F0E0D0C, 0x0B0A0908);
    const __m512i m16 = _mm512_set_epi64(-1LL, -1LL, -1LL, -1LL, 0LL, 0LL, 0LL, 0LL);
    const __m512i m8  = _mm512_set_epi64(-1LL, -1LL, 0LL, 0LL, -1LL, -1LL, 0LL, 0LL);
    const __m512i m4  = _mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    const __m512i m2  = _mm512_set1_epi64((long long)0xFFFF0000FFFF0000ULL);
    const __m512i m1  = _mm512_set1_epi64((long long)0xFFFF0000FFFF0000ULL);
    (void)m1;
    const __m512i m_aa = _mm512_set1_epi32((int)0xFFFF0000u);
    const __m512i m_cc = _mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    const __m512i m_f0 = _mm512_set_epi64(-1LL, 0LL, -1LL, 0LL, -1LL, 0LL, -1LL, 0LL);
    (void)m4; (void)m2;
    __m512i p, lo, hi;

    /* dist 16 (swap 256-bit halves) */
    p = _mm512_shuffle_i64x2(v, v, 0x4E);
    lo = _mm512_min_epu16(v, p);
    hi = _mm512_max_epu16(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m16, 0xD8);

    /* dist 8 (swap 128-bit quarters) */
    p = _mm512_shuffle_i64x2(v, v, 0xB1);
    lo = _mm512_min_epu16(v, p);
    hi = _mm512_max_epu16(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m8, 0xD8);

    /* dist 4, 2, 1 */
    v = mc512_u16_cmm_shufb(v, shuf4, m_f0);
    v = mc512_u16_cmm_shufb(v, shuf2, m_cc);
    v = mc512_u16_cmm_shufb(v, shuf1, m_aa);
    return v;
}

static inline __m512i mc512_u16_rev32(__m512i v) {
    const __m512i rev_idx = MC512_SETR_EPI16(
        31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
        15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0);
    return _mm512_permutexvar_epi16(rev_idx, v);
}

static inline __m512i mc512_sort_u16_32(__m512i v) {
    const __m512i shuf1 = _mm512_set4_epi32(
        0x0D0C0F0E, 0x09080B0A, 0x05040706, 0x01000302);
    const __m512i shuf2_rev = _mm512_set4_epi32(
        0x09080B0A, 0x0D0C0F0E, 0x01000302, 0x05040706);
    const __m512i shuf4_rev = _mm512_set4_epi32(
        0x01000302, 0x05040706, 0x09080B0A, 0x0D0C0F0E);
    const __m512i shuf2 = _mm512_set4_epi32(
        0x0B0A0908, 0x0F0E0D0C, 0x03020100, 0x07060504);
    const __m512i shuf4 = _mm512_set4_epi32(
        0x07060504, 0x03020100, 0x0F0E0D0C, 0x0B0A0908);
    const __m512i idx_rev8 = MC512_SETR_EPI16(
        15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0,
        31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16);
    const __m512i m_aa = _mm512_set1_epi32((int)0xFFFF0000u);
    const __m512i m_cc = _mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    const __m512i m_f0 = _mm512_set_epi64(-1LL, 0LL, -1LL, 0LL, -1LL, 0LL, -1LL, 0LL);
    const __m512i m_8  = _mm512_set_epi64(-1LL, -1LL, 0LL, 0LL, -1LL, -1LL, 0LL, 0LL);
    const __m512i m_16 = _mm512_set_epi64(-1LL, -1LL, -1LL, -1LL, 0LL, 0LL, 0LL, 0LL);

    /* Size 2 */
    v = mc512_u16_cmm_shufb(v, shuf1, m_aa);
    /* Size 4 */
    v = mc512_u16_cmm_shufb(v, shuf2_rev, m_cc);
    v = mc512_u16_cmm_shufb(v, shuf1, m_aa);
    /* Size 8 */
    v = mc512_u16_cmm_shufb(v, shuf4_rev, m_f0);
    v = mc512_u16_cmm_shufb(v, shuf2, m_cc);
    v = mc512_u16_cmm_shufb(v, shuf1, m_aa);
    /* Size 16 */
    v = mc512_u16_cmm_perm(v, idx_rev8, m_8);
    v = mc512_u16_cmm_shufb(v, shuf4, m_f0);
    v = mc512_u16_cmm_shufb(v, shuf2, m_cc);
    v = mc512_u16_cmm_shufb(v, shuf1, m_aa);
    /* Size 32 */
    v = mc512_u16_cmm_perm(v, MC512_SETR_EPI16(
        31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
        15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0), m_16);
    v = mc512_u16_merge32(v);
    return v;
}

static inline void mc512_sort_u16_64(__m512i *v0, __m512i *v1) {
    __m512i a = mc512_sort_u16_32(*v0);
    __m512i b = mc512_u16_rev32(mc512_sort_u16_32(*v1));
    __m512i lo = _mm512_min_epu16(a, b);
    __m512i hi = _mm512_max_epu16(a, b);
    *v0 = mc512_u16_merge32(lo);
    *v1 = mc512_u16_merge32(hi);
}

static inline void mc512_sort_u16_128(__m512i v[4]) {
    mc512_sort_u16_64(&v[0], &v[1]);
    mc512_sort_u16_64(&v[2], &v[3]);
    /* Reverse [2, 3] */
    __m512i r2 = mc512_u16_rev32(v[3]);
    __m512i r3 = mc512_u16_rev32(v[2]);
    __m512i a0 = _mm512_min_epu16(v[0], r2);
    __m512i b0 = _mm512_max_epu16(v[0], r2);
    __m512i a1 = _mm512_min_epu16(v[1], r3);
    __m512i b1 = _mm512_max_epu16(v[1], r3);
    __m512i l0 = _mm512_min_epu16(a0, a1);
    __m512i l1 = _mm512_max_epu16(a0, a1);
    __m512i h0 = _mm512_min_epu16(b0, b1);
    __m512i h1 = _mm512_max_epu16(b0, b1);
    v[0] = mc512_u16_merge32(l0);
    v[1] = mc512_u16_merge32(l1);
    v[2] = mc512_u16_merge32(h0);
    v[3] = mc512_u16_merge32(h1);
}

/* ---- Constant-time AVX-512 signed int32 power-of-2 bitonic sort (n >= 16) ---- */

static inline __m512i mc512_i32_V16(__m512i v) {
    const __m512i m_ff00 = _mm512_set_epi64(-1LL, -1LL, -1LL, -1LL, 0LL, 0LL, 0LL, 0LL);
    const __m512i m_f0f0 = _mm512_set_epi64(-1LL, -1LL, 0LL, 0LL, -1LL, -1LL, 0LL, 0LL);
    const __m512i m_cccc = _mm512_set_epi64(-1LL, 0LL, -1LL, 0LL, -1LL, 0LL, -1LL, 0LL);
    const __m512i m_aaaa = _mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    __m512i p, lo, hi;
    p = _mm512_shuffle_i32x4(v, v, 0x4E);
    lo = _mm512_min_epi32(v, p); hi = _mm512_max_epi32(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_ff00, 0xD8);

    p = _mm512_shuffle_i32x4(v, v, 0xB1);
    lo = _mm512_min_epi32(v, p); hi = _mm512_max_epi32(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_f0f0, 0xD8);

    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    lo = _mm512_min_epi32(v, p); hi = _mm512_max_epi32(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_cccc, 0xD8);

    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    lo = _mm512_min_epi32(v, p); hi = _mm512_max_epi32(v, p);
    return _mm512_ternarylogic_epi64(lo, hi, m_aaaa, 0xD8);
}

static inline __m512i mc512_i32_rev16(__m512i v) {
    const __m512i idx = _mm512_setr_epi32(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    return _mm512_permutexvar_epi32(idx, v);
}

static inline __m512i mc512_i32_sort16(__m512i v) {
    const __m512i rev8 = _mm512_setr_epi32(
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    const __m512i m_ff00 = _mm512_set_epi64(-1LL, -1LL, -1LL, -1LL, 0LL, 0LL, 0LL, 0LL);
    const __m512i m_f0f0 = _mm512_set_epi64(-1LL, -1LL, 0LL, 0LL, -1LL, -1LL, 0LL, 0LL);
    const __m512i m_cccc = _mm512_set_epi64(-1LL, 0LL, -1LL, 0LL, -1LL, 0LL, -1LL, 0LL);
    const __m512i m_aaaa = _mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    __m512i p, lo, hi;

    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    lo = _mm512_min_epi32(v, p); hi = _mm512_max_epi32(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_aaaa, 0xD8);

    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x1B);
    lo = _mm512_min_epi32(v, p); hi = _mm512_max_epi32(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_cccc, 0xD8);

    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    lo = _mm512_min_epi32(v, p); hi = _mm512_max_epi32(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_aaaa, 0xD8);

    p = _mm512_permutexvar_epi32(rev8, v);
    lo = _mm512_min_epi32(v, p); hi = _mm512_max_epi32(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_f0f0, 0xD8);

    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    lo = _mm512_min_epi32(v, p); hi = _mm512_max_epi32(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_cccc, 0xD8);

    p = _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    lo = _mm512_min_epi32(v, p); hi = _mm512_max_epi32(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_aaaa, 0xD8);

    p = mc512_i32_rev16(v);
    lo = _mm512_min_epi32(v, p); hi = _mm512_max_epi32(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_ff00, 0xD8);
    return mc512_i32_V16(v);
}

static inline void mc512_i32_cmm(__m512i *a, __m512i *b) {
    __m512i lo = _mm512_min_epi32(*a, *b);
    __m512i hi = _mm512_max_epi32(*a, *b);
    *a = lo;
    *b = hi;
}

static inline void mc512_i32_V64(__m512i *v0, __m512i *v1, __m512i *v2, __m512i *v3) {
    mc512_i32_cmm(v0, v2);
    mc512_i32_cmm(v1, v3);
    mc512_i32_cmm(v0, v1);
    mc512_i32_cmm(v2, v3);
    *v0 = mc512_i32_V16(*v0);
    *v1 = mc512_i32_V16(*v1);
    *v2 = mc512_i32_V16(*v2);
    *v3 = mc512_i32_V16(*v3);
}

static inline void mc512_i32_sort64_mem(int32_t *p) {
    __m512i v0 = mc512_i32_sort16(_mm512_loadu_si512(p + 0));
    __m512i v1 = mc512_i32_rev16(mc512_i32_sort16(_mm512_loadu_si512(p + 16)));
    __m512i v2 = mc512_i32_sort16(_mm512_loadu_si512(p + 32));
    __m512i v3 = mc512_i32_rev16(mc512_i32_sort16(_mm512_loadu_si512(p + 48)));

    mc512_i32_cmm(&v0, &v1);
    mc512_i32_cmm(&v2, &v3);
    v0 = mc512_i32_V16(v0);
    v1 = mc512_i32_V16(v1);
    v2 = mc512_i32_V16(v2);
    v3 = mc512_i32_V16(v3);

    __m512i r2 = mc512_i32_rev16(v3);
    __m512i r3 = mc512_i32_rev16(v2);
    v2 = r2;
    v3 = r3;
    mc512_i32_V64(&v0, &v1, &v2, &v3);

    _mm512_storeu_si512(p + 0, v0);
    _mm512_storeu_si512(p + 16, v1);
    _mm512_storeu_si512(p + 32, v2);
    _mm512_storeu_si512(p + 48, v3);
}

/* Sort power-of-2 array of int32_t, n >= 64 (multiple of 64). */
static inline void mc512_sort_i32_pow2(int32_t *x, int n) {
    int i, step, d, j;
    for (i = 0; i < n; i += 64) {
        mc512_i32_sort64_mem(x + i);
    }
    for (step = 64; step < n; step <<= 1) {
        /* Bitonic mirror stage of half-size `step` */
        for (i = 0; i < n; i += 2 * step) {
            for (j = 0; j < step; j += 16) {
                __m512i a = _mm512_loadu_si512(x + i + j);
                __m512i b = mc512_i32_rev16(_mm512_loadu_si512(x + i + 2 * step - j - 16));
                __m512i lo = _mm512_min_epi32(a, b);
                __m512i hi = _mm512_max_epi32(a, b);
                _mm512_storeu_si512(x + i + j, lo);
                _mm512_storeu_si512(x + i + 2 * step - j - 16, mc512_i32_rev16(hi));
            }
        }
        /* Downward merge stages down to 64 */
        for (d = step >> 1; d >= 64; d >>= 1) {
            for (i = 0; i < n; i += 2 * d) {
                for (j = 0; j < d; j += 32) {
                    __m512i a0 = _mm512_loadu_si512(x + i + j);
                    __m512i b0 = _mm512_loadu_si512(x + i + j + d);
                    __m512i a1 = _mm512_loadu_si512(x + i + j + 16);
                    __m512i b1 = _mm512_loadu_si512(x + i + j + d + 16);
                    mc512_i32_cmm(&a0, &b0);
                    mc512_i32_cmm(&a1, &b1);
                    _mm512_storeu_si512(x + i + j, a0);
                    _mm512_storeu_si512(x + i + j + d, b0);
                    _mm512_storeu_si512(x + i + j + 16, a1);
                    _mm512_storeu_si512(x + i + j + d + 16, b1);
                }
            }
        }
        /* Final fused 64-element V-merge in registers */
        for (i = 0; i < n; i += 64) {
            __m512i v0 = _mm512_loadu_si512(x + i + 0);
            __m512i v1 = _mm512_loadu_si512(x + i + 16);
            __m512i v2 = _mm512_loadu_si512(x + i + 32);
            __m512i v3 = _mm512_loadu_si512(x + i + 48);
            mc512_i32_V64(&v0, &v1, &v2, &v3);
            _mm512_storeu_si512(x + i + 0, v0);
            _mm512_storeu_si512(x + i + 16, v1);
            _mm512_storeu_si512(x + i + 32, v2);
            _mm512_storeu_si512(x + i + 48, v3);
        }
    }
}

/* ---- Constant-time AVX-512 signed int64 power-of-2 bitonic sort (n >= 32) ---- */

static inline __m512i mc512_i64_rev8(__m512i v) {
    const __m512i idx = _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    return _mm512_permutexvar_epi64(idx, v);
}

static inline __m512i mc512_i64_V8(__m512i v) {
    const __m512i m_f0 = _mm512_set_epi64(-1LL, -1LL, -1LL, -1LL, 0LL, 0LL, 0LL, 0LL);
    const __m512i m_cc = _mm512_set_epi64(-1LL, -1LL, 0LL, 0LL, -1LL, -1LL, 0LL, 0LL);
    const __m512i m_aa = _mm512_set_epi64(-1LL, 0LL, -1LL, 0LL, -1LL, 0LL, -1LL, 0LL);
    __m512i p, lo, hi;
    p = _mm512_shuffle_i64x2(v, v, 0x4E);
    lo = _mm512_min_epi64(v, p); hi = _mm512_max_epi64(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_f0, 0xD8);

    p = _mm512_permutex_epi64(v, 0x4E);
    lo = _mm512_min_epi64(v, p); hi = _mm512_max_epi64(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_cc, 0xD8);

    p = _mm512_permutex_epi64(v, 0xB1);
    lo = _mm512_min_epi64(v, p); hi = _mm512_max_epi64(v, p);
    return _mm512_ternarylogic_epi64(lo, hi, m_aa, 0xD8);
}

static inline __m512i mc512_i64_sort8(__m512i v) {
    const __m512i m_f0 = _mm512_set_epi64(-1LL, -1LL, -1LL, -1LL, 0LL, 0LL, 0LL, 0LL);
    const __m512i m_cc = _mm512_set_epi64(-1LL, -1LL, 0LL, 0LL, -1LL, -1LL, 0LL, 0LL);
    const __m512i m_aa = _mm512_set_epi64(-1LL, 0LL, -1LL, 0LL, -1LL, 0LL, -1LL, 0LL);
    __m512i p, lo, hi;
    p = _mm512_permutex_epi64(v, 0xB1);
    lo = _mm512_min_epi64(v, p); hi = _mm512_max_epi64(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_aa, 0xD8);

    p = _mm512_permutex_epi64(v, 0x1B);
    lo = _mm512_min_epi64(v, p); hi = _mm512_max_epi64(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_cc, 0xD8);

    p = _mm512_permutex_epi64(v, 0xB1);
    lo = _mm512_min_epi64(v, p); hi = _mm512_max_epi64(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_aa, 0xD8);

    p = mc512_i64_rev8(v);
    lo = _mm512_min_epi64(v, p); hi = _mm512_max_epi64(v, p);
    v = _mm512_ternarylogic_epi64(lo, hi, m_f0, 0xD8);
    return mc512_i64_V8(v);
}

static inline void mc512_i64_cmm(__m512i *a, __m512i *b) {
    __m512i lo = _mm512_min_epi64(*a, *b);
    __m512i hi = _mm512_max_epi64(*a, *b);
    *a = lo;
    *b = hi;
}

static inline void mc512_i64_V32(__m512i *v0, __m512i *v1, __m512i *v2, __m512i *v3) {
    mc512_i64_cmm(v0, v2);
    mc512_i64_cmm(v1, v3);
    mc512_i64_cmm(v0, v1);
    mc512_i64_cmm(v2, v3);
    *v0 = mc512_i64_V8(*v0);
    *v1 = mc512_i64_V8(*v1);
    *v2 = mc512_i64_V8(*v2);
    *v3 = mc512_i64_V8(*v3);
}

static inline void mc512_i64_sort32_mem(int64_t *p) {
    __m512i v0 = mc512_i64_sort8(_mm512_loadu_si512(p + 0));
    __m512i v1 = mc512_i64_rev8(mc512_i64_sort8(_mm512_loadu_si512(p + 8)));
    __m512i v2 = mc512_i64_sort8(_mm512_loadu_si512(p + 16));
    __m512i v3 = mc512_i64_rev8(mc512_i64_sort8(_mm512_loadu_si512(p + 24)));

    mc512_i64_cmm(&v0, &v1);
    mc512_i64_cmm(&v2, &v3);
    v0 = mc512_i64_V8(v0);
    v1 = mc512_i64_V8(v1);
    v2 = mc512_i64_V8(v2);
    v3 = mc512_i64_V8(v3);

    __m512i r2 = mc512_i64_rev8(v3);
    __m512i r3 = mc512_i64_rev8(v2);
    v2 = r2;
    v3 = r3;
    mc512_i64_V32(&v0, &v1, &v2, &v3);

    _mm512_storeu_si512(p + 0, v0);
    _mm512_storeu_si512(p + 8, v1);
    _mm512_storeu_si512(p + 16, v2);
    _mm512_storeu_si512(p + 24, v3);
}

static inline void mc512_sort_i64_pow2(int64_t *x, int n) {
    int i, step, d, j;
    for (i = 0; i < n; i += 32) {
        mc512_i64_sort32_mem(x + i);
    }
    for (step = 32; step < n; step <<= 1) {
        for (i = 0; i < n; i += 2 * step) {
            for (j = 0; j < step; j += 8) {
                __m512i a = _mm512_loadu_si512(x + i + j);
                __m512i b = mc512_i64_rev8(_mm512_loadu_si512(x + i + 2 * step - j - 8));
                __m512i lo = _mm512_min_epi64(a, b);
                __m512i hi = _mm512_max_epi64(a, b);
                _mm512_storeu_si512(x + i + j, lo);
                _mm512_storeu_si512(x + i + 2 * step - j - 8, mc512_i64_rev8(hi));
            }
        }
        for (d = step >> 1; d >= 32; d >>= 1) {
            for (i = 0; i < n; i += 2 * d) {
                for (j = 0; j < d; j += 16) {
                    __m512i a0 = _mm512_loadu_si512(x + i + j);
                    __m512i b0 = _mm512_loadu_si512(x + i + j + d);
                    __m512i a1 = _mm512_loadu_si512(x + i + j + 8);
                    __m512i b1 = _mm512_loadu_si512(x + i + j + d + 8);
                    mc512_i64_cmm(&a0, &b0);
                    mc512_i64_cmm(&a1, &b1);
                    _mm512_storeu_si512(x + i + j, a0);
                    _mm512_storeu_si512(x + i + j + d, b0);
                    _mm512_storeu_si512(x + i + j + 8, a1);
                    _mm512_storeu_si512(x + i + j + d + 8, b1);
                }
            }
        }
        for (i = 0; i < n; i += 32) {
            __m512i v0 = _mm512_loadu_si512(x + i + 0);
            __m512i v1 = _mm512_loadu_si512(x + i + 8);
            __m512i v2 = _mm512_loadu_si512(x + i + 16);
            __m512i v3 = _mm512_loadu_si512(x + i + 24);
            mc512_i64_V32(&v0, &v1, &v2, &v3);
            _mm512_storeu_si512(x + i + 0, v0);
            _mm512_storeu_si512(x + i + 8, v1);
            _mm512_storeu_si512(x + i + 16, v2);
            _mm512_storeu_si512(x + i + 24, v3);
        }
    }
}

#endif /* MCELIECE_AVX512_SORT_H */
