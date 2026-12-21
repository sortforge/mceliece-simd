/*
 * Fused Constant-Time AVX-512 Nassimi-Sahni Controlbits Generator (Best-of-Both L0 + L1).
 *
 * Algorithmic innovations:
 *  1. Sort-free w <= 7 (n <= 128): L0's packed multi-subproblem 1-ZMM w=2..5 + 2-ZMM w=6
 *     + 4-ZMM w=7 vpermi2w/vpblendmw base cases (ZERO outer crypto_sort calls for w <= 7).
 *  2. L1's 32-wide uint16_t ZMM packing + conjugate-inverse p^{-1}(x) = p(x^1)^1 + O(n)
 *     pairwise-cswap L pass + standard SUPERCOP crypto_sort_int32 for outer w >= 8
 *     (automatically backed by ttsort AVX-512 VPM-Sort or SUPERCOP's fastest sorter).
 *  3. Zero GCC/Clang vector spills at -O3 and -Os; zero masked-mem/scatter ops; proper
 *     SUPERCOP crypto_declassify on the verification loop.
 *
 * Bit-for-bit identical output to SUPERCOP controlbitsfrompermutation().
 */
#ifndef MCELIECE_CONTROLBITS_AVX512_H
#define MCELIECE_CONTROLBITS_AVX512_H

#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include "crypto_sort_int32.h"
#include "crypto_declassify.h"
#include "avx512_sort.h"

#if defined(__GNUC__) || defined(__clang__)
#define MC512_CB_NOINLINE __attribute__((noinline, unused))
#else
#define MC512_CB_NOINLINE
#endif

static const uint16_t MC512_CB_ID32[32] __attribute__((aligned(64))) = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
};
static const uint16_t MC512_CB_DUP_EVEN[32] __attribute__((aligned(64))) = {
     0,  0,  2,  2,  4,  4,  6,  6,  8,  8, 10, 10, 12, 12, 14, 14,
    16, 16, 18, 18, 20, 20, 22, 22, 24, 24, 26, 26, 28, 28, 30, 30
};
static const uint16_t MC512_CB_EVEN32[32] __attribute__((aligned(64))) = {
     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
     1,  3,  5,  7,  9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31
};
static const uint16_t MC512_CB_EVEN64[32] __attribute__((aligned(64))) = {
     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
    32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62
};
static const uint16_t MC512_CB_ODD64[32] __attribute__((aligned(64))) = {
     1,  3,  5,  7,  9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
    33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, 59, 61, 63
};

static inline void mc512_cb_scatter_bits(unsigned char *out, long long pos, long long step, uint64_t bits, int count) {
    int j;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (j = 0; j < count; j++) {
        out[pos >> 3] ^= (unsigned char)(((bits >> j) & 1ULL) << (pos & 7));
        pos += step;
    }
}

static inline __m512i mc512_cb_swap_adj(__m512i v) {
    const __m512i shuf1 = _mm512_set4_epi32(
        0x0D0C0F0E, 0x09080B0A, 0x05040706, 0x01000302);
    return _mm512_shuffle_epi8(v, shuf1);
}

static inline __m512i mc512_cb_dup_even(__m512i v) {
    const __m512i shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13));
    return _mm512_shuffle_epi8(v, shuf);
}

static inline __m512i mc512_cb_mux(__m512i a, __m512i b, __m512i m) {
    return _mm512_ternarylogic_epi64(a, b, m, 0xD8);
}

/* Interleave helpers */
static inline uint16_t mc512_interleave8(uint16_t a, uint16_t b) {
    a = (a | (a << 4)) & 0x0F0Fu;
    a = (a | (a << 2)) & 0x3333u;
    a = (a | (a << 1)) & 0x5555u;
    b = (b | (b << 4)) & 0x0F0Fu;
    b = (b | (b << 2)) & 0x3333u;
    b = (b | (b << 1)) & 0x5555u;
    return (uint16_t)(a | (b << 1));
}

static inline uint32_t mc512_interleave16(uint32_t a, uint32_t b) {
    a = (a | (a << 8)) & 0x00FF00FFu;
    a = (a | (a << 4)) & 0x0F0F0F0Fu;
    a = (a | (a << 2)) & 0x33333333u;
    a = (a | (a << 1)) & 0x55555555u;
    b = (b | (b << 8)) & 0x00FF00FFu;
    b = (b | (b << 4)) & 0x0F0F0F0Fu;
    b = (b | (b << 2)) & 0x33333333u;
    b = (b | (b << 1)) & 0x55555555u;
    return a | (b << 1);
}

static inline uint64_t mc512_interleave32(uint32_t a_in, uint32_t b_in) {
    uint64_t a = (uint64_t)a_in;
    uint64_t b = (uint64_t)b_in;
    a = (a | (a << 16)) & 0x0000FFFF0000FFFFULL;
    a = (a | (a <<  8)) & 0x00FF00FF00FF00FFULL;
    a = (a | (a <<  4)) & 0x0F0F0F0F0F0F0F0FULL;
    a = (a | (a <<  2)) & 0x3333333333333333ULL;
    a = (a | (a <<  1)) & 0x5555555555555555ULL;
    b = (b | (b << 16)) & 0x0000FFFF0000FFFFULL;
    b = (b | (b <<  8)) & 0x00FF00FF00FF00FFULL;
    b = (b | (b <<  4)) & 0x0F0F0F0F0F0F0F0FULL;
    b = (b | (b <<  2)) & 0x3333333333333333ULL;
    b = (b | (b <<  1)) & 0x5555555555555555ULL;
    return a | (b << 1);
}

/* ---- Sort-free in-register w <= 5 (packed in 1 ZMM = 32 uint16_t lanes) ---- */

static MC512_CB_NOINLINE void mc512_cb_w2_x8(__m512i pi_raw, uint16_t *f_out, uint16_t *m_out, uint16_t *l_out) {
    const __m512i base4 = MC512_SETR_EPI16(
         0, 0, 0, 0,  4, 4, 4, 4,  8, 8, 8, 8, 12,12,12,12,
        16,16,16,16, 20,20,20,20, 24,24,24,24, 28,28,28,28);
    const __m512i id4 = MC512_SETR_EPI16(
        0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3,
        0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3);
    const __m512i shuf_adj = _mm512_set4_epi32(
        0x0D0C0F0E, 0x09080B0A, 0x05040706, 0x01000302);
    const __m512i shuf_pair2 = _mm512_set4_epi32(
        0x09080B0A, 0x0D0C0F0E, 0x01000302, 0x05040706);
    const __m512i ones = _mm512_set1_epi16(1);
    const __m512i mask3 = _mm512_set1_epi16(3);
    const __m512i even_idx = _mm512_load_si512((const void *)MC512_CB_EVEN32);

    const __m512i m_aa = _mm512_set1_epi32((int)0xFFFF0000u);
    const __m512i m_cc = _mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    __m512i kv = _mm512_or_si512(_mm512_slli_epi16(pi_raw, 2), id4);
    kv = mc512_u16_cmm_shufb(kv, shuf_adj, m_aa);
    kv = mc512_u16_cmm_shufb(kv, shuf_pair2, m_cc);
    kv = mc512_u16_cmm_shufb(kv, shuf_adj, m_aa);
    __m512i pi_inv = _mm512_and_si512(kv, mask3);

    __m512i pi_inv_sw = _mm512_shuffle_epi8(pi_inv, shuf_adj);
    __m512i pbar = _mm512_permutexvar_epi16(_mm512_add_epi16(base4, _mm512_xor_si512(pi_inv_sw, ones)), pi_raw);
    __m512i c = _mm512_min_epu16(pbar, id4);

    __m512i F = _mm512_xor_si512(id4, _mm512_and_si512(mc512_cb_dup_even(c), ones));
    *f_out = (uint16_t)_mm512_test_epi16_mask(_mm512_permutexvar_epi16(even_idx, c), ones);

    __m512i Fpi = _mm512_permutexvar_epi16(_mm512_add_epi16(base4, pi_raw), F);
    *l_out = (uint16_t)_mm512_test_epi16_mask(_mm512_permutexvar_epi16(even_idx, Fpi), ones);

    __mmask32 l_mask = _mm512_test_epi16_mask(mc512_cb_dup_even(Fpi), ones);
    __m512i M = _mm512_mask_blend_epi16(l_mask, Fpi, _mm512_shuffle_epi8(Fpi, shuf_adj));

    const __m512i m_idx = MC512_SETR_EPI16(
        0,1, 4,5, 8,9, 12,13, 16,17, 20,21, 24,25, 28,29,
        0,1, 4,5, 8,9, 12,13, 16,17, 20,21, 24,25, 28,29);
    __m512i M_sel = _mm512_permutexvar_epi16(m_idx, _mm512_srli_epi16(M, 1));
    *m_out = (uint16_t)_mm512_test_epi16_mask(M_sel, ones);
}

static MC512_CB_NOINLINE void mc512_cb_w3_x4(__m512i pi_raw, uint16_t cb[5]) {
    const __m512i base8 = MC512_SETR_EPI16(
         0, 0, 0, 0,  0, 0, 0, 0,  8, 8, 8, 8,  8, 8, 8, 8,
        16,16,16,16, 16,16,16,16, 24,24,24,24, 24,24,24,24);
    const __m512i id8 = MC512_SETR_EPI16(
        0,1,2,3,4,5,6,7, 0,1,2,3,4,5,6,7,
        0,1,2,3,4,5,6,7, 0,1,2,3,4,5,6,7);
    const __m512i shuf1 = _mm512_set4_epi32(
        0x0D0C0F0E, 0x09080B0A, 0x05040706, 0x01000302);
    const __m512i shuf2_rev = _mm512_set4_epi32(
        0x09080B0A, 0x0D0C0F0E, 0x01000302, 0x05040706);
    const __m512i shuf4_rev = _mm512_set4_epi32(
        0x01000302, 0x05040706, 0x09080B0A, 0x0D0C0F0E);
    const __m512i shuf2 = _mm512_set4_epi32(
        0x0B0A0908, 0x0F0E0D0C, 0x03020100, 0x07060504);
    const __m512i even_idx = _mm512_load_si512((const void *)MC512_CB_EVEN32);
    const __m512i ones = _mm512_set1_epi16(1);
    const __m512i mask7 = _mm512_set1_epi16(7);

    const __m512i m_aa = _mm512_set1_epi32((int)0xFFFF0000u);
    const __m512i m_cc = _mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    const __m512i m_f0 = _mm512_set_epi64(-1LL, 0LL, -1LL, 0LL, -1LL, 0LL, -1LL, 0LL);
    __m512i kv = _mm512_or_si512(_mm512_slli_epi16(pi_raw, 3), id8);
    kv = mc512_u16_cmm_shufb(kv, shuf1, m_aa);
    kv = mc512_u16_cmm_shufb(kv, shuf2_rev, m_cc);
    kv = mc512_u16_cmm_shufb(kv, shuf1, m_aa);
    kv = mc512_u16_cmm_shufb(kv, shuf4_rev, m_f0);
    kv = mc512_u16_cmm_shufb(kv, shuf2, m_cc);
    kv = mc512_u16_cmm_shufb(kv, shuf1, m_aa);
    __m512i pi_inv = _mm512_and_si512(kv, mask7);

    __m512i pi_inv_sw = _mm512_shuffle_epi8(pi_inv, shuf1);
    __m512i pbar = _mm512_permutexvar_epi16(_mm512_add_epi16(base8, _mm512_xor_si512(pi_inv_sw, ones)), pi_raw);

    __m512i c = _mm512_min_epu16(pbar, id8);
    __m512i p = _mm512_permutexvar_epi16(_mm512_add_epi16(base8, pbar), pbar);
    __m512i cp = _mm512_permutexvar_epi16(_mm512_add_epi16(base8, p), c);
    c = _mm512_min_epu16(c, cp);

    __m512i F = _mm512_xor_si512(id8, _mm512_and_si512(mc512_cb_dup_even(c), ones));
    cb[0] = (uint16_t)_mm512_test_epi16_mask(_mm512_permutexvar_epi16(even_idx, c), ones);

    __m512i Fpi = _mm512_permutexvar_epi16(_mm512_add_epi16(base8, pi_raw), F);
    cb[4] = (uint16_t)_mm512_test_epi16_mask(_mm512_permutexvar_epi16(even_idx, Fpi), ones);

    __mmask32 l_mask = _mm512_test_epi16_mask(mc512_cb_dup_even(Fpi), ones);
    __m512i M = _mm512_mask_blend_epi16(l_mask, Fpi, _mm512_shuffle_epi8(Fpi, shuf1));

    const __m512i deinter8 = MC512_SETR_EPI16(
         0, 2, 4, 6,  1, 3, 5, 7,
         8,10,12,14,  9,11,13,15,
        16,18,20,22, 17,19,21,23,
        24,26,28,30, 25,27,29,31);
    __m512i q_w2 = _mm512_permutexvar_epi16(deinter8, _mm512_srli_epi16(M, 1));

    uint16_t f2, m2, l2;
    mc512_cb_w2_x8(q_w2, &f2, &m2, &l2);
    const uint16_t m_a = 0x9999u, m_b = 0x2222u, m_c = 0x4444u;
    cb[1] = (uint16_t)((f2 & m_a) | ((f2 & m_b) << 1) | ((f2 & m_c) >> 1));
    cb[2] = (uint16_t)((m2 & m_a) | ((m2 & m_b) << 1) | ((m2 & m_c) >> 1));
    cb[3] = (uint16_t)((l2 & m_a) | ((l2 & m_b) << 1) | ((l2 & m_c) >> 1));
}

static MC512_CB_NOINLINE void mc512_cb_w4_x2(__m512i pi_raw, uint16_t cb[7]) {
    const __m512i base16 = MC512_SETR_EPI16(
         0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0,
        16,16,16,16, 16,16,16,16, 16,16,16,16, 16,16,16,16);
    const __m512i id16 = MC512_SETR_EPI16(
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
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
        15,14,13,12,11,10, 9, 8,  7, 6, 5, 4, 3, 2, 1, 0,
        31,30,29,28,27,26,25,24, 23,22,21,20,19,18,17,16);
    const __m512i even_idx = _mm512_load_si512((const void *)MC512_CB_EVEN32);
    const __m512i ones = _mm512_set1_epi16(1);
    const __m512i mask15 = _mm512_set1_epi16(15);

    const __m512i m_aa = _mm512_set1_epi32((int)0xFFFF0000u);
    const __m512i m_cc = _mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    const __m512i m_f0 = _mm512_set_epi64(-1LL, 0LL, -1LL, 0LL, -1LL, 0LL, -1LL, 0LL);
    const __m512i m_8  = _mm512_set_epi64(-1LL, -1LL, 0LL, 0LL, -1LL, -1LL, 0LL, 0LL);
    __m512i kv = _mm512_or_si512(_mm512_slli_epi16(pi_raw, 4), id16);
    kv = mc512_u16_cmm_shufb(kv, shuf1, m_aa);
    kv = mc512_u16_cmm_shufb(kv, shuf2_rev, m_cc);
    kv = mc512_u16_cmm_shufb(kv, shuf1, m_aa);
    kv = mc512_u16_cmm_shufb(kv, shuf4_rev, m_f0);
    kv = mc512_u16_cmm_shufb(kv, shuf2, m_cc);
    kv = mc512_u16_cmm_shufb(kv, shuf1, m_aa);
    kv = mc512_u16_cmm_perm(kv, idx_rev8, m_8);
    kv = mc512_u16_cmm_shufb(kv, shuf4, m_f0);
    kv = mc512_u16_cmm_shufb(kv, shuf2, m_cc);
    kv = mc512_u16_cmm_shufb(kv, shuf1, m_aa);
    __m512i pi_inv = _mm512_and_si512(kv, mask15);

    __m512i pi_inv_sw = _mm512_shuffle_epi8(pi_inv, shuf1);
    __m512i pbar = _mm512_permutexvar_epi16(_mm512_add_epi16(base16, _mm512_xor_si512(pi_inv_sw, ones)), pi_raw);

    __m512i c = _mm512_min_epu16(pbar, id16);
    __m512i p = _mm512_permutexvar_epi16(_mm512_add_epi16(base16, pbar), pbar);
    __m512i cp = _mm512_permutexvar_epi16(_mm512_add_epi16(base16, p), c);
    c = _mm512_min_epu16(c, cp);
    p = _mm512_permutexvar_epi16(_mm512_add_epi16(base16, p), p);
    cp = _mm512_permutexvar_epi16(_mm512_add_epi16(base16, p), c);
    c = _mm512_min_epu16(c, cp);

    __m512i F = _mm512_xor_si512(id16, _mm512_and_si512(mc512_cb_dup_even(c), ones));
    cb[0] = (uint16_t)_mm512_test_epi16_mask(_mm512_permutexvar_epi16(even_idx, c), ones);

    __m512i Fpi = _mm512_permutexvar_epi16(_mm512_add_epi16(base16, pi_raw), F);
    cb[6] = (uint16_t)_mm512_test_epi16_mask(_mm512_permutexvar_epi16(even_idx, Fpi), ones);

    __mmask32 l_mask = _mm512_test_epi16_mask(mc512_cb_dup_even(Fpi), ones);
    __m512i M = _mm512_mask_blend_epi16(l_mask, Fpi, _mm512_shuffle_epi8(Fpi, shuf1));

    const __m512i deinter16 = MC512_SETR_EPI16(
         0, 2, 4, 6,  8,10,12,14,  1, 3, 5, 7,  9,11,13,15,
        16,18,20,22, 24,26,28,30, 17,19,21,23, 25,27,29,31);
    __m512i q_w3 = _mm512_permutexvar_epi16(deinter16, _mm512_srli_epi16(M, 1));

    uint16_t sub[5];
    mc512_cb_w3_x4(q_w3, sub);
    int ell;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (ell = 0; ell < 5; ell++) {
        uint16_t v = sub[ell];
        uint16_t lo_b = v & 0xFFu;
        uint16_t hi_b = v >> 8;
        uint16_t a0 = (lo_b & 0x0Fu), b0 = (lo_b >> 4);
        uint16_t a1 = (hi_b & 0x0Fu), b1 = (hi_b >> 4);
        a0 = (a0 | (a0 << 2)) & 0x33u; a0 = (a0 | (a0 << 1)) & 0x55u;
        b0 = (b0 | (b0 << 2)) & 0x33u; b0 = (b0 | (b0 << 1)) & 0x55u;
        a1 = (a1 | (a1 << 2)) & 0x33u; a1 = (a1 | (a1 << 1)) & 0x55u;
        b1 = (b1 | (b1 << 2)) & 0x33u; b1 = (b1 | (b1 << 1)) & 0x55u;
        cb[1 + ell] = (uint16_t)((a0 | (b0 << 1)) | ((a1 | (b1 << 1)) << 8));
    }
}

static MC512_CB_NOINLINE void mc512_cb_w5(__m512i pi_raw, uint16_t cb[9]) {
    const __m512i id32 = _mm512_load_si512((const void *)MC512_CB_ID32);
    const __m512i even_idx = _mm512_load_si512((const void *)MC512_CB_EVEN32);
    const __m512i ones = _mm512_set1_epi16(1);
    const __m512i mask31 = _mm512_set1_epi16(31);

    __m512i kv = mc512_sort_u16_32(_mm512_or_si512(_mm512_slli_epi16(pi_raw, 5), id32));
    __m512i pi_inv = _mm512_and_si512(kv, mask31);

    __m512i pbar = _mm512_permutexvar_epi16(_mm512_xor_si512(mc512_cb_swap_adj(pi_inv), ones), pi_raw);

    __m512i c = _mm512_min_epu16(pbar, id32);
    __m512i p = _mm512_permutexvar_epi16(pbar, pbar);
    __m512i cp = _mm512_permutexvar_epi16(p, c);
    c = _mm512_min_epu16(c, cp);
    p = _mm512_permutexvar_epi16(p, p);
    cp = _mm512_permutexvar_epi16(p, c);
    c = _mm512_min_epu16(c, cp);
    p = _mm512_permutexvar_epi16(p, p);
    cp = _mm512_permutexvar_epi16(p, c);
    c = _mm512_min_epu16(c, cp);

    __m512i F = _mm512_xor_si512(id32, _mm512_and_si512(mc512_cb_dup_even(c), ones));
    cb[0] = (uint16_t)_mm512_test_epi16_mask(_mm512_permutexvar_epi16(even_idx, c), ones);

    __m512i Fpi = _mm512_permutexvar_epi16(pi_raw, F);
    cb[8] = (uint16_t)_mm512_test_epi16_mask(_mm512_permutexvar_epi16(even_idx, Fpi), ones);

    __mmask32 l_mask = _mm512_test_epi16_mask(mc512_cb_dup_even(Fpi), ones);
    __m512i M = _mm512_mask_blend_epi16(l_mask, Fpi, mc512_cb_swap_adj(Fpi));

    __m512i q_w4 = _mm512_permutexvar_epi16(even_idx, _mm512_srli_epi16(M, 1));
    uint16_t sub[7];
    mc512_cb_w4_x2(q_w4, sub);
    int ell;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (ell = 0; ell < 7; ell++) {
        cb[1 + ell] = mc512_interleave8(sub[ell] & 0xFFu, sub[ell] >> 8);
    }
}

/* Split w=6 sort & permutation step from children so live ZMMs stay <= 18 -> 0 spills */
static MC512_CB_NOINLINE void mc512_cb_w6_split(const int16_t pi[64], uint32_t *f_out, uint32_t *l_out,
                                                int16_t q_top[32], int16_t q_bot[32]) {
    const __m512i id0 = _mm512_load_si512((const void *)MC512_CB_ID32);
    const __m512i id1 = _mm512_add_epi16(id0, _mm512_set1_epi16(32));
    const __m512i ones = _mm512_set1_epi16(1);
    const __m512i mask63 = _mm512_set1_epi16(63);

    __m512i kv0 = _mm512_or_si512(_mm512_slli_epi16(_mm512_loadu_si512((const void *)(pi + 0)), 6), id0);
    __m512i kv1 = _mm512_or_si512(_mm512_slli_epi16(_mm512_loadu_si512((const void *)(pi + 32)), 6), id1);
    mc512_sort_u16_64(&kv0, &kv1);
    __m512i inv0 = _mm512_and_si512(kv0, mask63);
    __m512i inv1 = _mm512_and_si512(kv1, mask63);

    __m512i pi0 = _mm512_loadu_si512((const void *)(pi + 0));
    __m512i pi1 = _mm512_loadu_si512((const void *)(pi + 32));

    __m512i idx0 = _mm512_xor_si512(mc512_cb_swap_adj(inv0), ones);
    __m512i idx1 = _mm512_xor_si512(mc512_cb_swap_adj(inv1), ones);
    __m512i pbar0 = _mm512_permutex2var_epi16(pi0, idx0, pi1);
    __m512i pbar1 = _mm512_permutex2var_epi16(pi0, idx1, pi1);

    __m512i c0 = _mm512_min_epu16(pbar0, id0);
    __m512i c1 = _mm512_min_epu16(pbar1, id1);
    __m512i p0 = _mm512_permutex2var_epi16(pbar0, pbar0, pbar1);
    __m512i p1 = _mm512_permutex2var_epi16(pbar0, pbar1, pbar1);
    int it;
    for (it = 1; it < 5; it++) {
        __m512i cp0 = _mm512_permutex2var_epi16(c0, p0, c1);
        __m512i cp1 = _mm512_permutex2var_epi16(c0, p1, c1);
        c0 = _mm512_min_epu16(c0, cp0);
        c1 = _mm512_min_epu16(c1, cp1);
        if (it < 4) {
            __m512i np0 = _mm512_permutex2var_epi16(p0, p0, p1);
            __m512i np1 = _mm512_permutex2var_epi16(p0, p1, p1);
            p0 = np0;
            p1 = np1;
        }
    }

    const __m512i even_idx64 = _mm512_load_si512((const void *)MC512_CB_EVEN64);
    const __m512i odd_idx64 = _mm512_load_si512((const void *)MC512_CB_ODD64);
    __m512i F0 = _mm512_xor_si512(id0, _mm512_and_si512(mc512_cb_dup_even(c0), ones));
    __m512i F1 = _mm512_xor_si512(id1, _mm512_and_si512(mc512_cb_dup_even(c1), ones));
    *f_out = (uint32_t)_mm512_test_epi16_mask(_mm512_permutex2var_epi16(c0, even_idx64, c1), ones);

    __m512i Fpi0 = _mm512_permutex2var_epi16(F0, pi0, F1);
    __m512i Fpi1 = _mm512_permutex2var_epi16(F0, pi1, F1);
    *l_out = (uint32_t)_mm512_test_epi16_mask(_mm512_permutex2var_epi16(Fpi0, even_idx64, Fpi1), ones);

    __mmask32 lm0 = _mm512_test_epi16_mask(mc512_cb_dup_even(Fpi0), ones);
    __mmask32 lm1 = _mm512_test_epi16_mask(mc512_cb_dup_even(Fpi1), ones);
    __m512i M0s = _mm512_srli_epi16(_mm512_mask_blend_epi16(lm0, Fpi0, mc512_cb_swap_adj(Fpi0)), 1);
    __m512i M1s = _mm512_srli_epi16(_mm512_mask_blend_epi16(lm1, Fpi1, mc512_cb_swap_adj(Fpi1)), 1);

    _mm512_storeu_si512((void *)q_top, _mm512_permutex2var_epi16(M0s, even_idx64, M1s));
    _mm512_storeu_si512((void *)q_bot, _mm512_permutex2var_epi16(M0s, odd_idx64, M1s));
}

static MC512_CB_NOINLINE void mc512_cb_w6_mem(const int16_t pi[64], uint32_t cb[11]) {
    int16_t q_top[32] __attribute__((aligned(64)));
    int16_t q_bot[32] __attribute__((aligned(64)));
    uint16_t cb_top[9], cb_bot[9];
    int ell;
    mc512_cb_w6_split(pi, &cb[0], &cb[10], q_top, q_bot);
    mc512_cb_w5(_mm512_load_si512((const void *)q_top), cb_top);
    mc512_cb_w5(_mm512_load_si512((const void *)q_bot), cb_bot);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (ell = 0; ell < 9; ell++) {
        cb[1 + ell] = mc512_interleave16(cb_top[ell], cb_bot[ell]);
    }
}

static MC512_CB_NOINLINE void mc512_cb_w6(unsigned char *out, long long pos, long long step, const int16_t *pi) {
    uint32_t cb[11];
    mc512_cb_w6_mem(pi, cb);
    long long layer_stride = 32 * step;
    int ell;
    for (ell = 0; ell < 11; ell++) {
        mc512_cb_scatter_bits(out, pos + (long long)ell * layer_stride, step, cb[ell], 32);
    }
}

/* 128-element u16 lookup across 4 ZMMs using 2 vpermi2w + vpblendmw (hi_mask = bit 6 of idx) */
static inline __m512i mc512_perm128_u16_m(
    __m512i t0, __m512i t1, __m512i t2, __m512i t3,
    __m512i idx, __mmask32 hi_mask)
{
    __m512i lo = _mm512_permutex2var_epi16(t0, idx, t1);
    __m512i hi = _mm512_permutex2var_epi16(t2, idx, t3);
    return _mm512_mask_blend_epi16(hi_mask, lo, hi);
}

/* Split w=7 phases (invert -> pbar/doubling -> F/L/split) into clean register windows -> 0 spills! */
static MC512_CB_NOINLINE void mc512_cb_w7_invert(int16_t inv[128], const int16_t pi[128]) {
    const __m512i id0 = _mm512_load_si512((const void *)MC512_CB_ID32);
    const __m512i c32 = _mm512_set1_epi16(32);
    const __m512i id1 = _mm512_add_epi16(id0, c32);
    const __m512i id2 = _mm512_add_epi16(id1, c32);
    const __m512i id3 = _mm512_add_epi16(id2, c32);
    const __m512i mask127 = _mm512_set1_epi16(127);

    __m512i kv[4];
    kv[0] = _mm512_or_si512(_mm512_slli_epi16(_mm512_loadu_si512((const void *)(pi +  0)), 7), id0);
    kv[1] = _mm512_or_si512(_mm512_slli_epi16(_mm512_loadu_si512((const void *)(pi + 32)), 7), id1);
    kv[2] = _mm512_or_si512(_mm512_slli_epi16(_mm512_loadu_si512((const void *)(pi + 64)), 7), id2);
    kv[3] = _mm512_or_si512(_mm512_slli_epi16(_mm512_loadu_si512((const void *)(pi + 96)), 7), id3);
    mc512_sort_u16_128(kv);
    _mm512_store_si512((void *)(inv +  0), _mm512_and_si512(kv[0], mask127));
    _mm512_store_si512((void *)(inv + 32), _mm512_and_si512(kv[1], mask127));
    _mm512_store_si512((void *)(inv + 64), _mm512_and_si512(kv[2], mask127));
    _mm512_store_si512((void *)(inv + 96), _mm512_and_si512(kv[3], mask127));
}

static MC512_CB_NOINLINE void mc512_cb_w7_cyclemin(int16_t c_out[128], const int16_t pi[128], const int16_t inv[128]) {
    const __m512i ones = _mm512_set1_epi16(1);
    const __m512i bit64 = _mm512_set1_epi16(64);
    const __m512i id0 = _mm512_load_si512((const void *)MC512_CB_ID32);
    const __m512i c32 = _mm512_set1_epi16(32);

    __m512i pi0 = _mm512_loadu_si512((const void *)(pi +  0));
    __m512i pi1 = _mm512_loadu_si512((const void *)(pi + 32));
    __m512i pi2 = _mm512_loadu_si512((const void *)(pi + 64));
    __m512i pi3 = _mm512_loadu_si512((const void *)(pi + 96));

    __m512i idx0 = _mm512_xor_si512(mc512_cb_swap_adj(_mm512_load_si512((const void *)(inv +  0))), ones);
    __m512i idx1 = _mm512_xor_si512(mc512_cb_swap_adj(_mm512_load_si512((const void *)(inv + 32))), ones);
    __m512i idx2 = _mm512_xor_si512(mc512_cb_swap_adj(_mm512_load_si512((const void *)(inv + 64))), ones);
    __m512i idx3 = _mm512_xor_si512(mc512_cb_swap_adj(_mm512_load_si512((const void *)(inv + 96))), ones);

    __m512i pbar0 = mc512_perm128_u16_m(pi0, pi1, pi2, pi3, idx0, _mm512_test_epi16_mask(idx0, bit64));
    __m512i pbar1 = mc512_perm128_u16_m(pi0, pi1, pi2, pi3, idx1, _mm512_test_epi16_mask(idx1, bit64));
    __m512i pbar2 = mc512_perm128_u16_m(pi0, pi1, pi2, pi3, idx2, _mm512_test_epi16_mask(idx2, bit64));
    __m512i pbar3 = mc512_perm128_u16_m(pi0, pi1, pi2, pi3, idx3, _mm512_test_epi16_mask(idx3, bit64));

    __m512i id1 = _mm512_add_epi16(id0, c32);
    __m512i id2 = _mm512_add_epi16(id1, c32);
    __m512i id3 = _mm512_add_epi16(id2, c32);
    __m512i c0 = _mm512_min_epu16(pbar0, id0);
    __m512i c1 = _mm512_min_epu16(pbar1, id1);
    __m512i c2 = _mm512_min_epu16(pbar2, id2);
    __m512i c3 = _mm512_min_epu16(pbar3, id3);

    __m512i p0 = mc512_perm128_u16_m(pbar0, pbar1, pbar2, pbar3, pbar0, _mm512_test_epi16_mask(pbar0, bit64));
    __m512i p1 = mc512_perm128_u16_m(pbar0, pbar1, pbar2, pbar3, pbar1, _mm512_test_epi16_mask(pbar1, bit64));
    __m512i p2 = mc512_perm128_u16_m(pbar0, pbar1, pbar2, pbar3, pbar2, _mm512_test_epi16_mask(pbar2, bit64));
    __m512i p3 = mc512_perm128_u16_m(pbar0, pbar1, pbar2, pbar3, pbar3, _mm512_test_epi16_mask(pbar3, bit64));

    int it;
    for (it = 1; it < 6; it++) {
        __mmask32 hm0 = _mm512_test_epi16_mask(p0, bit64);
        __mmask32 hm1 = _mm512_test_epi16_mask(p1, bit64);
        __mmask32 hm2 = _mm512_test_epi16_mask(p2, bit64);
        __mmask32 hm3 = _mm512_test_epi16_mask(p3, bit64);

        __m512i cp0 = mc512_perm128_u16_m(c0, c1, c2, c3, p0, hm0);
        __m512i cp1 = mc512_perm128_u16_m(c0, c1, c2, c3, p1, hm1);
        __m512i cp2 = mc512_perm128_u16_m(c0, c1, c2, c3, p2, hm2);
        __m512i cp3 = mc512_perm128_u16_m(c0, c1, c2, c3, p3, hm3);
        c0 = _mm512_min_epu16(c0, cp0);
        c1 = _mm512_min_epu16(c1, cp1);
        c2 = _mm512_min_epu16(c2, cp2);
        c3 = _mm512_min_epu16(c3, cp3);

        if (it < 5) {
            __m512i np0 = mc512_perm128_u16_m(p0, p1, p2, p3, p0, hm0);
            __m512i np1 = mc512_perm128_u16_m(p0, p1, p2, p3, p1, hm1);
            __m512i np2 = mc512_perm128_u16_m(p0, p1, p2, p3, p2, hm2);
            __m512i np3 = mc512_perm128_u16_m(p0, p1, p2, p3, p3, hm3);
            p0 = np0; p1 = np1; p2 = np2; p3 = np3;
        }
    }

    _mm512_store_si512((void *)(c_out +  0), c0);
    _mm512_store_si512((void *)(c_out + 32), c1);
    _mm512_store_si512((void *)(c_out + 64), c2);
    _mm512_store_si512((void *)(c_out + 96), c3);
}

static MC512_CB_NOINLINE void mc512_cb_w7_finish(
    const int16_t pi[128], const int16_t c_in[128],
    uint64_t *f_bits_out, uint64_t *l_bits_out,
    int16_t q_top[64], int16_t q_bot[64])
{
    const __m512i ones = _mm512_set1_epi16(1);
    const __m512i bit64 = _mm512_set1_epi16(64);
    const __m512i id0 = _mm512_load_si512((const void *)MC512_CB_ID32);
    const __m512i c32 = _mm512_set1_epi16(32);
    const __m512i id1 = _mm512_add_epi16(id0, c32);
    const __m512i id2 = _mm512_add_epi16(id1, c32);
    const __m512i id3 = _mm512_add_epi16(id2, c32);
    const __m512i even_idx64 = _mm512_load_si512((const void *)MC512_CB_EVEN64);
    const __m512i odd_idx64  = _mm512_load_si512((const void *)MC512_CB_ODD64);

    __m512i c0 = _mm512_load_si512((const void *)(c_in +  0));
    __m512i c1 = _mm512_load_si512((const void *)(c_in + 32));
    __m512i c2 = _mm512_load_si512((const void *)(c_in + 64));
    __m512i c3 = _mm512_load_si512((const void *)(c_in + 96));

    uint32_t f_lo = (uint32_t)_mm512_test_epi16_mask(_mm512_permutex2var_epi16(c0, even_idx64, c1), ones);
    uint32_t f_hi = (uint32_t)_mm512_test_epi16_mask(_mm512_permutex2var_epi16(c2, even_idx64, c3), ones);
    *f_bits_out = (uint64_t)f_lo | ((uint64_t)f_hi << 32);

    __m512i F0 = _mm512_xor_si512(id0, _mm512_and_si512(mc512_cb_dup_even(c0), ones));
    __m512i F1 = _mm512_xor_si512(id1, _mm512_and_si512(mc512_cb_dup_even(c1), ones));
    __m512i F2 = _mm512_xor_si512(id2, _mm512_and_si512(mc512_cb_dup_even(c2), ones));
    __m512i F3 = _mm512_xor_si512(id3, _mm512_and_si512(mc512_cb_dup_even(c3), ones));

    __m512i pi0 = _mm512_loadu_si512((const void *)(pi +  0));
    __m512i pi1 = _mm512_loadu_si512((const void *)(pi + 32));
    __m512i pi2 = _mm512_loadu_si512((const void *)(pi + 64));
    __m512i pi3 = _mm512_loadu_si512((const void *)(pi + 96));

    __m512i Fpi0 = mc512_perm128_u16_m(F0, F1, F2, F3, pi0, _mm512_test_epi16_mask(pi0, bit64));
    __m512i Fpi1 = mc512_perm128_u16_m(F0, F1, F2, F3, pi1, _mm512_test_epi16_mask(pi1, bit64));
    __m512i Fpi2 = mc512_perm128_u16_m(F0, F1, F2, F3, pi2, _mm512_test_epi16_mask(pi2, bit64));
    __m512i Fpi3 = mc512_perm128_u16_m(F0, F1, F2, F3, pi3, _mm512_test_epi16_mask(pi3, bit64));

    uint32_t l_lo = (uint32_t)_mm512_test_epi16_mask(_mm512_permutex2var_epi16(Fpi0, even_idx64, Fpi1), ones);
    uint32_t l_hi = (uint32_t)_mm512_test_epi16_mask(_mm512_permutex2var_epi16(Fpi2, even_idx64, Fpi3), ones);
    *l_bits_out = (uint64_t)l_lo | ((uint64_t)l_hi << 32);

    __mmask32 lm0 = _mm512_test_epi16_mask(mc512_cb_dup_even(Fpi0), ones);
    __mmask32 lm1 = _mm512_test_epi16_mask(mc512_cb_dup_even(Fpi1), ones);
    __mmask32 lm2 = _mm512_test_epi16_mask(mc512_cb_dup_even(Fpi2), ones);
    __mmask32 lm3 = _mm512_test_epi16_mask(mc512_cb_dup_even(Fpi3), ones);
    __m512i M0s = _mm512_srli_epi16(_mm512_mask_blend_epi16(lm0, Fpi0, mc512_cb_swap_adj(Fpi0)), 1);
    __m512i M1s = _mm512_srli_epi16(_mm512_mask_blend_epi16(lm1, Fpi1, mc512_cb_swap_adj(Fpi1)), 1);
    __m512i M2s = _mm512_srli_epi16(_mm512_mask_blend_epi16(lm2, Fpi2, mc512_cb_swap_adj(Fpi2)), 1);
    __m512i M3s = _mm512_srli_epi16(_mm512_mask_blend_epi16(lm3, Fpi3, mc512_cb_swap_adj(Fpi3)), 1);

    _mm512_store_si512((void *)(q_top +  0), _mm512_permutex2var_epi16(M0s, even_idx64, M1s));
    _mm512_store_si512((void *)(q_top + 32), _mm512_permutex2var_epi16(M2s, even_idx64, M3s));
    _mm512_store_si512((void *)(q_bot +  0), _mm512_permutex2var_epi16(M0s, odd_idx64,  M1s));
    _mm512_store_si512((void *)(q_bot + 32), _mm512_permutex2var_epi16(M2s, odd_idx64,  M3s));
}

static MC512_CB_NOINLINE void mc512_cb_w7(unsigned char *out, long long pos, long long step, const int16_t *pi) {
    int16_t inv[128] __attribute__((aligned(64)));
    int16_t c_arr[128] __attribute__((aligned(64)));
    int16_t q_top[64] __attribute__((aligned(64)));
    int16_t q_bot[64] __attribute__((aligned(64)));
    uint64_t f_bits, l_bits;
    uint32_t cb_top[11], cb_bot[11];

    mc512_cb_w7_invert(inv, pi);
    mc512_cb_w7_cyclemin(c_arr, pi, inv);
    mc512_cb_w7_finish(pi, c_arr, &f_bits, &l_bits, q_top, q_bot);

    mc512_cb_w6_mem(q_top, cb_top);
    mc512_cb_w6_mem(q_bot, cb_bot);

    long long layer_stride = 64 * step;
    mc512_cb_scatter_bits(out, pos, step, f_bits, 64);
    int ell;
    for (ell = 0; ell < 11; ell++) {
        uint64_t comb = mc512_interleave32(cb_top[ell], cb_bot[ell]);
        mc512_cb_scatter_bits(out, pos + (long long)(ell + 1) * layer_stride, step, comb, 64);
    }
    mc512_cb_scatter_bits(out, pos + 12 * layer_stride, step, l_bits, 64);
}

/* ---- 32-wide uint16 ZMM pack/unpack for outer w >= 8 (eliminates Clang vpscatterqd!) ---- */

static inline void mc512_cb_pack_u16_to_i32(int32_t *dst, __m512i hi, __m512i lo) {
    __m512i h0 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(hi));
    __m512i l0 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(lo));
    __m512i h1 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(hi, 1));
    __m512i l1 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(lo, 1));
    _mm512_storeu_si512((void *)(dst +  0), _mm512_or_si512(_mm512_slli_epi32(h0, 16), l0));
    _mm512_storeu_si512((void *)(dst + 16), _mm512_or_si512(_mm512_slli_epi32(h1, 16), l1));
}

static inline __m512i mc512_cb_unpack_i32_lo16(const int32_t *src) {
    __m256i a = _mm512_cvtepi32_epi16(_mm512_loadu_si512((const void *)(src +  0)));
    __m256i b = _mm512_cvtepi32_epi16(_mm512_loadu_si512((const void *)(src + 16)));
    return _mm512_shuffle_i64x2(_mm512_castsi256_si512(a), _mm512_castsi256_si512(b), 0x44);
}

/* ---- Outer recursion helpers (noinline around crypto_sort_int32 -> 0 ZMM spills across calls!) ---- */

static MC512_CB_NOINLINE void mc512_cb_pack_pbar_in(int32_t *A, const int16_t *pi, long long n) {
    const __m512i ones = _mm512_set1_epi16(1);
    long long x;
    for (x = 0; x < n; x += 32) {
        __m512i vpi = _mm512_loadu_si512((const void *)(pi + x));
        mc512_cb_pack_u16_to_i32(A + x, _mm512_xor_si512(vpi, ones), mc512_cb_swap_adj(vpi));
    }
}

static MC512_CB_NOINLINE void mc512_cb_init_pc_and_pack_p2(int32_t *A, uint16_t *p, uint16_t *c, long long n) {
    const __m512i id_base = _mm512_load_si512((const void *)MC512_CB_ID32);
    const __m512i ones = _mm512_set1_epi16(1);
    long long x;
    for (x = 0; x < n; x += 32) {
        __m512i px = mc512_cb_unpack_i32_lo16(A + x);
        __m512i idx = _mm512_add_epi16(id_base, _mm512_set1_epi16((short)x));
        _mm512_storeu_si512((void *)(p + x), px);
        _mm512_storeu_si512((void *)(c + x), _mm512_min_epu16(px, idx));
        __m512i pinv = _mm512_xor_si512(mc512_cb_swap_adj(px), ones);
        mc512_cb_pack_u16_to_i32(A + x, pinv, px);
    }
}

static MC512_CB_NOINLINE void mc512_cb_unpack_p(uint16_t *p, const int32_t *A, long long n) {
    long long x;
    for (x = 0; x < n; x += 32) {
        _mm512_storeu_si512((void *)(p + x), mc512_cb_unpack_i32_lo16(A + x));
    }
}

static MC512_CB_NOINLINE void mc512_cb_pack_dbl10(int32_t *A, const uint16_t *p, const uint16_t *c, long long n) {
    const __m512i ones = _mm512_set1_epi16(1);
    long long x;
    for (x = 0; x < n; x += 32) {
        __m512i px = _mm512_loadu_si512((const void *)(p + x));
        __m512i cx = _mm512_loadu_si512((const void *)(c + x));
        __m512i pinv = _mm512_xor_si512(mc512_cb_swap_adj(px), ones);
        __m512i pi0 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(pinv));
        __m512i p0  = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(px));
        __m512i c0  = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(cx));
        __m512i pi1 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(pinv, 1));
        __m512i p1  = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(px, 1));
        __m512i c1  = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(cx, 1));
        _mm512_storeu_si512((void *)(A + x +  0),
            _mm512_or_si512(_mm512_slli_epi32(pi0, 20), _mm512_or_si512(_mm512_slli_epi32(p0, 10), c0)));
        _mm512_storeu_si512((void *)(A + x + 16),
            _mm512_or_si512(_mm512_slli_epi32(pi1, 20), _mm512_or_si512(_mm512_slli_epi32(p1, 10), c1)));
    }
}

static MC512_CB_NOINLINE void mc512_cb_unpack_dbl10(uint16_t *p, uint16_t *c, const int32_t *A, long long n, int update_p) {
    const __m512i m3ff = _mm512_set1_epi16(0x03FF);
    long long x;
    for (x = 0; x < n; x += 32) {
        __m512i a0 = _mm512_loadu_si512((const void *)(A + x +  0));
        __m512i a1 = _mm512_loadu_si512((const void *)(A + x + 16));
        __m256i cp0 = _mm512_cvtepi32_epi16(a0);
        __m256i cp1 = _mm512_cvtepi32_epi16(a1);
        __m512i cp = _mm512_and_si512(
            _mm512_shuffle_i64x2(_mm512_castsi256_si512(cp0), _mm512_castsi256_si512(cp1), 0x44), m3ff);
        __m512i cx = _mm512_loadu_si512((const void *)(c + x));
        _mm512_storeu_si512((void *)(c + x), _mm512_min_epu16(cx, cp));
        if (update_p) {
            __m256i pp0 = _mm512_cvtepi32_epi16(_mm512_srli_epi32(a0, 10));
            __m256i pp1 = _mm512_cvtepi32_epi16(_mm512_srli_epi32(a1, 10));
            __m512i pp = _mm512_and_si512(
                _mm512_shuffle_i64x2(_mm512_castsi256_si512(pp0), _mm512_castsi256_si512(pp1), 0x44), m3ff);
            _mm512_storeu_si512((void *)(p + x), pp);
        }
    }
}

static MC512_CB_NOINLINE void mc512_cb_pack_pinv_val(int32_t *A, const uint16_t *p, const uint16_t *val, long long n) {
    const __m512i ones = _mm512_set1_epi16(1);
    long long x;
    for (x = 0; x < n; x += 32) {
        __m512i px = _mm512_loadu_si512((const void *)(p + x));
        __m512i vx = _mm512_loadu_si512((const void *)(val + x));
        __m512i pinv = _mm512_xor_si512(mc512_cb_swap_adj(px), ones);
        mc512_cb_pack_u16_to_i32(A + x, pinv, vx);
    }
}

static MC512_CB_NOINLINE void mc512_cb_min_c(uint16_t *c, const int32_t *A, long long n) {
    long long x;
    for (x = 0; x < n; x += 32) {
        __m512i cp = mc512_cb_unpack_i32_lo16(A + x);
        __m512i cx = _mm512_loadu_si512((const void *)(c + x));
        _mm512_storeu_si512((void *)(c + x), _mm512_min_epu16(cx, cp));
    }
}

static MC512_CB_NOINLINE void mc512_cb_pack_inv_pi(int32_t *A, const int16_t *pi, long long n) {
    const __m512i id_base = _mm512_load_si512((const void *)MC512_CB_ID32);
    long long x;
    for (x = 0; x < n; x += 32) {
        __m512i vpi = _mm512_loadu_si512((const void *)(pi + x));
        __m512i idx = _mm512_add_epi16(id_base, _mm512_set1_epi16((short)x));
        mc512_cb_pack_u16_to_i32(A + x, vpi, idx);
    }
}

static MC512_CB_NOINLINE long long mc512_cb_emit_f_pack_Fpi(
    unsigned char *out, long long pos, long long step, int32_t *A, const uint16_t *c, long long n)
{
    const __m512i id_base = _mm512_load_si512((const void *)MC512_CB_ID32);
    const __m512i ones = _mm512_set1_epi16(1);
    const __m512i even_idx32 = _mm512_load_si512((const void *)MC512_CB_EVEN32);
    long long x;
    for (x = 0; x < n; x += 32) {
        __m512i cx = _mm512_loadu_si512((const void *)(c + x));
        uint16_t f16 = (uint16_t)_mm512_test_epi16_mask(_mm512_permutexvar_epi16(even_idx32, cx), ones);
        mc512_cb_scatter_bits(out, pos, step, f16, 16);
        pos += 16 * step;
        __m512i idx = _mm512_add_epi16(id_base, _mm512_set1_epi16((short)x));
        __m512i Fx = _mm512_xor_si512(idx, _mm512_and_si512(mc512_cb_dup_even(cx), ones));
        __m512i pinv = mc512_cb_unpack_i32_lo16(A + x);
        mc512_cb_pack_u16_to_i32(A + x, pinv, Fx);
    }
    return pos;
}

static MC512_CB_NOINLINE long long mc512_cb_emit_l_split_q(
    unsigned char *out, long long pos, long long step, const int32_t *A, int16_t *q, long long n)
{
    const __m512i ones = _mm512_set1_epi16(1);
    const __m512i even_idx64 = _mm512_load_si512((const void *)MC512_CB_EVEN64);
    const __m512i odd_idx64  = _mm512_load_si512((const void *)MC512_CB_ODD64);
    long long half = n >> 1;
    long long x;
    for (x = 0; x < n; x += 64) {
        __m512i fp0 = mc512_cb_unpack_i32_lo16(A + x +  0);
        __m512i fp1 = mc512_cb_unpack_i32_lo16(A + x + 32);
        uint32_t l32 = (uint32_t)_mm512_test_epi16_mask(_mm512_permutex2var_epi16(fp0, even_idx64, fp1), ones);
        mc512_cb_scatter_bits(out, pos, step, l32, 32);
        pos += 32 * step;

        __mmask32 lm0 = _mm512_test_epi16_mask(mc512_cb_dup_even(fp0), ones);
        __mmask32 lm1 = _mm512_test_epi16_mask(mc512_cb_dup_even(fp1), ones);
        __m512i m0 = _mm512_srli_epi16(_mm512_mask_blend_epi16(lm0, fp0, mc512_cb_swap_adj(fp0)), 1);
        __m512i m1 = _mm512_srli_epi16(_mm512_mask_blend_epi16(lm1, fp1, mc512_cb_swap_adj(fp1)), 1);
        _mm512_storeu_si512((void *)(q + (x >> 1)),        _mm512_permutex2var_epi16(m0, even_idx64, m1));
        _mm512_storeu_si512((void *)(q + half + (x >> 1)), _mm512_permutex2var_epi16(m0, odd_idx64,  m1));
    }
    return pos;
}

static MC512_CB_NOINLINE void mc512_cbrecursion(unsigned char *out, long long pos, long long step,
                                                const int16_t *pi, long long w, long long n, int32_t *temp) {
    if (w == 7) {
        mc512_cb_w7(out, pos, step, pi);
        return;
    }
    if (w == 6) {
        mc512_cb_w6(out, pos, step, pi);
        return;
    }

    int32_t *A = temp;
    uint16_t *p = (uint16_t *)(temp + n);
    uint16_t *c = p + n;
    long long i;

    mc512_cb_pack_pbar_in(A, pi, n);
    crypto_sort_int32(A, n);
    mc512_cb_init_pc_and_pack_p2(A, p, c, n);
    crypto_sort_int32(A, n);
    mc512_cb_unpack_p(p, A, n);

    if (w <= 10) {
        for (i = 1; i < w - 1; i++) {
            mc512_cb_pack_dbl10(A, p, c, n);
            crypto_sort_int32(A, n);
            mc512_cb_unpack_dbl10(p, c, A, n, i < w - 2);
        }
    } else {
        for (i = 1; i < w - 1; i++) {
            mc512_cb_pack_pinv_val(A, p, c, n);
            crypto_sort_int32(A, n);
            mc512_cb_min_c(c, A, n);
            if (i < w - 2) {
                mc512_cb_pack_pinv_val(A, p, p, n);
                crypto_sort_int32(A, n);
                mc512_cb_unpack_p(p, A, n);
            }
        }
    }

    mc512_cb_pack_inv_pi(A, pi, n);
    crypto_sort_int32(A, n);
    pos = mc512_cb_emit_f_pack_Fpi(out, pos, step, A, c, n);
    crypto_sort_int32(A, n);

    long long half = n >> 1;
    pos += (2 * w - 3) * step * half;
    int16_t *q = (int16_t *)(temp + n);
    pos = mc512_cb_emit_l_split_q(out, pos, step, A, q, n);
    pos -= (2 * w - 2) * step * half;

    mc512_cbrecursion(out, pos, step << 1, q, w - 1, half, temp);
    mc512_cbrecursion(out, pos + step, step << 1, q + half, w - 1, half, temp);
}

/* ---- Vectorized AVX-512 verification pass on int16_t[n] ---- */

static MC512_CB_NOINLINE void mc512_cb_verify_layer_intra(int16_t *p, const unsigned char *cb, int s, int n) {
    int i;
    const __m512i shuf1 = _mm512_set4_epi32(
        0x0D0C0F0E, 0x09080B0A, 0x05040706, 0x01000302);
    const __m512i shuf2 = _mm512_set4_epi32(
        0x0B0A0908, 0x0F0E0D0C, 0x03020100, 0x07060504);
    const __m512i shuf4 = _mm512_set4_epi32(
        0x07060504, 0x03020100, 0x0F0E0D0C, 0x0B0A0908);

    if (s == 0) {
        for (i = 0; i < n; i += 32) {
            uint16_t c16;
            memcpy(&c16, cb + (i >> 4), 2);
            uint32_t m = mc512_interleave16(c16, c16);
            __m512i v = _mm512_loadu_si512((const __m512i *)(p + i));
            __m512i sw = _mm512_shuffle_epi8(v, shuf1);
            _mm512_storeu_si512((__m512i *)(p + i), _mm512_mask_blend_epi16((__mmask32)m, v, sw));
        }
    } else if (s == 1) {
        for (i = 0; i < n; i += 32) {
            uint16_t c16;
            memcpy(&c16, cb + (i >> 4), 2);
            uint32_t m = 0;
            int k;
            for (k = 0; k < 8; k++) {
                uint32_t pair = (uint32_t)((c16 >> (2 * k)) & 3u);
                m |= (pair | (pair << 2)) << (4 * k);
            }
            __m512i v = _mm512_loadu_si512((const __m512i *)(p + i));
            __m512i sw = _mm512_shuffle_epi8(v, shuf2);
            _mm512_storeu_si512((__m512i *)(p + i), _mm512_mask_blend_epi16((__mmask32)m, v, sw));
        }
    } else if (s == 2) {
        for (i = 0; i < n; i += 32) {
            uint16_t c16;
            memcpy(&c16, cb + (i >> 4), 2);
            uint32_t m = 0;
            int k;
            for (k = 0; k < 4; k++) {
                uint32_t nib = (uint32_t)((c16 >> (4 * k)) & 0xFu);
                m |= (nib | (nib << 4)) << (8 * k);
            }
            __m512i v = _mm512_loadu_si512((const __m512i *)(p + i));
            __m512i sw = _mm512_shuffle_epi8(v, shuf4);
            _mm512_storeu_si512((__m512i *)(p + i), _mm512_mask_blend_epi16((__mmask32)m, v, sw));
        }
    } else if (s == 3) {
        for (i = 0; i < n; i += 32) {
            uint16_t c16;
            memcpy(&c16, cb + (i >> 4), 2);
            uint32_t lo = (uint32_t)(c16 & 0xFFu);
            uint32_t hi = (uint32_t)(c16 >> 8);
            uint32_t m = lo | (lo << 8) | (hi << 16) | (hi << 24);
            __m512i v = _mm512_loadu_si512((const __m512i *)(p + i));
            __m512i sw = _mm512_shuffle_i64x2(v, v, 0xB1);
            _mm512_storeu_si512((__m512i *)(p + i), _mm512_mask_blend_epi16((__mmask32)m, v, sw));
        }
    } else if (s == 4) {
        for (i = 0; i < n; i += 32) {
            uint16_t c16;
            memcpy(&c16, cb + (i >> 4), 2);
            uint32_t m = (uint32_t)c16 | ((uint32_t)c16 << 16);
            __m512i v = _mm512_loadu_si512((const __m512i *)(p + i));
            __m512i sw = _mm512_shuffle_i64x2(v, v, 0x4E);
            _mm512_storeu_si512((__m512i *)(p + i), _mm512_mask_blend_epi16((__mmask32)m, v, sw));
        }
    } else {
        int stride = 1 << s;
        const unsigned char *cp = cb;
        for (i = 0; i < n; i += 2 * stride) {
            int j;
            for (j = 0; j < stride; j += 32) {
                uint32_t c32;
                memcpy(&c32, cp, 4);
                cp += 4;
                __mmask32 km = (__mmask32)c32;
                __m512i a = _mm512_loadu_si512((const __m512i *)(p + i + j));
                __m512i b = _mm512_loadu_si512((const __m512i *)(p + i + j + stride));
                _mm512_storeu_si512((__m512i *)(p + i + j), _mm512_mask_blend_epi16(km, a, b));
                _mm512_storeu_si512((__m512i *)(p + i + j + stride), _mm512_mask_blend_epi16(km, b, a));
            }
        }
    }
}

static MC512_CB_NOINLINE void mc512_cb_init_pitest(int16_t *pi_test, long long n) {
    const __m512i id_base = _mm512_load_si512((const void *)MC512_CB_ID32);
    long long i;
    for (i = 0; i < n; i += 32) {
        _mm512_store_si512((void *)(pi_test + i), _mm512_add_epi16(id_base, _mm512_set1_epi16((short)i)));
    }
}

static MC512_CB_NOINLINE uint64_t mc512_cb_diff_pitest(const int16_t *pi, const int16_t *pi_test, long long n) {
    __m512i acc = _mm512_setzero_si512();
    long long i;
    for (i = 0; i < n; i += 32) {
        __m512i a = _mm512_loadu_si512((const __m512i *)(pi + i));
        __m512i b = _mm512_load_si512((const __m512i *)(pi_test + i));
        acc = _mm512_or_si512(acc, _mm512_xor_si512(a, b));
    }
    return (uint64_t)_mm512_test_epi64_mask(acc, acc);
}

static MC512_CB_NOINLINE void mc512_controlbitsfrompermutation(unsigned char *out, const int16_t *pi, long long w, long long n) {
    int32_t temp[2 * (1 << 13)]; /* max n = 8192 */
    int16_t pi_test[1 << 13] __attribute__((aligned(64)));
    long long i;

    while (1) {
        memset(out, 0, (size_t)((((2 * w - 1) * (n >> 1)) + 7) >> 3));
        mc512_cbrecursion(out, 0, 1, pi, w, n, temp);
        mc512_cb_init_pitest(pi_test, n);

        const unsigned char *ptr = out;
        for (i = 0; i < w; i++) {
            mc512_cb_verify_layer_intra(pi_test, ptr, (int)i, (int)n);
            ptr += n >> 4;
        }
        for (i = w - 2; i >= 0; i--) {
            mc512_cb_verify_layer_intra(pi_test, ptr, (int)i, (int)n);
            ptr += n >> 4;
        }

        uint64_t nz = mc512_cb_diff_pitest(pi, pi_test, n);
        crypto_declassify(&nz, sizeof(nz));
        if (nz == 0ULL) break;
    }
}

#endif /* MCELIECE_CONTROLBITS_AVX512_H */
