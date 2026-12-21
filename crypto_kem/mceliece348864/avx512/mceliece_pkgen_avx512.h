/*
 * Constant-Time In-Register M4RI Gaussian Elimination (pk_gen) for Classic McEliece AVX-512.
 *
 * Algorithmic architecture:
 *  - 16-row contiguous ZMM DWORD stripe layout: S[col_dw][row_blk] holds 16 consecutive rows
 *    of one 32-bit column word in a single __m512i.
 *  - Phase 1 (In-Register CT-M4RI Inversion [M | I_N] -> [I_N | M^{-1}]):
 *      * Resolves pivot blocks of k = 5 columns via branchless unitriangular pivot-XOR
 *        (zero row swaps, zero secret-dependent memory accesses) + 5x5 CT binary inversion.
 *      * Builds 32-entry DWORD XOR table (T_lo, T_hi) in 2 ZMM registers (7 instructions).
 *      * Eliminates all N rows (above & below) via vpermi2d with branchless zero-index
 *        masking for pivot rows (T[0] = 0).
 *      * Preserves exact singularity detection and f-variant mov_columns semi-systematic form
 *        at row == PK_NROWS - 32.
 *  - Phase 2 (L1-Resident In-Register M4RM T = M^{-1} * R):
 *      * Generates trailing column strips 16 DWORDs (512 cols) at a time using ZMM bitsliced mul.
 *      * Streams 4-stripe batches (128 cols: 12 KB for 348864, 26.6 KB for 6688128, 100% L1-resident)
 *        through k=5 vpermi2d table multiplication with ZERO gather loops and ZERO row sorting.
 */
#ifndef MCELIECE_PKGEN_AVX512_H
#define MCELIECE_PKGEN_AVX512_H

#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include "params.h"
#include "crypto_sort_int64.h"
#include "crypto_declassify.h"
#include "mceliece_gf_vec512.h"
#include "mceliece_fft_avx512.h"

#define MC512_NROW_ZMM   (PK_NROWS / 16)         /* 48 for 348864, 104 for 6688128 */
#define MC512_NDW_LEFT   (PK_NROWS / 32)         /* 24 for 348864, 52 for 6688128 */
#ifdef MCELIECE_F_VARIANT
#define MC512_NDW_MAT    (MC512_NDW_LEFT + 1)    /* +1 extra 32-bit stripe for mov_columns & pk[0..3] */
#else
#define MC512_NDW_MAT    (MC512_NDW_LEFT)
#endif
#define MC512_NDW_TOT    (SYS_N / 32)            /* 109 for 348864, 209 for 6688128 */

typedef uint32_t __attribute__((__may_alias__)) mc512_u32a;

/* ---- Vectorized bitslice conversions for pk_gen ---- */

static MC512_NOINLINE void mc512_de_bitslicing(uint64_t out[1 << GFBITS], const __m512i in[MC512_FFT_NZMM][GFBITS]) {
    int z, w, b;
    for (z = 0; z < MC512_FFT_NZMM; z++) {
        uint64_t planes[GFBITS][8];
        for (b = 0; b < GFBITS; b++) {
            _mm512_storeu_si512((__m512i *)planes[b], in[z][b]);
        }
        for (w = 0; w < 8; w++) {
            __m512i v0 = _mm512_setzero_si512();
            __m512i v1 = _mm512_setzero_si512();
            for (b = GFBITS - 1; b >= 0; b--) {
                uint64_t x = planes[b][w];
                v0 = _mm512_or_si512(_mm512_slli_epi16(v0, 1), _mm512_maskz_set1_epi16((__mmask32)(x & 0xFFFFFFFFULL), 1));
                v1 = _mm512_or_si512(_mm512_slli_epi16(v1, 1), _mm512_maskz_set1_epi16((__mmask32)(x >> 32), 1));
            }
            uint16_t tmp[64];
            _mm512_storeu_si512((__m512i *)(tmp + 0), v0);
            _mm512_storeu_si512((__m512i *)(tmp + 32), v1);
            int base = z * 512 + w * 64;
            int r;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (r = 0; r < 64; r++) out[base + r] = tmp[r];
        }
    }
}

static MC512_NOINLINE void mc512_to_bitslicing_2x(__m512i out0[MC512_FFT_NZMM][GFBITS],
                                                  __m512i out1[MC512_FFT_NZMM][GFBITS],
                                                  const uint64_t in[1 << GFBITS]) {
    int z, w, b;
    for (z = 0; z < MC512_FFT_NZMM; z++) {
        uint64_t p0[GFBITS][8];
        uint64_t p1[GFBITS][8];
        for (w = 0; w < 8; w++) {
            const uint64_t *src = in + z * 512 + w * 64;
            uint16_t a_lo[64], a_hi[64];
            int r;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (r = 0; r < 64; r++) {
                uint64_t v = src[r];
                a_lo[r] = (uint16_t)(v & GFMASK);
                a_hi[r] = (uint16_t)((v >> GFBITS) & GFMASK);
            }
            __m512i lo0 = _mm512_loadu_si512((const __m512i *)(a_lo + 0));
            __m512i lo1 = _mm512_loadu_si512((const __m512i *)(a_lo + 32));
            __m512i hi0 = _mm512_loadu_si512((const __m512i *)(a_hi + 0));
            __m512i hi1 = _mm512_loadu_si512((const __m512i *)(a_hi + 32));
            for (b = 0; b < GFBITS; b++) {
                __m512i bit_rev = _mm512_set1_epi16((short)(1u << (GFBITS - 1 - b)));
                __m512i bit_fwd = _mm512_set1_epi16((short)(1u << b));
                uint64_t l0 = (uint64_t)(uint32_t)_mm512_test_epi16_mask(lo0, bit_rev);
                uint64_t l1 = (uint64_t)(uint32_t)_mm512_test_epi16_mask(lo1, bit_rev);
                p0[b][w] = l0 | (l1 << 32);
                uint64_t h0 = (uint64_t)(uint32_t)_mm512_test_epi16_mask(hi0, bit_fwd);
                uint64_t h1 = (uint64_t)(uint32_t)_mm512_test_epi16_mask(hi1, bit_fwd);
                p1[b][w] = h0 | (h1 << 32);
            }
        }
        for (b = 0; b < GFBITS; b++) {
            out0[z][b] = _mm512_loadu_si512((const __m512i *)p0[b]);
            out1[z][b] = _mm512_loadu_si512((const __m512i *)p1[b]);
        }
    }
}

/* ---- Build 32-entry DWORD XOR table (T_lo, T_hi) from 5 pivot DWORDs in 7 ZMM instructions ---- */

static MC512_NOINLINE void mc512_build_m4ri_tbl5(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, uint32_t p4,
                                                 __m512i *T_lo, __m512i *T_hi) {
    const __m512i m_aaaa = _mm512_set1_epi64((long long)0xFFFFFFFF00000000ULL);
    const __m512i m_cccc = _mm512_set_epi64(-1LL, 0LL, -1LL, 0LL, -1LL, 0LL, -1LL, 0LL);
    const __m512i m_f0f0 = _mm512_set_epi64(-1LL, -1LL, 0LL, 0LL, -1LL, -1LL, 0LL, 0LL);
    const __m512i m_ff00 = _mm512_set_epi64(-1LL, -1LL, -1LL, -1LL, 0LL, 0LL, 0LL, 0LL);
    __m512i v0 = _mm512_and_si512(_mm512_set1_epi32((int)p0), m_aaaa);
    __m512i v1 = _mm512_and_si512(_mm512_set1_epi32((int)p1), m_cccc);
    __m512i v2 = _mm512_and_si512(_mm512_set1_epi32((int)p2), m_f0f0);
    __m512i v3 = _mm512_and_si512(_mm512_set1_epi32((int)p3), m_ff00);
    __m512i lo = _mm512_xor_si512(_mm512_ternarylogic_epi32(v0, v1, v2, 0x96), v3);
    __m512i hi = _mm512_xor_si512(lo, _mm512_set1_epi32((int)p4));
    *T_lo = lo;
    *T_hi = hi;
}

/* Horizontal XOR of 16 uint32_t lanes in one ZMM -> uint32_t */
static inline uint32_t mc512_hxor_u32(__m512i v) {
    __m256i y = _mm256_xor_si256(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    __m128i x = _mm_xor_si128(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
    uint64_t q = (uint64_t)_mm_cvtsi128_si64(x) ^ (uint64_t)_mm_extract_epi64(x, 1);
    return (uint32_t)(q ^ (q >> 32));
}

/* Constant-time inversion of blk_k x blk_k (blk_k <= 5) invertible binary matrix A[0..4] -> Ainv[0..4] */
static inline void mc512_inv_small_gf2(uint8_t Ainv[5], const uint8_t A_in[5], int blk_k) {
    uint8_t A[5];
    int i, j;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (i = 0; i < 5; i++) {
        A[i] = (i < blk_k) ? A_in[i] : (uint8_t)(1u << i);
        Ainv[i] = (uint8_t)(1u << i);
    }
    for (i = 0; i < blk_k; i++) {
        for (j = i + 1; j < blk_k; j++) {
            uint8_t m = (uint8_t)(0u - (uint8_t)((~(A[i] >> i)) & (A[j] >> i) & 1u));
            __asm__ __volatile__("" : "+r"(m));
            A[i] ^= A[j] & m;
            Ainv[i] ^= Ainv[j] & m;
        }
        for (j = 0; j < blk_k; j++) {
            if (j != i) {
                uint8_t m = (uint8_t)(0u - (uint8_t)((A[j] >> i) & 1u));
                __asm__ __volatile__("" : "+r"(m));
                A[j] ^= A[i] & m;
                Ainv[j] ^= Ainv[i] & m;
            }
        }
    }
}

/* Apply a 5x5 binary matrix Ainv to 5 uint32_t words g[0..4] -> p[0..4] (constant-time) */
static inline void mc512_mul5x5_u32(uint32_t p[5], const uint8_t Ainv[5], const uint32_t g[5], int blk_k) {
    int i, j;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (i = 0; i < 5; i++) p[i] = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (i = 0; i < blk_k; i++) {
        uint32_t acc = 0;
        uint8_t row = Ainv[i];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (j = 0; j < blk_k; j++) {
            uint32_t m = 0u - (uint32_t)((row >> j) & 1u);
            __asm__ __volatile__("" : "+r"(m));
            acc ^= g[j] & m;
        }
        p[i] = acc;
    }
}

/* Leaf gather of 5 picked rows (11 ZMMs, zero calls = 0 ZMM spills across all GCC/Clang versions) */
static MC512_NOINLINE void mc512_m4ri_gather5(
    uint32_t out[5], const __m512i *stripe, int b, const uint16_t r_pick[5])
{
    uint32_t pb0 = (uint32_t)(r_pick[0] >> 4), pl0 = (uint32_t)(r_pick[0] & 15u);
    uint32_t pb1 = (uint32_t)(r_pick[1] >> 4), pl1 = (uint32_t)(r_pick[1] & 15u);
    uint32_t pb2 = (uint32_t)(r_pick[2] >> 4), pl2 = (uint32_t)(r_pick[2] & 15u);
    uint32_t pb3 = (uint32_t)(r_pick[3] >> 4), pl3 = (uint32_t)(r_pick[3] & 15u);
    uint32_t pb4 = (uint32_t)(r_pick[4] >> 4), pl4 = (uint32_t)(r_pick[4] & 15u);

    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512();
    __m512i a3 = _mm512_setzero_si512();
    __m512i a4 = _mm512_setzero_si512();

    int r;
    int r_start = b >> 4;
    for (r = r_start; r < MC512_NROW_ZMM; r++) {
        uint32_t d0 = (uint32_t)r ^ pb0;
        uint32_t d1 = (uint32_t)r ^ pb1;
        uint32_t d2 = (uint32_t)r ^ pb2;
        uint32_t d3 = (uint32_t)r ^ pb3;
        uint32_t d4 = (uint32_t)r ^ pb4;
        __m512i vm0 = _mm512_set1_epi32((int)(0u - (1u ^ ((d0 | (0u - d0)) >> 31))));
        __m512i vm1 = _mm512_set1_epi32((int)(0u - (1u ^ ((d1 | (0u - d1)) >> 31))));
        __m512i vm2 = _mm512_set1_epi32((int)(0u - (1u ^ ((d2 | (0u - d2)) >> 31))));
        __m512i vm3 = _mm512_set1_epi32((int)(0u - (1u ^ ((d3 | (0u - d3)) >> 31))));
        __m512i vm4 = _mm512_set1_epi32((int)(0u - (1u ^ ((d4 | (0u - d4)) >> 31))));
        __m512i row16 = _mm512_loadu_si512((const void *)(stripe + r));
        a0 = _mm512_xor_si512(a0, _mm512_and_si512(row16, vm0));
        a1 = _mm512_xor_si512(a1, _mm512_and_si512(row16, vm1));
        a2 = _mm512_xor_si512(a2, _mm512_and_si512(row16, vm2));
        a3 = _mm512_xor_si512(a3, _mm512_and_si512(row16, vm3));
        a4 = _mm512_xor_si512(a4, _mm512_and_si512(row16, vm4));
    }

    out[0] = (uint32_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_permutexvar_epi32(_mm512_set1_epi32((int)pl0), a0)));
    out[1] = (uint32_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_permutexvar_epi32(_mm512_set1_epi32((int)pl1), a1)));
    out[2] = (uint32_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_permutexvar_epi32(_mm512_set1_epi32((int)pl2), a2)));
    out[3] = (uint32_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_permutexvar_epi32(_mm512_set1_epi32((int)pl3), a3)));
    out[4] = (uint32_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_permutexvar_epi32(_mm512_set1_epi32((int)pl4), a4)));
}

/* Compute RREF pivot rows & 32-entry M4RI table for 1 stripe (zero ZMMs live across calls!) */
static MC512_NOINLINE void mc512_m4ri_prep_1stripe(
    __m512i *stripe, int b, int blk_k,
    const uint16_t r_pick[5], const uint8_t Ainv[5],
    __m512i *T_lo, __m512i *T_hi)
{
    uint32_t picked[5];
    uint32_t g[5] = {0, 0, 0, 0, 0};
    uint32_t piv[5] = {0, 0, 0, 0, 0};
    mc512_u32a *raw = (mc512_u32a *)stripe;
    int p;

    mc512_m4ri_gather5(picked, stripe, b, r_pick);
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (p = 0; p < blk_k; p++) g[p] = raw[b + p] ^ picked[p];

    mc512_mul5x5_u32(piv, Ainv, g, blk_k);
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (p = 0; p < blk_k; p++) raw[b + p] = piv[p];
    mc512_build_m4ri_tbl5(piv[0], piv[1], piv[2], piv[3], piv[4], T_lo, T_hi);
}

/* Stream M4RI elimination over ALL N rows for 1..8 stripes at once (halves idx_zmm[r] loads, 18 ZMMs = 0 spills) */
static MC512_NOINLINE void mc512_m4ri_elim_stripes8(
    __m512i *stripes[8], const __m512i T_lo[8], const __m512i T_hi[8],
    int nstripes, const __m512i idx_zmm[MC512_NROW_ZMM])
{
    int r, s;
    if (nstripes == 8) {
        __m512i *s0 = stripes[0], *s1 = stripes[1], *s2 = stripes[2], *s3 = stripes[3];
        __m512i *s4 = stripes[4], *s5 = stripes[5], *s6 = stripes[6], *s7 = stripes[7];
        __m512i l0 = T_lo[0], h0 = T_hi[0], l1 = T_lo[1], h1 = T_hi[1];
        __m512i l2 = T_lo[2], h2 = T_hi[2], l3 = T_lo[3], h3 = T_hi[3];
        __m512i l4 = T_lo[4], h4 = T_hi[4], l5 = T_lo[5], h5 = T_hi[5];
        __m512i l6 = T_lo[6], h6 = T_hi[6], l7 = T_lo[7], h7 = T_hi[7];
        for (r = 0; r < MC512_NROW_ZMM; r++) {
            __m512i ix = idx_zmm[r];
            s0[r] = _mm512_xor_si512(s0[r], _mm512_permutex2var_epi32(l0, ix, h0));
            s1[r] = _mm512_xor_si512(s1[r], _mm512_permutex2var_epi32(l1, ix, h1));
            s2[r] = _mm512_xor_si512(s2[r], _mm512_permutex2var_epi32(l2, ix, h2));
            s3[r] = _mm512_xor_si512(s3[r], _mm512_permutex2var_epi32(l3, ix, h3));
            s4[r] = _mm512_xor_si512(s4[r], _mm512_permutex2var_epi32(l4, ix, h4));
            s5[r] = _mm512_xor_si512(s5[r], _mm512_permutex2var_epi32(l5, ix, h5));
            s6[r] = _mm512_xor_si512(s6[r], _mm512_permutex2var_epi32(l6, ix, h6));
            s7[r] = _mm512_xor_si512(s7[r], _mm512_permutex2var_epi32(l7, ix, h7));
        }
    } else {
        for (r = 0; r < MC512_NROW_ZMM; r++) {
            __m512i ix = idx_zmm[r];
            for (s = 0; s < nstripes; s++) {
                stripes[s][r] = _mm512_xor_si512(stripes[s][r], _mm512_permutex2var_epi32(T_lo[s], ix, T_hi[s]));
            }
        }
    }
}

static MC512_NOINLINE void mc512_m4ri_apply_batch8(
    __m512i *batch[8], int cnt, int b, int blk_k,
    const uint16_t r_pick[5], const uint8_t Ainv[5], const __m512i idx_zmm[MC512_NROW_ZMM])
{
    __m512i T_lo[8], T_hi[8];
    int s;
    for (s = 0; s < cnt; s++) {
        mc512_m4ri_prep_1stripe(batch[s], b, blk_k, r_pick, Ainv, &T_lo[s], &T_hi[s]);
    }
    mc512_m4ri_elim_stripes8(batch, T_lo, T_hi, cnt, idx_zmm);
}

static MC512_NOINLINE void mc512_m4ri_extract_slice(
    uint8_t C[PK_NROWS], __m512i idx_zmm[MC512_NROW_ZMM],
    const __m512i M[MC512_NDW_MAT][MC512_NROW_ZMM], int b, int blk_k)
{
    uint32_t k_mask = (1u << blk_k) - 1u;
    int w0 = b >> 5;
    int sh = b & 31;
    int r, p;
    const __m512i v_kmask = _mm512_set1_epi32((int)k_mask);
    for (r = 0; r < MC512_NROW_ZMM; r++) {
        __m512i d0 = M[w0][r];
        __m512i bits;
        if (sh + blk_k <= 32) {
            bits = _mm512_and_si512(_mm512_srli_epi32(d0, sh), v_kmask);
        } else {
            __m512i d1 = M[w0 + 1][r];
            bits = _mm512_and_si512(
                _mm512_or_si512(_mm512_srli_epi32(d0, sh), _mm512_slli_epi32(d1, 32 - sh)),
                v_kmask);
        }
        __m128i bytes16 = _mm512_cvtepi32_epi8(bits);
        _mm_storeu_si128((__m128i *)(C + 16 * r), bytes16);
        idx_zmm[r] = bits;
    }
    mc512_u32a *idx_u32 = (mc512_u32a *)idx_zmm;
    for (p = 0; p < blk_k; p++) {
        idx_u32[b + p] = 0;
    }
}

static MC512_NOINLINE int mc512_m4ri_find_pivots(
    uint16_t r_pick[5], uint8_t A_orig[5],
    const uint8_t C[PK_NROWS], uint8_t Cw[PK_NROWS], int b, int blk_k)
{
    int p, r;
    memcpy(Cw + b, C + b, (size_t)(PK_NROWS - b));
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (p = 0; p < 5; p++) { r_pick[p] = 0xFFFFu; A_orig[p] = 0; }

    for (p = 0; p < blk_k; p++) {
        uint8_t need = (uint8_t)(1u ^ ((Cw[b + p] >> p) & 1u));
        uint16_t picked_r = 0xFFFFu;
        uint8_t picked_cw = 0;
        uint8_t picked_c0 = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (r = b + p + 1; r < PK_NROWS; r++) {
            uint8_t hit = (uint8_t)(((Cw[r] >> p) & 1u) & need);
            __asm__ __volatile__("" : "+r"(hit));
            uint16_t m16 = (uint16_t)(0u - (uint16_t)hit);
            uint8_t m8 = (uint8_t)(0u - hit);
            __asm__ __volatile__("" : "+r"(m16), "+r"(m8));
            picked_r  = (uint16_t)((picked_r & ~m16) | ((uint16_t)r & m16));
            picked_cw = (uint8_t)((picked_cw & ~m8) | (Cw[r] & m8));
            picked_c0 = (uint8_t)((picked_c0 & ~m8) | (C[r] & m8));
            need &= (uint8_t)(1u ^ hit);
        }
        Cw[b + p] ^= picked_cw;
        r_pick[p] = picked_r;
        A_orig[p] = (uint8_t)(C[b + p] ^ picked_c0);

        /* Exact singularity detection (declassified, matching SUPERCOP) */
        uint64_t sing = mc_ct_mask_u64_zero((uint64_t)((Cw[b + p] >> p) & 1u));
        crypto_declassify(&sing, sizeof(sing));
        if (sing != 0ULL) {
            return -1;
        }

        uint8_t piv_row = Cw[b + p];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (r = b + p + 1; r < PK_NROWS; r++) {
            uint8_t m8 = (uint8_t)(0u - (uint8_t)((Cw[r] >> p) & 1u));
            __asm__ __volatile__("" : "+r"(m8));
            Cw[r] ^= piv_row & m8;
        }
    }
    return 0;
}

/* Run CT-M4RI elimination on column range [col_start, col_end) across M and Minv */
static MC512_NOINLINE int mc512_m4ri_eliminate_range(
    __m512i M[MC512_NDW_MAT][MC512_NROW_ZMM],
    __m512i Minv[MC512_NDW_LEFT][MC512_NROW_ZMM],
    int col_start, int col_end)
{
    int b;
    uint8_t C[PK_NROWS];
    uint8_t Cw[PK_NROWS];
    __m512i idx_zmm[MC512_NROW_ZMM];

    for (b = col_start; b < col_end; ) {
        int blk_k = col_end - b;
        if (blk_k > 5) blk_k = 5;
        int w0 = b >> 5;

        mc512_m4ri_extract_slice(C, idx_zmm, M, b, blk_k);

        /* 2. Constant-time pivot search on tiny byte slice Cw[b..PK_NROWS-1] */
        uint16_t r_pick[5];
        uint8_t A_orig[5];
        if (mc512_m4ri_find_pivots(r_pick, A_orig, C, Cw, b, blk_k) != 0) {
            return -1;
        }

        /* 3. Constant-time 5x5 binary inversion Ainv = A_orig^{-1} */
        uint8_t Ainv[5];
        mc512_inv_small_gf2(Ainv, A_orig, blk_k);

        /* 4. Apply block across all active stripes of M (w0..MC512_NDW_MAT-1) and Minv (0..MC512_NDW_LEFT-1) in 8-stripe batches */
        __m512i *batch[8];
        int cnt = 0;
        int c;
        for (c = w0; c < MC512_NDW_MAT; c++) {
            batch[cnt++] = M[c];
            if (cnt == 8) {
                mc512_m4ri_apply_batch8(batch, 8, b, blk_k, r_pick, Ainv, idx_zmm);
                cnt = 0;
            }
        }
        for (c = 0; c < MC512_NDW_LEFT; c++) {
            batch[cnt++] = Minv[c];
            if (cnt == 8) {
                mc512_m4ri_apply_batch8(batch, 8, b, blk_k, r_pick, Ainv, idx_zmm);
                cnt = 0;
            }
        }
        if (cnt > 0) {
            mc512_m4ri_apply_batch8(batch, cnt, b, blk_k, r_pick, Ainv, idx_zmm);
        }

        b += blk_k;
    }
    return 0;
}

#ifdef MCELIECE_F_VARIANT
/* Exact constant-time semi-systematic mov_columns on stripes (PK_NROWS-32)/32 and PK_NROWS/32 */
static MC512_NOINLINE int mc512_mov_columns(__m512i M[MC512_NDW_MAT][MC512_NROW_ZMM], int16_t *pi, uint64_t *pivots) {
    int i, j, pivot_col[32];
    uint64_t buf[32], t, d;
    const int row = PK_NROWS - 32;
    mc512_u32a *col_lo = (mc512_u32a *)M[row >> 5];
    mc512_u32a *col_hi = (mc512_u32a *)M[(row >> 5) + 1];

    /* Extract 32x64 submatrix from rows row..row+31, cols row..row+63 */
    for (i = 0; i < 32; i++) {
        buf[i] = (uint64_t)col_lo[row + i] | ((uint64_t)col_hi[row + i] << 32);
    }

    *pivots = 0;
    for (i = 0; i < 32; i++) {
        t = buf[i];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (j = i + 1; j < 32; j++) t |= buf[j];
        uint64_t zt = mc_ct_mask_u64_zero(t);
        crypto_declassify(&zt, sizeof(zt));
        if (zt != 0ULL) return -1;

        pivot_col[i] = __builtin_ctzll(t);
        *pivots |= 1ULL << pivot_col[i];

#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (j = i + 1; j < 32; j++) {
            uint64_t m = 0ULL - (((buf[i] >> pivot_col[i]) & 1ULL) ^ 1ULL);
            buf[i] ^= buf[j] & m;
        }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (j = i + 1; j < 32; j++) {
            uint64_t m = 0ULL - ((buf[j] >> pivot_col[i]) & 1ULL);
            buf[j] ^= buf[i] & m;
        }
    }

    /* Update permutation pi[row..row+63] in constant time */
    for (i = 0; i < 32; i++) {
        for (j = i + 1; j < 64; j++) {
            uint16_t m = mc_ct_mask_u16_zero((uint16_t)(j ^ pivot_col[i]));
            int16_t diff = (int16_t)((pi[row + i] ^ pi[row + j]) & (int16_t)m);
            pi[row + i] ^= diff;
            pi[row + j] ^= diff;
        }
    }

    /* Swap columns in ALL PK_NROWS rows of col_lo and col_hi */
    for (i = 0; i < PK_NROWS; i++) {
        t = (uint64_t)col_lo[i] | ((uint64_t)col_hi[i] << 32);
        for (j = 0; j < 32; j++) {
            d = ((t >> j) ^ (t >> pivot_col[j])) & 1ULL;
            t ^= (d << pivot_col[j]) ^ (d << j);
        }
        col_lo[i] = (uint32_t)(t & 0xFFFFFFFFULL);
        col_hi[i] = (uint32_t)(t >> 32);
    }
    return 0;
}
#endif

/* ---- L1-Resident In-Register M4RM: T_strip = Minv * R_strip (4 stripes x 10 cols fused via vpternlogd 0x96!) ---- */

static MC512_NOINLINE void mc512_m4rm_4stripes_apply11(
    __m512i T[4][MC512_NROW_ZMM],
    const __m512i Minv[MC512_NDW_LEFT][MC512_NROW_ZMM],
    int w0, int sh0,
    const __m512i ta_lo[4], const __m512i ta_hi[4],
    const __m512i tb_lo[4], const __m512i tb_hi[4],
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3)
{
    const __m512i m31 = _mm512_set1_epi32(31);
    __m512i la0 = ta_lo[0], ha0 = ta_hi[0], la1 = ta_lo[1], ha1 = ta_hi[1];
    __m512i la2 = ta_lo[2], ha2 = ta_hi[2], la3 = ta_lo[3], ha3 = ta_hi[3];
    __m512i lb0 = tb_lo[0], hb0 = tb_hi[0], lb1 = tb_lo[1], hb1 = tb_hi[1];
    __m512i lb2 = tb_lo[2], hb2 = tb_hi[2], lb3 = tb_lo[3], hb3 = tb_hi[3];
    __m512i pc0 = _mm512_set1_epi32((int)c0);
    __m512i pc1 = _mm512_set1_epi32((int)c1);
    __m512i pc2 = _mm512_set1_epi32((int)c2);
    __m512i pc3 = _mm512_set1_epi32((int)c3);
    int r;

    if (sh0 <= 21) {
        int shc = 21 - sh0;
        for (r = 0; r < MC512_NROW_ZMM; r++) {
            __m512i d0 = Minv[w0][r];
            __m512i ix_a = _mm512_and_si512(_mm512_srli_epi32(d0, sh0), m31);
            __m512i ix_b = _mm512_and_si512(_mm512_srli_epi32(d0, sh0 + 5), m31);
            __m512i m_c  = _mm512_srai_epi32(_mm512_slli_epi32(d0, shc), 31);
            T[0][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[0][r], m_c, pc0, 0x78), _mm512_permutex2var_epi32(la0, ix_a, ha0), _mm512_permutex2var_epi32(lb0, ix_b, hb0), 0x96);
            T[1][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[1][r], m_c, pc1, 0x78), _mm512_permutex2var_epi32(la1, ix_a, ha1), _mm512_permutex2var_epi32(lb1, ix_b, hb1), 0x96);
            T[2][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[2][r], m_c, pc2, 0x78), _mm512_permutex2var_epi32(la2, ix_a, ha2), _mm512_permutex2var_epi32(lb2, ix_b, hb2), 0x96);
            T[3][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[3][r], m_c, pc3, 0x78), _mm512_permutex2var_epi32(la3, ix_a, ha3), _mm512_permutex2var_epi32(lb3, ix_b, hb3), 0x96);
        }
    } else if (sh0 == 22) {
        for (r = 0; r < MC512_NROW_ZMM; r++) {
            __m512i d0 = Minv[w0][r];
            __m512i d1 = Minv[w0 + 1][r];
            __m512i ix_a = _mm512_and_si512(_mm512_srli_epi32(d0, 22), m31);
            __m512i ix_b = _mm512_srli_epi32(d0, 27);
            __m512i m_c  = _mm512_srai_epi32(_mm512_slli_epi32(d1, 31), 31);
            T[0][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[0][r], m_c, pc0, 0x78), _mm512_permutex2var_epi32(la0, ix_a, ha0), _mm512_permutex2var_epi32(lb0, ix_b, hb0), 0x96);
            T[1][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[1][r], m_c, pc1, 0x78), _mm512_permutex2var_epi32(la1, ix_a, ha1), _mm512_permutex2var_epi32(lb1, ix_b, hb1), 0x96);
            T[2][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[2][r], m_c, pc2, 0x78), _mm512_permutex2var_epi32(la2, ix_a, ha2), _mm512_permutex2var_epi32(lb2, ix_b, hb2), 0x96);
            T[3][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[3][r], m_c, pc3, 0x78), _mm512_permutex2var_epi32(la3, ix_a, ha3), _mm512_permutex2var_epi32(lb3, ix_b, hb3), 0x96);
        }
    } else if (sh0 <= 27) {
        int sh1 = sh0 + 5;
        int shc = 53 - sh0;
        for (r = 0; r < MC512_NROW_ZMM; r++) {
            __m512i d0 = Minv[w0][r];
            __m512i d1 = Minv[w0 + 1][r];
            __m512i ix_a = _mm512_and_si512(_mm512_srli_epi32(d0, sh0), m31);
            __m512i ix_b = (sh1 == 32)
                ? _mm512_and_si512(d1, m31)
                : _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi32(d0, sh1), _mm512_slli_epi32(d1, 32 - sh1)), m31);
            __m512i m_c  = _mm512_srai_epi32(_mm512_slli_epi32(d1, shc), 31);
            T[0][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[0][r], m_c, pc0, 0x78), _mm512_permutex2var_epi32(la0, ix_a, ha0), _mm512_permutex2var_epi32(lb0, ix_b, hb0), 0x96);
            T[1][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[1][r], m_c, pc1, 0x78), _mm512_permutex2var_epi32(la1, ix_a, ha1), _mm512_permutex2var_epi32(lb1, ix_b, hb1), 0x96);
            T[2][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[2][r], m_c, pc2, 0x78), _mm512_permutex2var_epi32(la2, ix_a, ha2), _mm512_permutex2var_epi32(lb2, ix_b, hb2), 0x96);
            T[3][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[3][r], m_c, pc3, 0x78), _mm512_permutex2var_epi32(la3, ix_a, ha3), _mm512_permutex2var_epi32(lb3, ix_b, hb3), 0x96);
        }
    } else {
        int sh1 = sh0 - 27;
        int shc = 53 - sh0;
        for (r = 0; r < MC512_NROW_ZMM; r++) {
            __m512i d0 = Minv[w0][r];
            __m512i d1 = Minv[w0 + 1][r];
            __m512i ix_a = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi32(d0, sh0), _mm512_slli_epi32(d1, 32 - sh0)), m31);
            __m512i ix_b = _mm512_and_si512(_mm512_srli_epi32(d1, sh1), m31);
            __m512i m_c  = _mm512_srai_epi32(_mm512_slli_epi32(d1, shc), 31);
            T[0][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[0][r], m_c, pc0, 0x78), _mm512_permutex2var_epi32(la0, ix_a, ha0), _mm512_permutex2var_epi32(lb0, ix_b, hb0), 0x96);
            T[1][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[1][r], m_c, pc1, 0x78), _mm512_permutex2var_epi32(la1, ix_a, ha1), _mm512_permutex2var_epi32(lb1, ix_b, hb1), 0x96);
            T[2][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[2][r], m_c, pc2, 0x78), _mm512_permutex2var_epi32(la2, ix_a, ha2), _mm512_permutex2var_epi32(lb2, ix_b, hb2), 0x96);
            T[3][r] = _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(T[3][r], m_c, pc3, 0x78), _mm512_permutex2var_epi32(la3, ix_a, ha3), _mm512_permutex2var_epi32(lb3, ix_b, hb3), 0x96);
        }
    }
}

static MC512_NOINLINE void mc512_m4rm_tail_apply(
    __m512i T[4][MC512_NROW_ZMM],
    const __m512i Minv[MC512_NDW_LEFT][MC512_NROW_ZMM],
    int w0, int sh, int blk_k, int nstripes,
    const __m512i l[4], const __m512i h[4])
{
    int r, s;
    const __m512i km = _mm512_set1_epi32((1 << blk_k) - 1);
    for (r = 0; r < MC512_NROW_ZMM; r++) {
        __m512i ix;
        if (sh + blk_k <= 32) {
            ix = _mm512_and_si512(_mm512_srli_epi32(Minv[w0][r], sh), km);
        } else {
            ix = _mm512_and_si512(
                _mm512_or_si512(_mm512_srli_epi32(Minv[w0][r], sh),
                                _mm512_slli_epi32(Minv[w0 + 1][r], 32 - sh)), km);
        }
        for (s = 0; s < nstripes; s++) {
            T[s][r] = _mm512_xor_si512(T[s][r], _mm512_permutex2var_epi32(l[s], ix, h[s]));
        }
    }
}

static MC512_NOINLINE void mc512_m4rm_4stripes(
    __m512i T[4][MC512_NROW_ZMM],
    const __m512i Minv[MC512_NDW_LEFT][MC512_NROW_ZMM],
    const __m512i R[4][MC512_NROW_ZMM],
    int nstripes)
{
    int s, j;
    const mc512_u32a *Rraw[4];
    memset(T, 0, (size_t)nstripes * MC512_NROW_ZMM * sizeof(__m512i));
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (s = 0; s < nstripes; s++) {
        Rraw[s] = (const mc512_u32a *)R[s];
    }

    j = 0;
    if (nstripes == 4) {
        __m512i ta_lo[4], ta_hi[4], tb_lo[4], tb_hi[4];
        for (; j + 11 <= PK_NROWS; j += 11) {
            int w0 = j >> 5;
            int sh0 = j & 31;
            for (s = 0; s < 4; s++) {
                mc512_build_m4ri_tbl5(Rraw[s][j+0], Rraw[s][j+1], Rraw[s][j+2], Rraw[s][j+3], Rraw[s][j+4], &ta_lo[s], &ta_hi[s]);
                mc512_build_m4ri_tbl5(Rraw[s][j+5], Rraw[s][j+6], Rraw[s][j+7], Rraw[s][j+8], Rraw[s][j+9], &tb_lo[s], &tb_hi[s]);
            }
            mc512_m4rm_4stripes_apply11(
                T, Minv, w0, sh0, ta_lo, ta_hi, tb_lo, tb_hi,
                Rraw[0][j+10], Rraw[1][j+10], Rraw[2][j+10], Rraw[3][j+10]);
        }
    }

    for (; j < PK_NROWS; j += 5) {
        int blk_k = PK_NROWS - j;
        if (blk_k > 5) blk_k = 5;
        int w0 = j >> 5;
        int sh = j & 31;
        __m512i l[4], h[4];
        for (s = 0; s < nstripes; s++) {
            uint32_t p0 = Rraw[s][j + 0];
            uint32_t p1 = (blk_k > 1) ? Rraw[s][j + 1] : 0;
            uint32_t p2 = (blk_k > 2) ? Rraw[s][j + 2] : 0;
            uint32_t p3 = (blk_k > 3) ? Rraw[s][j + 3] : 0;
            uint32_t p4 = (blk_k > 4) ? Rraw[s][j + 4] : 0;
            mc512_build_m4ri_tbl5(p0, p1, p2, p3, p4, &l[s], &h[s]);
        }
        mc512_m4rm_tail_apply(T, Minv, w0, sh, blk_k, nstripes, l, h);
    }
}

/* Generate 16 DWORD stripes (512 columns) from one ZMM block (prod_blk, consts_blk) */
static MC512_NOINLINE void mc512_gen_512col_stripes(
    __m512i dst[16][MC512_NROW_ZMM],
    const __m512i prod_init[GFBITS],
    const __m512i consts_blk[GFBITS])
{
    __m512i cur[GFBITS];
    __m512i row_buf[16];
    int i, k, r16 = 0, buf_fill = 0;

    mc512_vec512_copy(cur, prod_init);
    for (i = 0; i < SYS_T; i++) {
        if (i > 0) mc512_vec512_mul(cur, cur, consts_blk);
        for (k = 0; k < GFBITS; k++) {
            row_buf[buf_fill++] = cur[k];
            if (buf_fill == 16) {
                mc512_transpose_16x16_u32(row_buf);
                int c;
                for (c = 0; c < 16; c++) dst[c][r16] = row_buf[c];
                r16++;
                buf_fill = 0;
            }
        }
    }
}

/* ---- Main pk_gen entry point ---- */

#ifdef MCELIECE_F_VARIANT
static int mc512_pk_gen(unsigned char *pk, const unsigned char *irr, uint32_t *perm, int16_t *pi, uint64_t *pivots)
#else
static int mc512_pk_gen(unsigned char *pk, const unsigned char *irr, uint32_t *perm, int16_t *pi)
#endif
{
    int i, j, z, c, r;

    __m512i eval[MC512_FFT_NZMM][GFBITS];
    __m512i prod[MC512_FFT_NZMM][GFBITS];
    __m512i consts[MC512_FFT_NZMM][GFBITS];
    __m512i tmp[GFBITS];
    uint64_t list[1 << GFBITS];

    /* 1. Load Goppa polynomial irr and evaluate on all 2^m field elements via 512-bit FFT */
#if GFBITS == 12
    uint64_t sk_int[12];
    {
        uint16_t irr16[SYS_T + 1];
        for (i = 0; i < SYS_T; i++) irr16[i] = (uint16_t)(((uint16_t)irr[2 * i + 1] << 8) | irr[2 * i]) & GFMASK;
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
        for (i = 0; i < SYS_T; i++) irr16[i] = (uint16_t)(((uint16_t)irr[2 * i + 1] << 8) | irr[2 * i]) & GFMASK;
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

    /* 2. Montgomery batch inversion of eval[0..MC512_FFT_NZMM-1] in 512-bit ZMMs */
    mc512_vec512_copy(prod[0], eval[0]);
    for (i = 1; i < MC512_FFT_NZMM; i++) {
        mc512_vec512_mul(prod[i], prod[i - 1], eval[i]);
    }
    mc512_vec512_inv(tmp, prod[MC512_FFT_NZMM - 1]);
    for (i = MC512_FFT_NZMM - 2; i >= 0; i--) {
        mc512_vec512_mul(prod[i + 1], prod[i], tmp);
        mc512_vec512_mul(tmp, tmp, eval[i + 1]);
    }
    mc512_vec512_copy(prod[0], tmp);

    /* 3. De-bitslice, combine with perm, sort with standard SUPERCOP crypto_sort_int64, check duplicates */
    mc512_de_bitslicing(list, prod);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (i = 0; i < (1 << GFBITS); i++) {
        list[i] = (list[i] << GFBITS) | (uint64_t)i | (((uint64_t)perm[i]) << 31);
    }
    crypto_sort_int64((int64_t *)list, 1 << GFBITS);

    uint64_t dup_mask = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (i = 1; i < (1 << GFBITS); i++) {
        dup_mask |= mc_ct_mask_u64_zero((list[i - 1] >> 31) ^ (list[i] >> 31));
    }
    crypto_declassify(&dup_mask, sizeof(dup_mask));
    if (dup_mask != 0ULL) return -1;

    mc512_to_bitslicing_2x(consts, prod, list);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (i = 0; i < (1 << GFBITS); i++) {
        pi[i] = (int16_t)(list[i] & GFMASK);
    }

    /* 4. Phase 1: Build left matrix M (MC512_NDW_MAT stripes) and identity Minv (MC512_NDW_LEFT stripes) */
    __m512i M[MC512_NDW_MAT][MC512_NROW_ZMM];
    __m512i Minv[MC512_NDW_LEFT][MC512_NROW_ZMM];
    __m512i blk16[16][MC512_NROW_ZMM];

    int left_zmm_blocks = (MC512_NDW_MAT + 15) / 16;
    for (z = 0; z < left_zmm_blocks; z++) {
        mc512_gen_512col_stripes(blk16, prod[z], consts[z]);
        int dw_base = z * 16;
        int dw_lim = (dw_base + 16 <= MC512_NDW_MAT) ? 16 : (MC512_NDW_MAT - dw_base);
        for (c = 0; c < dw_lim; c++) {
            for (r = 0; r < MC512_NROW_ZMM; r++) {
                M[dw_base + c][r] = blk16[c][r];
            }
        }
    }

    /* Initialize Minv = I_{PK_NROWS} in 16-row DWORD stripe layout (contiguous per stripe, zero scatter) */
    memset(Minv, 0, sizeof(Minv));
    for (c = 0; c < MC512_NDW_LEFT; c++) {
        mc512_u32a *col = (mc512_u32a *)Minv[c];
        int base_r = c << 5;
        for (j = 0; j < 32; j++) {
            col[base_r + j] = 1u << j;
        }
    }

    /* Run CT-M4RI elimination on left matrix (+ mov_columns for f-variant) */
#ifdef MCELIECE_F_VARIANT
    if (mc512_m4ri_eliminate_range(M, Minv, 0, PK_NROWS - 32) != 0) return -1;
    if (mc512_mov_columns(M, pi, pivots) != 0) return -1;
    if (mc512_m4ri_eliminate_range(M, Minv, PK_NROWS - 32, PK_NROWS) != 0) return -1;

    /* Pack first 32 bits (DWORD 0) of every pk row from M[MC512_NDW_LEFT] (byte stores prevent vpscatterqd) */
    {
        const mc512_u32a *first_col = (const mc512_u32a *)M[MC512_NDW_LEFT];
        for (i = 0; i < PK_NROWS; i++) {
            uint32_t v = first_col[i];
            unsigned char *dst = pk + (size_t)i * PK_ROW_BYTES;
            dst[0] = (unsigned char)(v & 0xFFu);
            dst[1] = (unsigned char)((v >> 8) & 0xFFu);
            dst[2] = (unsigned char)((v >> 16) & 0xFFu);
            dst[3] = (unsigned char)((v >> 24) & 0xFFu);
        }
    }
#else
    if (mc512_m4ri_eliminate_range(M, Minv, 0, PK_NROWS) != 0) return -1;
#endif

    /* 5. Phase 2: Stream remaining right-side columns through L1-resident M4RM (4 stripes = 128 cols at a time) */
    int dw_pk_start = MC512_NDW_MAT; /* first DWORD column not yet written to pk */
    int z_first = dw_pk_start >> 4;
    int z_last = (MC512_NDW_TOT + 15) >> 4;

    __m512i R4[4][MC512_NROW_ZMM];
    __m512i T4[4][MC512_NROW_ZMM];

    for (z = z_first; z < z_last; z++) {
        /* blk16 already holds z == left_zmm_blocks - 1 == z_first from Phase 1! */
        if (z != left_zmm_blocks - 1) {
            mc512_gen_512col_stripes(blk16, prod[z], consts[z]);
        }
        int dw_base = z * 16;
        int c_lo = (dw_base < dw_pk_start) ? (dw_pk_start - dw_base) : 0;
        int c_hi = (dw_base + 16 <= MC512_NDW_TOT) ? 16 : (MC512_NDW_TOT - dw_base);

        for (c = c_lo; c < c_hi; c += 4) {
            int nst = c_hi - c;
            if (nst > 4) nst = 4;
            int s;
            for (s = 0; s < nst; s++) {
                for (r = 0; r < MC512_NROW_ZMM; r++) R4[s][r] = blk16[c + s][r];
            }
            mc512_m4rm_4stripes(T4, Minv, R4, nst);

            /* Write computed DWORD stripes directly into row-major pk (4x16 transpose -> 16B stores when nst==4!) */
            size_t col_byte_off = (size_t)((dw_base + c) - MC512_NDW_LEFT) * 4u;
            if (nst == 4) {
                unsigned char *dst_base = pk + col_byte_off;
                for (r = 0; r < MC512_NROW_ZMM; r++) {
                    /* Transpose 4 ZMMs (each 16 rows x 1 DWORD) -> 16 rows x 4 DWORDs (16B each)! */
                    __m512i a0 = _mm512_unpacklo_epi32(T4[0][r], T4[1][r]);
                    __m512i a1 = _mm512_unpackhi_epi32(T4[0][r], T4[1][r]);
                    __m512i b0 = _mm512_unpacklo_epi32(T4[2][r], T4[3][r]);
                    __m512i b1 = _mm512_unpackhi_epi32(T4[2][r], T4[3][r]);
                    __m512i r0 = _mm512_unpacklo_epi64(a0, b0); /* rows 0, 4, 8, 12 */
                    __m512i r1 = _mm512_unpackhi_epi64(a0, b0); /* rows 1, 5, 9, 13 */
                    __m512i r2 = _mm512_unpacklo_epi64(a1, b1); /* rows 2, 6, 10, 14 */
                    __m512i r3 = _mm512_unpackhi_epi64(a1, b1); /* rows 3, 7, 11, 15 */
                    unsigned char *d = dst_base + (size_t)(r * 16) * PK_ROW_BYTES;
                    _mm_storeu_si128((__m128i *)(d +  0 * PK_ROW_BYTES), _mm512_castsi512_si128(r0));
                    _mm_storeu_si128((__m128i *)(d +  1 * PK_ROW_BYTES), _mm512_castsi512_si128(r1));
                    _mm_storeu_si128((__m128i *)(d +  2 * PK_ROW_BYTES), _mm512_castsi512_si128(r2));
                    _mm_storeu_si128((__m128i *)(d +  3 * PK_ROW_BYTES), _mm512_castsi512_si128(r3));
                    _mm_storeu_si128((__m128i *)(d +  4 * PK_ROW_BYTES), _mm512_extracti32x4_epi32(r0, 1));
                    _mm_storeu_si128((__m128i *)(d +  5 * PK_ROW_BYTES), _mm512_extracti32x4_epi32(r1, 1));
                    _mm_storeu_si128((__m128i *)(d +  6 * PK_ROW_BYTES), _mm512_extracti32x4_epi32(r2, 1));
                    _mm_storeu_si128((__m128i *)(d +  7 * PK_ROW_BYTES), _mm512_extracti32x4_epi32(r3, 1));
                    _mm_storeu_si128((__m128i *)(d +  8 * PK_ROW_BYTES), _mm512_extracti32x4_epi32(r0, 2));
                    _mm_storeu_si128((__m128i *)(d +  9 * PK_ROW_BYTES), _mm512_extracti32x4_epi32(r1, 2));
                    _mm_storeu_si128((__m128i *)(d + 10 * PK_ROW_BYTES), _mm512_extracti32x4_epi32(r2, 2));
                    _mm_storeu_si128((__m128i *)(d + 11 * PK_ROW_BYTES), _mm512_extracti32x4_epi32(r3, 2));
                    _mm_storeu_si128((__m128i *)(d + 12 * PK_ROW_BYTES), _mm512_extracti32x4_epi32(r0, 3));
                    _mm_storeu_si128((__m128i *)(d + 13 * PK_ROW_BYTES), _mm512_extracti32x4_epi32(r1, 3));
                    _mm_storeu_si128((__m128i *)(d + 14 * PK_ROW_BYTES), _mm512_extracti32x4_epi32(r2, 3));
                    _mm_storeu_si128((__m128i *)(d + 15 * PK_ROW_BYTES), _mm512_extracti32x4_epi32(r3, 3));
                }
            } else {
                for (s = 0; s < nst; s++) {
                    const mc512_u32a *col_u32 = (const mc512_u32a *)T4[s];
                    unsigned char *dst = pk + col_byte_off + (size_t)s * 4u;
                    for (i = 0; i < PK_NROWS; i++) {
                        uint32_t v = col_u32[i];
                        unsigned char *p = dst + (size_t)i * PK_ROW_BYTES;
                        p[0] = (unsigned char)(v & 0xFFu);
                        p[1] = (unsigned char)((v >> 8) & 0xFFu);
                        p[2] = (unsigned char)((v >> 16) & 0xFFu);
                        p[3] = (unsigned char)((v >> 24) & 0xFFu);
                    }
                }
            }
        }
    }

    return 0;
}

#endif /* MCELIECE_PKGEN_AVX512_H */
