/*
 * Vectorized AVX-512 Niederreiter Encryption:
 *  - ZMM-parallel constant-time gen_e (vpcmpeqw / vpsllvq bit-scatter, zero secret memory indices)
 *  - 16-row register-blocked vpternlogq (0x78) syndrome with ZMM tree horizontal parity reduction.
 */
#ifndef MCELIECE_ENCRYPT_AVX512_H
#define MCELIECE_ENCRYPT_AVX512_H

#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include "params.h"
#include "randombytes.h"
#include "crypto_declassify.h"
#include "avx512_sort.h"
#include "mceliece_gf_vec512.h"

#define MC512_E_NZMM ((SYS_N + 511) / 512) /* 7 for 3488, 14 for 6688 */

static MC512_NOINLINE void mc512_gen_e_sort_ind(uint16_t ind[SYS_T]) {
#if SYS_T == 64
    __m512i v0 = _mm512_loadu_si512((const __m512i *)(ind + 0));
    __m512i v1 = _mm512_loadu_si512((const __m512i *)(ind + 32));
    mc512_sort_u16_64(&v0, &v1);
    _mm512_storeu_si512((__m512i *)(ind + 0), v0);
    _mm512_storeu_si512((__m512i *)(ind + 32), v1);
#elif SYS_T == 128
    __m512i v[4];
    v[0] = _mm512_loadu_si512((const __m512i *)(ind + 0));
    v[1] = _mm512_loadu_si512((const __m512i *)(ind + 32));
    v[2] = _mm512_loadu_si512((const __m512i *)(ind + 64));
    v[3] = _mm512_loadu_si512((const __m512i *)(ind + 96));
    mc512_sort_u16_128(v);
    _mm512_storeu_si512((__m512i *)(ind + 0), v[0]);
    _mm512_storeu_si512((__m512i *)(ind + 32), v[1]);
    _mm512_storeu_si512((__m512i *)(ind + 64), v[2]);
    _mm512_storeu_si512((__m512i *)(ind + 96), v[3]);
#endif
}

static MC512_NOINLINE void mc512_gen_e_mask_nums(uint16_t nums[SYS_T * 2], const unsigned char rand_bytes[SYS_T * 2 * 2]) {
    const __m512i gf_mask = _mm512_set1_epi16((short)GFMASK);
    int i;
    for (i = 0; i < SYS_T * 2; i += 32) {
        __m512i v = _mm512_loadu_si512((const __m512i *)(rand_bytes + 2 * i));
        _mm512_storeu_si512((__m512i *)(nums + i), _mm512_and_si512(v, gf_mask));
    }
}

static MC512_NOINLINE uint32_t mc512_gen_e_check_dup(const uint16_t ind[SYS_T]) {
    uint32_t dup = 0;
    int i;
    const __m512i sh1 = MC512_SETR_EPI16(
         1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,
        17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,31);
    for (i = 0; i < SYS_T; i += 32) {
        __m512i cur = _mm512_loadu_si512((const __m512i *)(ind + i));
        __m512i nxt = _mm512_permutexvar_epi16(sh1, cur);
        __mmask32 eq = _mm512_cmpeq_epi16_mask(cur, nxt) & 0x7FFFFFFFu;
        dup |= (uint32_t)eq;
        if (i + 32 < SYS_T) {
            uint16_t eq_bdy = mc_ct_mask_u16_zero((uint16_t)(ind[i + 31] ^ ind[i + 32]));
            dup |= (uint32_t)eq_bdy;
        }
    }
    return dup;
}

static MC512_NOINLINE void mc512_gen_e_scatter_half(unsigned char *e_buf, const uint16_t word_idx[SYS_T],
                                                    const uint64_t bit_mask[SYS_T], int z_start, int z_count) {
    __m512i e_zmm[7];
    int i, z;
    for (z = 0; z < z_count; z++) e_zmm[z] = _mm512_setzero_si512();
    const __m512i lane8_base = _mm512_setr_epi64(
        (long long)(z_start * 8 + 0), (long long)(z_start * 8 + 1),
        (long long)(z_start * 8 + 2), (long long)(z_start * 8 + 3),
        (long long)(z_start * 8 + 4), (long long)(z_start * 8 + 5),
        (long long)(z_start * 8 + 6), (long long)(z_start * 8 + 7));
    const __m512i step8 = _mm512_set1_epi64(8);
    for (i = 0; i < SYS_T; i++) {
        __m512i vw = _mm512_set1_epi64((long long)word_idx[i]);
        __m512i vb = _mm512_set1_epi64((long long)bit_mask[i]);
        __m512i lid = lane8_base;
        for (z = 0; z < z_count; z++) {
            __mmask8 m = _mm512_cmpeq_epi64_mask(vw, lid);
            e_zmm[z] = _mm512_mask_or_epi64(e_zmm[z], m, e_zmm[z], vb);
            lid = _mm512_add_epi64(lid, step8);
        }
    }
    for (z = 0; z < z_count; z++) {
        _mm512_storeu_si512((__m512i *)(e_buf + 64 * (z_start + z)), e_zmm[z]);
    }
}

static MC512_NOINLINE void mc512_gen_e_scatter(unsigned char *e, const uint16_t ind[SYS_T]) {
    uint16_t word_idx[SYS_T] __attribute__((aligned(64)));
    uint64_t bit_mask[SYS_T] __attribute__((aligned(64)));
    const __m512i one64 = _mm512_set1_epi64(1);
    const __m512i mask63 = _mm512_set1_epi64(63);
    int i;

    for (i = 0; i < SYS_T; i += 8) {
        __m128i idx8_16 = _mm_loadu_si128((const __m128i *)(ind + i));
        __m128i w8_16 = _mm_srli_epi16(idx8_16, 6);
        _mm_storeu_si128((__m128i *)(word_idx + i), w8_16);
        __m512i idx8_64 = _mm512_cvtepu16_epi64(idx8_16);
        __m512i bm = _mm512_sllv_epi64(one64, _mm512_and_si512(idx8_64, mask63));
        _mm512_storeu_si512((__m512i *)(bit_mask + i), bm);
    }

    unsigned char e_buf[MC512_E_NZMM * 64] __attribute__((aligned(64)));
    mc512_gen_e_scatter_half(e_buf, word_idx, bit_mask, 0, 7);
#if MC512_E_NZMM == 14
    mc512_gen_e_scatter_half(e_buf, word_idx, bit_mask, 7, 7);
#endif
    memcpy(e, e_buf, SYS_N / 8);
}

/* Constant-time ZMM-parallel error vector generation of weight SYS_T */
static MC512_NOINLINE void mc512_gen_e(unsigned char *e) {
    unsigned char rand_bytes[SYS_T * 2 * 2];
    uint16_t nums[SYS_T * 2];
    uint16_t ind[SYS_T] __attribute__((aligned(64)));
    int i, count;

    while (1) {
        randombytes(rand_bytes, sizeof(rand_bytes));
        mc512_gen_e_mask_nums(nums, rand_bytes);

        /* Exact same rejection order as SUPERCOP encrypt.c (declassified < SYS_N check) */
        count = 0;
        for (i = 0; i < SYS_T * 2 && count < SYS_T; i++) {
            uint16_t lt = mc_ct_mask_u16_lt(nums[i], SYS_N);
            crypto_declassify(&lt, sizeof(lt));
            if (lt != 0u) {
                ind[count++] = nums[i];
            }
        }
        if (count < SYS_T) continue;

        /* Sort SYS_T uint16_t indices purely in ZMM registers and check duplicates */
        mc512_gen_e_sort_ind(ind);

        uint32_t dup = mc512_gen_e_check_dup(ind);
        crypto_declassify(&dup, sizeof(dup));
        if (dup == 0u) break;
    }

    mc512_gen_e_scatter(e, ind);
}

/* Horizontal parity reduction of 16 ZMM accumulators t[0..15] -> 16-bit bitmask */
static inline uint16_t mc512_hparity_16zmm(const __m512i t[16]) {
    __m512i u[8];
    __m128i x[8];
    int i;
    for (i = 0; i < 8; i++) {
        u[i] = _mm512_xor_si512(_mm512_unpacklo_epi64(t[2 * i], t[2 * i + 1]),
                                _mm512_unpackhi_epi64(t[2 * i], t[2 * i + 1]));
    }
    for (i = 0; i < 8; i++) {
        __m256i y = _mm256_xor_si256(_mm512_castsi512_si256(u[i]), _mm512_extracti64x4_epi64(u[i], 1));
        x[i] = _mm_xor_si128(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
    }
    __m512i q0 = _mm512_inserti32x4(
        _mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(x[0]), x[1], 1), x[2], 2), x[3], 3);
    __m512i q1 = _mm512_inserti32x4(
        _mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(x[4]), x[5], 1), x[6], 2), x[7], 3);
    __m256i d0 = _mm512_cvtepi64_epi32(_mm512_xor_si512(q0, _mm512_srli_epi64(q0, 32)));
    __m256i d1 = _mm512_cvtepi64_epi32(_mm512_xor_si512(q1, _mm512_srli_epi64(q1, 32)));
    __m512i z = _mm512_shuffle_i64x2(_mm512_castsi256_si512(d0), _mm512_castsi256_si512(d1), 0x44);
    z = _mm512_xor_si512(z, _mm512_srli_epi32(z, 16));
    z = _mm512_xor_si512(z, _mm512_srli_epi32(z, 8));
    z = _mm512_xor_si512(z, _mm512_srli_epi32(z, 4));
    z = _mm512_xor_si512(z, _mm512_srli_epi32(z, 2));
    z = _mm512_xor_si512(z, _mm512_srli_epi32(z, 1));
    return (uint16_t)_mm512_test_epi32_mask(z, _mm512_set1_epi32(1));
}

/* 16-row register-blocked AVX-512 syndrome: s = [I | pk] * e (zero stack spills!) */
static MC512_NOINLINE void mc512_syndrome(unsigned char *s, const unsigned char *pk, const unsigned char *e) {
    const unsigned char *e_ptr = e + SYND_BYTES;
    int row;

    memcpy(s, e, SYND_BYTES);

#if PK_ROW_BYTES == 340
    static const uint32_t tail_mask_340[16] __attribute__((aligned(64))) = {
        0,0,0,0, 0,0,0,0, 0,0,0, 0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu
    };
    const __m512i ew0 = _mm512_loadu_si512((const __m512i *)(e_ptr + 0));
    const __m512i ew1 = _mm512_loadu_si512((const __m512i *)(e_ptr + 64));
    const __m512i ew2 = _mm512_loadu_si512((const __m512i *)(e_ptr + 128));
    const __m512i ew3 = _mm512_loadu_si512((const __m512i *)(e_ptr + 192));
    const __m512i ew4 = _mm512_loadu_si512((const __m512i *)(e_ptr + 256));
    const __m512i ew5 = _mm512_and_si512(
        _mm512_loadu_si512((const __m512i *)(e_ptr + 276)),
        _mm512_load_si512((const __m512i *)tail_mask_340));
#define MC512_SYND_ACC(treg, rowptr) do { \
    __m512i _t = _mm512_and_si512(_mm512_loadu_si512((const __m512i *)((rowptr) + 0)), ew0); \
    _t = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 64)), ew1, 0x78); \
    _t = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 128)), ew2, 0x78); \
    _t = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 192)), ew3, 0x78); \
    _t = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 256)), ew4, 0x78); \
    (treg) = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 276)), ew5, 0x78); \
} while (0)
#elif PK_ROW_BYTES == 628
    static const uint32_t tail_mask_628[16] __attribute__((aligned(64))) = {
        0,0,0, 0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,
        0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu
    };
    const __m512i ew0 = _mm512_loadu_si512((const __m512i *)(e_ptr + 0));
    const __m512i ew1 = _mm512_loadu_si512((const __m512i *)(e_ptr + 64));
    const __m512i ew2 = _mm512_loadu_si512((const __m512i *)(e_ptr + 128));
    const __m512i ew3 = _mm512_loadu_si512((const __m512i *)(e_ptr + 192));
    const __m512i ew4 = _mm512_loadu_si512((const __m512i *)(e_ptr + 256));
    const __m512i ew5 = _mm512_loadu_si512((const __m512i *)(e_ptr + 320));
    const __m512i ew6 = _mm512_loadu_si512((const __m512i *)(e_ptr + 384));
    const __m512i ew7 = _mm512_loadu_si512((const __m512i *)(e_ptr + 448));
    const __m512i ew8 = _mm512_loadu_si512((const __m512i *)(e_ptr + 512));
    const __m512i ew9 = _mm512_and_si512(
        _mm512_loadu_si512((const __m512i *)(e_ptr + 564)),
        _mm512_load_si512((const __m512i *)tail_mask_628));
#define MC512_SYND_ACC(treg, rowptr) do { \
    __m512i _t = _mm512_and_si512(_mm512_loadu_si512((const __m512i *)((rowptr) + 0)), ew0); \
    _t = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 64)), ew1, 0x78); \
    _t = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 128)), ew2, 0x78); \
    _t = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 192)), ew3, 0x78); \
    _t = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 256)), ew4, 0x78); \
    _t = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 320)), ew5, 0x78); \
    _t = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 384)), ew6, 0x78); \
    _t = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 448)), ew7, 0x78); \
    _t = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 512)), ew8, 0x78); \
    (treg) = _mm512_ternarylogic_epi64(_t, _mm512_loadu_si512((const __m512i *)((rowptr) + 564)), ew9, 0x78); \
} while (0)
#else
#error "Unsupported PK_ROW_BYTES"
#endif

    for (row = 0; row < PK_NROWS; row += 16) {
        const unsigned char *p = pk + (size_t)row * PK_ROW_BYTES;
        __m512i t[16];
        MC512_SYND_ACC(t[0],  p +  0 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[1],  p +  1 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[2],  p +  2 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[3],  p +  3 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[4],  p +  4 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[5],  p +  5 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[6],  p +  6 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[7],  p +  7 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[8],  p +  8 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[9],  p +  9 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[10], p + 10 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[11], p + 11 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[12], p + 12 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[13], p + 13 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[14], p + 14 * PK_ROW_BYTES);
        MC512_SYND_ACC(t[15], p + 15 * PK_ROW_BYTES);
        uint16_t bits16 = mc512_hparity_16zmm(t);
        s[(row >> 3) + 0] ^= (unsigned char)(bits16 & 0xFFu);
        s[(row >> 3) + 1] ^= (unsigned char)(bits16 >> 8);
    }
#undef MC512_SYND_ACC
}

static void mc512_pke_encrypt(unsigned char *s, const unsigned char *pk, unsigned char *e) {
    mc512_gen_e(e);
    mc512_syndrome(s, pk, e);
}

#endif /* MCELIECE_ENCRYPT_AVX512_H */
