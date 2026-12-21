#!/usr/bin/env python3
"""Run REAL Valgrind TIMECOP (VALGRIND_MAKE_MEM_UNDEFINED on randombytes & sk,
VALGRIND_MAKE_MEM_DEFINED on crypto_declassify) across all 4 Classic McEliece AVX-512
and/or ARM64 NEON parameter sets: keypair, enc, dec (valid + 3x implicit-reject tampered),
plus a negative control proving Valgrind catches missing crypto_declassify calls.

Note: Valgrind <= 3.22 does not decode x86-64 AVX-512 EVEX (0x62) opcodes. With --simde
(default for x86_64), the exact unmodified mceliece*/avx512/*.c (or mceliece*/neon/*.c)
sources are compiled against SIMDe (<simde/x86/avx512.h> or <simde/arm/neon.h>) to pure
x86-64/SSE2/AVX2 instructions that Valgrind Memcheck executes natively with full bit-accurate
taint propagation across every C branch and memory address.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

from verify_kat_checksum import resolve_ref_src, run

PARAMS = ["mceliece348864", "mceliece348864f", "mceliece6688128", "mceliece6688128f"]

SIMDE_IMMINTRIN_H = r"""
#ifndef SIMDE_WRAP_IMMINTRIN_H
#define SIMDE_WRAP_IMMINTRIN_H
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <stdint.h>
#include <string.h>
#include <simde/x86/avx512.h>
#include <simde/x86/avx2.h>
#include <simde/x86/sse4.2.h>
#ifndef __mmask8
typedef simde__mmask8  __mmask8;
typedef simde__mmask16 __mmask16;
typedef simde__mmask32 __mmask32;
typedef simde__mmask64 __mmask64;
#endif

static inline uint32_t tc_ct_eq_u32(uint32_t a, uint32_t b) {
    uint32_t x = a ^ b;
    uint32_t nz = (x | (0u - x)) >> 31;
    return nz - 1u; /* ~0u if a == b else 0 */
}
static inline uint64_t tc_ct_eq_u64(uint64_t a, uint64_t b) {
    uint64_t x = a ^ b;
    uint64_t nz = (x | (0ULL - x)) >> 63;
    return nz - 1ULL;
}
static inline uint64_t tc_tern64(uint64_t a, uint64_t b, uint64_t c, int imm8) {
    uint64_t r = 0;
    if (imm8 & 0x01) r |= (~a & ~b & ~c);
    if (imm8 & 0x02) r |= (~a & ~b &  c);
    if (imm8 & 0x04) r |= (~a &  b & ~c);
    if (imm8 & 0x08) r |= (~a &  b &  c);
    if (imm8 & 0x10) r |= ( a & ~b & ~c);
    if (imm8 & 0x20) r |= ( a & ~b &  c);
    if (imm8 & 0x40) r |= ( a &  b & ~c);
    if (imm8 & 0x80) r |= ( a &  b &  c);
    return r;
}

#undef _mm512_ternarylogic_epi64
#define _mm512_ternarylogic_epi64(a, b, c, imm) tc_mm512_tern64((a), (b), (c), (imm))
static inline __m512i tc_mm512_tern64(__m512i a, __m512i b, __m512i c, int imm) {
    uint64_t av[8], bv[8], cv[8], rv[8];
    memcpy(av, &a, 64); memcpy(bv, &b, 64); memcpy(cv, &c, 64);
    for (int i = 0; i < 8; i++) rv[i] = tc_tern64(av[i], bv[i], cv[i], imm);
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_ternarylogic_epi32
#define _mm512_ternarylogic_epi32(a, b, c, imm) tc_mm512_tern64((a), (b), (c), (imm))

#undef _mm256_ternarylogic_epi64
#define _mm256_ternarylogic_epi64(a, b, c, imm) tc_mm256_tern64((a), (b), (c), (imm))
static inline __m256i tc_mm256_tern64(__m256i a, __m256i b, __m256i c, int imm) {
    uint64_t av[4], bv[4], cv[4], rv[4];
    memcpy(av, &a, 32); memcpy(bv, &b, 32); memcpy(cv, &c, 32);
    for (int i = 0; i < 4; i++) rv[i] = tc_tern64(av[i], bv[i], cv[i], imm);
    __m256i r; memcpy(&r, rv, 32); return r;
}
#undef _mm256_ternarylogic_epi32
#define _mm256_ternarylogic_epi32(a, b, c, imm) tc_mm256_tern64((a), (b), (c), (imm))

#undef _mm_ternarylogic_epi64
#define _mm_ternarylogic_epi64(a, b, c, imm) tc_mm128_tern64((a), (b), (c), (imm))
static inline __m128i tc_mm128_tern64(__m128i a, __m128i b, __m128i c, int imm) {
    uint64_t av[2], bv[2], cv[2], rv[2];
    memcpy(av, &a, 16); memcpy(bv, &b, 16); memcpy(cv, &c, 16);
    for (int i = 0; i < 2; i++) rv[i] = tc_tern64(av[i], bv[i], cv[i], imm);
    __m128i r; memcpy(&r, rv, 16); return r;
}

/* Branchless CT in-register crossbars (models exact hardware constant-time vpermi2/vperm/vpshufb) */
#undef _mm512_permutex2var_epi16
#define _mm512_permutex2var_epi16 tc_mm512_permutex2var_epi16
static inline __m512i tc_mm512_permutex2var_epi16(__m512i a, __m512i idx, __m512i b) {
    uint16_t av[32], bv[32], iv[32], rv[32];
    memcpy(av, &a, 64); memcpy(bv, &b, 64); memcpy(iv, &idx, 64);
    for (int i = 0; i < 32; i++) {
        uint32_t k = iv[i] & 63u;
        uint32_t acc = 0;
        for (uint32_t j = 0; j < 32; j++) {
            acc |= (av[j] & tc_ct_eq_u32(k, j)) | (bv[j] & tc_ct_eq_u32(k, j + 32u));
        }
        rv[i] = (uint16_t)acc;
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}

#undef _mm512_permutex2var_epi32
#define _mm512_permutex2var_epi32 tc_mm512_permutex2var_epi32
static inline __m512i tc_mm512_permutex2var_epi32(__m512i a, __m512i idx, __m512i b) {
    uint32_t av[16], bv[16], iv[16], rv[16];
    memcpy(av, &a, 64); memcpy(bv, &b, 64); memcpy(iv, &idx, 64);
    for (int i = 0; i < 16; i++) {
        uint32_t k = iv[i] & 31u;
        uint32_t acc = 0;
        for (uint32_t j = 0; j < 16; j++) {
            acc |= (av[j] & tc_ct_eq_u32(k, j)) | (bv[j] & tc_ct_eq_u32(k, j + 16u));
        }
        rv[i] = acc;
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}

#undef _mm512_permutex2var_epi64
#define _mm512_permutex2var_epi64 tc_mm512_permutex2var_epi64
static inline __m512i tc_mm512_permutex2var_epi64(__m512i a, __m512i idx, __m512i b) {
    uint64_t av[8], bv[8], iv[8], rv[8];
    memcpy(av, &a, 64); memcpy(bv, &b, 64); memcpy(iv, &idx, 64);
    for (int i = 0; i < 8; i++) {
        uint32_t k = (uint32_t)(iv[i] & 15u);
        uint64_t acc = 0;
        for (uint32_t j = 0; j < 8; j++) {
            acc |= (av[j] & tc_ct_eq_u64(k, j)) | (bv[j] & tc_ct_eq_u64(k, j + 8u));
        }
        rv[i] = acc;
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}

#undef _mm512_permutexvar_epi16
#define _mm512_permutexvar_epi16 tc_mm512_permutexvar_epi16
static inline __m512i tc_mm512_permutexvar_epi16(__m512i idx, __m512i a) {
    uint16_t av[32], iv[32], rv[32];
    memcpy(av, &a, 64); memcpy(iv, &idx, 64);
    for (int i = 0; i < 32; i++) {
        uint32_t k = iv[i] & 31u;
        uint32_t acc = 0;
        for (uint32_t j = 0; j < 32; j++) acc |= av[j] & tc_ct_eq_u32(k, j);
        rv[i] = (uint16_t)acc;
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}

#undef _mm512_permutexvar_epi32
#define _mm512_permutexvar_epi32 tc_mm512_permutexvar_epi32
static inline __m512i tc_mm512_permutexvar_epi32(__m512i idx, __m512i a) {
    uint32_t av[16], iv[16], rv[16];
    memcpy(av, &a, 64); memcpy(iv, &idx, 64);
    for (int i = 0; i < 16; i++) {
        uint32_t k = iv[i] & 15u;
        uint32_t acc = 0;
        for (uint32_t j = 0; j < 16; j++) acc |= av[j] & tc_ct_eq_u32(k, j);
        rv[i] = acc;
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}

#undef _mm512_permutexvar_epi64
#define _mm512_permutexvar_epi64 tc_mm512_permutexvar_epi64
static inline __m512i tc_mm512_permutexvar_epi64(__m512i idx, __m512i a) {
    uint64_t av[8], iv[8], rv[8];
    memcpy(av, &a, 64); memcpy(iv, &idx, 64);
    for (int i = 0; i < 8; i++) {
        uint32_t k = (uint32_t)(iv[i] & 7u);
        uint64_t acc = 0;
        for (uint32_t j = 0; j < 8; j++) acc |= av[j] & tc_ct_eq_u64(k, j);
        rv[i] = acc;
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}

#undef _mm512_shuffle_epi8
#define _mm512_shuffle_epi8 tc_mm512_shuffle_epi8
static inline __m512i tc_mm512_shuffle_epi8(__m512i a, __m512i b) {
    uint8_t av[64], bv[64], rv[64];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int lane = 0; lane < 4; lane++) {
        for (int i = 0; i < 16; i++) {
            uint32_t ctl = bv[16 * lane + i];
            uint32_t zero_m = (uint32_t)((int32_t)(ctl << 24) >> 31); /* ~0 if bit7 set */
            uint32_t k = ctl & 15u;
            uint32_t acc = 0;
            for (uint32_t j = 0; j < 16; j++) acc |= av[16 * lane + j] & tc_ct_eq_u32(k, j);
            rv[16 * lane + i] = (uint8_t)(acc & ~zero_m);
        }
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}

/* Branchless CT min/max/cmpeq/test/mask ops */
#undef _mm512_min_epu16
#define _mm512_min_epu16 tc_mm512_min_epu16
static inline __m512i tc_mm512_min_epu16(__m512i a, __m512i b) {
    uint16_t av[32], bv[32], rv[32];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int i = 0; i < 32; i++) {
        uint32_t lt = ((uint32_t)av[i] - (uint32_t)bv[i]) >> 31;
        uint16_t m = (uint16_t)(0u - lt);
        rv[i] = (uint16_t)((av[i] & m) | (bv[i] & ~m));
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_max_epu16
#define _mm512_max_epu16 tc_mm512_max_epu16
static inline __m512i tc_mm512_max_epu16(__m512i a, __m512i b) {
    uint16_t av[32], bv[32], rv[32];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int i = 0; i < 32; i++) {
        uint32_t lt = ((uint32_t)av[i] - (uint32_t)bv[i]) >> 31;
        uint16_t m = (uint16_t)(0u - lt);
        rv[i] = (uint16_t)((bv[i] & m) | (av[i] & ~m));
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_min_epi32
#define _mm512_min_epi32 tc_mm512_min_epi32
static inline __m512i tc_mm512_min_epi32(__m512i a, __m512i b) {
    int32_t av[16], bv[16], rv[16];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int i = 0; i < 16; i++) {
        uint64_t diff = (uint64_t)(int64_t)av[i] - (uint64_t)(int64_t)bv[i];
        uint32_t m = (uint32_t)(0u - (uint32_t)(diff >> 63));
        rv[i] = (int32_t)(((uint32_t)av[i] & m) | ((uint32_t)bv[i] & ~m));
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_max_epi32
#define _mm512_max_epi32 tc_mm512_max_epi32
static inline __m512i tc_mm512_max_epi32(__m512i a, __m512i b) {
    int32_t av[16], bv[16], rv[16];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int i = 0; i < 16; i++) {
        uint64_t diff = (uint64_t)(int64_t)av[i] - (uint64_t)(int64_t)bv[i];
        uint32_t m = (uint32_t)(0u - (uint32_t)(diff >> 63));
        rv[i] = (int32_t)(((uint32_t)bv[i] & m) | ((uint32_t)av[i] & ~m));
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_min_epi64
#define _mm512_min_epi64 tc_mm512_min_epi64
static inline __m512i tc_mm512_min_epi64(__m512i a, __m512i b) {
    int64_t av[8], bv[8], rv[8];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int i = 0; i < 8; i++) {
        uint64_t ua = (uint64_t)av[i] ^ (1ULL << 63);
        uint64_t ub = (uint64_t)bv[i] ^ (1ULL << 63);
        uint64_t borrow = ((~ua & ub) | ((~(ua ^ ub)) & (ua - ub))) >> 63;
        uint64_t m = 0ULL - borrow;
        rv[i] = (int64_t)(((uint64_t)av[i] & m) | ((uint64_t)bv[i] & ~m));
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_max_epi64
#define _mm512_max_epi64 tc_mm512_max_epi64
static inline __m512i tc_mm512_max_epi64(__m512i a, __m512i b) {
    int64_t av[8], bv[8], rv[8];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int i = 0; i < 8; i++) {
        uint64_t ua = (uint64_t)av[i] ^ (1ULL << 63);
        uint64_t ub = (uint64_t)bv[i] ^ (1ULL << 63);
        uint64_t borrow = ((~ua & ub) | ((~(ua ^ ub)) & (ua - ub))) >> 63;
        uint64_t m = 0ULL - borrow;
        rv[i] = (int64_t)(((uint64_t)bv[i] & m) | ((uint64_t)av[i] & ~m));
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}

#undef _mm512_cmpeq_epi16_mask
#define _mm512_cmpeq_epi16_mask tc_mm512_cmpeq_epi16_mask
static inline __mmask32 tc_mm512_cmpeq_epi16_mask(__m512i a, __m512i b) {
    uint16_t av[32], bv[32];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    uint32_t m = 0;
    for (int i = 0; i < 32; i++) m |= (tc_ct_eq_u32(av[i], bv[i]) & 1u) << i;
    return (__mmask32)m;
}
#undef _mm512_cmpeq_epi64_mask
#define _mm512_cmpeq_epi64_mask tc_mm512_cmpeq_epi64_mask
static inline __mmask8 tc_mm512_cmpeq_epi64_mask(__m512i a, __m512i b) {
    uint64_t av[8], bv[8];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    uint32_t m = 0;
    for (int i = 0; i < 8; i++) m |= (uint32_t)(tc_ct_eq_u64(av[i], bv[i]) & 1ULL) << i;
    return (__mmask8)m;
}
#undef _mm512_test_epi16_mask
#define _mm512_test_epi16_mask tc_mm512_test_epi16_mask
static inline __mmask32 tc_mm512_test_epi16_mask(__m512i a, __m512i b) {
    uint16_t av[32], bv[32];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    uint32_t m = 0;
    for (int i = 0; i < 32; i++) {
        uint32_t x = av[i] & bv[i];
        m |= ((x | (0u - x)) >> 31) << i;
    }
    return (__mmask32)m;
}
#undef _mm512_test_epi32_mask
#define _mm512_test_epi32_mask tc_mm512_test_epi32_mask
static inline __mmask16 tc_mm512_test_epi32_mask(__m512i a, __m512i b) {
    uint32_t av[16], bv[16];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    uint32_t m = 0;
    for (int i = 0; i < 16; i++) {
        uint32_t x = av[i] & bv[i];
        m |= ((x | (0u - x)) >> 31) << i;
    }
    return (__mmask16)m;
}
#undef _mm512_test_epi64_mask
#define _mm512_test_epi64_mask tc_mm512_test_epi64_mask
static inline __mmask8 tc_mm512_test_epi64_mask(__m512i a, __m512i b) {
    uint64_t av[8], bv[8];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    uint32_t m = 0;
    for (int i = 0; i < 8; i++) {
        uint64_t x = av[i] & bv[i];
        m |= (uint32_t)((x | (0ULL - x)) >> 63) << i;
    }
    return (__mmask8)m;
}
#undef _mm512_movm_epi16
#define _mm512_movm_epi16 tc_mm512_movm_epi16
static inline __m512i tc_mm512_movm_epi16(__mmask32 k) {
    uint16_t rv[32];
    for (int i = 0; i < 32; i++) rv[i] = (uint16_t)(0u - (((uint32_t)k >> i) & 1u));
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_maskz_set1_epi16
#define _mm512_maskz_set1_epi16 tc_mm512_maskz_set1_epi16
static inline __m512i tc_mm512_maskz_set1_epi16(__mmask32 k, short v) {
    uint16_t rv[32];
    for (int i = 0; i < 32; i++) {
        uint16_t m = (uint16_t)(0u - (((uint32_t)k >> i) & 1u));
        rv[i] = (uint16_t)((uint16_t)v & m);
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_mask_blend_epi16
#define _mm512_mask_blend_epi16 tc_mm512_mask_blend_epi16
static inline __m512i tc_mm512_mask_blend_epi16(__mmask32 k, __m512i a, __m512i b) {
    uint16_t av[32], bv[32], rv[32];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int i = 0; i < 32; i++) {
        uint16_t m = (uint16_t)(0u - (((uint32_t)k >> i) & 1u));
        rv[i] = (uint16_t)((bv[i] & m) | (av[i] & ~m));
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_mask_blend_epi64
#define _mm512_mask_blend_epi64 tc_mm512_mask_blend_epi64
static inline __m512i tc_mm512_mask_blend_epi64(__mmask8 k, __m512i a, __m512i b) {
    uint64_t av[8], bv[8], rv[8];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int i = 0; i < 8; i++) {
        uint64_t m = 0ULL - (((uint64_t)k >> i) & 1ULL);
        rv[i] = (bv[i] & m) | (av[i] & ~m);
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_mask_or_epi64
#define _mm512_mask_or_epi64 tc_mm512_mask_or_epi64
static inline __m512i tc_mm512_mask_or_epi64(__m512i src, __mmask8 k, __m512i a, __m512i b) {
    uint64_t sv[8], av[8], bv[8], rv[8];
    memcpy(sv, &src, 64); memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int i = 0; i < 8; i++) {
        uint64_t m = 0ULL - (((uint64_t)k >> i) & 1ULL);
        rv[i] = ((av[i] | bv[i]) & m) | (sv[i] & ~m);
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}

/* Remaining 16 intrinsics missing from SIMDe 0.7.2 */
#undef _mm256_cvtepi16_epi8
#define _mm256_cvtepi16_epi8 tc_mm256_cvtepi16_epi8
static inline __m128i tc_mm256_cvtepi16_epi8(__m256i a) {
    uint16_t av[16]; uint8_t rv[16];
    memcpy(av, &a, 32);
    for (int i = 0; i < 16; i++) rv[i] = (uint8_t)av[i];
    __m128i r; memcpy(&r, rv, 16); return r;
}
#undef _mm512_cvtepi32_epi16
#define _mm512_cvtepi32_epi16 tc_mm512_cvtepi32_epi16
static inline __m256i tc_mm512_cvtepi32_epi16(__m512i a) {
    uint32_t av[16]; uint16_t rv[16];
    memcpy(av, &a, 64);
    for (int i = 0; i < 16; i++) rv[i] = (uint16_t)av[i];
    __m256i r; memcpy(&r, rv, 32); return r;
}
#undef _mm512_cvtepi64_epi32
#define _mm512_cvtepi64_epi32 tc_mm512_cvtepi64_epi32
static inline __m256i tc_mm512_cvtepi64_epi32(__m512i a) {
    uint64_t av[8]; uint32_t rv[8];
    memcpy(av, &a, 64);
    for (int i = 0; i < 8; i++) rv[i] = (uint32_t)av[i];
    __m256i r; memcpy(&r, rv, 32); return r;
}
#undef _mm512_cvtepu16_epi32
#define _mm512_cvtepu16_epi32 tc_mm512_cvtepu16_epi32
static inline __m512i tc_mm512_cvtepu16_epi32(__m256i a) {
    uint16_t av[16]; uint32_t rv[16];
    memcpy(av, &a, 32);
    for (int i = 0; i < 16; i++) rv[i] = (uint32_t)av[i];
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_cvtepu16_epi64
#define _mm512_cvtepu16_epi64 tc_mm512_cvtepu16_epi64
static inline __m512i tc_mm512_cvtepu16_epi64(__m128i a) {
    uint16_t av[8]; uint64_t rv[8];
    memcpy(av, &a, 16);
    for (int i = 0; i < 8; i++) rv[i] = (uint64_t)av[i];
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_permutex_epi64
#define _mm512_permutex_epi64(a, imm) tc_mm512_permutex_epi64((a), (imm))
static inline __m512i tc_mm512_permutex_epi64(__m512i a, int imm) {
    uint64_t av[8], rv[8];
    memcpy(av, &a, 64);
    for (int b = 0; b < 8; b += 4)
        for (int i = 0; i < 4; i++)
            rv[b + i] = av[b + ((imm >> (2 * i)) & 3)];
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_shuffle_epi32
#define _mm512_shuffle_epi32(a, imm) tc_mm512_shuffle_epi32((a), (imm))
static inline __m512i tc_mm512_shuffle_epi32(__m512i a, int imm) {
    uint32_t av[16], rv[16];
    memcpy(av, &a, 64);
    for (int b = 0; b < 16; b += 4)
        for (int i = 0; i < 4; i++)
            rv[b + i] = av[b + ((imm >> (2 * i)) & 3)];
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_rol_epi32
#define _mm512_rol_epi32(a, imm) tc_mm512_rol_epi32((a), (imm))
static inline __m512i tc_mm512_rol_epi32(__m512i a, int imm) {
    uint32_t av[16], rv[16];
    unsigned s = (unsigned)imm & 31u;
    memcpy(av, &a, 64);
    for (int i = 0; i < 16; i++) rv[i] = s ? ((av[i] << s) | (av[i] >> (32u - s))) : av[i];
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_sllv_epi64
#define _mm512_sllv_epi64 tc_mm512_sllv_epi64
static inline __m512i tc_mm512_sllv_epi64(__m512i a, __m512i cnt) {
    uint64_t av[8], cv[8], rv[8];
    memcpy(av, &a, 64); memcpy(cv, &cnt, 64);
    for (int i = 0; i < 8; i++) {
        /* constant-time variable shift by 0..63 (returns 0 if cnt >= 64) */
        uint64_t x = av[i];
        uint64_t c = cv[i];
        uint64_t hi = c >> 6;
        uint64_t in_range = ((hi | (0ULL - hi)) >> 63) - 1ULL;
        x = (x & in_range);
        uint64_t s = c & 63ULL;
        for (int b = 0; b < 6; b++) {
            uint64_t m = 0ULL - ((s >> b) & 1ULL);
            x = ((x << (1u << b)) & m) | (x & ~m);
        }
        rv[i] = x;
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_srai_epi32
#define _mm512_srai_epi32(a, imm) tc_mm512_srai_epi32((a), (imm))
static inline __m512i tc_mm512_srai_epi32(__m512i a, unsigned int imm) {
    int32_t av[16], rv[16];
    unsigned s = imm > 31u ? 31u : imm;
    memcpy(av, &a, 64);
    for (int i = 0; i < 16; i++) rv[i] = av[i] >> s;
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_unpacklo_epi32
#define _mm512_unpacklo_epi32 tc_mm512_unpacklo_epi32
static inline __m512i tc_mm512_unpacklo_epi32(__m512i a, __m512i b) {
    uint32_t av[16], bv[16], rv[16];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int l = 0; l < 16; l += 4) {
        rv[l+0] = av[l+0]; rv[l+1] = bv[l+0]; rv[l+2] = av[l+1]; rv[l+3] = bv[l+1];
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_unpacklo_epi64
#define _mm512_unpacklo_epi64 tc_mm512_unpacklo_epi64
static inline __m512i tc_mm512_unpacklo_epi64(__m512i a, __m512i b) {
    uint64_t av[8], bv[8], rv[8];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int l = 0; l < 8; l += 2) { rv[l+0] = av[l+0]; rv[l+1] = bv[l+0]; }
    __m512i r; memcpy(&r, rv, 64); return r;
}
typedef int _MM_PERM_ENUM;

#undef _mm512_shuffle_i64x2
#define _mm512_shuffle_i64x2(a, b, imm) tc_mm512_shuffle_i64x2((a), (b), (imm))
static inline __m512i tc_mm512_shuffle_i64x2(__m512i a, __m512i b, int imm) {
    uint64_t av[8], bv[8], rv[8];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int i = 0; i < 2; i++) {
        int s = (imm >> (2 * i)) & 3;
        rv[2*i+0] = av[2*s+0]; rv[2*i+1] = av[2*s+1];
    }
    for (int i = 2; i < 4; i++) {
        int s = (imm >> (2 * i)) & 3;
        rv[2*i+0] = bv[2*s+0]; rv[2*i+1] = bv[2*s+1];
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_shuffle_i32x4
#define _mm512_shuffle_i32x4(a, b, imm) tc_mm512_shuffle_i64x2((a), (b), (imm))

#undef _mm512_broadcast_i32x4
#define _mm512_broadcast_i32x4 tc_mm512_broadcast_i32x4
static inline __m512i tc_mm512_broadcast_i32x4(__m128i a) {
    uint64_t av[2], rv[8];
    memcpy(av, &a, 16);
    for (int i = 0; i < 4; i++) { rv[2*i] = av[0]; rv[2*i+1] = av[1]; }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_broadcast_i64x4
#define _mm512_broadcast_i64x4 tc_mm512_broadcast_i64x4
static inline __m512i tc_mm512_broadcast_i64x4(__m256i a) {
    uint64_t av[4], rv[8];
    memcpy(av, &a, 32);
    for (int i = 0; i < 4; i++) { rv[i] = av[i]; rv[4+i] = av[i]; }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_inserti32x4
#define _mm512_inserti32x4(a, b, imm) tc_mm512_inserti32x4((a), (b), (imm))
static inline __m512i tc_mm512_inserti32x4(__m512i a, __m128i b, int imm) {
    uint64_t av[8], bv[2];
    memcpy(av, &a, 64); memcpy(bv, &b, 16);
    int k = imm & 3;
    av[2*k] = bv[0]; av[2*k+1] = bv[1];
    __m512i r; memcpy(&r, av, 64); return r;
}
#undef _mm512_extracti32x4_epi32
#define _mm512_extracti32x4_epi32(a, imm) tc_mm512_extracti32x4_epi32((a), (imm))
static inline __m128i tc_mm512_extracti32x4_epi32(__m512i a, int imm) {
    uint64_t av[8], rv[2];
    memcpy(av, &a, 64);
    int k = imm & 3;
    rv[0] = av[2*k]; rv[1] = av[2*k+1];
    __m128i r; memcpy(&r, rv, 16); return r;
}
#undef _mm512_extracti64x4_epi64
#define _mm512_extracti64x4_epi64(a, imm) tc_mm512_extracti64x4_epi64((a), (imm))
static inline __m256i tc_mm512_extracti64x4_epi64(__m512i a, int imm) {
    uint64_t av[8], rv[4];
    memcpy(av, &a, 64);
    int k = imm & 1;
    memcpy(rv, av + 4*k, 32);
    __m256i r; memcpy(&r, rv, 32); return r;
}
#undef _mm512_cvtepi32_epi8
#define _mm512_cvtepi32_epi8 tc_mm512_cvtepi32_epi8
static inline __m128i tc_mm512_cvtepi32_epi8(__m512i a) {
    uint32_t av[16]; uint8_t rv[16];
    memcpy(av, &a, 64);
    for (int i = 0; i < 16; i++) rv[i] = (uint8_t)av[i];
    __m128i r; memcpy(&r, rv, 16); return r;
}
#undef _mm512_cvtepu8_epi16
#define _mm512_cvtepu8_epi16 tc_mm512_cvtepu8_epi16
static inline __m512i tc_mm512_cvtepu8_epi16(__m256i a) {
    uint8_t av[32]; uint16_t rv[32];
    memcpy(av, &a, 32);
    for (int i = 0; i < 32; i++) rv[i] = (uint16_t)av[i];
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_unpackhi_epi32
#define _mm512_unpackhi_epi32 tc_mm512_unpackhi_epi32
static inline __m512i tc_mm512_unpackhi_epi32(__m512i a, __m512i b) {
    uint32_t av[16], bv[16], rv[16];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int l = 0; l < 16; l += 4) {
        rv[l+0] = av[l+2]; rv[l+1] = bv[l+2]; rv[l+2] = av[l+3]; rv[l+3] = bv[l+3];
    }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_unpackhi_epi64
#define _mm512_unpackhi_epi64 tc_mm512_unpackhi_epi64
static inline __m512i tc_mm512_unpackhi_epi64(__m512i a, __m512i b) {
    uint64_t av[8], bv[8], rv[8];
    memcpy(av, &a, 64); memcpy(bv, &b, 64);
    for (int l = 0; l < 8; l += 2) { rv[l+0] = av[l+1]; rv[l+1] = bv[l+1]; }
    __m512i r; memcpy(&r, rv, 64); return r;
}
#undef _mm512_set4_epi32
#define _mm512_set4_epi32 tc_mm512_set4_epi32
static inline __m512i tc_mm512_set4_epi32(int d, int c, int b, int a) {
    int rv[16] = {a,b,c,d, a,b,c,d, a,b,c,d, a,b,c,d};
    __m512i r; memcpy(&r, rv, 64); return r;
}
#endif
"""

TIMECOP_DRIVER_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <valgrind/memcheck.h>

static uint64_t rng_s[4] = {
    0x123456789ABCDEF0ULL, 0xFEDCBA9876543210ULL,
    0x0F1E2D3C4B5A6978ULL, 0x8796A5B4C3D2E1F0ULL
};
static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t rng_next(void) {
    uint64_t res = rotl64(rng_s[1] * 5, 7) * 9;
    uint64_t t = rng_s[1] << 17;
    rng_s[2] ^= rng_s[0]; rng_s[3] ^= rng_s[1]; rng_s[1] ^= rng_s[2]; rng_s[0] ^= rng_s[3];
    rng_s[2] ^= t; rng_s[3] = rotl64(rng_s[3], 45);
    return res;
}

void randombytes(unsigned char *x, unsigned long long xlen) {
    unsigned char *orig = x;
    unsigned long long orig_len = xlen;
    while (xlen >= 8) { uint64_t v = rng_next(); memcpy(x, &v, 8); x += 8; xlen -= 8; }
    if (xlen > 0) { uint64_t v = rng_next(); memcpy(x, &v, (size_t)xlen); }
    VALGRIND_MAKE_MEM_UNDEFINED(orig, (size_t)orig_len);
}

void crypto_declassify(const void *x, unsigned long long xlen) {
#ifndef NEGATIVE_CONTROL
    VALGRIND_MAKE_MEM_DEFINED(x, (size_t)xlen);
#else
    (void)x; (void)xlen;
#endif
}

extern int crypto_kem_keypair(unsigned char *pk, unsigned char *sk);
extern int crypto_kem_enc(unsigned char *c, unsigned char *k, const unsigned char *pk);
extern int crypto_kem_dec(unsigned char *k, const unsigned char *c, const unsigned char *sk);

int main(void) {
    unsigned char *pk = malloc(PK_BYTES);
    unsigned char *sk = malloc(SK_BYTES);
    unsigned char *ct = malloc(CT_BYTES);
    unsigned char *ct_bad = malloc(CT_BYTES);
    unsigned char *ss1 = malloc(SS_BYTES);
    unsigned char *ss2 = malloc(SS_BYTES);
    unsigned char *ss3 = malloc(SS_BYTES);

    /* 1. Keypair with tainted randombytes (exercises sk_gen, pk_gen, controlbits) */
    if (crypto_kem_keypair(pk, sk) != 0) { fprintf(stderr, "keypair failed\n"); return 1; }
    VALGRIND_MAKE_MEM_DEFINED(pk, PK_BYTES);
    VALGRIND_MAKE_MEM_UNDEFINED(sk, SK_BYTES);

    /* 2. Encapsulation with tainted randombytes (exercises gen_e + syndrome) */
    if (crypto_kem_enc(ct, ss1, pk) != 0) { fprintf(stderr, "enc failed\n"); return 1; }
    VALGRIND_MAKE_MEM_DEFINED(ct, CT_BYTES);

    /* 3. Decapsulation of valid ciphertext with tainted sk */
    if (crypto_kem_dec(ss2, ct, sk) != 0) { fprintf(stderr, "dec valid failed\n"); return 1; }

    /* 4. Implicit-reject decapsulation of 3 tampered ciphertexts with tainted sk */
    memcpy(ct_bad, ct, CT_BYTES);
    ct_bad[0] ^= 0x01;
    VALGRIND_MAKE_MEM_DEFINED(ct_bad, CT_BYTES);
    if (crypto_kem_dec(ss3, ct_bad, sk) != 0) { fprintf(stderr, "dec bad1 failed\n"); return 1; }

    memset(ct_bad, 0x00, CT_BYTES);
    VALGRIND_MAKE_MEM_DEFINED(ct_bad, CT_BYTES);
    if (crypto_kem_dec(ss3, ct_bad, sk) != 0) { fprintf(stderr, "dec bad0 failed\n"); return 1; }

    memset(ct_bad, 0xFF, CT_BYTES);
    VALGRIND_MAKE_MEM_DEFINED(ct_bad, CT_BYTES);
    if (crypto_kem_dec(ss3, ct_bad, sk) != 0) { fprintf(stderr, "dec badFF failed\n"); return 1; }

    /* Declassify outputs solely for post-test functional assertion */
    VALGRIND_MAKE_MEM_DEFINED(ss1, SS_BYTES);
    VALGRIND_MAKE_MEM_DEFINED(ss2, SS_BYTES);
    VALGRIND_MAKE_MEM_DEFINED(ss3, SS_BYTES);
    if (memcmp(ss1, ss2, SS_BYTES) != 0) { fprintf(stderr, "ss1 != ss2\n"); return 1; }
    if (memcmp(ss1, ss3, SS_BYTES) == 0) { fprintf(stderr, "ss1 == ss3 (reject failed)\n"); return 1; }

    free(pk); free(sk); free(ct); free(ct_bad); free(ss1); free(ss2); free(ss3);
    return 0;
}
"""


def build_portable_support(cc: str, ref_src: pathlib.Path, td: pathlib.Path) -> list[pathlib.Path]:
    """Compile Valgrind-safe portable shake256 + crypto_sort_{int16,int32,int64} + cryptoint optblockers."""
    objs: list[pathlib.Path] = []
    inc = td / "psupp_inc"
    inc.mkdir(parents=True, exist_ok=True)
    (inc / "crypto_xof.h").write_text("")
    (inc / "crypto_sort.h").write_text("")
    base_inc = ["-I", str(inc), "-I", str(ref_src / "include"), "-I", str(ref_src / "cryptoint")]

    o_sh = td / "shake256.o"
    sh_dir = ref_src / "crypto_xof/shake256/tweet"
    r = run([cc, "-O2", *base_inc, "-I", str(sh_dir), "-Dcrypto_xof=crypto_xof_shake256",
             "-c", str(sh_dir / "shake256.c"), "-o", str(o_sh)])
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    objs.append(o_sh)

    for bits in ("int16", "int32", "int64"):
        sdir = ref_src / "crypto_sort" / bits / "portable4"
        if not sdir.is_dir():
            sdir = ref_src / "crypto_sort" / bits / "portable3"
        for cf in sorted(sdir.glob("*.c")):
            o = td / f"psort_{bits}_{cf.stem}.o"
            r = run([cc, "-O2", *base_inc, "-I", str(sdir),
                     f"-Dcrypto_sort=crypto_sort_{bits}",
                     f"-DCRYPTO_NAMESPACE(s)=psort_{bits}_##s",
                     "-c", str(cf), "-o", str(o)])
            if r.returncode != 0:
                raise RuntimeError(f"psort {bits} {cf}:\n{r.stderr}")
            objs.append(o)

    for ob in sorted((ref_src / "cryptoint").glob("*_optblocker.c")):
        if "N_optblocker" in ob.name:
            continue
        o = td / f"pob_{ob.stem}.o"
        r = run([cc, "-O2", *base_inc, "-c", str(ob), "-o", str(o)])
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        objs.append(o)
    return objs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kem-root", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parent.parent / "crypto_kem")
    ap.add_argument("--ref-root", type=pathlib.Path, default=pathlib.Path("/tmp/supercop-20261216"))
    ap.add_argument("--cc", default=os.environ.get("CC", "gcc"))
    ap.add_argument("--opt", default="-O2")
    ap.add_argument("--impl", choices=["avx512", "neon"], default="avx512")
    ap.add_argument("--simde", action="store_true", default=True,
                    help="Compile unmodified intrinsics via SIMDe so Valgrind 3.22 executes all C paths natively")
    ap.add_argument("--params", default=",".join(PARAMS))
    args = ap.parse_args()

    ref_src = resolve_ref_src(args.ref_root)
    params = [p.strip() for p in args.params.split(",") if p.strip()]
    with tempfile.TemporaryDirectory(prefix="mc-timecop-") as td_s:
        td = pathlib.Path(td_s)
        supp_objs = build_portable_support(args.cc, ref_src, td)
        drv_c = td / "timecop_driver.c"
        drv_c.write_text(TIMECOP_DRIVER_C)

        simde_inc = td / "simde_wrap"
        simde_inc.mkdir()
        if args.impl == "avx512":
            (simde_inc / "immintrin.h").write_text(SIMDE_IMMINTRIN_H)
            extra_flags = [
                "-mno-avx512f", "-mno-avx2", "-msse4.2",
                "-D__AVX512F__=1", "-D__AVX512VL__=1", "-D__AVX512DQ__=1", "-D__AVX512BW__=1",
                "-DSIMDE_NO_NATIVE",
                "-Wno-unused-function",
            ]
        else:
            (simde_inc / "arm_neon.h").write_text(
                "#define SIMDE_ENABLE_NATIVE_ALIASES\n"
                "#include <stdint.h>\n"
                "#include <string.h>\n"
                "#include <simde/arm/neon.h>\n"
                "#undef vextq_u64\n"
                "#define vextq_u64(a, b, n) tc_vextq_u64((a), (b), (n))\n"
                "static inline uint64x2_t tc_vextq_u64(uint64x2_t a, uint64x2_t b, int n) {\n"
                "    uint64_t av[2], bv[2], rv[2];\n"
                "    memcpy(av, &a, 16); memcpy(bv, &b, 16);\n"
                "    rv[0] = (n & 1) ? av[1] : av[0];\n"
                "    rv[1] = (n & 1) ? bv[0] : av[1];\n"
                "    uint64x2_t r; memcpy(&r, rv, 16); return r;\n"
                "}\n"
                "#undef vsliq_n_u8\n"
                "#define vsliq_n_u8(a, b, n) tc_vsliq_n_u8((a), (b), (n))\n"
                "static inline uint8x16_t tc_vsliq_n_u8(uint8x16_t a, uint8x16_t b, int n) {\n"
                "    uint8_t av[16], bv[16], rv[16];\n"
                "    memcpy(av, &a, 16); memcpy(bv, &b, 16);\n"
                "    uint8_t mask = (uint8_t)(0xFFu << n);\n"
                "    for (int i = 0; i < 16; i++) rv[i] = (uint8_t)((av[i] & ~mask) | ((bv[i] << n) & mask));\n"
                "    uint8x16_t r; memcpy(&r, rv, 16); return r;\n"
                "}\n"
                "#undef vsriq_n_u8\n"
                "#define vsriq_n_u8(a, b, n) tc_vsriq_n_u8((a), (b), (n))\n"
                "static inline uint8x16_t tc_vsriq_n_u8(uint8x16_t a, uint8x16_t b, int n) {\n"
                "    uint8_t av[16], bv[16], rv[16];\n"
                "    memcpy(av, &a, 16); memcpy(bv, &b, 16);\n"
                "    uint8_t mask = (uint8_t)(0xFFu >> n);\n"
                "    for (int i = 0; i < 16; i++) rv[i] = (uint8_t)((av[i] & ~mask) | ((bv[i] >> n) & mask));\n"
                "    uint8x16_t r; memcpy(&r, rv, 16); return r;\n"
                "}\n"
            )
            extra_flags = [
                "-D__ARM_NEON=1", "-D__aarch64__=1", "-fno-strict-aliasing",
                "-DSIMDE_NO_NATIVE",
                "-Wno-unused-function",
            ]

        for idx, param in enumerate(params):
            pdir = args.kem_root / param / args.impl
            inc = td / f"inc_{param}"
            inc.mkdir()
            (inc / "crypto_kem.h").write_text(
                '#include "api.h"\n'
                "#define CRYPTO_NAMESPACE(s) tc_##s\n"
                "#define CRYPTO_SHARED_NAMESPACE(s) tc_sh_##s\n"
                "int crypto_kem_keypair(unsigned char *, unsigned char *);\n"
                "int crypto_kem_enc(unsigned char *, unsigned char *, const unsigned char *);\n"
                "int crypto_kem_dec(unsigned char *, const unsigned char *, const unsigned char *);\n"
            )
            (inc / "crypto_xof_shake256.h").write_text(
                "int crypto_xof_shake256(unsigned char *, long long, const unsigned char *, long long);\n"
            )
            (inc / "crypto_sort_int16.h").write_text("void crypto_sort_int16(void *, long long);\n")
            (inc / "crypto_sort_int32.h").write_text("void crypto_sort_int32(void *, long long);\n")
            (inc / "crypto_sort_int64.h").write_text("void crypto_sort_int64(void *, long long);\n")
            (inc / "crypto_declassify.h").write_text("void crypto_declassify(const void *, unsigned long long);\n")
            (inc / "randombytes.h").write_text("void randombytes(unsigned char *, unsigned long long);\n")

            objs = []
            for cf in sorted(pdir.glob("*.c")):
                o = td / f"tc_{param}_{cf.stem}.o"
                cmd = [
                    args.cc, args.opt, "-g", "-std=c99",
                    *extra_flags,
                    "-I", str(simde_inc),
                    "-I", str(inc),
                    "-I", str(pdir),
                    "-I", str(ref_src / "cryptoint"),
                    "-I", str(ref_src / "include"),
                    "-c", str(cf), "-o", str(o),
                ]
                r = run(cmd)
                if r.returncode != 0:
                    print(f"FAIL [timecop-compile] {param}/{args.impl}/{cf.name}:\n{r.stderr}", file=sys.stderr)
                    return 1
                objs.append(o)

            api = (pdir / "api.h").read_text()
            defs = dict(l.split()[1:3] for l in api.splitlines() if l.startswith("#define "))
            exe = td / f"timecop_{param}"
            r = run([
                args.cc, args.opt, "-g",
                f"-DPK_BYTES={defs['CRYPTO_PUBLICKEYBYTES']}",
                f"-DSK_BYTES={defs['CRYPTO_SECRETKEYBYTES']}",
                f"-DCT_BYTES={defs['CRYPTO_CIPHERTEXTBYTES']}",
                f"-DSS_BYTES={defs['CRYPTO_BYTES']}",
                str(drv_c), *(str(o) for o in objs), *(str(o) for o in supp_objs),
                "-o", str(exe),
            ])
            if r.returncode != 0:
                print(f"FAIL [timecop-link] {param}:\n{r.stderr}", file=sys.stderr)
                return 1
            vr = run(["valgrind", "--error-exitcode=99", "--track-origins=yes", "--leak-check=no", str(exe)])
            if vr.returncode != 0:
                print(f"FAIL [timecop-valgrind] {param}/{args.impl} (rc={vr.returncode}):\n{vr.stdout}{vr.stderr}", file=sys.stderr)
                return 1
            print(
                f"PASS [valgrind-timecop {args.impl} {args.opt}] {param}: "
                "0 Valgrind errors (keypair + enc + valid dec + 3x tampered dec)",
                flush=True,
            )

            # Negative control on first parameter set: prove Valgrind catches missing crypto_declassify
            if idx == 0:
                exe_neg = td / f"timecop_neg_{param}"
                r = run([
                    args.cc, args.opt, "-g", "-DNEGATIVE_CONTROL=1",
                    f"-DPK_BYTES={defs['CRYPTO_PUBLICKEYBYTES']}",
                    f"-DSK_BYTES={defs['CRYPTO_SECRETKEYBYTES']}",
                    f"-DCT_BYTES={defs['CRYPTO_CIPHERTEXTBYTES']}",
                    f"-DSS_BYTES={defs['CRYPTO_BYTES']}",
                    str(drv_c), *(str(o) for o in objs), *(str(o) for o in supp_objs),
                    "-o", str(exe_neg),
                ])
                if r.returncode != 0:
                    raise RuntimeError(r.stderr)
                vr_neg = run(["valgrind", "--error-exitcode=99", "--leak-check=no", str(exe_neg)])
                if vr_neg.returncode != 99:
                    print(f"FAIL [negative-control] {param}/{args.impl}: expected rc=99, got {vr_neg.returncode}", file=sys.stderr)
                    return 1
                print(
                    f"PASS [valgrind-timecop negative-control {args.impl}] {param}: "
                    "Valgrind caught missing crypto_declassify (rc=99)",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
