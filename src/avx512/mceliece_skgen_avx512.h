/*
 * Vectorized AVX-512 Goppa Minimal Polynomial Generation (genpoly_gen).
 * Uses pure-register vpshufb 4-bit nibble-LUT GF(2^m) scalar-vector arithmetic for both
 * polynomial powers in GF((2^m)^t) and constant-time Gaussian elimination over GF(2^m).
 */
#ifndef MCELIECE_SKGEN_AVX512_H
#define MCELIECE_SKGEN_AVX512_H

#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include "params.h"
#include "crypto_declassify.h"
#include "mceliece_gf_vec512.h"
#include "mceliece_bm_avx512.h"

static MC512_NOINLINE void mc512_gf_poly_mul_acc(gf dst[SYS_T], const gf f[SYS_T], const mc512_nibble_lut_t *lut) {
    int j;
    for (j = 0; j < SYS_T / 32; j++) {
        __m512i fv  = _mm512_loadu_si512((const __m512i *)(f + 32 * j));
        __m512i cur = _mm512_loadu_si512((const __m512i *)(dst + 32 * j));
        __m512i add = mc512_gf_sv_mul(fv, lut);
        _mm512_storeu_si512((__m512i *)(dst + 32 * j), _mm512_xor_si512(cur, add));
    }
}

/* Multiply polynomial `v` by `f` in GF(2^m)[y] / F(y) using vpshufb nibble-LUT */
static MC512_NOINLINE void mc512_gf_poly_mul(gf out[SYS_T], const gf v[SYS_T], const gf f[SYS_T]) {
    gf prod[2 * SYS_T];
    memset(prod, 0, sizeof(prod));

    int i;
    for (i = 0; i < SYS_T; i++) {
        mc512_nibble_lut_t lut;
        mc512_build_nibble_lut(&lut, v[i]);
        mc512_gf_poly_mul_acc(prod + i, f, &lut);
    }

    /* Reduce modulo F(y) */
#if SYS_T == 64 && GFBITS == 12
    for (i = 2 * SYS_T - 2; i >= SYS_T; i--) {
        gf c = prod[i];
        prod[i - 64 + 3] ^= c;
        prod[i - 64 + 1] ^= c;
        prod[i - 64 + 0] ^= mc_gf_mul_z(c);
    }
#elif SYS_T == 128 && GFBITS == 13
    for (i = 2 * SYS_T - 2; i >= SYS_T; i--) {
        gf c = prod[i];
        prod[i - 128 + 7] ^= c;
        prod[i - 128 + 2] ^= c;
        prod[i - 128 + 1] ^= c;
        prod[i - 128 + 0] ^= c;
    }
#else
#error "Unsupported (SYS_T, GFBITS) for genpoly_gen"
#endif

    memcpy(out, prod, SYS_T * sizeof(gf));
}

static MC512_NOINLINE void mc512_skgen_row_scale(gf row[SYS_T], gf inv) {
    mc512_nibble_lut_t lut_inv;
    mc512_build_nibble_lut(&lut_inv, inv);
    int k;
    for (k = 0; k < SYS_T; k += 32) {
        __m512i v = mc512_gf_sv_mul(_mm512_loadu_si512((const __m512i *)(row + k)), &lut_inv);
        _mm512_storeu_si512((__m512i *)(row + k), v);
    }
}

static MC512_NOINLINE void mc512_skgen_row_elim(gf dst[SYS_T], const gf src[SYS_T], gf factor) {
    mc512_nibble_lut_t lut_f;
    mc512_build_nibble_lut(&lut_f, factor);
    int k;
    for (k = 0; k < SYS_T; k += 32) {
        __m512i rj  = _mm512_loadu_si512((const __m512i *)(dst + k));
        __m512i ri  = _mm512_loadu_si512((const __m512i *)(src + k));
        __m512i sub = mc512_gf_sv_mul(ri, &lut_f);
        _mm512_storeu_si512((__m512i *)(dst + k), _mm512_xor_si512(rj, sub));
    }
}

static MC512_NOINLINE void mc512_skgen_row_add_masked(gf dst[SYS_T], const gf src[SYS_T], uint16_t m16) {
    __m512i vm = _mm512_set1_epi16((short)m16);
    int k;
    for (k = 0; k < SYS_T; k += 32) {
        __m512i ri = _mm512_loadu_si512((const __m512i *)(dst + k));
        __m512i rj = _mm512_loadu_si512((const __m512i *)(src + k));
        ri = _mm512_ternarylogic_epi64(ri, rj, vm, 0x78);
        _mm512_storeu_si512((__m512i *)(dst + k), ri);
    }
}

static MC512_NOINLINE void mc512_skgen_init_mat(gf mat[SYS_T][SYS_T], gf pow_f[SYS_T], const gf f[SYS_T]) {
    int j;
    memset(mat, 0, sizeof(gf) * SYS_T * SYS_T);
    mat[0][0] = 1;
    memcpy(pow_f, f, sizeof(gf) * SYS_T);
    for (j = 0; j < SYS_T; j++) {
        mat[j][1] = f[j];
    }
}

/* Compute minimal polynomial of f in GF((2^m)^t); returns 0 on success, -1 if singular */
static int mc512_genpoly_gen(gf *out, gf *f) {
    gf mat[SYS_T][SYS_T] __attribute__((aligned(64)));
    gf pow_f[SYS_T] __attribute__((aligned(64)));
    int i, j, k;

    /* Column 0 = 1, Column 1 = f, Column k = f^k mod F(y), RHS out = f^t mod F(y) */
    mc512_skgen_init_mat(mat, pow_f, f);
    for (k = 2; k <= SYS_T; k++) {
        mc512_gf_poly_mul(pow_f, pow_f, f);
        if (k < SYS_T) {
            for (j = 0; j < SYS_T; j++) mat[j][k] = pow_f[j];
        } else {
            memcpy(out, pow_f, sizeof(gf) * SYS_T);
        }
    }

    /* Constant-time Gauss-Jordan elimination over GF(2^m) using ZMM vpshufb nibble-LUT */
    for (i = 0; i < SYS_T; i++) {
        /* If mat[i][i] == 0, XOR in lower rows until non-zero */
        for (j = i + 1; j < SYS_T; j++) {
            uint16_t m16 = mc_ct_mask_u16_zero(mat[i][i]);
            mc512_skgen_row_add_masked(mat[i], mat[j], m16);
            out[i] ^= out[j] & m16;
        }

        gf piv = mat[i][i];
        uint16_t zmask = mc_ct_mask_u16_zero(piv);
        crypto_declassify(&zmask, sizeof(zmask));
        if (zmask != 0u) return -1;

        gf inv = mc_gf_inv(piv);
        mc512_skgen_row_scale(mat[i], inv);
        out[i] = mc_gf_mul(out[i], inv);

        for (j = 0; j < SYS_T; j++) {
            if (j != i) {
                gf factor = mat[j][i];
                mc512_skgen_row_elim(mat[j], mat[i], factor);
                out[j] ^= mc_gf_mul(out[i], factor);
            }
        }
    }

    return 0;
}

#endif /* MCELIECE_SKGEN_AVX512_H */
