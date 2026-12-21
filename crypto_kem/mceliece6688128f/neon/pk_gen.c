/*
 * 32-Q-register ARM64 NEON public-key generation for mceliece6688128f (semi-systematic).
 * - Constant-time in-register NEON M4RI (vqtbl1q_u8, k=4, 16-entry LUTs) operating
 *   on 16 target rows simultaneously per byte stripe (zero secret-dependent memory indexing):
 *     * Phase 1: 8-row panel blocked LU with exact pivot search, exact singularity check,
 *       exact semi-systematic 32x64 mov_columns at b == PK_NROWS - 32, and 17-Q-register
 *       in-register vqtbl1q_u8 trailing-matrix elimination
 *     * Phase 2: In-place 16x16 byte transpose of L^-1/U (leaving mat.v[][nBlocks_I] intact)
 *       + L1-resident 4-stripe x 16-source-row vqtbl1q_u8 M4RI fused apply L^-1 & apply U^-1
 * - 0 Q-register stack spills at both -O3 and -Os
 * - NEON 16x16 bit-transposed de_bitslicing and to_bitslicing_2x
 */
#include "pk_gen.h"
#include "vec128_gf.h"
#include "controlbits.h"
#include "crypto_sort_int64.h"
#include "params.h"
#include "util.h"
#include "fft.h"
#include "crypto_declassify.h"
#include "crypto_int16.h"
#include "crypto_uint16.h"
#include "crypto_int64.h"
#include "crypto_uint64.h"
#include <stddef.h>
#include <stdint.h>

#define nBlocks_I 13
#define MAT_V_COLS (nBlocks_I + 1)
#define par_width 20
#define NGROUPS (PK_NROWS / 16)

static crypto_uint64 uint64_is_equal_declassify(uint64_t t, uint64_t u)
{
    crypto_uint64 mask = crypto_uint64_equal_mask(t, u);
    crypto_declassify(&mask, sizeof mask);
    return mask;
}

static crypto_uint64 uint64_is_zero_declassify(uint64_t t)
{
    crypto_uint64 mask = crypto_uint64_zero_mask(t);
    crypto_declassify(&mask, sizeof mask);
    return mask;
}

static inline void int16_cswap(int16_t *x, int16_t *y, uint16_t m)
{
    int16_t d = (int16_t)((*x ^ *y) & (int16_t)m);
    *x ^= d;
    *y ^= d;
}

static inline void uint16_cswap(uint16_t *x, uint16_t *y, uint16_t m)
{
    uint16_t d = (*x ^ *y) & m;
    *x ^= d;
    *y ^= d;
}

static inline void minmax_rows(uint16_t *x, vec128 (*mat)[par_width], int i0, int i1)
{
    int i;
    uint16_t m = (uint16_t)crypto_uint16_smaller_mask(x[i1], x[i0]);
    vec128 mm = vec128_set1_16b(m);

    uint16_cswap(&x[i0], &x[i1], m);

    for (i = 0; i < par_width; i++)
        vec128_cswap(&mat[i0][i], &mat[i1][i], mm);
}

static void merge_rows(int n, int bound, uint16_t *x, vec128 (*mat)[par_width], int off, int lg_step)
{
    int step = 1 << lg_step;
    if (n == 1) {
        if (off + step < bound)
            minmax_rows(x, mat, off, off + step);
    } else {
        int half = n >> 1;
        int limit = bound - step;
        int count, pos;
        merge_rows(half, bound, x, mat, off, lg_step + 1);
        merge_rows(half, bound, x, mat, off + step, lg_step + 1);
        for (count = 1, pos = off + step; count < (n << 1) - 1 && pos < limit; count += 2, pos += step << 1)
            minmax_rows(x, mat, pos, pos + step);
    }
}

static void sort_rows(int n, int bound, uint16_t *x, vec128 (*mat)[par_width], int off)
{
    int half;
    if (n <= 1) return;
    half = n >> 1;
    sort_rows(half, bound, x, mat, off);
    sort_rows(half, bound, x, mat, off + half);
    merge_rows(half, bound, x, mat, off, 0);
}

static void transpose_16x16_u16(uint8x16_t buf[16])
{
    int i, j;
    const uint8x16_t m2 = vdupq_n_u8(0x33);
    const uint8x16_t m1 = vdupq_n_u8(0x55);

    for (i = 0; i < 8; i++) {
        uint8x16_t a = buf[i], b = buf[i + 8];
        buf[i]     = vtrn1q_u8(a, b);
        buf[i + 8] = vtrn2q_u8(a, b);
    }
    for (i = 0; i < 16; i += 8) {
        for (j = 0; j < 4; j++) {
            uint8x16_t a = buf[i + j], b = buf[i + j + 4];
            buf[i + j]     = vsliq_n_u8(a, b, 4);
            buf[i + j + 4] = vsriq_n_u8(b, a, 4);
        }
    }
    for (i = 0; i < 16; i += 4) {
        for (j = 0; j < 2; j++) {
            uint8x16_t a = buf[i + j], b = buf[i + j + 2];
            buf[i + j]     = vbslq_u8(m2, a, vshlq_n_u8(b, 2));
            buf[i + j + 2] = vbslq_u8(m2, vshrq_n_u8(a, 2), b);
        }
    }
    for (i = 0; i < 16; i += 2) {
        uint8x16_t a = buf[i], b = buf[i + 1];
        buf[i]     = vbslq_u8(m1, a, vshlq_n_u8(b, 1));
        buf[i + 1] = vbslq_u8(m1, vshrq_n_u8(a, 1), b);
    }
}

static void de_bitslicing(uint64_t *out, const vec128 in[][GFBITS])
{
    int i, j;
    uint8x16_t buf[16];

    for (i = 0; i < 64; i++) {
        for (j = 0; j < GFBITS; j++)
            buf[j] = vreinterpretq_u8_u64(in[i][j]);
        for (j = GFBITS; j < 16; j++)
            buf[j] = vdupq_n_u8(0);

        transpose_16x16_u16(buf);

        for (j = 0; j < 16; j++) {
            uint16x8_t w = vreinterpretq_u16_u8(buf[j]);
            out[i * 128 +  0 + j] = vgetq_lane_u16(w, 0);
            out[i * 128 + 16 + j] = vgetq_lane_u16(w, 1);
            out[i * 128 + 32 + j] = vgetq_lane_u16(w, 2);
            out[i * 128 + 48 + j] = vgetq_lane_u16(w, 3);
            out[i * 128 + 64 + j] = vgetq_lane_u16(w, 4);
            out[i * 128 + 80 + j] = vgetq_lane_u16(w, 5);
            out[i * 128 + 96 + j] = vgetq_lane_u16(w, 6);
            out[i * 128 + 112 + j] = vgetq_lane_u16(w, 7);
        }
    }
}

static void to_bitslicing_2x(vec128 out0[][GFBITS], vec128 out1[][GFBITS], const uint64_t *in)
{
    int i, j;
    uint8x16_t buf0[16], buf1[16];

    for (i = 0; i < 64; i++) {
        const uint64_t *base = in + i * 128;
        for (j = 0; j < 16; j++) {
            uint16_t a[8], b[8];
            int k;
            for (k = 0; k < 8; k++) {
                uint64_t v = base[k * 16 + j];
                a[k] = (uint16_t)(v & GFMASK);
                b[k] = (uint16_t)((v >> GFBITS) & GFMASK);
            }
            buf0[j] = vreinterpretq_u8_u16(vld1q_u16(a));
            buf1[j] = vreinterpretq_u8_u16(vld1q_u16(b));
        }

        transpose_16x16_u16(buf0);
        transpose_16x16_u16(buf1);

        for (j = 0; j < GFBITS; j++) {
            out0[i][GFBITS - 1 - j] = vreinterpretq_u64_u8(buf0[j]);
            out1[i][j]              = vreinterpretq_u64_u8(buf1[j]);
        }
    }
}

static int mov_columns(uint64_t mat[][MAT_V_COLS * 2], int16_t *pi, uint64_t *pivots)
{
    int i, j, pivot_col[32];
    uint64_t buf[32], t, d;
    const uint64_t allone = ~(uint64_t)0;
    const uint64_t one = 1;

    int row = PK_NROWS - 32;
    int block_idx = row / 64;

    for (i = 0; i < 32; i++)
        buf[i] = (mat[row + i][block_idx + 0] >> 32) |
                 (mat[row + i][block_idx + 1] << 32);

    *pivots = 0;

    for (i = 0; i < 32; i++) {
        t = buf[i];
        for (j = i + 1; j < 32; j++)
            t |= buf[j];

        if (uint64_is_zero_declassify(t))
            return -1;

        pivot_col[i] = (int)crypto_uint64_bottomzeros_num(t);
        *pivots |= one << pivot_col[i];

        for (j = i + 1; j < 32; j++)
            buf[i] ^= buf[j] & ~(uint64_t)crypto_uint64_bitmod_mask(buf[i], pivot_col[i]);
        for (j = i + 1; j < 32; j++)
            buf[j] ^= buf[i] & (uint64_t)crypto_uint64_bitmod_mask(buf[j], pivot_col[i]);
    }

    for (i = 0; i < 32; i++)
        for (j = i + 1; j < 64; j++)
            int16_cswap(&pi[row + i], &pi[row + j],
                        (uint16_t)crypto_int16_equal_mask((int16_t)j, (int16_t)pivot_col[i]));

    for (i = 0; i < PK_NROWS; i++) {
        t = (mat[i][block_idx + 0] >> 32) |
            (mat[i][block_idx + 1] << 32);

        for (j = 0; j < 32; j++) {
            d  = t >> j;
            d ^= t >> pivot_col[j];
            d  = crypto_uint64_bottombit_01(d);
            t ^= d << pivot_col[j];
            t ^= d << j;
        }

        mat[i][block_idx + 0] = (mat[i][block_idx + 0] & (allone >> 32)) | (t << 32);
        mat[i][block_idx + 1] = (mat[i][block_idx + 1] & (allone << 32)) | (t >> 32);
    }

    return 0;
}

static void composeinv(int n, uint16_t *y, const uint16_t *x, const uint16_t *pi)
{
    int i;
    int32_t t[n];

    for (i = 0; i < n; i += 4) {
        uint32x4_t vp = vmovl_u16(vld1_u16(pi + i));
        uint32x4_t vx = vmovl_u16(vld1_u16(x + i));
        vst1q_s32(t + i, vreinterpretq_s32_u32(vorrq_u32(vshlq_n_u32(vp, 16), vx)));
    }

    cb_sort_int32(t, n);

    for (i = 0; i < n; i += 4)
        vst1_u16(y + i, vmovn_u32(vld1q_u32((const uint32_t *)(t + i))));
}

/* ===== Constant-Time In-Register NEON M4RI Primitives (vqtbl1q_u8, k=4) ===== */

#define TRN16_STAGE(a, b, suff, T) do { \
    T _x = vreinterpretq_##suff##_u8(a), _y = vreinterpretq_##suff##_u8(b); \
    (a) = vreinterpretq_u8_##suff(vtrn1q_##suff(_x, _y)); \
    (b) = vreinterpretq_u8_##suff(vtrn2q_##suff(_x, _y)); \
} while (0)

#define TRANSPOSE_16X16_BYTES(r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15) do { \
    uint8x16_t _x, _y; \
    _x = r0;  _y = r1;  r0  = vtrn1q_u8(_x, _y); r1  = vtrn2q_u8(_x, _y); \
    _x = r2;  _y = r3;  r2  = vtrn1q_u8(_x, _y); r3  = vtrn2q_u8(_x, _y); \
    _x = r4;  _y = r5;  r4  = vtrn1q_u8(_x, _y); r5  = vtrn2q_u8(_x, _y); \
    _x = r6;  _y = r7;  r6  = vtrn1q_u8(_x, _y); r7  = vtrn2q_u8(_x, _y); \
    _x = r8;  _y = r9;  r8  = vtrn1q_u8(_x, _y); r9  = vtrn2q_u8(_x, _y); \
    _x = r10; _y = r11; r10 = vtrn1q_u8(_x, _y); r11 = vtrn2q_u8(_x, _y); \
    _x = r12; _y = r13; r12 = vtrn1q_u8(_x, _y); r13 = vtrn2q_u8(_x, _y); \
    _x = r14; _y = r15; r14 = vtrn1q_u8(_x, _y); r15 = vtrn2q_u8(_x, _y); \
    TRN16_STAGE(r0,  r2,  u16, uint16x8_t); TRN16_STAGE(r1,  r3,  u16, uint16x8_t); \
    TRN16_STAGE(r4,  r6,  u16, uint16x8_t); TRN16_STAGE(r5,  r7,  u16, uint16x8_t); \
    TRN16_STAGE(r8,  r10, u16, uint16x8_t); TRN16_STAGE(r9,  r11, u16, uint16x8_t); \
    TRN16_STAGE(r12, r14, u16, uint16x8_t); TRN16_STAGE(r13, r15, u16, uint16x8_t); \
    TRN16_STAGE(r0,  r4,  u32, uint32x4_t); TRN16_STAGE(r1,  r5,  u32, uint32x4_t); \
    TRN16_STAGE(r2,  r6,  u32, uint32x4_t); TRN16_STAGE(r3,  r7,  u32, uint32x4_t); \
    TRN16_STAGE(r8,  r12, u32, uint32x4_t); TRN16_STAGE(r9,  r13, u32, uint32x4_t); \
    TRN16_STAGE(r10, r14, u32, uint32x4_t); TRN16_STAGE(r11, r15, u32, uint32x4_t); \
    TRN16_STAGE(r0,  r8,  u64, uint64x2_t); TRN16_STAGE(r1,  r9,  u64, uint64x2_t); \
    TRN16_STAGE(r2,  r10, u64, uint64x2_t); TRN16_STAGE(r3,  r11, u64, uint64x2_t); \
    TRN16_STAGE(r4,  r12, u64, uint64x2_t); TRN16_STAGE(r5,  r13, u64, uint64x2_t); \
    TRN16_STAGE(r6,  r14, u64, uint64x2_t); TRN16_STAGE(r7,  r15, u64, uint64x2_t); \
} while (0)

static inline __attribute__((always_inline)) void m4ri_build_lut4(
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    uint8x16_t *l0, uint8x16_t *l1, uint8x16_t *l2, uint8x16_t *l3)
{
    uint32x4_t p0 = vdupq_n_u32(0);
    p0 = vsetq_lane_u32(s0, p0, 1);
    p0 = vsetq_lane_u32(s1, p0, 2);
    p0 = vsetq_lane_u32(s0 ^ s1, p0, 3);
    uint32x4_t vs2 = vdupq_n_u32(s2);
    uint32x4_t vs3 = vdupq_n_u32(s3);
    uint8x16_t q0 = vreinterpretq_u8_u32(p0);
    uint8x16_t q1 = vreinterpretq_u8_u32(veorq_u32(p0, vs2));
    uint8x16_t q2 = vreinterpretq_u8_u32(veorq_u32(p0, vs3));
    uint8x16_t q3 = vreinterpretq_u8_u32(veorq_u32(vreinterpretq_u32_u8(q1), vs3));

    uint8x16_t a0 = vuzp1q_u8(q0, q1), a1 = vuzp2q_u8(q0, q1);
    uint8x16_t a2 = vuzp1q_u8(q2, q3), a3 = vuzp2q_u8(q2, q3);
    *l0 = vuzp1q_u8(a0, a2);
    *l2 = vuzp2q_u8(a0, a2);
    *l1 = vuzp1q_u8(a1, a3);
    *l3 = vuzp2q_u8(a1, a3);
}

static __attribute__((noinline)) void m4ri_phase1_update_u32col(
    uint32_t (*mat_u32)[MAT_V_COLS * 4],
    const uint8_t *elim,
    int b, int w32)
{
    uint8x16_t la0, la1, la2, la3, lb0, lb1, lb2, lb3;
    const uint8x16_t v0f = vdupq_n_u8(0x0F);
    int g;

    m4ri_build_lut4(mat_u32[b + 0][w32], mat_u32[b + 1][w32],
                    mat_u32[b + 2][w32], mat_u32[b + 3][w32],
                    &la0, &la1, &la2, &la3);
    m4ri_build_lut4(mat_u32[b + 4][w32], mat_u32[b + 5][w32],
                    mat_u32[b + 6][w32], mat_u32[b + 7][w32],
                    &lb0, &lb1, &lb2, &lb3);

    for (g = (b + 8) >> 4; g < NGROUPS; g++) {
        int r = g << 4;
        uint8x16_t mb   = vld1q_u8(elim + r);
        uint8x16_t idxA = vandq_u8(mb, v0f);
        uint8x16_t idxB = vshrq_n_u8(mb, 4);

        uint32x4_t u0 = vdupq_n_u32(0), u1 = vdupq_n_u32(0);
        uint32x4_t u2 = vdupq_n_u32(0), u3 = vdupq_n_u32(0);
        u0 = vld1q_lane_u32(&mat_u32[r +  0][w32], u0, 0);
        u0 = vld1q_lane_u32(&mat_u32[r +  1][w32], u0, 1);
        u0 = vld1q_lane_u32(&mat_u32[r +  2][w32], u0, 2);
        u0 = vld1q_lane_u32(&mat_u32[r +  3][w32], u0, 3);
        u1 = vld1q_lane_u32(&mat_u32[r +  4][w32], u1, 0);
        u1 = vld1q_lane_u32(&mat_u32[r +  5][w32], u1, 1);
        u1 = vld1q_lane_u32(&mat_u32[r +  6][w32], u1, 2);
        u1 = vld1q_lane_u32(&mat_u32[r +  7][w32], u1, 3);
        u2 = vld1q_lane_u32(&mat_u32[r +  8][w32], u2, 0);
        u2 = vld1q_lane_u32(&mat_u32[r +  9][w32], u2, 1);
        u2 = vld1q_lane_u32(&mat_u32[r + 10][w32], u2, 2);
        u2 = vld1q_lane_u32(&mat_u32[r + 11][w32], u2, 3);
        u3 = vld1q_lane_u32(&mat_u32[r + 12][w32], u3, 0);
        u3 = vld1q_lane_u32(&mat_u32[r + 13][w32], u3, 1);
        u3 = vld1q_lane_u32(&mat_u32[r + 14][w32], u3, 2);
        u3 = vld1q_lane_u32(&mat_u32[r + 15][w32], u3, 3);

        uint8x16_t q0 = vreinterpretq_u8_u32(u0), q1 = vreinterpretq_u8_u32(u1);
        uint8x16_t q2 = vreinterpretq_u8_u32(u2), q3 = vreinterpretq_u8_u32(u3);
        uint8x16_t a0 = vuzp1q_u8(q0, q1), a1 = vuzp2q_u8(q0, q1);
        uint8x16_t a2 = vuzp1q_u8(q2, q3), a3 = vuzp2q_u8(q2, q3);
        uint8x16_t t0 = vuzp1q_u8(a0, a2), t2 = vuzp2q_u8(a0, a2);
        uint8x16_t t1 = vuzp1q_u8(a1, a3), t3 = vuzp2q_u8(a1, a3);

        t0 = veorq_u8(t0, veorq_u8(vqtbl1q_u8(la0, idxA), vqtbl1q_u8(lb0, idxB)));
        t1 = veorq_u8(t1, veorq_u8(vqtbl1q_u8(la1, idxA), vqtbl1q_u8(lb1, idxB)));
        t2 = veorq_u8(t2, veorq_u8(vqtbl1q_u8(la2, idxA), vqtbl1q_u8(lb2, idxB)));
        t3 = veorq_u8(t3, veorq_u8(vqtbl1q_u8(la3, idxA), vqtbl1q_u8(lb3, idxB)));

        uint16x8_t b0 = vreinterpretq_u16_u8(vzip1q_u8(t0, t1));
        uint16x8_t b1 = vreinterpretq_u16_u8(vzip1q_u8(t2, t3));
        uint16x8_t b2 = vreinterpretq_u16_u8(vzip2q_u8(t0, t1));
        uint16x8_t b3 = vreinterpretq_u16_u8(vzip2q_u8(t2, t3));
        u0 = vreinterpretq_u32_u16(vzip1q_u16(b0, b1));
        u1 = vreinterpretq_u32_u16(vzip2q_u16(b0, b1));
        u2 = vreinterpretq_u32_u16(vzip1q_u16(b2, b3));
        u3 = vreinterpretq_u32_u16(vzip2q_u16(b2, b3));

        vst1q_lane_u32(&mat_u32[r +  0][w32], u0, 0);
        vst1q_lane_u32(&mat_u32[r +  1][w32], u0, 1);
        vst1q_lane_u32(&mat_u32[r +  2][w32], u0, 2);
        vst1q_lane_u32(&mat_u32[r +  3][w32], u0, 3);
        vst1q_lane_u32(&mat_u32[r +  4][w32], u1, 0);
        vst1q_lane_u32(&mat_u32[r +  5][w32], u1, 1);
        vst1q_lane_u32(&mat_u32[r +  6][w32], u1, 2);
        vst1q_lane_u32(&mat_u32[r +  7][w32], u1, 3);
        vst1q_lane_u32(&mat_u32[r +  8][w32], u2, 0);
        vst1q_lane_u32(&mat_u32[r +  9][w32], u2, 1);
        vst1q_lane_u32(&mat_u32[r + 10][w32], u2, 2);
        vst1q_lane_u32(&mat_u32[r + 11][w32], u2, 3);
        vst1q_lane_u32(&mat_u32[r + 12][w32], u3, 0);
        vst1q_lane_u32(&mat_u32[r + 13][w32], u3, 1);
        vst1q_lane_u32(&mat_u32[r + 14][w32], u3, 2);
        vst1q_lane_u32(&mat_u32[r + 15][w32], u3, 3);
    }
}

/* In-place 16x16 byte transpose of columns 0..nBlocks_I-1 only (mat[][nBlocks_I] untouched for f-variant). */
static __attribute__((noinline)) void mat_transpose_inplace(vec128 mat[PK_NROWS][MAT_V_COLS])
{
    int g, c;
    for (g = 0; g < NGROUPS; g++) {
        int r = g << 4;
        for (c = 0; c < nBlocks_I; c++) {
            uint8x16_t r0  = vreinterpretq_u8_u64(mat[r +  0][c]);
            uint8x16_t r1  = vreinterpretq_u8_u64(mat[r +  1][c]);
            uint8x16_t r2  = vreinterpretq_u8_u64(mat[r +  2][c]);
            uint8x16_t r3  = vreinterpretq_u8_u64(mat[r +  3][c]);
            uint8x16_t r4  = vreinterpretq_u8_u64(mat[r +  4][c]);
            uint8x16_t r5  = vreinterpretq_u8_u64(mat[r +  5][c]);
            uint8x16_t r6  = vreinterpretq_u8_u64(mat[r +  6][c]);
            uint8x16_t r7  = vreinterpretq_u8_u64(mat[r +  7][c]);
            uint8x16_t r8  = vreinterpretq_u8_u64(mat[r +  8][c]);
            uint8x16_t r9  = vreinterpretq_u8_u64(mat[r +  9][c]);
            uint8x16_t r10 = vreinterpretq_u8_u64(mat[r + 10][c]);
            uint8x16_t r11 = vreinterpretq_u8_u64(mat[r + 11][c]);
            uint8x16_t r12 = vreinterpretq_u8_u64(mat[r + 12][c]);
            uint8x16_t r13 = vreinterpretq_u8_u64(mat[r + 13][c]);
            uint8x16_t r14 = vreinterpretq_u8_u64(mat[r + 14][c]);
            uint8x16_t r15 = vreinterpretq_u8_u64(mat[r + 15][c]);

            TRANSPOSE_16X16_BYTES(r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15);

            mat[r +  0][c] = vreinterpretq_u64_u8(r0);
            mat[r +  1][c] = vreinterpretq_u64_u8(r1);
            mat[r +  2][c] = vreinterpretq_u64_u8(r2);
            mat[r +  3][c] = vreinterpretq_u64_u8(r3);
            mat[r +  4][c] = vreinterpretq_u64_u8(r4);
            mat[r +  5][c] = vreinterpretq_u64_u8(r5);
            mat[r +  6][c] = vreinterpretq_u64_u8(r6);
            mat[r +  7][c] = vreinterpretq_u64_u8(r7);
            mat[r +  8][c] = vreinterpretq_u64_u8(r8);
            mat[r +  9][c] = vreinterpretq_u64_u8(r9);
            mat[r + 10][c] = vreinterpretq_u64_u8(r10);
            mat[r + 11][c] = vreinterpretq_u64_u8(r11);
            mat[r + 12][c] = vreinterpretq_u64_u8(r12);
            mat[r + 13][c] = vreinterpretq_u64_u8(r13);
            mat[r + 14][c] = vreinterpretq_u64_u8(r14);
            mat[r + 15][c] = vreinterpretq_u64_u8(r15);
        }
    }
}

static __attribute__((noinline)) void par_col_to_st(
    uint8x16_t st[4][NGROUPS][4],
    const vec128 par[PK_NROWS][par_width],
    int col)
{
    int g;
    for (g = 0; g < NGROUPS; g++) {
        int r = g << 4;
        uint8x16_t r0  = vreinterpretq_u8_u64(par[r +  0][col]);
        uint8x16_t r1  = vreinterpretq_u8_u64(par[r +  1][col]);
        uint8x16_t r2  = vreinterpretq_u8_u64(par[r +  2][col]);
        uint8x16_t r3  = vreinterpretq_u8_u64(par[r +  3][col]);
        uint8x16_t r4  = vreinterpretq_u8_u64(par[r +  4][col]);
        uint8x16_t r5  = vreinterpretq_u8_u64(par[r +  5][col]);
        uint8x16_t r6  = vreinterpretq_u8_u64(par[r +  6][col]);
        uint8x16_t r7  = vreinterpretq_u8_u64(par[r +  7][col]);
        uint8x16_t r8  = vreinterpretq_u8_u64(par[r +  8][col]);
        uint8x16_t r9  = vreinterpretq_u8_u64(par[r +  9][col]);
        uint8x16_t r10 = vreinterpretq_u8_u64(par[r + 10][col]);
        uint8x16_t r11 = vreinterpretq_u8_u64(par[r + 11][col]);
        uint8x16_t r12 = vreinterpretq_u8_u64(par[r + 12][col]);
        uint8x16_t r13 = vreinterpretq_u8_u64(par[r + 13][col]);
        uint8x16_t r14 = vreinterpretq_u8_u64(par[r + 14][col]);
        uint8x16_t r15 = vreinterpretq_u8_u64(par[r + 15][col]);

        TRANSPOSE_16X16_BYTES(r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15);

        st[0][g][0] = r0;  st[0][g][1] = r1;  st[0][g][2] = r2;  st[0][g][3] = r3;
        st[1][g][0] = r4;  st[1][g][1] = r5;  st[1][g][2] = r6;  st[1][g][3] = r7;
        st[2][g][0] = r8;  st[2][g][1] = r9;  st[2][g][2] = r10; st[2][g][3] = r11;
        st[3][g][0] = r12; st[3][g][1] = r13; st[3][g][2] = r14; st[3][g][3] = r15;
    }
}

static __attribute__((noinline)) void mat_extra_to_st(
    uint8x16_t st[4][NGROUPS][4],
    const vec128 mat[PK_NROWS][MAT_V_COLS])
{
    int g;
    for (g = 0; g < NGROUPS; g++) {
        int r = g << 4;
        uint8x16_t r0  = vreinterpretq_u8_u64(mat[r +  0][nBlocks_I]);
        uint8x16_t r1  = vreinterpretq_u8_u64(mat[r +  1][nBlocks_I]);
        uint8x16_t r2  = vreinterpretq_u8_u64(mat[r +  2][nBlocks_I]);
        uint8x16_t r3  = vreinterpretq_u8_u64(mat[r +  3][nBlocks_I]);
        uint8x16_t r4  = vreinterpretq_u8_u64(mat[r +  4][nBlocks_I]);
        uint8x16_t r5  = vreinterpretq_u8_u64(mat[r +  5][nBlocks_I]);
        uint8x16_t r6  = vreinterpretq_u8_u64(mat[r +  6][nBlocks_I]);
        uint8x16_t r7  = vreinterpretq_u8_u64(mat[r +  7][nBlocks_I]);
        uint8x16_t r8  = vreinterpretq_u8_u64(mat[r +  8][nBlocks_I]);
        uint8x16_t r9  = vreinterpretq_u8_u64(mat[r +  9][nBlocks_I]);
        uint8x16_t r10 = vreinterpretq_u8_u64(mat[r + 10][nBlocks_I]);
        uint8x16_t r11 = vreinterpretq_u8_u64(mat[r + 11][nBlocks_I]);
        uint8x16_t r12 = vreinterpretq_u8_u64(mat[r + 12][nBlocks_I]);
        uint8x16_t r13 = vreinterpretq_u8_u64(mat[r + 13][nBlocks_I]);
        uint8x16_t r14 = vreinterpretq_u8_u64(mat[r + 14][nBlocks_I]);
        uint8x16_t r15 = vreinterpretq_u8_u64(mat[r + 15][nBlocks_I]);

        TRANSPOSE_16X16_BYTES(r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15);

        st[0][g][0] = r0;  st[0][g][1] = r1;  st[0][g][2] = r2;  st[0][g][3] = r3;
        st[1][g][0] = r4;  st[1][g][1] = r5;  st[1][g][2] = r6;  st[1][g][3] = r7;
        st[2][g][0] = r8;  st[2][g][1] = r9;  st[2][g][2] = r10; st[2][g][3] = r11;
        st[3][g][0] = r12; st[3][g][1] = r13; st[3][g][2] = r14; st[3][g][3] = r15;
    }
}

static __attribute__((noinline)) void par_st_to_col(
    vec128 par[PK_NROWS][par_width],
    const uint8x16_t st[4][NGROUPS][4],
    int col)
{
    int g;
    for (g = 0; g < NGROUPS; g++) {
        int r = g << 4;
        uint8x16_t r0  = st[0][g][0], r1  = st[0][g][1], r2  = st[0][g][2], r3  = st[0][g][3];
        uint8x16_t r4  = st[1][g][0], r5  = st[1][g][1], r6  = st[1][g][2], r7  = st[1][g][3];
        uint8x16_t r8  = st[2][g][0], r9  = st[2][g][1], r10 = st[2][g][2], r11 = st[2][g][3];
        uint8x16_t r12 = st[3][g][0], r13 = st[3][g][1], r14 = st[3][g][2], r15 = st[3][g][3];

        TRANSPOSE_16X16_BYTES(r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15);

        par[r +  0][col] = vreinterpretq_u64_u8(r0);
        par[r +  1][col] = vreinterpretq_u64_u8(r1);
        par[r +  2][col] = vreinterpretq_u64_u8(r2);
        par[r +  3][col] = vreinterpretq_u64_u8(r3);
        par[r +  4][col] = vreinterpretq_u64_u8(r4);
        par[r +  5][col] = vreinterpretq_u64_u8(r5);
        par[r +  6][col] = vreinterpretq_u64_u8(r6);
        par[r +  7][col] = vreinterpretq_u64_u8(r7);
        par[r +  8][col] = vreinterpretq_u64_u8(r8);
        par[r +  9][col] = vreinterpretq_u64_u8(r9);
        par[r + 10][col] = vreinterpretq_u64_u8(r10);
        par[r + 11][col] = vreinterpretq_u64_u8(r11);
        par[r + 12][col] = vreinterpretq_u64_u8(r12);
        par[r + 13][col] = vreinterpretq_u64_u8(r13);
        par[r + 14][col] = vreinterpretq_u64_u8(r14);
        par[r + 15][col] = vreinterpretq_u64_u8(r15);
    }
}

static const uint8_t LOWER_MASK_LO[16] = {
    0x00, 0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF
};

static const uint8_t LOWER_MASK_HI[16] = {
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F
};

static __attribute__((noinline)) void m4ri_apply_4x16_L(
    uint8x16_t st[NGROUPS][4],
    const vec128 mat_T[PK_NROWS][MAT_V_COLS])
{
    const uint8x16_t v0f = vdupq_n_u8(0x0F);
    const uint8x16_t mlo = vld1q_u8(LOWER_MASK_LO);
    const uint8x16_t mhi = vld1q_u8(LOWER_MASK_HI);
    int g_src, g_tgt;

    for (g_src = NGROUPS - 1; g_src >= 0; g_src--) {
        uint8x16_t s0 = st[g_src][0], s1 = st[g_src][1];
        uint8x16_t s2 = st[g_src][2], s3 = st[g_src][3];

        uint16x8_t b0 = vreinterpretq_u16_u8(vzip1q_u8(s0, s1));
        uint16x8_t b1 = vreinterpretq_u16_u8(vzip1q_u8(s2, s3));
        uint16x8_t b2 = vreinterpretq_u16_u8(vzip2q_u8(s0, s1));
        uint16x8_t b3 = vreinterpretq_u16_u8(vzip2q_u8(s2, s3));
        uint32x4_t u0 = vreinterpretq_u32_u16(vzip1q_u16(b0, b1));
        uint32x4_t u1 = vreinterpretq_u32_u16(vzip2q_u16(b0, b1));
        uint32x4_t u2 = vreinterpretq_u32_u16(vzip1q_u16(b2, b3));
        uint32x4_t u3 = vreinterpretq_u32_u16(vzip2q_u16(b2, b3));

        uint8x16_t l00, l01, l02, l03, l10, l11, l12, l13;
        uint8x16_t l20, l21, l22, l23, l30, l31, l32, l33;
        m4ri_build_lut4(vgetq_lane_u32(u0, 0), vgetq_lane_u32(u0, 1),
                        vgetq_lane_u32(u0, 2), vgetq_lane_u32(u0, 3), &l00, &l01, &l02, &l03);
        m4ri_build_lut4(vgetq_lane_u32(u1, 0), vgetq_lane_u32(u1, 1),
                        vgetq_lane_u32(u1, 2), vgetq_lane_u32(u1, 3), &l10, &l11, &l12, &l13);
        m4ri_build_lut4(vgetq_lane_u32(u2, 0), vgetq_lane_u32(u2, 1),
                        vgetq_lane_u32(u2, 2), vgetq_lane_u32(u2, 3), &l20, &l21, &l22, &l23);
        m4ri_build_lut4(vgetq_lane_u32(u3, 0), vgetq_lane_u32(u3, 1),
                        vgetq_lane_u32(u3, 2), vgetq_lane_u32(u3, 3), &l30, &l31, &l32, &l33);

        int c_v  = g_src >> 3;
        int b_lo = (g_src & 7) << 1;

        {
            uint8x16_t mb0 = vandq_u8(vreinterpretq_u8_u64(mat_T[(g_src << 4) + b_lo    ][c_v]), mlo);
            uint8x16_t mb1 = vandq_u8(vreinterpretq_u8_u64(mat_T[(g_src << 4) + b_lo + 1][c_v]), mhi);
            uint8x16_t i0 = vandq_u8(mb0, v0f), i1 = vshrq_n_u8(mb0, 4);
            uint8x16_t i2 = vandq_u8(mb1, v0f), i3 = vshrq_n_u8(mb1, 4);
            st[g_src][0] = veorq_u8(s0, veorq_u8(veorq_u8(vqtbl1q_u8(l00, i0), vqtbl1q_u8(l10, i1)),
                                                 veorq_u8(vqtbl1q_u8(l20, i2), vqtbl1q_u8(l30, i3))));
            st[g_src][1] = veorq_u8(s1, veorq_u8(veorq_u8(vqtbl1q_u8(l01, i0), vqtbl1q_u8(l11, i1)),
                                                 veorq_u8(vqtbl1q_u8(l21, i2), vqtbl1q_u8(l31, i3))));
            st[g_src][2] = veorq_u8(s2, veorq_u8(veorq_u8(vqtbl1q_u8(l02, i0), vqtbl1q_u8(l12, i1)),
                                                 veorq_u8(vqtbl1q_u8(l22, i2), vqtbl1q_u8(l32, i3))));
            st[g_src][3] = veorq_u8(s3, veorq_u8(veorq_u8(vqtbl1q_u8(l03, i0), vqtbl1q_u8(l13, i1)),
                                                 veorq_u8(vqtbl1q_u8(l23, i2), vqtbl1q_u8(l33, i3))));
        }

        for (g_tgt = g_src + 1; g_tgt < NGROUPS; g_tgt++) {
            uint8x16_t mb0 = vreinterpretq_u8_u64(mat_T[(g_tgt << 4) + b_lo    ][c_v]);
            uint8x16_t mb1 = vreinterpretq_u8_u64(mat_T[(g_tgt << 4) + b_lo + 1][c_v]);
            uint8x16_t i0 = vandq_u8(mb0, v0f), i1 = vshrq_n_u8(mb0, 4);
            uint8x16_t i2 = vandq_u8(mb1, v0f), i3 = vshrq_n_u8(mb1, 4);
            st[g_tgt][0] = veorq_u8(st[g_tgt][0], veorq_u8(veorq_u8(vqtbl1q_u8(l00, i0), vqtbl1q_u8(l10, i1)),
                                                           veorq_u8(vqtbl1q_u8(l20, i2), vqtbl1q_u8(l30, i3))));
            st[g_tgt][1] = veorq_u8(st[g_tgt][1], veorq_u8(veorq_u8(vqtbl1q_u8(l01, i0), vqtbl1q_u8(l11, i1)),
                                                           veorq_u8(vqtbl1q_u8(l21, i2), vqtbl1q_u8(l31, i3))));
            st[g_tgt][2] = veorq_u8(st[g_tgt][2], veorq_u8(veorq_u8(vqtbl1q_u8(l02, i0), vqtbl1q_u8(l12, i1)),
                                                           veorq_u8(vqtbl1q_u8(l22, i2), vqtbl1q_u8(l32, i3))));
            st[g_tgt][3] = veorq_u8(st[g_tgt][3], veorq_u8(veorq_u8(vqtbl1q_u8(l03, i0), vqtbl1q_u8(l13, i1)),
                                                           veorq_u8(vqtbl1q_u8(l23, i2), vqtbl1q_u8(l33, i3))));
        }
    }
}

static __attribute__((noinline)) void m4ri_apply_4x16_U(
    uint8x16_t st[NGROUPS][4],
    const vec128 mat_T[PK_NROWS][MAT_V_COLS],
    uint32_t row32[16],
    uint16_t umask[16])
{
    const uint8x16_t v0f = vdupq_n_u8(0x0F);
    int g_src, g_tgt, s, r;

    for (g_src = NGROUPS - 1; g_src >= 0; g_src--) {
        int c_v  = g_src >> 3;
        int b_lo = (g_src & 7) << 1;

        {
            uint8x16_t s0 = st[g_src][0], s1 = st[g_src][1];
            uint8x16_t s2 = st[g_src][2], s3 = st[g_src][3];
            uint16x8_t b0 = vreinterpretq_u16_u8(vzip1q_u8(s0, s1));
            uint16x8_t b1 = vreinterpretq_u16_u8(vzip1q_u8(s2, s3));
            uint16x8_t b2 = vreinterpretq_u16_u8(vzip2q_u8(s0, s1));
            uint16x8_t b3 = vreinterpretq_u16_u8(vzip2q_u8(s2, s3));
            vst1q_u32(row32 +  0, vreinterpretq_u32_u16(vzip1q_u16(b0, b1)));
            vst1q_u32(row32 +  4, vreinterpretq_u32_u16(vzip2q_u16(b0, b1)));
            vst1q_u32(row32 +  8, vreinterpretq_u32_u16(vzip1q_u16(b2, b3)));
            vst1q_u32(row32 + 12, vreinterpretq_u32_u16(vzip2q_u16(b2, b3)));

            uint8x16_t ulo = vreinterpretq_u8_u64(mat_T[(g_src << 4) + b_lo    ][c_v]);
            uint8x16_t uhi = vreinterpretq_u8_u64(mat_T[(g_src << 4) + b_lo + 1][c_v]);
            vst1q_u16(umask + 0, vreinterpretq_u16_u8(vzip1q_u8(ulo, uhi)));
            vst1q_u16(umask + 8, vreinterpretq_u16_u8(vzip2q_u8(ulo, uhi)));
        }

        for (s = 15; s >= 1; s--) {
            uint32_t piv = row32[s];
            for (r = 0; r < s; r++)
                row32[r] ^= piv & -(uint32_t)((umask[r] >> s) & 1u);
        }

        {
            uint8x16_t q0 = vreinterpretq_u8_u32(vld1q_u32(row32 +  0));
            uint8x16_t q1 = vreinterpretq_u8_u32(vld1q_u32(row32 +  4));
            uint8x16_t q2 = vreinterpretq_u8_u32(vld1q_u32(row32 +  8));
            uint8x16_t q3 = vreinterpretq_u8_u32(vld1q_u32(row32 + 12));
            uint8x16_t a0 = vuzp1q_u8(q0, q1), a1 = vuzp2q_u8(q0, q1);
            uint8x16_t a2 = vuzp1q_u8(q2, q3), a3 = vuzp2q_u8(q2, q3);
            st[g_src][0] = vuzp1q_u8(a0, a2);
            st[g_src][2] = vuzp2q_u8(a0, a2);
            st[g_src][1] = vuzp1q_u8(a1, a3);
            st[g_src][3] = vuzp2q_u8(a1, a3);
        }

        if (g_src == 0)
            break;

        uint8x16_t l00, l01, l02, l03, l10, l11, l12, l13;
        uint8x16_t l20, l21, l22, l23, l30, l31, l32, l33;
        m4ri_build_lut4(row32[ 0], row32[ 1], row32[ 2], row32[ 3], &l00, &l01, &l02, &l03);
        m4ri_build_lut4(row32[ 4], row32[ 5], row32[ 6], row32[ 7], &l10, &l11, &l12, &l13);
        m4ri_build_lut4(row32[ 8], row32[ 9], row32[10], row32[11], &l20, &l21, &l22, &l23);
        m4ri_build_lut4(row32[12], row32[13], row32[14], row32[15], &l30, &l31, &l32, &l33);

        for (g_tgt = 0; g_tgt < g_src; g_tgt++) {
            uint8x16_t mb0 = vreinterpretq_u8_u64(mat_T[(g_tgt << 4) + b_lo    ][c_v]);
            uint8x16_t mb1 = vreinterpretq_u8_u64(mat_T[(g_tgt << 4) + b_lo + 1][c_v]);
            uint8x16_t i0 = vandq_u8(mb0, v0f), i1 = vshrq_n_u8(mb0, 4);
            uint8x16_t i2 = vandq_u8(mb1, v0f), i3 = vshrq_n_u8(mb1, 4);
            st[g_tgt][0] = veorq_u8(st[g_tgt][0], veorq_u8(veorq_u8(vqtbl1q_u8(l00, i0), vqtbl1q_u8(l10, i1)),
                                                           veorq_u8(vqtbl1q_u8(l20, i2), vqtbl1q_u8(l30, i3))));
            st[g_tgt][1] = veorq_u8(st[g_tgt][1], veorq_u8(veorq_u8(vqtbl1q_u8(l01, i0), vqtbl1q_u8(l11, i1)),
                                                           veorq_u8(vqtbl1q_u8(l21, i2), vqtbl1q_u8(l31, i3))));
            st[g_tgt][2] = veorq_u8(st[g_tgt][2], veorq_u8(veorq_u8(vqtbl1q_u8(l02, i0), vqtbl1q_u8(l12, i1)),
                                                           veorq_u8(vqtbl1q_u8(l22, i2), vqtbl1q_u8(l32, i3))));
            st[g_tgt][3] = veorq_u8(st[g_tgt][3], veorq_u8(veorq_u8(vqtbl1q_u8(l03, i0), vqtbl1q_u8(l13, i1)),
                                                           veorq_u8(vqtbl1q_u8(l23, i2), vqtbl1q_u8(l33, i3))));
        }
    }
}

int pk_gen(unsigned char *pk, const unsigned char *irr, uint32_t *perm, int16_t *pi, uint64_t *pivots)
{
    int i, j, k, b, c;
    int row;

    union {
        uint32_t u32[PK_NROWS][MAT_V_COLS * 4];
        uint64_t w[PK_NROWS][MAT_V_COLS * 2];
        vec128   v[PK_NROWS][MAT_V_COLS];
    } mat;

    union {
        uint64_t w[PK_NROWS][par_width * 2];
        vec128   v[PK_NROWS][par_width];
    } par;

    uint8x16_t st[4][NGROUPS][4];
    uint32_t diag_row32[16];
    uint16_t diag_umask[16];
    uint8_t elim[PK_NROWS];

    vec128 sk_int[GFBITS];
    vec128 consts[64][GFBITS];
    vec128 eval[64][GFBITS];
    vec128 prod[64][GFBITS];
    vec128 tmp[GFBITS];
    uint64_t list[1 << GFBITS];
    uint16_t ind[(1 << GFBITS) / 4];
    uint16_t ind_inv[(1 << GFBITS) / 4];
    const uint64_t one = 1;

    irr_load(sk_int, irr);
    fft(eval, sk_int);

    vec128_copy(prod[0], eval[0]);
    for (i = 1; i < 64; i++)
        vec128_mul(prod[i], prod[i - 1], eval[i]);

    vec128_inv(tmp, prod[63]);
    for (i = 62; i >= 0; i--) {
        vec128_mul(prod[i + 1], prod[i], tmp);
        vec128_mul(tmp, tmp, eval[i + 1]);
    }
    vec128_copy(prod[0], tmp);

    de_bitslicing(list, prod);

    for (i = 0; i < (1 << GFBITS); i++) {
        list[i] <<= GFBITS;
        list[i] |= (uint64_t)i;
        list[i] |= ((uint64_t)perm[i]) << 31;
    }

    crypto_sort_int64(list, 1 << GFBITS);

    for (i = 1; i < (1 << GFBITS); i++)
        if (uint64_is_equal_declassify(list[i - 1] >> 31, list[i] >> 31))
            return -1;

    to_bitslicing_2x(consts, prod, list);

    for (i = 0; i < (1 << GFBITS); i++)
        pi[i] = (int16_t)(list[i] & GFMASK);

    for (j = 0; j < MAT_V_COLS; j++)
        for (k = 0; k < GFBITS; k++)
            mat.v[k][j] = prod[j][k];

    for (i = 1; i < SYS_T; i++)
        for (j = 0; j < MAT_V_COLS; j++) {
            vec128_mul(prod[j], prod[j], consts[j]);
            for (k = 0; k < GFBITS; k++)
                mat.v[i * GFBITS + k][j] = prod[j][k];
        }

    for (i = 0; i < (1 << GFBITS) / 4; i++)
        ind_inv[i] = ind[i] = (uint16_t)i;

    /* Phase 1: 8-row panel blocked LU with exact mov_columns at b == PK_NROWS - 32 + M4RI trailing updates */
    for (b = 0; b < PK_NROWS; b += 8) {
        int w_piv = b >> 6;
        int s, p, w, w32;

        if (b == PK_NROWS - 32) {
            if (mov_columns(mat.w, pi, pivots))
                return -1;
        }

        for (k = b; k < PK_NROWS; k++)
            elim[k] = 0;

        for (s = 0; s < 8; s++) {
            row = b + s;
            j = row & 63;

            vec128 r0  = mat.v[row][0],  r1  = mat.v[row][1],  r2  = mat.v[row][2];
            vec128 r3  = mat.v[row][3],  r4  = mat.v[row][4],  r5  = mat.v[row][5];
            vec128 r6  = mat.v[row][6],  r7  = mat.v[row][7],  r8  = mat.v[row][8];
            vec128 r9  = mat.v[row][9],  r10 = mat.v[row][10], r11 = mat.v[row][11];
            vec128 r12 = mat.v[row][12], r13 = mat.v[row][13];
            uint64_t rw = mat.w[row][w_piv];
            uint16_t ind_r = ind[row];
            uint8_t elim_r = elim[row];
            const vec128 vbit = vdupq_n_u64(one << j);

            for (k = row + 1; k < PK_NROWS; k++) {
                uint64_t kw = mat.w[k][w_piv];
                vec128 mm   = vtstq_u64(vdupq_n_u64((~rw) & kw), vbit);
                uint64_t m64 = vgetq_lane_u64(mm, 0);

                rw ^= (rw ^ kw) & m64;
                uint16_cswap(&ind_r, &ind[k], (uint16_t)m64);
                {
                    uint8_t ed = (uint8_t)((elim_r ^ elim[k]) & (uint8_t)m64);
                    elim_r ^= ed;
                    elim[k] ^= ed;
                }

                vec128 *vk = mat.v[k];
                vec128 t;
                t = vk[0];  vk[0]  = vbslq_u64(mm, r0,  t); r0  = vbslq_u64(mm, t, r0);
                t = vk[1];  vk[1]  = vbslq_u64(mm, r1,  t); r1  = vbslq_u64(mm, t, r1);
                t = vk[2];  vk[2]  = vbslq_u64(mm, r2,  t); r2  = vbslq_u64(mm, t, r2);
                t = vk[3];  vk[3]  = vbslq_u64(mm, r3,  t); r3  = vbslq_u64(mm, t, r3);
                t = vk[4];  vk[4]  = vbslq_u64(mm, r4,  t); r4  = vbslq_u64(mm, t, r4);
                t = vk[5];  vk[5]  = vbslq_u64(mm, r5,  t); r5  = vbslq_u64(mm, t, r5);
                t = vk[6];  vk[6]  = vbslq_u64(mm, r6,  t); r6  = vbslq_u64(mm, t, r6);
                t = vk[7];  vk[7]  = vbslq_u64(mm, r7,  t); r7  = vbslq_u64(mm, t, r7);
                t = vk[8];  vk[8]  = vbslq_u64(mm, r8,  t); r8  = vbslq_u64(mm, t, r8);
                t = vk[9];  vk[9]  = vbslq_u64(mm, r9,  t); r9  = vbslq_u64(mm, t, r9);
                t = vk[10]; vk[10] = vbslq_u64(mm, r10, t); r10 = vbslq_u64(mm, t, r10);
                t = vk[11]; vk[11] = vbslq_u64(mm, r11, t); r11 = vbslq_u64(mm, t, r11);
                t = vk[12]; vk[12] = vbslq_u64(mm, r12, t); r12 = vbslq_u64(mm, t, r12);
                t = vk[13]; vk[13] = vbslq_u64(mm, r13, t); r13 = vbslq_u64(mm, t, r13);
            }

            ind[row] = ind_r;
            elim[row] = elim_r;
            mat.v[row][0]  = r0;  mat.v[row][1]  = r1;  mat.v[row][2]  = r2;
            mat.v[row][3]  = r3;  mat.v[row][4]  = r4;  mat.v[row][5]  = r5;
            mat.v[row][6]  = r6;  mat.v[row][7]  = r7;  mat.v[row][8]  = r8;
            mat.v[row][9]  = r9;  mat.v[row][10] = r10; mat.v[row][11] = r11;
            mat.v[row][12] = r12; mat.v[row][13] = r13;

            if (uint64_is_zero_declassify((uint64_t)crypto_int64_bitmod_01((int64_t)rw, j)))
                return -1;

            for (p = 0; p < s; p++) {
                uint64_t m = -(uint64_t)((elim_r >> p) & 1u);
                for (w = 0; w < MAT_V_COLS * 2; w++) {
                    if (w != w_piv)
                        mat.w[row][w] ^= mat.w[b + p][w] & m;
                }
            }

            {
                uint64_t piv_w = mat.w[row][w_piv];
                for (k = row + 1; k < PK_NROWS; k++) {
                    uint64_t kw = mat.w[k][w_piv];
                    uint64_t eb = (kw >> j) & 1ULL;
                    uint64_t m  = -eb;
                    elim[k] |= (uint8_t)(eb << s);
                    mat.w[k][w_piv] = (kw ^ (piv_w & m)) | (eb << j);
                }
            }
        }

        for (s = 0; s < 8; s++)
            elim[b + s] = 0;

        if (b + 8 < PK_NROWS) {
            for (w32 = 0; w32 < MAT_V_COLS * 4; w32++) {
                if ((w32 >> 1) != w_piv)
                    m4ri_phase1_update_u32col(mat.u32, elim, b, w32);
            }
        }
    }

    composeinv((1 << GFBITS) / 4, ind_inv, ind_inv, ind);
    mat_transpose_inplace(mat.v);

    for (j = 13; j < 53; j += par_width) {
        for (k = 0; k < GFBITS; k++)
            for (b = 0; b < par_width; b++)
                par.v[k][b] = prod[j + b][k];

        for (i = 1; i < SYS_T; i++) {
            for (b = 0; b < par_width; b++)
                vec128_mul(prod[j + b], prod[j + b], consts[j + b]);
            for (k = 0; k < GFBITS; k++)
                for (b = 0; b < par_width; b++)
                    par.v[i * GFBITS + k][b] = prod[j + b][k];
        }

        for (i = 0; i < PK_NROWS; i++)
            ind[i] = ind_inv[i];

        sort_rows((1 << GFBITS) / 4, PK_NROWS, ind, par.v, 0);

        /* Phase 2: Fused L1-resident M4RI apply L^-1 and apply U^-1 per column */
        for (c = 0; c < par_width; c++) {
            int sl;
            if (j == 13 && c == 0) {
                /* Column 0 already has L^-1 + mov_columns applied in mat.v[][nBlocks_I] */
                mat_extra_to_st(st, mat.v);
                for (sl = 0; sl < 4; sl++)
                    m4ri_apply_4x16_U(st[sl], mat.v, diag_row32, diag_umask);
                par_st_to_col(par.v, st, 0);
            } else {
                int n_slices = (j != 13 && c == 19) ? 1 : 4;
                par_col_to_st(st, par.v, c);
                for (sl = 0; sl < n_slices; sl++) {
                    m4ri_apply_4x16_L(st[sl], mat.v);
                    m4ri_apply_4x16_U(st[sl], mat.v, diag_row32, diag_umask);
                }
                par_st_to_col(par.v, st, c);
            }
        }

        if (j == 13) {
            for (row = 0; row < PK_NROWS; row++)
                for (k = 0; k < 20; k++)
                    store16(pk + (size_t)PK_ROW_BYTES * (size_t)row + (size_t)(k * 16), par.v[row][k]);
        } else {
            for (row = 0; row < PK_NROWS; row++) {
                unsigned char *dst = pk + (size_t)PK_ROW_BYTES * (size_t)row + (size_t)(20 * 16);
                for (k = 0; k < 19; k++)
                    store16(dst + (size_t)(k * 16), par.v[row][k]);
                store_i(dst + 304, par.w[row][38], 4);
            }
        }
    }

    return 0;
}
