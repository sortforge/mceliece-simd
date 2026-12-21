/*
 * Constant-time ARM64 NEON Niederreiter encryption:
 *   - NEON-parallel constant-time gen_e (vshlq_u64 bit-mask gen + 2x8-wide vceqq_u16 bit-scatter)
 *   - 8-row register-blocked NEON syndrome with hardware vcnt+vpadd parity tree
 * Zero Q-register spills at -O3 and -Os.
 */
#include "encrypt.h"
#include "gf.h"
#include "util.h"
#include "params.h"
#include "vec128.h"
#include "crypto_sort_int16.h"
#include "randombytes.h"
#include "crypto_declassify.h"
#include "crypto_uint16.h"
#include "crypto_uint32.h"
#include <stdint.h>
#include <string.h>

static inline crypto_uint16 uint16_is_smaller_declassify(uint16_t t, uint16_t u)
{
    crypto_uint16 mask = crypto_uint16_smaller_mask(t, u);
    crypto_declassify(&mask, sizeof mask);
    return mask;
}

static inline crypto_uint32 uint32_is_equal_declassify(uint32_t t, uint32_t u)
{
    crypto_uint32 mask = crypto_uint32_equal_mask(t, u);
    crypto_declassify(&mask, sizeof mask);
    return mask;
}

static void gen_e(unsigned char *e)
{
    int i, j, eq, count;
    const int n_words = (SYS_N + 63) / 64;

    union {
        uint16_t nums[SYS_T * 2];
        unsigned char bytes[SYS_T * 2 * sizeof(uint16_t)];
    } buf;

    uint16_t ind[SYS_T];
    uint16_t blk[SYS_T];
    uint64_t val[SYS_T];

    while (1) {
        const uint16x8_t vgfmask = vdupq_n_u16(GFMASK);
        randombytes(buf.bytes, sizeof(buf));

        for (i = 0; i < SYS_T * 2; i += 8) {
            uint16x8_t v = vreinterpretq_u16_u8(vld1q_u8(buf.bytes + i * 2));
            vst1q_u16(buf.nums + i, vandq_u16(v, vgfmask));
        }

        count = 0;
        for (i = 0; i < SYS_T * 2 && count < SYS_T; i++)
            if (uint16_is_smaller_declassify(buf.nums[i], SYS_N))
                ind[count++] = buf.nums[i];

        if (count < SYS_T)
            continue;

        crypto_sort_int16(ind, SYS_T);

        eq = 0;
        for (i = 1; i < SYS_T; i++)
            if (uint32_is_equal_declassify(ind[i - 1], ind[i]))
                eq = 1;

        if (eq == 0)
            break;
    }

    /* Constant-time NEON bit-mask generation: val[j] = 1ULL << (ind[j] & 63), blk[j] = ind[j] >> 6 */
    {
        const uint16x8_t v63    = vdupq_n_u16(63);
        const uint64x2_t vone64 = vdupq_n_u64(1);
        for (j = 0; j < SYS_T; j += 8) {
            uint16x8_t vi  = vld1q_u16(ind + j);
            uint16x8_t vb  = vshrq_n_u16(vi, 6);
            uint16x8_t vs  = vandq_u16(vi, v63);
            uint32x4_t s03 = vmovl_u16(vget_low_u16(vs));
            uint32x4_t s47 = vmovl_u16(vget_high_u16(vs));
            vst1q_u16(blk + j, vb);
            vst1q_u64(val + j + 0, vshlq_u64(vone64, vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(s03)))));
            vst1q_u64(val + j + 2, vshlq_u64(vone64, vreinterpretq_s64_u64(vmovl_u32(vget_high_u32(s03)))));
            vst1q_u64(val + j + 4, vshlq_u64(vone64, vreinterpretq_s64_u64(vmovl_u32(vget_low_u32(s47)))));
            vst1q_u64(val + j + 6, vshlq_u64(vone64, vreinterpretq_s64_u64(vmovl_u32(vget_high_u32(s47)))));
        }
    }

    /* Constant-time 2x-outer, 8x-inner NEON vceqq_u16 bit-scatter directly into e[] */
    for (i = 0; i + 1 < n_words; i += 2) {
        uint16x8_t vi0 = vdupq_n_u16((uint16_t)i);
        uint16x8_t vi1 = vdupq_n_u16((uint16_t)(i + 1));
        uint64x2_t acc0 = vdupq_n_u64(0);
        uint64x2_t acc1 = vdupq_n_u64(0);

        for (j = 0; j < SYS_T; j += 8) {
            uint16x8_t bv  = vld1q_u16(blk + j);
            uint64x2_t v01 = vld1q_u64(val + j + 0);
            uint64x2_t v23 = vld1q_u64(val + j + 2);
            uint64x2_t v45 = vld1q_u64(val + j + 4);
            uint64x2_t v67 = vld1q_u64(val + j + 6);

            int16x8_t e0  = vreinterpretq_s16_u16(vceqq_u16(bv, vi0));
            int32x4_t e0l = vmovl_s16(vget_low_s16(e0));
            int32x4_t e0h = vmovl_s16(vget_high_s16(e0));
            acc0 = vorrq_u64(acc0, vandq_u64(v01, vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(e0l)))));
            acc0 = vorrq_u64(acc0, vandq_u64(v23, vreinterpretq_u64_s64(vmovl_s32(vget_high_s32(e0l)))));
            acc0 = vorrq_u64(acc0, vandq_u64(v45, vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(e0h)))));
            acc0 = vorrq_u64(acc0, vandq_u64(v67, vreinterpretq_u64_s64(vmovl_s32(vget_high_s32(e0h)))));

            int16x8_t e1  = vreinterpretq_s16_u16(vceqq_u16(bv, vi1));
            int32x4_t e1l = vmovl_s16(vget_low_s16(e1));
            int32x4_t e1h = vmovl_s16(vget_high_s16(e1));
            acc1 = vorrq_u64(acc1, vandq_u64(v01, vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(e1l)))));
            acc1 = vorrq_u64(acc1, vandq_u64(v23, vreinterpretq_u64_s64(vmovl_s32(vget_high_s32(e1l)))));
            acc1 = vorrq_u64(acc1, vandq_u64(v45, vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(e1h)))));
            acc1 = vorrq_u64(acc1, vandq_u64(v67, vreinterpretq_u64_s64(vmovl_s32(vget_high_s32(e1h)))));
        }

        uint64x2_t pair = vorrq_u64(vtrn1q_u64(acc0, acc1), vtrn2q_u64(acc0, acc1));
        vst1q_u8(e + i * 8, vreinterpretq_u8_u64(pair));
    }

    /* Final trailing word (SYS_N % 64 == 32 for both 348864 and 6688128) */
    {
        uint16x8_t vi = vdupq_n_u16((uint16_t)(n_words - 1));
        uint64x2_t acc = vdupq_n_u64(0);
        uint64_t last_w;

        for (j = 0; j < SYS_T; j += 8) {
            int16x8_t e0  = vreinterpretq_s16_u16(vceqq_u16(vld1q_u16(blk + j), vi));
            int32x4_t e0l = vmovl_s16(vget_low_s16(e0));
            int32x4_t e0h = vmovl_s16(vget_high_s16(e0));
            acc = vorrq_u64(acc, vandq_u64(vld1q_u64(val + j + 0), vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(e0l)))));
            acc = vorrq_u64(acc, vandq_u64(vld1q_u64(val + j + 2), vreinterpretq_u64_s64(vmovl_s32(vget_high_s32(e0l)))));
            acc = vorrq_u64(acc, vandq_u64(vld1q_u64(val + j + 4), vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(e0h)))));
            acc = vorrq_u64(acc, vandq_u64(vld1q_u64(val + j + 6), vreinterpretq_u64_s64(vmovl_s32(vget_high_s32(e0h)))));
        }

        last_w = vgetq_lane_u64(acc, 0) | vgetq_lane_u64(acc, 1);
        for (j = 0; j < (SYS_N % 64); j += 8)
            e[(n_words - 1) * 8 + (j / 8)] = (unsigned char)((last_w >> j) & 0xFF);
    }
}

/* 8-row-parallel ARM64 NEON syndrome computation (zero spills, hardware vcnt+vpadd parity). */
static void syndrome_neon(unsigned char *s, const unsigned char *pk, const unsigned char *e)
{
    static const int8_t sh8[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    const int8x8_t vsh = vld1_s8(sh8);
    const unsigned char *e_ptr = e + SYND_BYTES;
    const int vec_bytes = PK_ROW_BYTES & ~15;
    const uint32x4_t ve_tail = vdupq_n_u32(load4(e_ptr + vec_bytes));
    int i, j;

    for (i = 0; i < PK_NROWS; i += 8) {
        const unsigned char *p0 = pk + (size_t)PK_ROW_BYTES * (size_t)(i + 0);
        const unsigned char *p1 = pk + (size_t)PK_ROW_BYTES * (size_t)(i + 1);
        const unsigned char *p2 = pk + (size_t)PK_ROW_BYTES * (size_t)(i + 2);
        const unsigned char *p3 = pk + (size_t)PK_ROW_BYTES * (size_t)(i + 3);
        const unsigned char *p4 = pk + (size_t)PK_ROW_BYTES * (size_t)(i + 4);
        const unsigned char *p5 = pk + (size_t)PK_ROW_BYTES * (size_t)(i + 5);
        const unsigned char *p6 = pk + (size_t)PK_ROW_BYTES * (size_t)(i + 6);
        const unsigned char *p7 = pk + (size_t)PK_ROW_BYTES * (size_t)(i + 7);

        uint8x16_t a0 = vdupq_n_u8(0), a1 = vdupq_n_u8(0);
        uint8x16_t a2 = vdupq_n_u8(0), a3 = vdupq_n_u8(0);
        uint8x16_t a4 = vdupq_n_u8(0), a5 = vdupq_n_u8(0);
        uint8x16_t a6 = vdupq_n_u8(0), a7 = vdupq_n_u8(0);

        for (j = 0; j < vec_bytes; j += 16) {
            uint8x16_t ev = vld1q_u8(e_ptr + j);
            a0 = veorq_u8(a0, vandq_u8(vld1q_u8(p0 + j), ev));
            a1 = veorq_u8(a1, vandq_u8(vld1q_u8(p1 + j), ev));
            a2 = veorq_u8(a2, vandq_u8(vld1q_u8(p2 + j), ev));
            a3 = veorq_u8(a3, vandq_u8(vld1q_u8(p3 + j), ev));
            a4 = veorq_u8(a4, vandq_u8(vld1q_u8(p4 + j), ev));
            a5 = veorq_u8(a5, vandq_u8(vld1q_u8(p5 + j), ev));
            a6 = veorq_u8(a6, vandq_u8(vld1q_u8(p6 + j), ev));
            a7 = veorq_u8(a7, vandq_u8(vld1q_u8(p7 + j), ev));
        }

        /* Packed NEON parity tree across all 8 rows + trailing 4 bytes */
        uint32_t t0[4] = {
            load4(p0 + vec_bytes), load4(p1 + vec_bytes),
            load4(p2 + vec_bytes), load4(p3 + vec_bytes)
        };
        uint32_t t1[4] = {
            load4(p4 + vec_bytes), load4(p5 + vec_bytes),
            load4(p6 + vec_bytes), load4(p7 + vec_bytes)
        };
        uint8x16_t tc0 = vcntq_u8(vreinterpretq_u8_u32(vandq_u32(vld1q_u32(t0), ve_tail)));
        uint8x16_t tc1 = vcntq_u8(vreinterpretq_u8_u32(vandq_u32(vld1q_u32(t1), ve_tail)));
        uint8x16_t tsum = vpaddq_u8(tc0, tc1);
        uint8x8_t  tpar = vpadd_u8(vget_low_u8(tsum), vget_high_u8(tsum));

        uint8x16_t p01 = vpaddq_u8(vcntq_u8(a0), vcntq_u8(a1));
        uint8x16_t p23 = vpaddq_u8(vcntq_u8(a2), vcntq_u8(a3));
        uint8x16_t p45 = vpaddq_u8(vcntq_u8(a4), vcntq_u8(a5));
        uint8x16_t p67 = vpaddq_u8(vcntq_u8(a6), vcntq_u8(a7));

        uint8x16_t q03 = vpaddq_u8(p01, p23);
        uint8x16_t q47 = vpaddq_u8(p45, p67);
        uint8x16_t r07 = vpaddq_u8(q03, q47);

        uint8x8_t par = veor_u8(vpadd_u8(vget_low_u8(r07), vget_high_u8(r07)), tpar);
        par = vand_u8(par, vdup_n_u8(1));
        uint8_t sbyte = vaddv_u8(vshl_u8(par, vsh));
        s[i >> 3] = (unsigned char)(e[i >> 3] ^ sbyte);
    }
}

void pke_encrypt(unsigned char *s, const unsigned char *pk, unsigned char *e)
{
    gen_e(e);
    syndrome_neon(s, pk, e);
}
