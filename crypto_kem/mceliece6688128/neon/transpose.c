/*
 * Clean-slate ARM64 NEON register-resident bit-matrix transposes:
 *   - transpose_64x128_sp: two independent 64x64 bit matrices in uint64x2_t[64]
 *   - transpose_64x64:     single 64x64 bit matrix in uint64_t[64]
 *
 * Uses baseline ARMv8-A NEON trn1/trn2 (32/16/8-bit), sli/sri (4-bit),
 * and bit/bif (2/1-bit) with <= 14 live Q-registers and zero stack spills.
 */
#include "transpose.h"

#define TRN32_PAIR(a, b) do { \
    uint32x4_t _a = vreinterpretq_u32_u64(a); \
    uint32x4_t _b = vreinterpretq_u32_u64(b); \
    (a) = vreinterpretq_u64_u32(vtrn1q_u32(_a, _b)); \
    (b) = vreinterpretq_u64_u32(vtrn2q_u32(_a, _b)); \
} while (0)

#define TRN16_PAIR(a, b) do { \
    uint16x8_t _a = vreinterpretq_u16_u64(a); \
    uint16x8_t _b = vreinterpretq_u16_u64(b); \
    (a) = vreinterpretq_u64_u16(vtrn1q_u16(_a, _b)); \
    (b) = vreinterpretq_u64_u16(vtrn2q_u16(_a, _b)); \
} while (0)

#define TRN8_PAIR(a, b) do { \
    uint8x16_t _a = vreinterpretq_u8_u64(a); \
    uint8x16_t _b = vreinterpretq_u8_u64(b); \
    (a) = vreinterpretq_u64_u8(vtrn1q_u8(_a, _b)); \
    (b) = vreinterpretq_u64_u8(vtrn2q_u8(_a, _b)); \
} while (0)

#define SWAP_NIBBLE(a, b) do { \
    uint8x16_t _a = (a); \
    uint8x16_t _b = (b); \
    (a) = vsliq_n_u8(_a, _b, 4); \
    (b) = vsriq_n_u8(_b, _a, 4); \
} while (0)

#define SWAP_BITS_MASK(a, b, s, mask) do { \
    uint8x16_t _a = (a); \
    uint8x16_t _b = (b); \
    uint8x16_t _t0 = vshlq_n_u8(_b, (s)); \
    uint8x16_t _t1 = vshrq_n_u8(_a, (s)); \
    (a) = vbslq_u8((mask), _a, _t0); \
    (b) = vbslq_u8((mask), _t1, _b); \
} while (0)

void transpose_64x128_sp(vec128 *in)
{
    int g;
    const uint8x16_t m2 = vdupq_n_u8(0x33);
    const uint8x16_t m1 = vdupq_n_u8(0x55);

    /* Pass 1: 32-bit, 16-bit, and 8-bit stages across 8 groups of stride-8 vectors */
    for (g = 0; g < 8; g++) {
        vec128 r0 = in[g +  0];
        vec128 r1 = in[g +  8];
        vec128 r2 = in[g + 16];
        vec128 r3 = in[g + 24];
        vec128 r4 = in[g + 32];
        vec128 r5 = in[g + 40];
        vec128 r6 = in[g + 48];
        vec128 r7 = in[g + 56];

        TRN32_PAIR(r0, r4);
        TRN32_PAIR(r1, r5);
        TRN32_PAIR(r2, r6);
        TRN32_PAIR(r3, r7);

        TRN16_PAIR(r0, r2);
        TRN16_PAIR(r1, r3);
        TRN16_PAIR(r4, r6);
        TRN16_PAIR(r5, r7);

        TRN8_PAIR(r0, r1);
        TRN8_PAIR(r2, r3);
        TRN8_PAIR(r4, r5);
        TRN8_PAIR(r6, r7);

        in[g +  0] = r0;
        in[g +  8] = r1;
        in[g + 16] = r2;
        in[g + 24] = r3;
        in[g + 32] = r4;
        in[g + 40] = r5;
        in[g + 48] = r6;
        in[g + 56] = r7;
    }

    /* Pass 2: 4-bit (sli/sri), 2-bit, and 1-bit stages across 8 contiguous groups */
    for (g = 0; g < 64; g += 8) {
        uint8x16_t r0 = vreinterpretq_u8_u64(in[g + 0]);
        uint8x16_t r1 = vreinterpretq_u8_u64(in[g + 1]);
        uint8x16_t r2 = vreinterpretq_u8_u64(in[g + 2]);
        uint8x16_t r3 = vreinterpretq_u8_u64(in[g + 3]);
        uint8x16_t r4 = vreinterpretq_u8_u64(in[g + 4]);
        uint8x16_t r5 = vreinterpretq_u8_u64(in[g + 5]);
        uint8x16_t r6 = vreinterpretq_u8_u64(in[g + 6]);
        uint8x16_t r7 = vreinterpretq_u8_u64(in[g + 7]);

        SWAP_NIBBLE(r0, r4);
        SWAP_NIBBLE(r1, r5);
        SWAP_NIBBLE(r2, r6);
        SWAP_NIBBLE(r3, r7);

        SWAP_BITS_MASK(r0, r2, 2, m2);
        SWAP_BITS_MASK(r1, r3, 2, m2);
        SWAP_BITS_MASK(r4, r6, 2, m2);
        SWAP_BITS_MASK(r5, r7, 2, m2);

        SWAP_BITS_MASK(r0, r1, 1, m1);
        SWAP_BITS_MASK(r2, r3, 1, m1);
        SWAP_BITS_MASK(r4, r5, 1, m1);
        SWAP_BITS_MASK(r6, r7, 1, m1);

        in[g + 0] = vreinterpretq_u64_u8(r0);
        in[g + 1] = vreinterpretq_u64_u8(r1);
        in[g + 2] = vreinterpretq_u64_u8(r2);
        in[g + 3] = vreinterpretq_u64_u8(r3);
        in[g + 4] = vreinterpretq_u64_u8(r4);
        in[g + 5] = vreinterpretq_u64_u8(r5);
        in[g + 6] = vreinterpretq_u64_u8(r6);
        in[g + 7] = vreinterpretq_u64_u8(r7);
    }
}

void transpose_64x64(uint64_t *in)
{
    int g;
    const uint8x16_t m2 = vdupq_n_u8(0x33);
    const uint8x16_t m1 = vdupq_n_u8(0x55);

    /* Pass 1: treat in[0..63] as 32 pairs of rows; 4 groups of 8 vec128s = 16 rows/group */
    for (g = 0; g < 4; g++) {
        vec128 r0 = vld1q_u64(in + 2 * (g +  0));
        vec128 r1 = vld1q_u64(in + 2 * (g +  4));
        vec128 r2 = vld1q_u64(in + 2 * (g +  8));
        vec128 r3 = vld1q_u64(in + 2 * (g + 12));
        vec128 r4 = vld1q_u64(in + 2 * (g + 16));
        vec128 r5 = vld1q_u64(in + 2 * (g + 20));
        vec128 r6 = vld1q_u64(in + 2 * (g + 24));
        vec128 r7 = vld1q_u64(in + 2 * (g + 28));

        TRN32_PAIR(r0, r4);
        TRN32_PAIR(r1, r5);
        TRN32_PAIR(r2, r6);
        TRN32_PAIR(r3, r7);

        TRN16_PAIR(r0, r2);
        TRN16_PAIR(r1, r3);
        TRN16_PAIR(r4, r6);
        TRN16_PAIR(r5, r7);

        TRN8_PAIR(r0, r1);
        TRN8_PAIR(r2, r3);
        TRN8_PAIR(r4, r5);
        TRN8_PAIR(r6, r7);

        vst1q_u64(in + 2 * (g +  0), r0);
        vst1q_u64(in + 2 * (g +  4), r1);
        vst1q_u64(in + 2 * (g +  8), r2);
        vst1q_u64(in + 2 * (g + 12), r3);
        vst1q_u64(in + 2 * (g + 16), r4);
        vst1q_u64(in + 2 * (g + 20), r5);
        vst1q_u64(in + 2 * (g + 24), r6);
        vst1q_u64(in + 2 * (g + 28), r7);
    }

    /* Pass 2: 8 contiguous groups of 4 vec128s = 8 rows/group */
    for (g = 0; g < 64; g += 8) {
        uint8x16_t r0 = vreinterpretq_u8_u64(vld1q_u64(in + g + 0));
        uint8x16_t r1 = vreinterpretq_u8_u64(vld1q_u64(in + g + 2));
        uint8x16_t r2 = vreinterpretq_u8_u64(vld1q_u64(in + g + 4));
        uint8x16_t r3 = vreinterpretq_u8_u64(vld1q_u64(in + g + 6));

        SWAP_NIBBLE(r0, r2);
        SWAP_NIBBLE(r1, r3);

        SWAP_BITS_MASK(r0, r1, 2, m2);
        SWAP_BITS_MASK(r2, r3, 2, m2);

        /* Deinterleave even/odd rows into 64-bit lanes for 1-bit swap */
        uint64x2_t q0 = vreinterpretq_u64_u8(r0);
        uint64x2_t q1 = vreinterpretq_u64_u8(r1);
        uint64x2_t q2 = vreinterpretq_u64_u8(r2);
        uint64x2_t q3 = vreinterpretq_u64_u8(r3);

        uint8x16_t e0 = vreinterpretq_u8_u64(vtrn1q_u64(q0, q1));
        uint8x16_t o0 = vreinterpretq_u8_u64(vtrn2q_u64(q0, q1));
        uint8x16_t e1 = vreinterpretq_u8_u64(vtrn1q_u64(q2, q3));
        uint8x16_t o1 = vreinterpretq_u8_u64(vtrn2q_u64(q2, q3));

        SWAP_BITS_MASK(e0, o0, 1, m1);
        SWAP_BITS_MASK(e1, o1, 1, m1);

        q0 = vreinterpretq_u64_u8(e0);
        q1 = vreinterpretq_u64_u8(o0);
        q2 = vreinterpretq_u64_u8(e1);
        q3 = vreinterpretq_u64_u8(o1);

        vst1q_u64(in + g + 0, vtrn1q_u64(q0, q1));
        vst1q_u64(in + g + 2, vtrn2q_u64(q0, q1));
        vst1q_u64(in + g + 4, vtrn1q_u64(q2, q3));
        vst1q_u64(in + g + 6, vtrn2q_u64(q2, q3));
    }
}
