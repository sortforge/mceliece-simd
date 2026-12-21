/*
 * Zero-transpose 32-Q-register ARM64 NEON Benes network (n = 8192) for mceliece6688128{,f}.
 *
 * Eliminates all 64x128 bit-matrix transposes from both control-bit loading and
 * permutation application. All 25 layers execute directly on r[0..63] (two 4096-bit
 * halves) in 3 register-resident passes:
 *   Pass 1: layers 0..9          (intra-Q-reg tbl/sli/sri/rev/ext/bsl + 8-Q-reg cswap)
 *   Pass 2: layers 10->11->12->11->10 (8-Q-reg stride-8 cswap across both halves)
 *   Pass 3: layers 9..0          (8-Q-reg cswap + intra-Q-reg ext/rev/sli/sri/tbl/bsl)
 * Zero Q-register stack spills at both -O3 and -Os; zero bits_int stack buffer.
 */
#include "benes.h"

#define CSWAP(a, b, cptr) do { \
    vec128 _va = (a), _vb = (b); \
    vec128 _m = vreinterpretq_u64_u8(vld1q_u8((cptr))); \
    (a) = vbslq_u64(_m, _vb, _va); \
    (b) = vbslq_u64(_m, _va, _vb); \
} while (0)

#define LAYER_S0_PAIR(a, b, cptr, tbl0, v0f, v55) do { \
    uint8x16_t _c  = vld1q_u8((cptr)); \
    uint8x16_t _lo = vqtbl1q_u8((tbl0), vandq_u8(_c, (v0f))); \
    uint8x16_t _hi = vqtbl1q_u8((tbl0), vshrq_n_u8(_c, 4)); \
    uint8x16_t _m0 = vzip1q_u8(_lo, _hi); \
    uint8x16_t _m1 = vzip2q_u8(_lo, _hi); \
    uint8x16_t _a8 = vreinterpretq_u8_u64((a)); \
    uint8x16_t _b8 = vreinterpretq_u8_u64((b)); \
    uint8x16_t _sa = vbslq_u8((v55), vshrq_n_u8(_a8, 1), vshlq_n_u8(_a8, 1)); \
    uint8x16_t _sb = vbslq_u8((v55), vshrq_n_u8(_b8, 1), vshlq_n_u8(_b8, 1)); \
    (a) = vreinterpretq_u64_u8(vbslq_u8(_m0, _sa, _a8)); \
    (b) = vreinterpretq_u64_u8(vbslq_u8(_m1, _sb, _b8)); \
} while (0)

#define LAYER_S1_PAIR(a, b, cptr, tbl1, v0f, v33) do { \
    uint8x16_t _c  = vld1q_u8((cptr)); \
    uint8x16_t _lo = vqtbl1q_u8((tbl1), vandq_u8(_c, (v0f))); \
    uint8x16_t _hi = vqtbl1q_u8((tbl1), vshrq_n_u8(_c, 4)); \
    uint8x16_t _m0 = vzip1q_u8(_lo, _hi); \
    uint8x16_t _m1 = vzip2q_u8(_lo, _hi); \
    uint8x16_t _a8 = vreinterpretq_u8_u64((a)); \
    uint8x16_t _b8 = vreinterpretq_u8_u64((b)); \
    uint8x16_t _sa = vbslq_u8((v33), vshrq_n_u8(_a8, 2), vshlq_n_u8(_a8, 2)); \
    uint8x16_t _sb = vbslq_u8((v33), vshrq_n_u8(_b8, 2), vshlq_n_u8(_b8, 2)); \
    (a) = vreinterpretq_u64_u8(vbslq_u8(_m0, _sa, _a8)); \
    (b) = vreinterpretq_u64_u8(vbslq_u8(_m1, _sb, _b8)); \
} while (0)

#define LAYER_S2_PAIR(a, b, cptr) do { \
    uint8x16_t _c  = vld1q_u8((cptr)); \
    uint8x16_t _lo = vsliq_n_u8(_c, _c, 4); \
    uint8x16_t _hi = vsriq_n_u8(_c, _c, 4); \
    uint8x16_t _m0 = vzip1q_u8(_lo, _hi); \
    uint8x16_t _m1 = vzip2q_u8(_lo, _hi); \
    uint8x16_t _a8 = vreinterpretq_u8_u64((a)); \
    uint8x16_t _b8 = vreinterpretq_u8_u64((b)); \
    uint8x16_t _sa = vsliq_n_u8(vshrq_n_u8(_a8, 4), _a8, 4); \
    uint8x16_t _sb = vsliq_n_u8(vshrq_n_u8(_b8, 4), _b8, 4); \
    (a) = vreinterpretq_u64_u8(vbslq_u8(_m0, _sa, _a8)); \
    (b) = vreinterpretq_u64_u8(vbslq_u8(_m1, _sb, _b8)); \
} while (0)

#define LAYER_S3_PAIR(a, b, cptr) do { \
    uint8x16_t _c  = vld1q_u8((cptr)); \
    uint8x16_t _m0 = vzip1q_u8(_c, _c); \
    uint8x16_t _m1 = vzip2q_u8(_c, _c); \
    uint8x16_t _a8 = vreinterpretq_u8_u64((a)); \
    uint8x16_t _b8 = vreinterpretq_u8_u64((b)); \
    (a) = vreinterpretq_u64_u8(vbslq_u8(_m0, vrev16q_u8(_a8), _a8)); \
    (b) = vreinterpretq_u64_u8(vbslq_u8(_m1, vrev16q_u8(_b8), _b8)); \
} while (0)

#define LAYER_S4_PAIR(a, b, cptr) do { \
    uint16x8_t _c   = vreinterpretq_u16_u8(vld1q_u8((cptr))); \
    uint16x8_t _m0  = vzip1q_u16(_c, _c); \
    uint16x8_t _m1  = vzip2q_u16(_c, _c); \
    uint16x8_t _a16 = vreinterpretq_u16_u64((a)); \
    uint16x8_t _b16 = vreinterpretq_u16_u64((b)); \
    (a) = vreinterpretq_u64_u16(vbslq_u16(_m0, vrev32q_u16(_a16), _a16)); \
    (b) = vreinterpretq_u64_u16(vbslq_u16(_m1, vrev32q_u16(_b16), _b16)); \
} while (0)

#define LAYER_S5_PAIR(a, b, cptr) do { \
    uint32x4_t _c   = vreinterpretq_u32_u8(vld1q_u8((cptr))); \
    uint32x4_t _m0  = vzip1q_u32(_c, _c); \
    uint32x4_t _m1  = vzip2q_u32(_c, _c); \
    uint32x4_t _a32 = vreinterpretq_u32_u64((a)); \
    uint32x4_t _b32 = vreinterpretq_u32_u64((b)); \
    (a) = vreinterpretq_u64_u32(vbslq_u32(_m0, vrev64q_u32(_a32), _a32)); \
    (b) = vreinterpretq_u64_u32(vbslq_u32(_m1, vrev64q_u32(_b32), _b32)); \
} while (0)

#define LAYER_S6_PAIR(a, b, cptr) do { \
    uint64x2_t _c  = vreinterpretq_u64_u8(vld1q_u8((cptr))); \
    uint64x2_t _m0 = vtrn1q_u64(_c, _c); \
    uint64x2_t _m1 = vtrn2q_u64(_c, _c); \
    uint64x2_t _va = (a), _vb = (b); \
    (a) = vbslq_u64(_m0, vextq_u64(_va, _va, 1), _va); \
    (b) = vbslq_u64(_m1, vextq_u64(_vb, _vb, 1), _vb); \
} while (0)

static const uint8_t TBL_S0[16] = {
    0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F,
    0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC, 0xFF
};

static const uint8_t TBL_S1[16] = {
    0x00, 0x05, 0x0A, 0x0F, 0x50, 0x55, 0x5A, 0x5F,
    0xA0, 0xA5, 0xAA, 0xAF, 0xF0, 0xF5, 0xFA, 0xFF
};

static inline __attribute__((always_inline)) void intra_0_to_6(
    vec128 *a, vec128 *b, const unsigned char *base, int step, int off)
{
    const uint8x16_t tbl0 = vld1q_u8(TBL_S0);
    const uint8x16_t tbl1 = vld1q_u8(TBL_S1);
    const uint8x16_t v0f  = vdupq_n_u8(0x0F);
    const uint8x16_t v33  = vdupq_n_u8(0x33);
    const uint8x16_t v55  = vdupq_n_u8(0x55);
    vec128 va = *a, vb = *b;
    const unsigned char *p = base + off;
    LAYER_S0_PAIR(va, vb, p, tbl0, v0f, v55); p += step;
    LAYER_S1_PAIR(va, vb, p, tbl1, v0f, v33); p += step;
    LAYER_S2_PAIR(va, vb, p);                 p += step;
    __asm__ volatile("" : "+w"(va), "+w"(vb));
    LAYER_S3_PAIR(va, vb, p);                 p += step;
    LAYER_S4_PAIR(va, vb, p);                 p += step;
    LAYER_S5_PAIR(va, vb, p);                 p += step;
    LAYER_S6_PAIR(va, vb, p);
    *a = va;
    *b = vb;
}

static inline __attribute__((always_inline)) void intra_6_to_0(
    vec128 *a, vec128 *b, const unsigned char *base, int step, int off)
{
    const uint8x16_t tbl0 = vld1q_u8(TBL_S0);
    const uint8x16_t tbl1 = vld1q_u8(TBL_S1);
    const uint8x16_t v0f  = vdupq_n_u8(0x0F);
    const uint8x16_t v33  = vdupq_n_u8(0x33);
    const uint8x16_t v55  = vdupq_n_u8(0x55);
    vec128 va = *a, vb = *b;
    const unsigned char *p = base + off;
    LAYER_S6_PAIR(va, vb, p);                 p += step;
    LAYER_S5_PAIR(va, vb, p);                 p += step;
    LAYER_S4_PAIR(va, vb, p);                 p += step;
    LAYER_S3_PAIR(va, vb, p);                 p += step;
    LAYER_S2_PAIR(va, vb, p);                 p += step;
    LAYER_S1_PAIR(va, vb, p, tbl1, v0f, v33); p += step;
    LAYER_S0_PAIR(va, vb, p, tbl0, v0f, v55);
    *a = va;
    *b = vb;
}

/* Pass 1: Fused layers 0..9 across 8 chunks of 8 Q-registers (0 spills at -O3/-Os) */
static __attribute__((noinline)) void pass_0_to_9(vec128 *r, const unsigned char *base, int step)
{
    const unsigned char *c7 = base + 7 * step;
    const unsigned char *c8 = base + 8 * step;
    const unsigned char *c9 = base + 9 * step;
    int g;

    for (g = 0; g < 64; g += 8) {
        int cg = g * 8;
        vec128 v0 = r[g + 0], v1 = r[g + 1];
        intra_0_to_6(&v0, &v1, base, step, cg +  0);
        vec128 v2 = r[g + 2], v3 = r[g + 3];
        intra_0_to_6(&v2, &v3, base, step, cg + 16);
        vec128 v4 = r[g + 4], v5 = r[g + 5];
        intra_0_to_6(&v4, &v5, base, step, cg + 32);
        vec128 v6 = r[g + 6], v7 = r[g + 7];
        intra_0_to_6(&v6, &v7, base, step, cg + 48);

        CSWAP(v0, v1, c7 + cg +  0); CSWAP(v2, v3, c7 + cg + 16);
        CSWAP(v4, v5, c7 + cg + 32); CSWAP(v6, v7, c7 + cg + 48);

        CSWAP(v0, v2, c8 + cg +  0); CSWAP(v1, v3, c8 + cg + 16);
        CSWAP(v4, v6, c8 + cg + 32); CSWAP(v5, v7, c8 + cg + 48);

        CSWAP(v0, v4, c9 + cg +  0); CSWAP(v1, v5, c9 + cg + 16);
        CSWAP(v2, v6, c9 + cg + 32); CSWAP(v3, v7, c9 + cg + 48);

        r[g + 0] = v0; r[g + 1] = v1; r[g + 2] = v2; r[g + 3] = v3;
        r[g + 4] = v4; r[g + 5] = v5; r[g + 6] = v6; r[g + 7] = v7;
    }
}

/* Pass 2: Fused 5-layer center pass 10 -> 11 -> 12 -> 11 -> 10 across 8 stride-8 octets */
static __attribute__((noinline)) void pass_10_11_12_11_10(vec128 *r,
                                const unsigned char *c10a, const unsigned char *c11a,
                                const unsigned char *c12,
                                const unsigned char *c11b, const unsigned char *c10b)
{
    int k;
    for (k = 0; k < 8; k++) {
        int o0 = (k +  0) * 16;
        int o1 = (k +  8) * 16;
        int o2 = (k + 16) * 16;
        int o3 = (k + 24) * 16;

        vec128 v0 = r[k +  0], v1 = r[k +  8], v2 = r[k + 16], v3 = r[k + 24];
        vec128 v4 = r[k + 32], v5 = r[k + 40], v6 = r[k + 48], v7 = r[k + 56];

        CSWAP(v0, v1, c10a + o0); CSWAP(v2, v3, c10a + o1);
        CSWAP(v4, v5, c10a + o2); CSWAP(v6, v7, c10a + o3);

        CSWAP(v0, v2, c11a + o0); CSWAP(v1, v3, c11a + o1);
        CSWAP(v4, v6, c11a + o2); CSWAP(v5, v7, c11a + o3);

        CSWAP(v0, v4, c12  + o0); CSWAP(v1, v5, c12  + o1);
        CSWAP(v2, v6, c12  + o2); CSWAP(v3, v7, c12  + o3);

        CSWAP(v0, v2, c11b + o0); CSWAP(v1, v3, c11b + o1);
        CSWAP(v4, v6, c11b + o2); CSWAP(v5, v7, c11b + o3);

        CSWAP(v0, v1, c10b + o0); CSWAP(v2, v3, c10b + o1);
        CSWAP(v4, v5, c10b + o2); CSWAP(v6, v7, c10b + o3);

        r[k +  0] = v0; r[k +  8] = v1; r[k + 16] = v2; r[k + 24] = v3;
        r[k + 32] = v4; r[k + 40] = v5; r[k + 48] = v6; r[k + 56] = v7;
    }
}

/* Pass 3: Fused layers 9..0 across 8 chunks of 8 Q-registers (0 spills at -O3/-Os) */
static __attribute__((noinline)) void pass_9_to_0(vec128 *r, const unsigned char *base, int step)
{
    const unsigned char *c9    = base + 0 * step;
    const unsigned char *c8    = base + 1 * step;
    const unsigned char *c7    = base + 2 * step;
    const unsigned char *intra = base + 3 * step;
    int g;

    for (g = 0; g < 64; g += 8) {
        int cg = g * 8;
        vec128 v0 = r[g + 0], v1 = r[g + 1];
        vec128 v2 = r[g + 2], v3 = r[g + 3];
        vec128 v4 = r[g + 4], v5 = r[g + 5];
        vec128 v6 = r[g + 6], v7 = r[g + 7];

        CSWAP(v0, v4, c9 + cg +  0); CSWAP(v1, v5, c9 + cg + 16);
        CSWAP(v2, v6, c9 + cg + 32); CSWAP(v3, v7, c9 + cg + 48);

        CSWAP(v0, v2, c8 + cg +  0); CSWAP(v1, v3, c8 + cg + 16);
        CSWAP(v4, v6, c8 + cg + 32); CSWAP(v5, v7, c8 + cg + 48);

        CSWAP(v0, v1, c7 + cg +  0); CSWAP(v2, v3, c7 + cg + 16);
        CSWAP(v4, v5, c7 + cg + 32); CSWAP(v6, v7, c7 + cg + 48);

        intra_6_to_0(&v0, &v1, intra, step, cg +  0); r[g + 0] = v0; r[g + 1] = v1;
        intra_6_to_0(&v2, &v3, intra, step, cg + 16); r[g + 2] = v2; r[g + 3] = v3;
        intra_6_to_0(&v4, &v5, intra, step, cg + 32); r[g + 4] = v4; r[g + 5] = v5;
        intra_6_to_0(&v6, &v7, intra, step, cg + 48); r[g + 6] = v6; r[g + 7] = v7;
    }
}

void benes(vec128 *r, const unsigned char *bits, int rev)
{
    const unsigned char *base = rev ? (bits + 24 * 512) : bits;
    const int step = rev ? -512 : 512;

    pass_0_to_9(r, base, step);
    pass_10_11_12_11_10(r, base + 10 * step, base + 11 * step, base + 12 * step,
                        base + 13 * step, base + 14 * step);
    pass_9_to_0(r, base + 15 * step, step);
}
