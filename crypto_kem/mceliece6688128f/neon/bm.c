/*
 * 128-bit ARM64 NEON inversion-free Berlekamp-Massey for mceliece6688128{,f}.
 * Uses pure NEON 128-bit right shift with carry-in (vext+vshl+vsri), hardware
 * vcnt+vpadd parity reduction across all 13 slices, NEON trn/sli/sri/bsl
 * 16x16 transpose, and vbsl constant-time conditional move with zero spills.
 */
#include "bm.h"
#include "vec128_gf.h"
#include "gf.h"
#include "crypto_int64.h"
#include "crypto_uint64.h"

static inline void vec128_cmov(vec128 *out, const vec128 *in, uint16_t mask)
{
    int i;
    vec128 m = vec128_set1_16b(mask);
    for (i = 0; i < GFBITS; i++)
        out[i] = vbslq_u64(m, in[i], out[i]);
}

/* 3-instruction NEON 128-bit shift-right by 1 inserting bit i of c at bit 127 (0 dup in loop) */
static inline void bm_update_128(vec128 v[GFBITS], gf c)
{
    int i;
    vec128 vc = vdupq_n_u64((uint64_t)c);
    for (i = 0; i < GFBITS; i++) {
        vec128 hi_lo = vextq_u64(v[i], vc, 1); /* { v.hi, c >> i } */
        v[i] = vsriq_n_u64(vshlq_n_u64(hi_lo, 63), v[i], 1);
        vc   = vshrq_n_u64(vc, 1);
    }
}

/* Hardware NEON popcount parity reduction across 13 vec128 bit-slices */
static inline gf vec_reduce_neon(const vec128 prod[GFBITS])
{
    static const int8_t sh[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    uint8x16_t z = vdupq_n_u8(0);

    uint8x16_t p0 = vpaddq_u8(vcntq_u8(vreinterpretq_u8_u64(prod[0])),
                              vcntq_u8(vreinterpretq_u8_u64(prod[1])));
    uint8x16_t p1 = vpaddq_u8(vcntq_u8(vreinterpretq_u8_u64(prod[2])),
                              vcntq_u8(vreinterpretq_u8_u64(prod[3])));
    uint8x16_t p2 = vpaddq_u8(vcntq_u8(vreinterpretq_u8_u64(prod[4])),
                              vcntq_u8(vreinterpretq_u8_u64(prod[5])));
    uint8x16_t p3 = vpaddq_u8(vcntq_u8(vreinterpretq_u8_u64(prod[6])),
                              vcntq_u8(vreinterpretq_u8_u64(prod[7])));
    uint8x16_t p4 = vpaddq_u8(vcntq_u8(vreinterpretq_u8_u64(prod[8])),
                              vcntq_u8(vreinterpretq_u8_u64(prod[9])));
    uint8x16_t p5 = vpaddq_u8(vcntq_u8(vreinterpretq_u8_u64(prod[10])),
                              vcntq_u8(vreinterpretq_u8_u64(prod[11])));
    uint8x16_t p6 = vpaddq_u8(vcntq_u8(vreinterpretq_u8_u64(prod[12])), z);
    uint8x16_t p7 = z;

    uint8x16_t q0 = vpaddq_u8(p0, p1);
    uint8x16_t q1 = vpaddq_u8(p2, p3);
    uint8x16_t q2 = vpaddq_u8(p4, p5);
    uint8x16_t q3 = vpaddq_u8(p6, p7);

    uint8x16_t r0 = vpaddq_u8(q0, q1);
    uint8x16_t r1 = vpaddq_u8(q2, q3);

    uint8x16_t s = vpaddq_u8(r0, r1);
    s = vandq_u8(s, vdupq_n_u8(1));

    int8x8_t vsh = vld1_s8(sh);
    uint8_t lo = vaddv_u8(vshl_u8(vget_low_u8(s), vsh));
    uint8_t hi = vaddv_u8(vshl_u8(vget_high_u8(s), vsh));
    return (gf)((uint16_t)lo | ((uint16_t)hi << 8));
}

#define BM_TRN8(a, b) do { \
    uint8x16_t _a = (a), _b = (b); \
    (a) = vtrn1q_u8(_a, _b); \
    (b) = vtrn2q_u8(_a, _b); \
} while (0)

#define BM_NIB4(a, b) do { \
    uint8x16_t _a = (a), _b = (b); \
    (a) = vsliq_n_u8(_a, _b, 4); \
    (b) = vsriq_n_u8(_b, _a, 4); \
} while (0)

#define BM_SWP(a, b, s, m) do { \
    uint8x16_t _a = (a), _b = (b); \
    (a) = vbslq_u8((m), _a, vshlq_n_u8(_b, (s))); \
    (b) = vbslq_u8((m), vshrq_n_u8(_a, (s)), _b); \
} while (0)

#define BM_STORE_COL(out, idx, vec, mask) do { \
    uint16x8_t _w = vandq_u16(vreinterpretq_u16_u8(vec), (mask)); \
    (out)[0 * 16 + (idx)] = vgetq_lane_u16(_w, 0); \
    (out)[1 * 16 + (idx)] = vgetq_lane_u16(_w, 1); \
    (out)[2 * 16 + (idx)] = vgetq_lane_u16(_w, 2); \
    (out)[3 * 16 + (idx)] = vgetq_lane_u16(_w, 3); \
    (out)[4 * 16 + (idx)] = vgetq_lane_u16(_w, 4); \
    (out)[5 * 16 + (idx)] = vgetq_lane_u16(_w, 5); \
    (out)[6 * 16 + (idx)] = vgetq_lane_u16(_w, 6); \
    (out)[7 * 16 + (idx)] = vgetq_lane_u16(_w, 7); \
} while (0)

static void get_coefs_half(gf *out, uint8x16_t b0, uint8x16_t b1, uint8x16_t b2, uint8x16_t b3,
                           uint8x16_t b4, uint8x16_t b5, uint8x16_t b6, uint8x16_t b7)
{
    const uint8x16_t m2 = vdupq_n_u8(0x33);
    const uint8x16_t m1 = vdupq_n_u8(0x55);
    const uint16x8_t gfmask = vdupq_n_u16(GFMASK);

    BM_NIB4(b0, b4); BM_NIB4(b1, b5); BM_NIB4(b2, b6); BM_NIB4(b3, b7);

    BM_SWP(b0, b2, 2, m2); BM_SWP(b1, b3, 2, m2);
    BM_SWP(b4, b6, 2, m2); BM_SWP(b5, b7, 2, m2);

    BM_SWP(b0, b1, 1, m1); BM_SWP(b2, b3, 1, m1);
    BM_SWP(b4, b5, 1, m1); BM_SWP(b6, b7, 1, m1);

    BM_STORE_COL(out, 0, b0, gfmask); BM_STORE_COL(out, 1, b1, gfmask);
    BM_STORE_COL(out, 2, b2, gfmask); BM_STORE_COL(out, 3, b3, gfmask);
    BM_STORE_COL(out, 4, b4, gfmask); BM_STORE_COL(out, 5, b5, gfmask);
    BM_STORE_COL(out, 6, b6, gfmask); BM_STORE_COL(out, 7, b7, gfmask);
}

static __attribute__((noinline)) void get_coefs(gf *out, const vec128 *in)
{
    const uint8x16_t z = vdupq_n_u8(0);
    /* Two 8-register halves: peak <= 12 caller-saved Q-regs, 0 Q-spills */
    get_coefs_half(out + 0,
        vtrn1q_u8(vreinterpretq_u8_u64(in[0]), vreinterpretq_u8_u64(in[8])),
        vtrn1q_u8(vreinterpretq_u8_u64(in[1]), vreinterpretq_u8_u64(in[9])),
        vtrn1q_u8(vreinterpretq_u8_u64(in[2]), vreinterpretq_u8_u64(in[10])),
        vtrn1q_u8(vreinterpretq_u8_u64(in[3]), vreinterpretq_u8_u64(in[11])),
        vtrn1q_u8(vreinterpretq_u8_u64(in[4]), vreinterpretq_u8_u64(in[12])),
        vtrn1q_u8(vreinterpretq_u8_u64(in[5]), z),
        vtrn1q_u8(vreinterpretq_u8_u64(in[6]), z),
        vtrn1q_u8(vreinterpretq_u8_u64(in[7]), z));
    get_coefs_half(out + 8,
        vtrn2q_u8(vreinterpretq_u8_u64(in[0]), vreinterpretq_u8_u64(in[8])),
        vtrn2q_u8(vreinterpretq_u8_u64(in[1]), vreinterpretq_u8_u64(in[9])),
        vtrn2q_u8(vreinterpretq_u8_u64(in[2]), vreinterpretq_u8_u64(in[10])),
        vtrn2q_u8(vreinterpretq_u8_u64(in[3]), vreinterpretq_u8_u64(in[11])),
        vtrn2q_u8(vreinterpretq_u8_u64(in[4]), vreinterpretq_u8_u64(in[12])),
        vtrn2q_u8(vreinterpretq_u8_u64(in[5]), z),
        vtrn2q_u8(vreinterpretq_u8_u64(in[6]), z),
        vtrn2q_u8(vreinterpretq_u8_u64(in[7]), z));
}

void bm(vec128 *out, vec128 in[][GFBITS])
{
    int i;
    uint16_t N, L;
    uint16_t mask;
    uint64_t t;

    vec128 prod[GFBITS];
    vec128 interval[GFBITS];
    vec128 dd[GFBITS], bb[GFBITS];
    vec128 B[GFBITS], C[GFBITS];
    vec128 B_tmp[GFBITS], C_tmp[GFBITS];

    gf d, b, c0 = 1;
    gf coefs[256];

    get_coefs(&coefs[0],   in[0]);
    get_coefs(&coefs[128], in[1]);

    C[0] = vec128_setzero();
    B[0] = vec128_set2x(0, 1ULL << 63);
    for (i = 1; i < GFBITS; i++)
        C[i] = B[i] = vec128_setzero();

    b = 1;
    L = 0;

    for (i = 0; i < GFBITS; i++)
        interval[i] = vec128_setzero();

    for (N = 0; N < 256; N++) {
        vec128_mul(prod, C, interval);
        bm_update_128(interval, coefs[N]);
        d = vec_reduce_neon(prod);

        t = gf_mul2(c0, coefs[N], b);
        d ^= (gf)(t & 0xFFFFFFFFu);

        mask = (uint16_t)(crypto_uint64_nonzero_mask(d) & crypto_uint64_leq_mask((uint64_t)L * 2, N));

        {
            vec128 vd = vdupq_n_u64((uint64_t)d);
            vec128 vb = vdupq_n_u64((uint64_t)b);
            for (i = 0; i < GFBITS; i++) {
                vec128 bm_bit = vdupq_n_u64(1ULL << i);
                dd[i] = vtstq_u64(vd, bm_bit);
                bb[i] = vtstq_u64(vb, bm_bit);
            }
        }

        vec128_mul(B_tmp, dd, B);
        vec128_mul(C_tmp, bb, C);

        vec128_cmov(B, C, mask);
        bm_update_128(B, (gf)(c0 & mask));

        for (i = 0; i < GFBITS; i++)
            C[i] = veorq_u64(B_tmp[i], C_tmp[i]);

        c0 = (gf)(t >> 32);
        b = (gf)((d & mask) | (b & ~mask));
        L = (uint16_t)(((N + 1 - L) & mask) | (L & ~mask));
    }

    c0 = gf_inv(c0);

    {
        vec128 vc0 = vdupq_n_u64((uint64_t)c0);
        for (i = 0; i < GFBITS; i++)
            out[i] = vtstq_u64(vc0, vdupq_n_u64(1ULL << i));
    }

    vec128_mul(out, out, C);
}
