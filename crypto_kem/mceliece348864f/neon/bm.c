/*
 * 128-bit ARM64 NEON inversion-free Berlekamp-Massey for mceliece348864{,f}.
 * Uses NEON trn/sli/sri/bsl 16x16 bit-transpose, hardware vcnt+vpadd parity reduction,
 * and vbsl constant-time conditional move with zero stack spills.
 */
#include "bm.h"
#include "vec128_gf.h"
#include "vec128.h"
#include "vec.h"
#include "gf.h"
#include "crypto_int64.h"
#include "crypto_uint64.h"
#include <stdint.h>

static inline void bm_update_64(uint64_t *v, gf c, int stride_u64)
{
    int i;
    for (i = 0; i < GFBITS; i++) {
        uint64_t bit = (uint64_t)((c >> i) & 1);
        v[i * stride_u64] = (v[i * stride_u64] >> 1) | (bit << 63);
    }
}

/* NEON hardware popcount parity reduction across 12 uint64_t bit-slices */
static inline gf vec_reduce_neon(const uint64_t prod[GFBITS])
{
    static const int8_t sh[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    uint8x16_t c0 = vcntq_u8(vreinterpretq_u8_u64(vld1q_u64(prod +  0)));
    uint8x16_t c1 = vcntq_u8(vreinterpretq_u8_u64(vld1q_u64(prod +  2)));
    uint8x16_t c2 = vcntq_u8(vreinterpretq_u8_u64(vld1q_u64(prod +  4)));
    uint8x16_t c3 = vcntq_u8(vreinterpretq_u8_u64(vld1q_u64(prod +  6)));
    uint8x16_t c4 = vcntq_u8(vreinterpretq_u8_u64(vld1q_u64(prod +  8)));
    uint8x16_t c5 = vcntq_u8(vreinterpretq_u8_u64(vld1q_u64(prod + 10)));
    uint8x16_t z  = vdupq_n_u8(0);

    /* Each cK has 8 bytes for prod[2K] and 8 bytes for prod[2K+1] */
    uint8x16_t p0 = vpaddq_u8(c0, c1); /* 4 bytes per slice: 0,1,2,3 */
    uint8x16_t p1 = vpaddq_u8(c2, c3); /* 4 bytes per slice: 4,5,6,7 */
    uint8x16_t p2 = vpaddq_u8(c4, c5); /* 4 bytes per slice: 8,9,10,11 */
    uint8x16_t p3 = z;

    uint8x16_t q0 = vpaddq_u8(p0, p1); /* 2 bytes per slice: 0..7 */
    uint8x16_t q1 = vpaddq_u8(p2, p3); /* 2 bytes per slice: 8..11, 0..3 */

    uint8x16_t s  = vpaddq_u8(q0, q1); /* 1 byte per slice: 0..11, 0,0,0,0 */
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
        vtrn1q_u8(vreinterpretq_u8_u64(in[4]), z),
        vtrn1q_u8(vreinterpretq_u8_u64(in[5]), z),
        vtrn1q_u8(vreinterpretq_u8_u64(in[6]), z),
        vtrn1q_u8(vreinterpretq_u8_u64(in[7]), z));
    get_coefs_half(out + 8,
        vtrn2q_u8(vreinterpretq_u8_u64(in[0]), vreinterpretq_u8_u64(in[8])),
        vtrn2q_u8(vreinterpretq_u8_u64(in[1]), vreinterpretq_u8_u64(in[9])),
        vtrn2q_u8(vreinterpretq_u8_u64(in[2]), vreinterpretq_u8_u64(in[10])),
        vtrn2q_u8(vreinterpretq_u8_u64(in[3]), vreinterpretq_u8_u64(in[11])),
        vtrn2q_u8(vreinterpretq_u8_u64(in[4]), z),
        vtrn2q_u8(vreinterpretq_u8_u64(in[5]), z),
        vtrn2q_u8(vreinterpretq_u8_u64(in[6]), z),
        vtrn2q_u8(vreinterpretq_u8_u64(in[7]), z));
}

void bm(uint64_t out[GFBITS], vec128 in[GFBITS])
{
    uint16_t i;
    uint16_t N, L;

    uint64_t prod[GFBITS];
    uint64_t in_tmp[GFBITS];
    uint64_t C_col[GFBITS];

    vec128 db[GFBITS];
    vec128 BC_tmp[GFBITS];
    vec128 BC[GFBITS];

    uint64_t mask, t;
    gf d, b, c0 = 1;
    gf coefs[SYS_T * 2];

    BC[0] = vec128_set2x(1ULL << 63, 0);
    for (i = 1; i < GFBITS; i++)
        BC[i] = vec128_setzero();

    b = 1;
    L = 0;

    get_coefs(coefs, in);

    for (i = 0; i < GFBITS; i++)
        in_tmp[i] = 0;

    for (N = 0; N < SYS_T * 2; N++) {
        for (i = 0; i < GFBITS; i++)
            C_col[i] = vec128_extract(BC[i], 1);

        vec_mul(prod, in_tmp, C_col);
        bm_update_64(in_tmp, coefs[N], 1);

        d = vec_reduce_neon(prod);

        t = gf_mul2(c0, coefs[N], b);
        d ^= (gf)(t & 0xFFFFFFFFu);

        mask = crypto_uint64_nonzero_mask(d) & crypto_uint64_leq_mask((uint64_t)L * 2, N);

        {
            vec128 v_db = vec128_set2x(d, b);
            for (i = 0; i < GFBITS; i++)
                db[i] = vtstq_u64(v_db, vdupq_n_u64(1ULL << i));
        }

        vec128_mul(BC_tmp, db, BC);

        /* Pure NEON lane-0 cmov + carry-in right shift + lane-1 folded XOR */
        {
            vec128 vmask = vdupq_n_u64(mask);
            vec128 vins  = vdupq_n_u64((uint64_t)(mask & c0));
            for (i = 0; i < GFBITS; i++) {
                vec128 cur  = BC[i];
                vec128 sel  = vbslq_u64(vmask, vtrn2q_u64(cur, cur), cur);
                vec128 nb   = vsriq_n_u64(vshlq_n_u64(vins, 63), sel, 1);
                vec128 tmpi = BC_tmp[i];
                vec128 nc   = veorq_u64(tmpi, vextq_u64(tmpi, tmpi, 1));
                BC[i] = vtrn1q_u64(nb, nc);
                vins  = vshrq_n_u64(vins, 1);
            }
        }

        c0 = (gf)(t >> 32);
        b = (gf)((d & mask) | (b & ~mask));
        L = (uint16_t)(((N + 1 - L) & mask) | (L & ~mask));
    }

    c0 = gf_inv(c0);

    for (i = 0; i < GFBITS; i++) {
        out[i] = -(uint64_t)crypto_int64_bitmod_01(c0, i);
        C_col[i] = vec128_extract(BC[i], 1);
    }

    vec_mul(out, out, C_col);
}
