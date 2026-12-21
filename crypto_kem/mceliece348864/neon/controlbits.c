/*
 * Constant-time ARM64 NEON Nassimi-Sahni controlbitsfrompermutation.
 *
 * Algorithmic upgrades (bit-exact parity with SUPERCOP controlbits.c):
 *   1. Conjugate-inverse identity p^{-1}[x] = p[x^1]^1 across all widths w >= 7,
 *      eliminating all pibar^{-1} and p^{-1} sorts.
 *   2. Fused pibar + pi^{-1} sort for w <= 10 and zero-sort involution-L M step
 *      across all widths.
 *   3. In-register NEON tbl base-case solver for w <= 6 (vqtbl4q_u8 for n=64,
 *      vqtbl2q_u8 for n=32, vqtbl1q_u8 for n=16, vtbl1_u8 for n=8, straight-line
 *      10-op solver for n=4) eliminating 100% of crypto_sort calls for w <= 6.
 *   4. Fused multi-layer NEON cswap self-verification (0-1-2, paired stride layers,
 *      and 3-layer center pass) with zero Q-register spills.
 */
#include <arm_neon.h>
#include <string.h>
#include "crypto_declassify.h"
#include "controlbits.h"
#include "crypto_int32.h"
#include "crypto_int16.h"
#include "crypto_uint16.h"
#include "crypto_int8.h"

typedef int16_t int16;
typedef int32_t int32;

static inline void emit_bit(unsigned char *out, long long pos, unsigned int bit)
{
    out[pos >> 3] ^= (unsigned char)(bit << (pos & 7));
}

/* Straight-line branchless w=2 (n=4) base case (includes both w=1 leaves), 0 sorts. */
static inline void cbrecursion_w2(unsigned char *out, long long pos, long long step,
                                  uint8_t p0, uint8_t p1, uint8_t p2)
{
    uint8_t f1  = (uint8_t)(((p0 ^ p1) & 1u) ^ 1u);
    uint8_t fp0 = (uint8_t)(p0 ^ (f1 & (p0 >> 1)));
    uint8_t fp1 = (uint8_t)(p1 ^ (f1 & (p1 >> 1)));
    uint8_t fp2 = (uint8_t)(p2 ^ (f1 & (p2 >> 1)));
    uint8_t l0  = fp0 & 1u;
    uint8_t l1  = fp2 & 1u;
    uint8_t sw0 = (uint8_t)((fp0 ^ fp1) & (uint8_t)(-l0));
    uint8_t m0  = fp0 ^ sw0;
    uint8_t m1  = fp1 ^ sw0;

    emit_bit(out, pos + 1 * step, f1);
    emit_bit(out, pos + 2 * step, m0 >> 1);
    emit_bit(out, pos + 3 * step, m1 >> 1);
    emit_bit(out, pos + 4 * step, l0);
    emit_bit(out, pos + 5 * step, l1);
}

/* In-register NEON vtbl1_u8 base case for w=3 (n=8), 0 sorts. */
static void cbrecursion_w3(unsigned char *out, long long pos, long long step, uint8x8_t pi)
{
    static const uint8_t ID8[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    const uint8x8_t id   = vld1_u8(ID8);
    const uint8x8_t vone = vdup_n_u8(1);
    const uint8x8_t k    = veor_u8(pi, vone);
    const uint8x8_t v    = vrev16_u8(pi);
    uint8x8_t pibar = vdup_n_u8(0);
    uint8x8_t c, p, f_ev, F, F_pi, l_ev, l_msk, M, M_shr;
    uint64_t fb, lb, m64;
    long long posL;
    int j;

#define PB8(x) pibar = vbsl_u8(vceq_u8(id, vdup_lane_u8(k, (x))), vdup_lane_u8(v, (x)), pibar)
    PB8(0); PB8(1); PB8(2); PB8(3); PB8(4); PB8(5); PB8(6); PB8(7);
#undef PB8

    c = vmin_u8(pibar, id);
    p = vtbl1_u8(pibar, pibar);
    c = vmin_u8(c, vtbl1_u8(c, p));

    f_ev = vand_u8(c, vone);
    F    = veor_u8(id, vtrn1_u8(f_ev, f_ev));
    fb   = vget_lane_u64(vreinterpret_u64_u8(f_ev), 0);
    for (j = 0; j < 4; j++)
        emit_bit(out, pos + j * step, (unsigned int)((fb >> (j * 16)) & 1u));

    F_pi  = vtbl1_u8(F, pi);
    l_ev  = vand_u8(F_pi, vone);
    l_msk = vtst_u8(vtrn1_u8(l_ev, l_ev), vone);
    M     = vbsl_u8(l_msk, vrev16_u8(F_pi), F_pi);

    posL = pos + 16 * step;
    lb   = vget_lane_u64(vreinterpret_u64_u8(l_ev), 0);
    for (j = 0; j < 4; j++)
        emit_bit(out, posL + j * step, (unsigned int)((lb >> (j * 16)) & 1u));

    M_shr = vshr_n_u8(M, 1);
    m64   = vget_lane_u64(vreinterpret_u64_u8(M_shr), 0);
    cbrecursion_w2(out, pos + 4 * step, step << 1,
                   (uint8_t)((m64 >>  0) & 3u), (uint8_t)((m64 >> 16) & 3u),
                   (uint8_t)((m64 >> 32) & 3u));
    cbrecursion_w2(out, pos + 5 * step, step << 1,
                   (uint8_t)((m64 >>  8) & 3u), (uint8_t)((m64 >> 24) & 3u),
                   (uint8_t)((m64 >> 40) & 3u));
}

/* In-register NEON vqtbl1q_u8 base case for w=4 (n=16), 0 sorts. */
static void cbrecursion_w4(unsigned char *out, long long pos, long long step, uint8x16_t pi)
{
    static const uint8_t ID16[16] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    };
    const uint8x16_t id   = vld1q_u8(ID16);
    const uint8x16_t vone = vdupq_n_u8(1);
    const uint8x16_t k    = veorq_u8(pi, vone);
    const uint8x16_t v    = vrev16q_u8(pi);
    uint8x16_t pibar = vdupq_n_u8(0);
    uint8x16_t c, p, f_ev, F, F_pi, l_ev, l_msk, M, M_shr;
    uint64_t fb, lb;
    long long posL;
    int j;

#define PB16(x) pibar = vbslq_u8(vceqq_u8(id, vdupq_laneq_u8(k, (x))), vdupq_laneq_u8(v, (x)), pibar)
    PB16(0);  PB16(1);  PB16(2);  PB16(3);  PB16(4);  PB16(5);  PB16(6);  PB16(7);
    PB16(8);  PB16(9);  PB16(10); PB16(11); PB16(12); PB16(13); PB16(14); PB16(15);
#undef PB16

    c = vminq_u8(pibar, id);
    p = vqtbl1q_u8(pibar, pibar);
    c = vminq_u8(c, vqtbl1q_u8(c, p));
    p = vqtbl1q_u8(p, p);
    c = vminq_u8(c, vqtbl1q_u8(c, p));

    f_ev = vandq_u8(c, vone);
    F    = veorq_u8(id, vtrn1q_u8(f_ev, f_ev));
    fb   = vget_lane_u64(vreinterpret_u64_u8(vuzp1_u8(vget_low_u8(f_ev), vget_high_u8(f_ev))), 0);
    for (j = 0; j < 8; j++)
        emit_bit(out, pos + j * step, (unsigned int)((fb >> (j * 8)) & 1u));

    F_pi  = vqtbl1q_u8(F, pi);
    l_ev  = vandq_u8(F_pi, vone);
    l_msk = vtstq_u8(vtrn1q_u8(l_ev, l_ev), vone);
    M     = vbslq_u8(l_msk, vrev16q_u8(F_pi), F_pi);

    posL = pos + 48 * step;
    lb   = vget_lane_u64(vreinterpret_u64_u8(vuzp1_u8(vget_low_u8(l_ev), vget_high_u8(l_ev))), 0);
    for (j = 0; j < 8; j++)
        emit_bit(out, posL + j * step, (unsigned int)((lb >> (j * 8)) & 1u));

    M_shr = vshrq_n_u8(M, 1);
    cbrecursion_w3(out, pos + 8 * step, step << 1,
                   vuzp1_u8(vget_low_u8(M_shr), vget_high_u8(M_shr)));
    cbrecursion_w3(out, pos + 9 * step, step << 1,
                   vuzp2_u8(vget_low_u8(M_shr), vget_high_u8(M_shr)));
}

/* In-register NEON vqtbl2q_u8 base case for w=5 (n=32), 0 sorts. */
static void cbrecursion_w5(unsigned char *out, long long pos, long long step,
                           uint8x16_t pi0, uint8x16_t pi1)
{
    static const uint8_t ID0[16] = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15
    };
    static const uint8_t ID1[16] = {
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    };
    const uint8x16_t id0  = vld1q_u8(ID0);
    const uint8x16_t id1  = vld1q_u8(ID1);
    const uint8x16_t vone = vdupq_n_u8(1);
    uint8_t kbuf[32], vbuf[32];
    uint8x16x2_t pibar, c, p, F;
    uint8x16_t f0, f1, fp0, fp1, l0, l1, m0, m1, q0, q1;
    uint64_t fb0, fb1, lb0, lb1;
    long long posL;
    int x, i, j;

    vst1q_u8(kbuf +  0, veorq_u8(pi0, vone));
    vst1q_u8(kbuf + 16, veorq_u8(pi1, vone));
    vst1q_u8(vbuf +  0, vrev16q_u8(pi0));
    vst1q_u8(vbuf + 16, vrev16q_u8(pi1));

    pibar.val[0] = vdupq_n_u8(0);
    pibar.val[1] = vdupq_n_u8(0);
    for (x = 0; x < 32; x++) {
        uint8x16_t dk = vdupq_n_u8(kbuf[x]);
        uint8x16_t dv = vdupq_n_u8(vbuf[x]);
        pibar.val[0] = vbslq_u8(vceqq_u8(id0, dk), dv, pibar.val[0]);
        pibar.val[1] = vbslq_u8(vceqq_u8(id1, dk), dv, pibar.val[1]);
    }

    c.val[0] = vminq_u8(pibar.val[0], id0);
    c.val[1] = vminq_u8(pibar.val[1], id1);
    p.val[0] = vqtbl2q_u8(pibar, pibar.val[0]);
    p.val[1] = vqtbl2q_u8(pibar, pibar.val[1]);

    for (i = 0; i < 3; i++) {
        uint8x16_t cp0 = vqtbl2q_u8(c, p.val[0]);
        uint8x16_t cp1 = vqtbl2q_u8(c, p.val[1]);
        c.val[0] = vminq_u8(c.val[0], cp0);
        c.val[1] = vminq_u8(c.val[1], cp1);
        if (i < 2) {
            uint8x16_t pp0 = vqtbl2q_u8(p, p.val[0]);
            uint8x16_t pp1 = vqtbl2q_u8(p, p.val[1]);
            p.val[0] = pp0;
            p.val[1] = pp1;
        }
    }

    f0 = vandq_u8(c.val[0], vone);
    f1 = vandq_u8(c.val[1], vone);
    F.val[0] = veorq_u8(id0, vtrn1q_u8(f0, f0));
    F.val[1] = veorq_u8(id1, vtrn1q_u8(f1, f1));

    fb0 = vget_lane_u64(vreinterpret_u64_u8(vuzp1_u8(vget_low_u8(f0), vget_high_u8(f0))), 0);
    fb1 = vget_lane_u64(vreinterpret_u64_u8(vuzp1_u8(vget_low_u8(f1), vget_high_u8(f1))), 0);
    for (j = 0; j < 8; j++) {
        emit_bit(out, pos + j * step,       (unsigned int)((fb0 >> (j * 8)) & 1u));
        emit_bit(out, pos + (j + 8) * step, (unsigned int)((fb1 >> (j * 8)) & 1u));
    }

    fp0 = vqtbl2q_u8(F, pi0);
    fp1 = vqtbl2q_u8(F, pi1);
    l0  = vandq_u8(fp0, vone);
    l1  = vandq_u8(fp1, vone);
    m0  = vbslq_u8(vtstq_u8(vtrn1q_u8(l0, l0), vone), vrev16q_u8(fp0), fp0);
    m1  = vbslq_u8(vtstq_u8(vtrn1q_u8(l1, l1), vone), vrev16q_u8(fp1), fp1);

    posL = pos + 128 * step;
    lb0  = vget_lane_u64(vreinterpret_u64_u8(vuzp1_u8(vget_low_u8(l0), vget_high_u8(l0))), 0);
    lb1  = vget_lane_u64(vreinterpret_u64_u8(vuzp1_u8(vget_low_u8(l1), vget_high_u8(l1))), 0);
    for (j = 0; j < 8; j++) {
        emit_bit(out, posL + j * step,       (unsigned int)((lb0 >> (j * 8)) & 1u));
        emit_bit(out, posL + (j + 8) * step, (unsigned int)((lb1 >> (j * 8)) & 1u));
    }

    m0 = vshrq_n_u8(m0, 1);
    m1 = vshrq_n_u8(m1, 1);
    q0 = vuzp1q_u8(m0, m1);
    q1 = vuzp2q_u8(m0, m1);
    cbrecursion_w4(out, pos + 16 * step, step << 1, q0);
    cbrecursion_w4(out, pos + 17 * step, step << 1, q1);
}

/* In-register NEON 4-Q-register vqtbl4q_u8 base case for w=6 (n=64), 0 sorts. */
static void cbrecursion_w6(unsigned char *out, long long pos, long long step, const int16 *pi)
{
    static const uint8_t ID64[64] = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
        48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
    };
    const uint8x16_t id0  = vld1q_u8(ID64 +  0);
    const uint8x16_t id1  = vld1q_u8(ID64 + 16);
    const uint8x16_t id2  = vld1q_u8(ID64 + 32);
    const uint8x16_t id3  = vld1q_u8(ID64 + 48);
    const uint8x16_t vone = vdupq_n_u8(1);
    uint8x16_t pi0, pi1, pi2, pi3;
    uint8_t kbuf[64], vbuf[64];
    uint8x16x4_t pibar, c, p, F;
    uint8x16_t m0, m1, m2, m3;
    long long posL;
    int x, i, j;

    pi0 = vcombine_u8(vmovn_u16(vld1q_u16((const uint16_t *)(pi +  0))),
                      vmovn_u16(vld1q_u16((const uint16_t *)(pi +  8))));
    pi1 = vcombine_u8(vmovn_u16(vld1q_u16((const uint16_t *)(pi + 16))),
                      vmovn_u16(vld1q_u16((const uint16_t *)(pi + 24))));
    pi2 = vcombine_u8(vmovn_u16(vld1q_u16((const uint16_t *)(pi + 32))),
                      vmovn_u16(vld1q_u16((const uint16_t *)(pi + 40))));
    pi3 = vcombine_u8(vmovn_u16(vld1q_u16((const uint16_t *)(pi + 48))),
                      vmovn_u16(vld1q_u16((const uint16_t *)(pi + 56))));

    vst1q_u8(kbuf +  0, veorq_u8(pi0, vone));
    vst1q_u8(kbuf + 16, veorq_u8(pi1, vone));
    vst1q_u8(kbuf + 32, veorq_u8(pi2, vone));
    vst1q_u8(kbuf + 48, veorq_u8(pi3, vone));
    vst1q_u8(vbuf +  0, vrev16q_u8(pi0));
    vst1q_u8(vbuf + 16, vrev16q_u8(pi1));
    vst1q_u8(vbuf + 32, vrev16q_u8(pi2));
    vst1q_u8(vbuf + 48, vrev16q_u8(pi3));

    pibar.val[0] = vdupq_n_u8(0);
    pibar.val[1] = vdupq_n_u8(0);
    pibar.val[2] = vdupq_n_u8(0);
    pibar.val[3] = vdupq_n_u8(0);
    for (x = 0; x < 64; x++) {
        uint8x16_t dk = vdupq_n_u8(kbuf[x]);
        uint8x16_t dv = vdupq_n_u8(vbuf[x]);
        pibar.val[0] = vbslq_u8(vceqq_u8(id0, dk), dv, pibar.val[0]);
        pibar.val[1] = vbslq_u8(vceqq_u8(id1, dk), dv, pibar.val[1]);
        pibar.val[2] = vbslq_u8(vceqq_u8(id2, dk), dv, pibar.val[2]);
        pibar.val[3] = vbslq_u8(vceqq_u8(id3, dk), dv, pibar.val[3]);
    }

    c.val[0] = vminq_u8(pibar.val[0], id0);
    c.val[1] = vminq_u8(pibar.val[1], id1);
    c.val[2] = vminq_u8(pibar.val[2], id2);
    c.val[3] = vminq_u8(pibar.val[3], id3);

    p.val[0] = vqtbl4q_u8(pibar, pibar.val[0]);
    p.val[1] = vqtbl4q_u8(pibar, pibar.val[1]);
    p.val[2] = vqtbl4q_u8(pibar, pibar.val[2]);
    p.val[3] = vqtbl4q_u8(pibar, pibar.val[3]);

    for (i = 0; i < 4; i++) {
        uint8x16_t cp0 = vqtbl4q_u8(c, p.val[0]);
        uint8x16_t cp1 = vqtbl4q_u8(c, p.val[1]);
        uint8x16_t cp2 = vqtbl4q_u8(c, p.val[2]);
        uint8x16_t cp3 = vqtbl4q_u8(c, p.val[3]);
        c.val[0] = vminq_u8(c.val[0], cp0);
        c.val[1] = vminq_u8(c.val[1], cp1);
        c.val[2] = vminq_u8(c.val[2], cp2);
        c.val[3] = vminq_u8(c.val[3], cp3);
        if (i < 3) {
            uint8x16_t pp0 = vqtbl4q_u8(p, p.val[0]);
            uint8x16_t pp1 = vqtbl4q_u8(p, p.val[1]);
            uint8x16_t pp2 = vqtbl4q_u8(p, p.val[2]);
            uint8x16_t pp3 = vqtbl4q_u8(p, p.val[3]);
            p.val[0] = pp0; p.val[1] = pp1; p.val[2] = pp2; p.val[3] = pp3;
        }
    }

    {
        uint8x16_t f0 = vandq_u8(c.val[0], vone);
        uint8x16_t f1 = vandq_u8(c.val[1], vone);
        uint8x16_t f2 = vandq_u8(c.val[2], vone);
        uint8x16_t f3 = vandq_u8(c.val[3], vone);
        uint8x16_t f01 = vuzp1q_u8(f0, f1);
        uint8x16_t f23 = vuzp1q_u8(f2, f3);
        uint64_t fb0 = vgetq_lane_u64(vreinterpretq_u64_u8(f01), 0);
        uint64_t fb1 = vgetq_lane_u64(vreinterpretq_u64_u8(f01), 1);
        uint64_t fb2 = vgetq_lane_u64(vreinterpretq_u64_u8(f23), 0);
        uint64_t fb3 = vgetq_lane_u64(vreinterpretq_u64_u8(f23), 1);

        F.val[0] = veorq_u8(id0, vtrn1q_u8(f0, f0));
        F.val[1] = veorq_u8(id1, vtrn1q_u8(f1, f1));
        F.val[2] = veorq_u8(id2, vtrn1q_u8(f2, f2));
        F.val[3] = veorq_u8(id3, vtrn1q_u8(f3, f3));

        for (j = 0; j < 8; j++) {
            emit_bit(out, pos + (j +  0) * step, (unsigned int)((fb0 >> (j * 8)) & 1u));
            emit_bit(out, pos + (j +  8) * step, (unsigned int)((fb1 >> (j * 8)) & 1u));
            emit_bit(out, pos + (j + 16) * step, (unsigned int)((fb2 >> (j * 8)) & 1u));
            emit_bit(out, pos + (j + 24) * step, (unsigned int)((fb3 >> (j * 8)) & 1u));
        }
    }

    {
        uint8x16_t fp0 = vqtbl4q_u8(F, pi0);
        uint8x16_t fp1 = vqtbl4q_u8(F, pi1);
        uint8x16_t fp2 = vqtbl4q_u8(F, pi2);
        uint8x16_t fp3 = vqtbl4q_u8(F, pi3);
        uint8x16_t l0 = vandq_u8(fp0, vone);
        uint8x16_t l1 = vandq_u8(fp1, vone);
        uint8x16_t l2 = vandq_u8(fp2, vone);
        uint8x16_t l3 = vandq_u8(fp3, vone);
        uint8x16_t l01 = vuzp1q_u8(l0, l1);
        uint8x16_t l23 = vuzp1q_u8(l2, l3);
        uint64_t lb0 = vgetq_lane_u64(vreinterpretq_u64_u8(l01), 0);
        uint64_t lb1 = vgetq_lane_u64(vreinterpretq_u64_u8(l01), 1);
        uint64_t lb2 = vgetq_lane_u64(vreinterpretq_u64_u8(l23), 0);
        uint64_t lb3 = vgetq_lane_u64(vreinterpretq_u64_u8(l23), 1);

        posL = pos + 320 * step;
        for (j = 0; j < 8; j++) {
            emit_bit(out, posL + (j +  0) * step, (unsigned int)((lb0 >> (j * 8)) & 1u));
            emit_bit(out, posL + (j +  8) * step, (unsigned int)((lb1 >> (j * 8)) & 1u));
            emit_bit(out, posL + (j + 16) * step, (unsigned int)((lb2 >> (j * 8)) & 1u));
            emit_bit(out, posL + (j + 24) * step, (unsigned int)((lb3 >> (j * 8)) & 1u));
        }

        m0 = vshrq_n_u8(vbslq_u8(vtstq_u8(vtrn1q_u8(l0, l0), vone), vrev16q_u8(fp0), fp0), 1);
        m1 = vshrq_n_u8(vbslq_u8(vtstq_u8(vtrn1q_u8(l1, l1), vone), vrev16q_u8(fp1), fp1), 1);
        m2 = vshrq_n_u8(vbslq_u8(vtstq_u8(vtrn1q_u8(l2, l2), vone), vrev16q_u8(fp2), fp2), 1);
        m3 = vshrq_n_u8(vbslq_u8(vtstq_u8(vtrn1q_u8(l3, l3), vone), vrev16q_u8(fp3), fp3), 1);
    }

    cbrecursion_w5(out, pos + 32 * step, step << 1, vuzp1q_u8(m0, m1), vuzp1q_u8(m2, m3));
    cbrecursion_w5(out, pos + 33 * step, step << 1, vuzp2q_u8(m0, m1), vuzp2q_u8(m2, m3));
}

static void cbrecursion(unsigned char *out, long long pos, long long step,
                        const int16 *pi, long long w, long long n, int32 *temp)
{
#define A temp
#define B (temp + n)
#define q ((int16 *)(temp + n + (n >> 2)))

    long long x, i, j, k;
    long long half = n >> 1;

    if (w == 6) {
        cbrecursion_w6(out, pos, step, pi);
        return;
    }
    if (w == 1) {
        emit_bit(out, pos, (unsigned int)(pi[0] & 1));
        return;
    }

    static const int32_t idx0123[4] = { 0, 1, 2, 3 };
    const int32x4_t vstep4 = vdupq_n_s32(4);
    const int32x4_t v0123  = vld1q_s32(idx0123);
    const int32x4_t vone   = vdupq_n_s32(1);
    const int32x4_t vmask16 = vdupq_n_s32(0xFFFF);

    if (w <= 10) {
        /* Fused pibar + pi^{-1} sort + conjugate-inverse p^{-1}[x] = p[x^1]^1 */
        const int32x4_t vmask10 = vdupq_n_s32(0x3FF);
        const int32x4_t vmask20 = vdupq_n_s32(0xFFFFF);
        const int32x4_t vmask_m = vdupq_n_s32(0xFFC00);
        int16 pi_inv[1024];
        int32x4_t vx = v0123;

        /* Pack A[x] = (pi[x]<<20) | (pi[x^1]<<10) | x -> 1 sort gives both pi^{-1} and pibar */
        for (x = 0; x < n; x += 4) {
            uint16x4_t p  = vld1_u16((const uint16_t *)(pi + x));
            uint16x4_t px = vrev32_u16(p);
            int32x4_t vp  = vreinterpretq_s32_u32(vmovl_u16(p));
            int32x4_t vpx = vreinterpretq_s32_u32(vmovl_u16(px));
            vst1q_s32(A + x, vorrq_s32(vorrq_s32(vshlq_n_s32(vp, 20), vshlq_n_s32(vpx, 10)), vx));
            vx = vaddq_s32(vx, vstep4);
        }
        cb_sort_int32(A, n);

        vx = v0123;
        for (x = 0; x < n; x += 4) {
            int32x4_t va  = vld1q_s32(A + x);
            int32x4_t inv = vandq_s32(va, vmask10);
            int32x4_t pb  = vandq_s32(vshrq_n_s32(vrev64q_s32(va), 10), vmask10);
            int32x4_t cx  = vminq_s32(pb, vx);
            int32x4_t pbi = veorq_s32(vrev64q_s32(pb), vone); /* pibar^{-1}[x] = pibar[x^1]^1 */
            vst1_s16(pi_inv + x, vmovn_s32(inv));
            vst1q_s32(B + x, cx);
            vst1q_s32(A + x, vorrq_s32(vshlq_n_s32(pbi, 16), pb));
            vx = vaddq_s32(vx, vstep4);
        }
        cb_sort_int32(A, n); /* A = (id<<16) + pibar^2 */

        for (x = 0; x < n; x += 4) {
            int32x4_t va = vandq_s32(vld1q_s32(A + x), vmask10);
            int32x4_t vb = vld1q_s32(B + x);
            vst1q_s32(B + x, vorrq_s32(vshlq_n_s32(va, 10), vb));
        }

        for (i = 1; i < w - 1; ++i) {
            for (x = 0; x < n; x += 4) {
                int32x4_t vb   = vld1q_s32(B + x);
                int32x4_t pinv = veorq_s32(vshrq_n_s32(vrev64q_s32(vb), 10), vone);
                vst1q_s32(A + x, vorrq_s32(vshlq_n_s32(pinv, 20), vb));
            }
            cb_sort_int32(A, n); /* A = (id<<20)+(pp<<10)+cp */

            for (x = 0; x < n; x += 4) {
                int32x4_t va    = vld1q_s32(A + x);
                int32x4_t vb    = vld1q_s32(B + x);
                int32x4_t ppcpx = vandq_s32(va, vmask20);
                int32x4_t ppcx  = vorrq_s32(vandq_s32(va, vmask_m), vandq_s32(vb, vmask10));
                vst1q_s32(B + x, vminq_s32(ppcx, ppcpx));
            }
        }

        for (j = 0; j < half; ++j) {
            long long xx = j << 1;
            int32 fj  = B[xx] & 1;
            int32 Fx  = (int32)xx + fj;
            int32 Fx1 = Fx ^ 1;

            emit_bit(out, pos, (unsigned int)fj);
            pos += step;

            B[xx]     = ((int32)pi_inv[xx] << 16) | Fx;
            B[xx + 1] = ((int32)pi_inv[xx + 1] << 16) | Fx1;
        }
    } else {
        /* w >= 11 (n = 2048, 4096, 8192): conjugate-inverse p^{-1}[x] = p[x^1]^1 */
        const uint32x4_t vone32 = vdupq_n_u32(1);
        int32x4_t vx;

        for (x = 0; x < n; x += 4) {
            uint16x4_t p  = vld1_u16((const uint16_t *)(pi + x));
            uint16x4_t px = vrev32_u16(p);
            uint32x4_t pu = veorq_u32(vmovl_u16(p), vone32);
            vst1q_s32(A + x, vreinterpretq_s32_u32(vorrq_u32(vshlq_n_u32(pu, 16), vmovl_u16(px))));
        }
        cb_sort_int32(A, n); /* A = (id<<16)+pibar */

        vx = v0123;
        for (x = 0; x < n; x += 4) {
            int32x4_t pb  = vandq_s32(vld1q_s32(A + x), vmask16);
            int32x4_t cx  = vminq_s32(pb, vx);
            int32x4_t pbi = veorq_s32(vrev64q_s32(pb), vone); /* pibar^{-1}[x] = pibar[x^1]^1 */
            vst1q_s32(B + x, cx);
            vst1q_s32(A + x, vorrq_s32(vshlq_n_s32(pbi, 16), pb));
            vx = vaddq_s32(vx, vstep4);
        }
        cb_sort_int32(A, n); /* A = (id<<16)+pibar^2 */

        for (x = 0; x < n; x += 4) {
            int32x4_t va = vld1q_s32(A + x);
            int32x4_t vb = vld1q_s32(B + x);
            vst1q_s32(B + x, vorrq_s32(vshlq_n_s32(va, 16), vb));
        }

        for (i = 1; i < w - 1; ++i) {
            for (x = 0; x < n; x += 4) {
                int32x4_t vb   = vld1q_s32(B + x);
                int32x4_t pinv = veorq_s32(vshrq_n_s32(vrev64q_s32(vb), 16), vone);
                int32x4_t cx   = vandq_s32(vb, vmask16);
                vst1q_s32(A + x, vorrq_s32(vshlq_n_s32(pinv, 16), cx));
                if (i < w - 2) {
                    int32x4_t px = vshrq_n_s32(vb, 16);
                    vst1q_s32(B + x, vorrq_s32(vshlq_n_s32(pinv, 16), px));
                }
            }
            if (i < w - 2) {
                cb_sort_int32(B, n); /* B = (id<<16)+p^2 */
                for (x = 0; x < n; x += 4) {
                    int32x4_t va = vld1q_s32(A + x);
                    int32x4_t vb = vld1q_s32(B + x);
                    vst1q_s32(B + x, vorrq_s32(vshlq_n_s32(vb, 16), vandq_s32(va, vmask16)));
                }
            }
            cb_sort_int32(A, n); /* A = (id<<16)+cp */
            for (x = 0; x < n; x += 4) {
                int32x4_t va  = vld1q_s32(A + x);
                int32x4_t vb  = vld1q_s32(B + x);
                int32x4_t cpx = vbslq_s32(vreinterpretq_u32_s32(vmask16), va, vb);
                vst1q_s32(B + x, vminq_s32(vb, cpx));
            }
        }

        vx = v0123;
        for (x = 0; x < n; x += 4) {
            int32x4_t vp = vmovl_s16(vld1_s16(pi + x));
            vst1q_s32(A + x, vaddq_s32(vshlq_n_s32(vp, 16), vx));
            vx = vaddq_s32(vx, vstep4);
        }
        cb_sort_int32(A, n); /* A = (id<<16)+pi^{-1} */

        for (j = 0; j < half; ++j) {
            long long xx = j << 1;
            int32 fj  = B[xx] & 1;
            int32 Fx  = (int32)xx + fj;
            int32 Fx1 = Fx ^ 1;

            emit_bit(out, pos, (unsigned int)fj);
            pos += step;

            B[xx]     = (A[xx] << 16) | Fx;
            B[xx + 1] = (A[xx + 1] << 16) | Fx1;
        }
    }

    cb_sort_int32(B, n); /* B = (id<<16)+F(pi) */

    pos += (2 * w - 3) * step * half;

    /* Zero-sort M via involution L: L only conditionally swaps adjacent (2k, 2k+1).
       Stage into A (disjoint from B) before copying into q = (int16 *)(B + n/4). */
    {
        int16 *qt = (int16 *)A;
        for (k = 0; k < half; ++k) {
            long long y = k << 1;
            int32 b0 = B[y] & 0xFFFF;
            int32 b1 = B[y + 1] & 0xFFFF;
            int32 lk = b0 & 1;
            int32 d  = (b0 ^ b1) & (-lk);

            emit_bit(out, pos, (unsigned int)lk);
            pos += step;

            qt[k]        = (int16)((b0 ^ d) >> 1);
            qt[k + half] = (int16)((b1 ^ d) >> 1);
        }
        memcpy(q, qt, (size_t)n * sizeof(int16));
    }

    pos -= (2 * w - 2) * step * half;

    cbrecursion(out, pos,        step << 1, q,        w - 1, half, temp);
    cbrecursion(out, pos + step, step << 1, q + half, w - 1, half, temp);

#undef A
#undef B
#undef q
}

/* Fused intra-Q-reg cswap layers 0 -> 1 -> 2 in one memory pass */
static void layer_012_neon(int16_t *p, const unsigned char *c0,
                           const unsigned char *c1, const unsigned char *c2, int n)
{
    static const uint16_t b0a[8] = { 1, 1, 2, 2, 4, 4, 8, 8 };
    static const uint16_t b0b[8] = { 16, 16, 32, 32, 64, 64, 128, 128 };
    static const uint16_t b1a[8] = { 1, 2, 1, 2, 4, 8, 4, 8 };
    static const uint16_t b1b[8] = { 16, 32, 16, 32, 64, 128, 64, 128 };
    static const uint16_t b2a[8] = { 1, 2, 4, 8, 1, 2, 4, 8 };
    static const uint16_t b2b[8] = { 16, 32, 64, 128, 16, 32, 64, 128 };
    const uint16x8_t v0a = vld1q_u16(b0a), v0b = vld1q_u16(b0b);
    const uint16x8_t v1a = vld1q_u16(b1a), v1b = vld1q_u16(b1b);
    const uint16x8_t v2a = vld1q_u16(b2a), v2b = vld1q_u16(b2b);
    int i;

    for (i = 0; i < n; i += 16) {
        int bi = i >> 4;
        int16x8_t v0 = vld1q_s16(p + i);
        int16x8_t v1 = vld1q_s16(p + i + 8);
        uint16x8_t cb;

        cb = vdupq_n_u16((uint16_t)c0[bi]);
        v0 = vbslq_s16(vtstq_u16(cb, v0a), vrev32q_s16(v0), v0);
        v1 = vbslq_s16(vtstq_u16(cb, v0b), vrev32q_s16(v1), v1);

        cb = vdupq_n_u16((uint16_t)c1[bi]);
        v0 = vbslq_s16(vtstq_u16(cb, v1a), vreinterpretq_s16_s32(vrev64q_s32(vreinterpretq_s32_s16(v0))), v0);
        v1 = vbslq_s16(vtstq_u16(cb, v1b), vreinterpretq_s16_s32(vrev64q_s32(vreinterpretq_s32_s16(v1))), v1);

        cb = vdupq_n_u16((uint16_t)c2[bi]);
        v0 = vbslq_s16(vtstq_u16(cb, v2a), vextq_s16(v0, v0, 4), v0);
        v1 = vbslq_s16(vtstq_u16(cb, v2b), vextq_s16(v1, v1, 4), v1);

        vst1q_s16(p + i,     v0);
        vst1q_s16(p + i + 8, v1);
    }
}

/* Fused intra-Q-reg cswap layers 2 -> 1 -> 0 in one memory pass */
static void layer_210_neon(int16_t *p, const unsigned char *c2,
                           const unsigned char *c1, const unsigned char *c0, int n)
{
    static const uint16_t b0a[8] = { 1, 1, 2, 2, 4, 4, 8, 8 };
    static const uint16_t b0b[8] = { 16, 16, 32, 32, 64, 64, 128, 128 };
    static const uint16_t b1a[8] = { 1, 2, 1, 2, 4, 8, 4, 8 };
    static const uint16_t b1b[8] = { 16, 32, 16, 32, 64, 128, 64, 128 };
    static const uint16_t b2a[8] = { 1, 2, 4, 8, 1, 2, 4, 8 };
    static const uint16_t b2b[8] = { 16, 32, 64, 128, 16, 32, 64, 128 };
    const uint16x8_t v0a = vld1q_u16(b0a), v0b = vld1q_u16(b0b);
    const uint16x8_t v1a = vld1q_u16(b1a), v1b = vld1q_u16(b1b);
    const uint16x8_t v2a = vld1q_u16(b2a), v2b = vld1q_u16(b2b);
    int i;

    for (i = 0; i < n; i += 16) {
        int bi = i >> 4;
        int16x8_t v0 = vld1q_s16(p + i);
        int16x8_t v1 = vld1q_s16(p + i + 8);
        uint16x8_t cb;

        cb = vdupq_n_u16((uint16_t)c2[bi]);
        v0 = vbslq_s16(vtstq_u16(cb, v2a), vextq_s16(v0, v0, 4), v0);
        v1 = vbslq_s16(vtstq_u16(cb, v2b), vextq_s16(v1, v1, 4), v1);

        cb = vdupq_n_u16((uint16_t)c1[bi]);
        v0 = vbslq_s16(vtstq_u16(cb, v1a), vreinterpretq_s16_s32(vrev64q_s32(vreinterpretq_s32_s16(v0))), v0);
        v1 = vbslq_s16(vtstq_u16(cb, v1b), vreinterpretq_s16_s32(vrev64q_s32(vreinterpretq_s32_s16(v1))), v1);

        cb = vdupq_n_u16((uint16_t)c0[bi]);
        v0 = vbslq_s16(vtstq_u16(cb, v0a), vrev32q_s16(v0), v0);
        v1 = vbslq_s16(vtstq_u16(cb, v0b), vrev32q_s16(v1), v1);

        vst1q_s16(p + i,     v0);
        vst1q_s16(p + i + 8, v1);
    }
}

#define CSWAP16(a, b, m) do { \
    int16x8_t _va = (a), _vb = (b); \
    uint16x8_t _m = (m); \
    (a) = vbslq_s16(_m, _vb, _va); \
    (b) = vbslq_s16(_m, _va, _vb); \
} while (0)

/* Single stride layer s >= 3 */
static void layer_single_neon(int16_t *p, const unsigned char *cb, int s, int n)
{
    static const uint16_t bits[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    const uint16x8_t vbits = vld1q_u16(bits);
    const int stride = 1 << s;
    int i, j, bidx = 0;

    for (i = 0; i < n; i += stride * 2) {
        for (j = 0; j < stride; j += 8) {
            uint16x8_t m = vtstq_u16(vdupq_n_u16((uint16_t)cb[bidx++]), vbits);
            int16x8_t va = vld1q_s16(p + i + j);
            int16x8_t vb = vld1q_s16(p + i + j + stride);
            CSWAP16(va, vb, m);
            vst1q_s16(p + i + j,          va);
            vst1q_s16(p + i + j + stride, vb);
        }
    }
}

/* Fused adjacent stride layers (s, s+1) forward or (s+1, s) reverse in one pass (4 Q-regs) */
static void layer_pair_neon(int16_t *p, const unsigned char *ca,
                            const unsigned char *cb, int s, int n, int rev)
{
    static const uint16_t bits[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    const uint16x8_t vbits = vld1q_u16(bits);
    const int stride = 1 << s;
    const int bstride = stride >> 3;
    int i, j;

    for (i = 0; i < n; i += stride * 4) {
        int base = i >> 4;
        for (j = 0; j < stride; j += 8) {
            int idx0 = base + (j >> 3);
            int idx1 = idx0 + bstride;
            int16x8_t v0 = vld1q_s16(p + i + j + 0 * stride);
            int16x8_t v1 = vld1q_s16(p + i + j + 1 * stride);
            int16x8_t v2 = vld1q_s16(p + i + j + 2 * stride);
            int16x8_t v3 = vld1q_s16(p + i + j + 3 * stride);

            if (!rev) {
                CSWAP16(v0, v1, vtstq_u16(vdupq_n_u16((uint16_t)ca[idx0]), vbits));
                CSWAP16(v2, v3, vtstq_u16(vdupq_n_u16((uint16_t)ca[idx1]), vbits));
                CSWAP16(v0, v2, vtstq_u16(vdupq_n_u16((uint16_t)cb[idx0]), vbits));
                CSWAP16(v1, v3, vtstq_u16(vdupq_n_u16((uint16_t)cb[idx1]), vbits));
            } else {
                CSWAP16(v0, v2, vtstq_u16(vdupq_n_u16((uint16_t)ca[idx0]), vbits));
                CSWAP16(v1, v3, vtstq_u16(vdupq_n_u16((uint16_t)ca[idx1]), vbits));
                CSWAP16(v0, v1, vtstq_u16(vdupq_n_u16((uint16_t)cb[idx0]), vbits));
                CSWAP16(v2, v3, vtstq_u16(vdupq_n_u16((uint16_t)cb[idx1]), vbits));
            }

            vst1q_s16(p + i + j + 0 * stride, v0);
            vst1q_s16(p + i + j + 1 * stride, v1);
            vst1q_s16(p + i + j + 2 * stride, v2);
            vst1q_s16(p + i + j + 3 * stride, v3);
        }
    }
}

/* Fused 3-layer center pass (w-2 -> w-1 -> w-2) in one memory pass */
static void layer_center3_neon(int16_t *p, const unsigned char *ca,
                               const unsigned char *cm, const unsigned char *cb,
                               int s, int n)
{
    static const uint16_t bits[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    const uint16x8_t vbits = vld1q_u16(bits);
    const int stride = 1 << s;
    const int bstride = stride >> 3;
    int j;

    for (j = 0; j < stride; j += 8) {
        int idx0 = j >> 3;
        int idx1 = idx0 + bstride;
        int16x8_t v0 = vld1q_s16(p + j + 0 * stride);
        int16x8_t v1 = vld1q_s16(p + j + 1 * stride);
        int16x8_t v2 = vld1q_s16(p + j + 2 * stride);
        int16x8_t v3 = vld1q_s16(p + j + 3 * stride);

        CSWAP16(v0, v1, vtstq_u16(vdupq_n_u16((uint16_t)ca[idx0]), vbits));
        CSWAP16(v2, v3, vtstq_u16(vdupq_n_u16((uint16_t)ca[idx1]), vbits));
        CSWAP16(v0, v2, vtstq_u16(vdupq_n_u16((uint16_t)cm[idx0]), vbits));
        CSWAP16(v1, v3, vtstq_u16(vdupq_n_u16((uint16_t)cm[idx1]), vbits));
        CSWAP16(v0, v1, vtstq_u16(vdupq_n_u16((uint16_t)cb[idx0]), vbits));
        CSWAP16(v2, v3, vtstq_u16(vdupq_n_u16((uint16_t)cb[idx1]), vbits));

        vst1q_s16(p + j + 0 * stride, v0);
        vst1q_s16(p + j + 1 * stride, v1);
        vst1q_s16(p + j + 2 * stride, v2);
        vst1q_s16(p + j + 3 * stride, v3);
    }
    (void)n;
}

void controlbitsfrompermutation(unsigned char *out, const int16 *pi, long long w, long long n)
{
    int32 temp[2 * n];
    int16 pi_test[n];
    int16 diff;
    int i;
    const int layer_bytes = (int)(n >> 4);
    unsigned char *ptr;

    while (1) {
        size_t out_bytes = (((size_t)(2 * w - 1) * ((size_t)n >> 1)) + 7u) >> 3;
        memset(out, 0, out_bytes);
        cbrecursion(out, 0, 1, pi, w, n, temp);

        /* Verify control bits reproduce pi using fused multi-layer NEON cswap passes */
        {
            static const int16_t init8[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
            int16x8_t v = vld1q_s16(init8);
            int16x8_t v8 = vdupq_n_s16(8);
            for (i = 0; i < n; i += 8) {
                vst1q_s16(pi_test + i, v);
                v = vaddq_s16(v, v8);
            }
        }

        ptr = out;
        layer_012_neon(pi_test, ptr, ptr + layer_bytes, ptr + 2 * layer_bytes, (int)n);
        ptr += 3 * layer_bytes;

        for (i = 3; i + 1 < (int)w - 2; i += 2) {
            layer_pair_neon(pi_test, ptr, ptr + layer_bytes, i, (int)n, 0);
            ptr += 2 * layer_bytes;
        }
        if (i < (int)w - 2) {
            layer_single_neon(pi_test, ptr, i, (int)n);
            ptr += layer_bytes;
        }

        layer_center3_neon(pi_test, ptr, ptr + layer_bytes, ptr + 2 * layer_bytes, (int)w - 2, (int)n);
        ptr += 3 * layer_bytes;

        i = (int)w - 3;
        if (((int)w - 5) & 1) {
            layer_single_neon(pi_test, ptr, i, (int)n);
            ptr += layer_bytes;
            i--;
        }
        for (; i >= 4; i -= 2) {
            layer_pair_neon(pi_test, ptr, ptr + layer_bytes, i - 1, (int)n, 1);
            ptr += 2 * layer_bytes;
        }

        layer_210_neon(pi_test, ptr, ptr + layer_bytes, ptr + 2 * layer_bytes, (int)n);

        {
            uint16x8_t vdiff = vdupq_n_u16(0);
            for (i = 0; i < n; i += 8) {
                uint16x8_t a = vld1q_u16((const uint16_t *)(pi + i));
                uint16x8_t b = vld1q_u16((const uint16_t *)(pi_test + i));
                vdiff = vorrq_u16(vdiff, veorq_u16(a, b));
            }
            diff = (int16)crypto_uint16_nonzero_mask(vmaxvq_u16(vdiff));
        }

        crypto_declassify(&diff, sizeof diff);
        if (diff == 0)
            break;
    }
}
