/*
 * 128-bit ARM64 NEON Gao-Mateer additive FFT for mceliece6688128{,f}.
 * - Pure NEON radix_conversions with zero scalar lane crossings
 * - NEON vtstq_u64 beta expansion (0 volatile optblocker loads)
 * - Final powers[] XOR fused into last butterfly pass (saves 13 KiB memory pass)
 */
#include "fft.h"
#include "transpose.h"
#include "vec128_gf.h"
#include <stdint.h>

static void radix_conversions(vec128 *in)
{
    int i, j;
    const vec128 m0a = vdupq_n_u64(0x8888888888888888ULL);
    const vec128 m0b = vdupq_n_u64(0x4444444444444444ULL);
    const vec128 m1a = vdupq_n_u64(0xC0C0C0C0C0C0C0C0ULL);
    const vec128 m1b = vdupq_n_u64(0x3030303030303030ULL);
    const vec128 m2a = vdupq_n_u64(0xF000F000F000F000ULL);
    const vec128 m2b = vdupq_n_u64(0x0F000F000F000F00ULL);
    const vec128 m3a = vdupq_n_u64(0xFF000000FF000000ULL);
    const vec128 m3b = vdupq_n_u64(0x00FF000000FF0000ULL);
    const vec128 m4a = vdupq_n_u64(0xFFFF000000000000ULL);
    const vec128 m4b = vdupq_n_u64(0x0000FFFF00000000ULL);
    const vec128 z   = vdupq_n_u64(0);

    static const vec128 s[5][GFBITS] = {
#include "scalars_2x.data"
    };

    for (j = 0; j <= 5; j++) {
        for (i = 0; i < GFBITS; i++) {
            vec128 v = in[i];
            v = veorq_u64(v, vshrq_n_u64(vtrn2q_u64(z, v), 32));
            v = veorq_u64(v, vshlq_n_u64(vextq_u64(v, z, 1), 32));

            if (j <= 4) {
                v = veorq_u64(v, vshrq_n_u64(vandq_u64(v, m4a), 16));
                v = veorq_u64(v, vshrq_n_u64(vandq_u64(v, m4b), 16));
            }
            if (j <= 3) {
                v = veorq_u64(v, vshrq_n_u64(vandq_u64(v, m3a), 8));
                v = veorq_u64(v, vshrq_n_u64(vandq_u64(v, m3b), 8));
            }
            if (j <= 2) {
                v = veorq_u64(v, vshrq_n_u64(vandq_u64(v, m2a), 4));
                v = veorq_u64(v, vshrq_n_u64(vandq_u64(v, m2b), 4));
            }
            if (j <= 1) {
                v = veorq_u64(v, vshrq_n_u64(vandq_u64(v, m1a), 2));
                v = veorq_u64(v, vshrq_n_u64(vandq_u64(v, m1b), 2));
            }
            if (j <= 0) {
                v = veorq_u64(v, vshrq_n_u64(vandq_u64(v, m0a), 1));
                v = veorq_u64(v, vshrq_n_u64(vandq_u64(v, m0b), 1));
            }
            in[i] = v;
        }

        if (j < 5)
            vec128_mul(in, in, s[j]);
    }
}

static void butterflies(vec128 out[][GFBITS], const vec128 *in)
{
    int i, j, k, s, b;

    vec128 tmp[GFBITS];
    vec128 t[GFBITS];
    vec128 pre[8][GFBITS];
    vec128 buf[64];

    uint64_t consts_ptr = 1;

    static const vec128 consts[64][GFBITS] = {
#include "consts.data"
    };

    static const vec128 powers[64][GFBITS] = {
#include "powers.data"
    };

    static const unsigned char reversal[64] = {
         0, 32, 16, 48,  8, 40, 24, 56,
         4, 36, 20, 52, 12, 44, 28, 60,
         2, 34, 18, 50, 10, 42, 26, 58,
         6, 38, 22, 54, 14, 46, 30, 62,
         1, 33, 17, 49,  9, 41, 25, 57,
         5, 37, 21, 53, 13, 45, 29, 61,
         3, 35, 19, 51, 11, 43, 27, 59,
         7, 39, 23, 55, 15, 47, 31, 63
    };

    static const uint16_t beta[8] = { 2522, 7827, 7801, 8035, 6897, 8167, 3476, 0 };

    for (j = 0; j < GFBITS; j++)
        t[j] = vtrn2q_u64(in[j], in[j]);

    for (i = 0; i < 8; i += 2) {
        vec128 vb = vec128_set2x(beta[i + 0], beta[i + 1]);
        for (j = 0; j < GFBITS; j++)
            tmp[j] = vtstq_u64(vb, vdupq_n_u64(1ULL << j));

        vec128_mul(tmp, t, tmp);

        for (j = 0; j < GFBITS; j++) {
            pre[i + 0][j] = vtrn1q_u64(tmp[j], tmp[j]);
            pre[i + 1][j] = vtrn2q_u64(tmp[j], tmp[j]);
        }
    }

    for (i = 0; i < GFBITS; i++) {
        vec128 p0 = pre[0][i], p1 = pre[1][i], p2 = pre[2][i];
        vec128 p3 = pre[3][i], p4 = pre[4][i], p5 = pre[5][i];
        vec128 lo = vtrn1q_u64(in[i], in[i]);
        buf[0] = vtrn1q_u64(lo, veorq_u64(lo, pre[6][i]));

#define X(a, b) veorq_u64((a), (b))
        buf[1]  = X(buf[0],  p0);  buf[16] = X(buf[0],  p4);
        buf[3]  = X(buf[1],  p1);  buf[48] = X(buf[16], p5);
                                   buf[49] = X(buf[48], p0);
        buf[2]  = X(buf[0],  p1);  buf[51] = X(buf[49], p1);
        buf[6]  = X(buf[2],  p2);  buf[50] = X(buf[51], p0);
        buf[7]  = X(buf[6],  p0);  buf[54] = X(buf[50], p2);
        buf[5]  = X(buf[7],  p1);  buf[55] = X(buf[54], p0);
                                   buf[53] = X(buf[55], p1);
        buf[4]  = X(buf[0],  p2);  buf[52] = X(buf[53], p0);
        buf[12] = X(buf[4],  p3);  buf[60] = X(buf[52], p3);
        buf[13] = X(buf[12], p0);  buf[61] = X(buf[60], p0);
        buf[15] = X(buf[13], p1);  buf[63] = X(buf[61], p1);
        buf[14] = X(buf[15], p0);  buf[62] = X(buf[63], p0);
        buf[10] = X(buf[14], p2);  buf[58] = X(buf[62], p2);
        buf[11] = X(buf[10], p0);  buf[59] = X(buf[58], p0);
        buf[9]  = X(buf[11], p1);  buf[57] = X(buf[59], p1);
                                   buf[56] = X(buf[57], p0);
        buf[8]  = X(buf[0],  p3);  buf[40] = X(buf[56], p4);
        buf[24] = X(buf[8],  p4);  buf[41] = X(buf[40], p0);
        buf[25] = X(buf[24], p0);  buf[43] = X(buf[41], p1);
        buf[27] = X(buf[25], p1);  buf[42] = X(buf[43], p0);
        buf[26] = X(buf[27], p0);  buf[46] = X(buf[42], p2);
        buf[30] = X(buf[26], p2);  buf[47] = X(buf[46], p0);
        buf[31] = X(buf[30], p0);  buf[45] = X(buf[47], p1);
        buf[29] = X(buf[31], p1);  buf[44] = X(buf[45], p0);
        buf[28] = X(buf[29], p0);  buf[36] = X(buf[44], p3);
        buf[20] = X(buf[28], p3);  buf[37] = X(buf[36], p0);
        buf[21] = X(buf[20], p0);  buf[39] = X(buf[37], p1);
        buf[23] = X(buf[21], p1);  buf[38] = X(buf[39], p0);
        buf[22] = X(buf[23], p0);  buf[34] = X(buf[38], p2);
        buf[18] = X(buf[22], p2);  buf[35] = X(buf[34], p0);
        buf[19] = X(buf[18], p0);  buf[33] = X(buf[35], p1);
        buf[17] = X(buf[19], p1);  buf[32] = X(buf[33], p0);
#undef X

        transpose_64x128_sp(buf);

        for (j = 0; j < 64; j++)
            out[reversal[j]][i] = buf[j];
    }

    for (i = 0; i <= 4; i++) {
        s = 1 << i;
        for (j = 0; j < 64; j += 2 * s)
            for (k = j; k < j + s; k++) {
                vec128_mul(tmp, out[k + s], consts[consts_ptr + (uint64_t)(k - j)]);
                for (b = 0; b < GFBITS; b++) {
                    vec128 a = veorq_u64(out[k][b], tmp[b]);
                    out[k][b] = a;
                    out[k + s][b] = veorq_u64(out[k + s][b], a);
                }
            }
        consts_ptr += (uint64_t)s;
    }

    /* Final stage (i == 5, s == 32): fuse powers[] XOR to save a full 13 KiB pass */
    for (k = 0; k < 32; k++) {
        vec128_mul(tmp, out[k + 32], consts[consts_ptr + (uint64_t)k]);
        for (b = 0; b < GFBITS; b++) {
            vec128 a = veorq_u64(out[k][b], tmp[b]);
            out[k][b]      = veorq_u64(a, powers[k][b]);
            out[k + 32][b] = veorq_u64(veorq_u64(out[k + 32][b], a), powers[k + 32][b]);
        }
    }
}

void fft(vec128 out[][GFBITS], vec128 *in)
{
    radix_conversions(in);
    butterflies(out, in);
}
