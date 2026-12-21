/*
 * 128-bit ARM64 NEON transpose Gao-Mateer additive FFT for mceliece6688128{,f}.
 */
#include "fft_tr.h"
#include "transpose.h"
#include "vec128_gf.h"
#include <stdint.h>

static void radix_conversions_tr(vec128 in[][GFBITS])
{
    int i, j;
    const vec128 m0a = vdupq_n_u64(0x2222222222222222ULL);
    const vec128 m0b = vdupq_n_u64(0x4444444444444444ULL);
    const vec128 m1a = vdupq_n_u64(0x0C0C0C0C0C0C0C0CULL);
    const vec128 m1b = vdupq_n_u64(0x3030303030303030ULL);
    const vec128 m2a = vdupq_n_u64(0x00F000F000F000F0ULL);
    const vec128 m2b = vdupq_n_u64(0x0F000F000F000F00ULL);
    const vec128 m3a = vdupq_n_u64(0x0000FF000000FF00ULL);
    const vec128 m3b = vdupq_n_u64(0x00FF000000FF0000ULL);
    const vec128 m4a = vdupq_n_u64(0x00000000FFFF0000ULL);
    const vec128 m4b = vdupq_n_u64(0x0000FFFF00000000ULL);
    const vec128 z   = vdupq_n_u64(0);

    static const vec128 s[6][2][GFBITS] = {
#include "scalars_4x.data"
    };

    for (j = 6; j >= 0; j--) {
        if (j < 6) {
            vec128_mul(in[0], in[0], s[j][0]);
            vec128_mul(in[1], in[1], s[j][1]);
        }

        for (i = 0; i < GFBITS; i++) {
            vec128 a = in[0][i];
            vec128 b = in[1][i];

            if (j <= 0) {
                a = veorq_u64(a, vshlq_n_u64(vandq_u64(a, m0a), 1));
                a = veorq_u64(a, vshlq_n_u64(vandq_u64(a, m0b), 1));
                b = veorq_u64(b, vshlq_n_u64(vandq_u64(b, m0a), 1));
                b = veorq_u64(b, vshlq_n_u64(vandq_u64(b, m0b), 1));
            }
            if (j <= 1) {
                a = veorq_u64(a, vshlq_n_u64(vandq_u64(a, m1a), 2));
                a = veorq_u64(a, vshlq_n_u64(vandq_u64(a, m1b), 2));
                b = veorq_u64(b, vshlq_n_u64(vandq_u64(b, m1a), 2));
                b = veorq_u64(b, vshlq_n_u64(vandq_u64(b, m1b), 2));
            }
            if (j <= 2) {
                a = veorq_u64(a, vshlq_n_u64(vandq_u64(a, m2a), 4));
                a = veorq_u64(a, vshlq_n_u64(vandq_u64(a, m2b), 4));
                b = veorq_u64(b, vshlq_n_u64(vandq_u64(b, m2a), 4));
                b = veorq_u64(b, vshlq_n_u64(vandq_u64(b, m2b), 4));
            }
            if (j <= 3) {
                a = veorq_u64(a, vshlq_n_u64(vandq_u64(a, m3a), 8));
                a = veorq_u64(a, vshlq_n_u64(vandq_u64(a, m3b), 8));
                b = veorq_u64(b, vshlq_n_u64(vandq_u64(b, m3a), 8));
                b = veorq_u64(b, vshlq_n_u64(vandq_u64(b, m3b), 8));
            }
            if (j <= 4) {
                a = veorq_u64(a, vshlq_n_u64(vandq_u64(a, m4a), 16));
                a = veorq_u64(a, vshlq_n_u64(vandq_u64(a, m4b), 16));
                b = veorq_u64(b, vshlq_n_u64(vandq_u64(b, m4a), 16));
                b = veorq_u64(b, vshlq_n_u64(vandq_u64(b, m4b), 16));
            }
            if (j <= 5) {
                vec128 x0 = vtrn1q_u64(a, b);
                vec128 x1 = vtrn2q_u64(a, b);
                x1 = veorq_u64(x1, vshrq_n_u64(x0, 32));
                x1 = veorq_u64(x1, vshlq_n_u64(x1, 32));
                a = vtrn1q_u64(x0, x1);
                b = vtrn2q_u64(x0, x1);
            }
            /* Pure NEON: v2 ^= v1; v3 ^= v2_new (= v3 ^ v2 ^ v1); */
            {
                vec128 v1dup = vdupq_laneq_u64(a, 1);
                vec128 b1    = veorq_u64(b, v1dup);
                b = veorq_u64(b1, vextq_u64(z, b, 1));
            }
            in[0][i] = a;
            in[1][i] = b;
        }
    }
}

static void butterflies_tr(vec128 out[][GFBITS], vec128 in[][GFBITS])
{
    int i, j, k, s, b;

    vec128 tmp0[GFBITS];
    vec128 tmp1[GFBITS];
    vec128 tmp[GFBITS];
    vec128 pre[6][GFBITS];
    vec128 buf[64];

    static const vec128 consts[64][GFBITS] = {
#include "consts.data"
    };

    uint64_t consts_ptr = 64;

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

    static const uint16_t beta[6] = { 5246, 5306, 6039, 6685, 4905, 6755 };

    for (i = 5; i >= 0; i--) {
        s = 1 << i;
        consts_ptr -= (uint64_t)s;

        for (j = 0; j < 64; j += 2 * s)
            for (k = j; k < j + s; k++) {
                for (b = 0; b < GFBITS; b++)
                    in[k][b] = veorq_u64(in[k][b], in[k + s][b]);
                vec128_mul(tmp, in[k], consts[consts_ptr + (uint64_t)(k - j)]);
                for (b = 0; b < GFBITS; b++)
                    in[k + s][b] = veorq_u64(in[k + s][b], tmp[b]);
            }
    }

    for (j = 0; j < 64; j += 2) {
        for (i = 0; i < GFBITS; i++) {
            tmp0[i] = vtrn1q_u64(in[j][i], in[j + 1][i]);
            tmp1[i] = vtrn2q_u64(in[j][i], in[j + 1][i]);
            tmp0[i] = veorq_u64(tmp0[i], tmp1[i]);
        }

        vec128_mul(tmp, tmp0, consts[0]);

        for (i = 0; i < GFBITS; i++) {
            vec128 y = veorq_u64(tmp1[i], tmp[i]);
            in[j + 0][i] = vtrn1q_u64(tmp0[i], y);
            in[j + 1][i] = vtrn2q_u64(tmp0[i], y);
        }
    }

    for (i = 0; i < GFBITS; i++) {
        for (k = 0; k < 64; k++)
            buf[k] = in[reversal[k]][i];

        transpose_64x128_sp(buf);

#define X(a, b) veorq_u64((a), (b))
        pre[0][i] = buf[32]; buf[33] = X(buf[33], buf[32]);
        pre[1][i] = buf[33]; buf[35] = X(buf[35], buf[33]);
        pre[0][i] = X(pre[0][i], buf[35]); buf[34] = X(buf[34], buf[35]);
        pre[2][i] = buf[34]; buf[38] = X(buf[38], buf[34]);
        pre[0][i] = X(pre[0][i], buf[38]); buf[39] = X(buf[39], buf[38]);
        pre[1][i] = X(pre[1][i], buf[39]); buf[37] = X(buf[37], buf[39]);
        pre[0][i] = X(pre[0][i], buf[37]); buf[36] = X(buf[36], buf[37]);
        pre[3][i] = buf[36]; buf[44] = X(buf[44], buf[36]);
        pre[0][i] = X(pre[0][i], buf[44]); buf[45] = X(buf[45], buf[44]);
        pre[1][i] = X(pre[1][i], buf[45]); buf[47] = X(buf[47], buf[45]);
        pre[0][i] = X(pre[0][i], buf[47]); buf[46] = X(buf[46], buf[47]);
        pre[2][i] = X(pre[2][i], buf[46]); buf[42] = X(buf[42], buf[46]);
        pre[0][i] = X(pre[0][i], buf[42]); buf[43] = X(buf[43], buf[42]);
        pre[1][i] = X(pre[1][i], buf[43]); buf[41] = X(buf[41], buf[43]);
        pre[0][i] = X(pre[0][i], buf[41]); buf[40] = X(buf[40], buf[41]);
        pre[4][i] = buf[40]; buf[56] = X(buf[56], buf[40]);
        pre[0][i] = X(pre[0][i], buf[56]); buf[57] = X(buf[57], buf[56]);
        pre[1][i] = X(pre[1][i], buf[57]); buf[59] = X(buf[59], buf[57]);
        pre[0][i] = X(pre[0][i], buf[59]); buf[58] = X(buf[58], buf[59]);
        pre[2][i] = X(pre[2][i], buf[58]); buf[62] = X(buf[62], buf[58]);
        pre[0][i] = X(pre[0][i], buf[62]); buf[63] = X(buf[63], buf[62]);
        pre[1][i] = X(pre[1][i], buf[63]); buf[61] = X(buf[61], buf[63]);
        pre[0][i] = X(pre[0][i], buf[61]); buf[60] = X(buf[60], buf[61]);
        pre[3][i] = X(pre[3][i], buf[60]); buf[52] = X(buf[52], buf[60]);
        pre[0][i] = X(pre[0][i], buf[52]); buf[53] = X(buf[53], buf[52]);
        pre[1][i] = X(pre[1][i], buf[53]); buf[55] = X(buf[55], buf[53]);
        pre[0][i] = X(pre[0][i], buf[55]); buf[54] = X(buf[54], buf[55]);
        pre[2][i] = X(pre[2][i], buf[54]); buf[50] = X(buf[50], buf[54]);
        pre[0][i] = X(pre[0][i], buf[50]); buf[51] = X(buf[51], buf[50]);
        pre[1][i] = X(pre[1][i], buf[51]); buf[49] = X(buf[49], buf[51]);
        pre[0][i] = X(pre[0][i], buf[49]); buf[48] = X(buf[48], buf[49]);
        pre[5][i] = buf[48]; buf[16] = X(buf[16], buf[48]);
        pre[0][i] = X(pre[0][i], buf[16]); buf[17] = X(buf[17], buf[16]);
        pre[1][i] = X(pre[1][i], buf[17]); buf[19] = X(buf[19], buf[17]);
        pre[0][i] = X(pre[0][i], buf[19]); buf[18] = X(buf[18], buf[19]);
        pre[2][i] = X(pre[2][i], buf[18]); buf[22] = X(buf[22], buf[18]);
        pre[0][i] = X(pre[0][i], buf[22]); buf[23] = X(buf[23], buf[22]);
        pre[1][i] = X(pre[1][i], buf[23]); buf[21] = X(buf[21], buf[23]);
        pre[0][i] = X(pre[0][i], buf[21]); buf[20] = X(buf[20], buf[21]);
        pre[3][i] = X(pre[3][i], buf[20]); buf[28] = X(buf[28], buf[20]);
        pre[0][i] = X(pre[0][i], buf[28]); buf[29] = X(buf[29], buf[28]);
        pre[1][i] = X(pre[1][i], buf[29]); buf[31] = X(buf[31], buf[29]);
        pre[0][i] = X(pre[0][i], buf[31]); buf[30] = X(buf[30], buf[31]);
        pre[2][i] = X(pre[2][i], buf[30]); buf[26] = X(buf[26], buf[30]);
        pre[0][i] = X(pre[0][i], buf[26]); buf[27] = X(buf[27], buf[26]);
        pre[1][i] = X(pre[1][i], buf[27]); buf[25] = X(buf[25], buf[27]);
        pre[0][i] = X(pre[0][i], buf[25]); buf[24] = X(buf[24], buf[25]);
        pre[4][i] = X(pre[4][i], buf[24]); buf[8]  = X(buf[8],  buf[24]);
        pre[0][i] = X(pre[0][i], buf[8]);  buf[9]  = X(buf[9],  buf[8]);
        pre[1][i] = X(pre[1][i], buf[9]);  buf[11] = X(buf[11], buf[9]);
        pre[0][i] = X(pre[0][i], buf[11]); buf[10] = X(buf[10], buf[11]);
        pre[2][i] = X(pre[2][i], buf[10]); buf[14] = X(buf[14], buf[10]);
        pre[0][i] = X(pre[0][i], buf[14]); buf[15] = X(buf[15], buf[14]);
        pre[1][i] = X(pre[1][i], buf[15]); buf[13] = X(buf[13], buf[15]);
        pre[0][i] = X(pre[0][i], buf[13]); buf[12] = X(buf[12], buf[13]);
        pre[3][i] = X(pre[3][i], buf[12]); buf[4]  = X(buf[4],  buf[12]);
        pre[0][i] = X(pre[0][i], buf[4]);  buf[5]  = X(buf[5],  buf[4]);
        pre[1][i] = X(pre[1][i], buf[5]);  buf[7]  = X(buf[7],  buf[5]);
        pre[0][i] = X(pre[0][i], buf[7]);  buf[6]  = X(buf[6],  buf[7]);
        pre[2][i] = X(pre[2][i], buf[6]);  buf[2]  = X(buf[2],  buf[6]);
        pre[0][i] = X(pre[0][i], buf[2]);  buf[3]  = X(buf[3],  buf[2]);
        pre[1][i] = X(pre[1][i], buf[3]);  buf[1]  = X(buf[1],  buf[3]);
        pre[0][i] = X(pre[0][i], buf[1]);  out[0][i] = X(buf[0], buf[1]);
#undef X
    }

    {
        vec128 vb0 = vdupq_n_u64(beta[0]);
        for (j = 0; j < GFBITS; j++)
            tmp[j] = vtstq_u64(vb0, vdupq_n_u64(1ULL << j));
    }
    vec128_mul(out[1], pre[0], tmp);

    for (i = 1; i < 6; i++) {
        vec128 vbi = vdupq_n_u64(beta[i]);
        for (j = 0; j < GFBITS; j++)
            tmp[j] = vtstq_u64(vbi, vdupq_n_u64(1ULL << j));
        vec128_mul(tmp, pre[i], tmp);
        for (b = 0; b < GFBITS; b++)
            out[1][b] = veorq_u64(out[1][b], tmp[b]);
    }
}

void fft_tr(vec128 out[][GFBITS], vec128 in[][GFBITS])
{
    butterflies_tr(out, in);
    radix_conversions_tr(out);
}
