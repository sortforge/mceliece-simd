/*
 * 128-bit ARM64 NEON transpose Gao-Mateer additive FFT for mceliece348864{,f}.
 */
#include "fft_tr.h"
#include "transpose.h"
#include "vec128_gf.h"
#include <stdint.h>

static void radix_conversions_tr(vec128 in[GFBITS])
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

    static const vec128 s[5][GFBITS] = {
#include "scalars_2x.data"
    };

    for (j = 5; j >= 0; j--) {
        if (j < 5)
            vec128_mul(in, in, s[j]);

        for (i = 0; i < GFBITS; i++) {
            vec128 v = in[i];
            if (j <= 0) {
                v = veorq_u64(v, vshlq_n_u64(vandq_u64(v, m0a), 1));
                v = veorq_u64(v, vshlq_n_u64(vandq_u64(v, m0b), 1));
            }
            if (j <= 1) {
                v = veorq_u64(v, vshlq_n_u64(vandq_u64(v, m1a), 2));
                v = veorq_u64(v, vshlq_n_u64(vandq_u64(v, m1b), 2));
            }
            if (j <= 2) {
                v = veorq_u64(v, vshlq_n_u64(vandq_u64(v, m2a), 4));
                v = veorq_u64(v, vshlq_n_u64(vandq_u64(v, m2b), 4));
            }
            if (j <= 3) {
                v = veorq_u64(v, vshlq_n_u64(vandq_u64(v, m3a), 8));
                v = veorq_u64(v, vshlq_n_u64(vandq_u64(v, m3b), 8));
            }
            if (j <= 4) {
                v = veorq_u64(v, vshlq_n_u64(vandq_u64(v, m4a), 16));
                v = veorq_u64(v, vshlq_n_u64(vandq_u64(v, m4b), 16));
            }
            /* Pure NEON lane-crossing: v1 ^= v0 >> 32; v1 ^= v1 << 32; */
            v = veorq_u64(v, vshrq_n_u64(vextq_u64(z, v, 1), 32));
            v = veorq_u64(v, vshlq_n_u64(vtrn2q_u64(z, v), 32));
            in[i] = v;
        }
    }
}

static void butterflies_tr(vec128 out[GFBITS], vec128 in[][GFBITS])
{
    int i, j, k, s, b;

    uint64_t pre[6][GFBITS];
    uint64_t out64[2][GFBITS];

    vec128 p2[6];
    vec128 buf[64];
    vec128 tt[GFBITS];
    vec128 x[GFBITS], y[GFBITS];
    vec128 pvec[GFBITS], bvec[GFBITS], acc_v[GFBITS];

    static const vec128 consts[32][GFBITS] = {
#include "consts.data"
    };

    uint64_t consts_ptr = 32;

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

    static const uint16_t beta[6] = { 8, 1300, 3408, 1354, 2341, 1154 };

    for (i = 4; i >= 0; i--) {
        s = 1 << i;
        consts_ptr -= (uint64_t)s;

        for (j = 0; j < 32; j += 2 * s) {
            for (k = j; k < j + s; k++) {
                for (b = 0; b < GFBITS; b++)
                    in[k][b] = veorq_u64(in[k][b], in[k + s][b]);
                vec128_mul(tt, in[k], consts[consts_ptr + (uint64_t)(k - j)]);
                for (b = 0; b < GFBITS; b++)
                    in[k + s][b] = veorq_u64(in[k + s][b], tt[b]);
            }
        }
    }

    for (i = 0; i < 32; i += 2) {
        for (b = 0; b < GFBITS; b++) {
            x[b] = vtrn1q_u64(in[i + 0][b], in[i + 1][b]);
            y[b] = vtrn2q_u64(in[i + 0][b], in[i + 1][b]);
            in[i + 0][b] = veorq_u64(x[b], y[b]);
        }
        vec128_mul(tt, in[i + 0], consts[0]);
        for (b = 0; b < GFBITS; b++)
            in[i + 1][b] = veorq_u64(y[b], tt[b]);
    }

    for (i = 0; i < GFBITS; i += 2) {
        for (j = 0; j < 64; j += 4) {
            vec128 a0 = in[j / 2 + 0][i + 0];
            vec128 a1 = in[j / 2 + 0][i + 1];
            vec128 b0 = in[j / 2 + 1][i + 0];
            vec128 b1 = in[j / 2 + 1][i + 1];
            buf[reversal[j + 0]] = vtrn1q_u64(a0, a1);
            buf[reversal[j + 1]] = vtrn1q_u64(b0, b1);
            buf[reversal[j + 2]] = vtrn2q_u64(a0, a1);
            buf[reversal[j + 3]] = vtrn2q_u64(b0, b1);
        }

        transpose_64x128_sp(buf);

#define X(a, b) veorq_u64((a), (b))
        p2[0] = buf[32]; buf[33] = X(buf[33], buf[32]);
        p2[1] = buf[33]; buf[35] = X(buf[35], buf[33]);
        p2[0] = X(p2[0], buf[35]); buf[34] = X(buf[34], buf[35]);
        p2[2] = buf[34]; buf[38] = X(buf[38], buf[34]);
        p2[0] = X(p2[0], buf[38]); buf[39] = X(buf[39], buf[38]);
        p2[1] = X(p2[1], buf[39]); buf[37] = X(buf[37], buf[39]);
        p2[0] = X(p2[0], buf[37]); buf[36] = X(buf[36], buf[37]);
        p2[3] = buf[36]; buf[44] = X(buf[44], buf[36]);
        p2[0] = X(p2[0], buf[44]); buf[45] = X(buf[45], buf[44]);
        p2[1] = X(p2[1], buf[45]); buf[47] = X(buf[47], buf[45]);
        p2[0] = X(p2[0], buf[47]); buf[46] = X(buf[46], buf[47]);
        p2[2] = X(p2[2], buf[46]); buf[42] = X(buf[42], buf[46]);
        p2[0] = X(p2[0], buf[42]); buf[43] = X(buf[43], buf[42]);
        p2[1] = X(p2[1], buf[43]); buf[41] = X(buf[41], buf[43]);
        p2[0] = X(p2[0], buf[41]); buf[40] = X(buf[40], buf[41]);
        p2[4] = buf[40]; buf[56] = X(buf[56], buf[40]);
        p2[0] = X(p2[0], buf[56]); buf[57] = X(buf[57], buf[56]);
        p2[1] = X(p2[1], buf[57]); buf[59] = X(buf[59], buf[57]);
        p2[0] = X(p2[0], buf[59]); buf[58] = X(buf[58], buf[59]);
        p2[2] = X(p2[2], buf[58]); buf[62] = X(buf[62], buf[58]);
        p2[0] = X(p2[0], buf[62]); buf[63] = X(buf[63], buf[62]);
        p2[1] = X(p2[1], buf[63]); buf[61] = X(buf[61], buf[63]);
        p2[0] = X(p2[0], buf[61]); buf[60] = X(buf[60], buf[61]);
        p2[3] = X(p2[3], buf[60]); buf[52] = X(buf[52], buf[60]);
        p2[0] = X(p2[0], buf[52]); buf[53] = X(buf[53], buf[52]);
        p2[1] = X(p2[1], buf[53]); buf[55] = X(buf[55], buf[53]);
        p2[0] = X(p2[0], buf[55]); buf[54] = X(buf[54], buf[55]);
        p2[2] = X(p2[2], buf[54]); buf[50] = X(buf[50], buf[54]);
        p2[0] = X(p2[0], buf[50]); buf[51] = X(buf[51], buf[50]);
        p2[1] = X(p2[1], buf[51]); buf[49] = X(buf[49], buf[51]);
        p2[0] = X(p2[0], buf[49]); buf[48] = X(buf[48], buf[49]);
        p2[5] = buf[48]; buf[16] = X(buf[16], buf[48]);
        p2[0] = X(p2[0], buf[16]); buf[17] = X(buf[17], buf[16]);
        p2[1] = X(p2[1], buf[17]); buf[19] = X(buf[19], buf[17]);
        p2[0] = X(p2[0], buf[19]); buf[18] = X(buf[18], buf[19]);
        p2[2] = X(p2[2], buf[18]); buf[22] = X(buf[22], buf[18]);
        p2[0] = X(p2[0], buf[22]); buf[23] = X(buf[23], buf[22]);
        p2[1] = X(p2[1], buf[23]); buf[21] = X(buf[21], buf[23]);
        p2[0] = X(p2[0], buf[21]); buf[20] = X(buf[20], buf[21]);
        p2[3] = X(p2[3], buf[20]); buf[28] = X(buf[28], buf[20]);
        p2[0] = X(p2[0], buf[28]); buf[29] = X(buf[29], buf[28]);
        p2[1] = X(p2[1], buf[29]); buf[31] = X(buf[31], buf[29]);
        p2[0] = X(p2[0], buf[31]); buf[30] = X(buf[30], buf[31]);
        p2[2] = X(p2[2], buf[30]); buf[26] = X(buf[26], buf[30]);
        p2[0] = X(p2[0], buf[26]); buf[27] = X(buf[27], buf[26]);
        p2[1] = X(p2[1], buf[27]); buf[25] = X(buf[25], buf[27]);
        p2[0] = X(p2[0], buf[25]); buf[24] = X(buf[24], buf[25]);
        p2[4] = X(p2[4], buf[24]); buf[8]  = X(buf[8],  buf[24]);
        p2[0] = X(p2[0], buf[8]);  buf[9]  = X(buf[9],  buf[8]);
        p2[1] = X(p2[1], buf[9]);  buf[11] = X(buf[11], buf[9]);
        p2[0] = X(p2[0], buf[11]); buf[10] = X(buf[10], buf[11]);
        p2[2] = X(p2[2], buf[10]); buf[14] = X(buf[14], buf[10]);
        p2[0] = X(p2[0], buf[14]); buf[15] = X(buf[15], buf[14]);
        p2[1] = X(p2[1], buf[15]); buf[13] = X(buf[13], buf[15]);
        p2[0] = X(p2[0], buf[13]); buf[12] = X(buf[12], buf[13]);
        p2[3] = X(p2[3], buf[12]); buf[4]  = X(buf[4],  buf[12]);
        p2[0] = X(p2[0], buf[4]);  buf[5]  = X(buf[5],  buf[4]);
        p2[1] = X(p2[1], buf[5]);  buf[7]  = X(buf[7],  buf[5]);
        p2[0] = X(p2[0], buf[7]);  buf[6]  = X(buf[6],  buf[7]);
        p2[2] = X(p2[2], buf[6]);  buf[2]  = X(buf[2],  buf[6]);
        p2[0] = X(p2[0], buf[2]);  buf[3]  = X(buf[3],  buf[2]);
        p2[1] = X(p2[1], buf[3]);  buf[1]  = X(buf[1],  buf[3]);
        p2[0] = X(p2[0], buf[1]);  buf[0]  = X(buf[0],  buf[1]);
#undef X

        for (j = 0; j < 6; j++) {
            pre[j][i + 0] = vec128_extract(p2[j], 0);
            pre[j][i + 1] = vec128_extract(p2[j], 1);
        }
        out64[0][i + 0] = vec128_extract(buf[0], 0);
        out64[0][i + 1] = vec128_extract(buf[0], 1);
    }

    /* 3 packed 128-bit NEON vec128_mul calls (2 betas/call) replacing 6 scalar vec_mul calls */
    for (i = 0; i < 6; i += 2) {
        vec128 vb = vec128_set2x(beta[i + 0], beta[i + 1]);
        for (j = 0; j < GFBITS; j++) {
            pvec[j] = vec128_set2x(pre[i + 0][j], pre[i + 1][j]);
            bvec[j] = vtstq_u64(vb, vdupq_n_u64(1ULL << j));
        }
        vec128_mul(tt, pvec, bvec);
        if (i == 0) {
            for (b = 0; b < GFBITS; b++)
                acc_v[b] = tt[b];
        } else {
            for (b = 0; b < GFBITS; b++)
                acc_v[b] = veorq_u64(acc_v[b], tt[b]);
        }
    }

    for (b = 0; b < GFBITS; b++) {
        uint64_t hi = vec128_extract(acc_v[b], 0) ^ vec128_extract(acc_v[b], 1);
        out[b] = vec128_set2x(out64[0][b], hi);
    }
}

void fft_tr(vec128 out[GFBITS], vec128 in[][GFBITS])
{
    butterflies_tr(out, in);
    radix_conversions_tr(out);
}
