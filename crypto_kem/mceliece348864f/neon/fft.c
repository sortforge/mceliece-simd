/*
 * 128-bit ARM64 NEON Gao-Mateer additive FFT for mceliece348864{,f}.
 * - NEON-vectorized radix_conversions (6 Q-register pairs across all 12 slices)
 * - NEON vtstq_u64 (cmtst) bit-expansion replacing 768 volatile optblocker calls
 * - Final powers[] XOR folded into last butterfly pass (saves 6 KiB memory pass)
 */
#include "fft.h"
#include "vec128_gf.h"
#include "vec.h"

static void radix_conversions(uint64_t *in)
{
    int i, j, k;
    const uint64x2_t m0a = vdupq_n_u64(0x8888888888888888ULL);
    const uint64x2_t m0b = vdupq_n_u64(0x4444444444444444ULL);
    const uint64x2_t m1a = vdupq_n_u64(0xC0C0C0C0C0C0C0C0ULL);
    const uint64x2_t m1b = vdupq_n_u64(0x3030303030303030ULL);
    const uint64x2_t m2a = vdupq_n_u64(0xF000F000F000F000ULL);
    const uint64x2_t m2b = vdupq_n_u64(0x0F000F000F000F00ULL);
    const uint64x2_t m3a = vdupq_n_u64(0xFF000000FF000000ULL);
    const uint64x2_t m3b = vdupq_n_u64(0x00FF000000FF0000ULL);
    const uint64x2_t m4a = vdupq_n_u64(0xFFFF000000000000ULL);
    const uint64x2_t m4b = vdupq_n_u64(0x0000FFFF00000000ULL);

    static const uint64_t s[5][GFBITS] = {
#include "scalars.data"
    };

    for (j = 0; j <= 4; j++) {
        for (i = 0; i < GFBITS; i += 2) {
            uint64x2_t v = vld1q_u64(in + i);
            v = veorq_u64(v, vshrq_n_u64(vandq_u64(v, m4a), 16));
            v = veorq_u64(v, vshrq_n_u64(vandq_u64(v, m4b), 16));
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
            vst1q_u64(in + i, v);
        }
        (void)k;
        vec_mul(in, in, s[j]);
    }
}

static void butterflies(vec128 out[][GFBITS], const uint64_t *in)
{
    int i, j, k, s, b;

    static const vec128 consts[32][GFBITS] = {
#include "consts.data"
    };

    static const vec128 powers[32][GFBITS] = {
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

    uint64_t consts_ptr = 0;
    vec128 tmp[GFBITS];

    /* Branchless NEON cmtst bit expansion (0 volatile optblocker loads) */
    for (j = 0; j < 64; j += 4) {
        vec128 m0 = vec128_set2x(1ULL << reversal[j + 0], 1ULL << reversal[j + 2]);
        vec128 m1 = vec128_set2x(1ULL << reversal[j + 1], 1ULL << reversal[j + 3]);
        for (i = 0; i < GFBITS; i++) {
            vec128 vi = vdupq_n_u64(in[i]);
            out[j / 2 + 0][i] = vtstq_u64(vi, m0);
            out[j / 2 + 1][i] = vtstq_u64(vi, m1);
        }
    }

    for (i = 0; i < 32; i += 2) {
        vec128_mul(tmp, out[i + 1], consts[0]);

        for (b = 0; b < GFBITS; b++) {
            vec128 a = veorq_u64(out[i + 0][b], tmp[b]);
            vec128 c = veorq_u64(out[i + 1][b], a);
            out[i + 0][b] = vtrn1q_u64(a, c);
            out[i + 1][b] = vtrn2q_u64(a, c);
        }
    }

    consts_ptr += 1;

    for (i = 0; i <= 3; i++) {
        s = 1 << i;
        for (j = 0; j < 32; j += 2 * s) {
            for (k = j; k < j + s; k++) {
                vec128_mul(tmp, out[k + s], consts[consts_ptr + (uint64_t)(k - j)]);
                for (b = 0; b < GFBITS; b++) {
                    vec128 a = veorq_u64(out[k][b], tmp[b]);
                    out[k][b] = a;
                    out[k + s][b] = veorq_u64(out[k + s][b], a);
                }
            }
        }
        consts_ptr += (uint64_t)s;
    }

    /* Final stage (i == 4, s == 16): fuse powers[] XOR to save a full 6 KiB pass */
    for (k = 0; k < 16; k++) {
        vec128_mul(tmp, out[k + 16], consts[consts_ptr + (uint64_t)k]);
        for (b = 0; b < GFBITS; b++) {
            vec128 a = veorq_u64(out[k][b], tmp[b]);
            out[k][b]      = veorq_u64(a, powers[k][b]);
            out[k + 16][b] = veorq_u64(veorq_u64(out[k + 16][b], a), powers[k + 16][b]);
        }
    }
}

void fft(vec128 out[][GFBITS], uint64_t *in)
{
    radix_conversions(in);
    butterflies(out, in);
}
