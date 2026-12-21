/*
 * Constant-time standalone FIPS 202 SHAKE256 for libmceliece_simd.
 * Zero heap allocations, zero data-dependent branches or table lookups.
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */
#include "mceliece_simd.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define SHAKE256_RATE 136u

static const uint64_t KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

static inline uint64_t rotl64(uint64_t x, unsigned int n) {
    return (x << n) | (x >> (64u - n));
}

static inline uint64_t load64_le(const uint8_t *p) {
    return ((uint64_t)p[0])       | ((uint64_t)p[1] << 8)  |
           ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
}

static inline void store64_le(uint8_t *p, uint64_t v) {
    p[0] = (uint8_t)(v);       p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
    p[4] = (uint8_t)(v >> 32); p[5] = (uint8_t)(v >> 40);
    p[6] = (uint8_t)(v >> 48); p[7] = (uint8_t)(v >> 56);
}

static void keccak_f1600(uint64_t st[25]) {
    static const unsigned int RHO[24] = {
        1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
        27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44
    };
    static const unsigned int PI[24] = {
        10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
        15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1
    };

    for (unsigned int round = 0; round < 24u; ++round) {
        uint64_t bc[5];
        for (unsigned int i = 0; i < 5u; ++i) {
            bc[i] = st[i] ^ st[i + 5u] ^ st[i + 10u] ^ st[i + 15u] ^ st[i + 20u];
        }
        for (unsigned int i = 0; i < 5u; ++i) {
            uint64_t t = bc[(i + 4u) % 5u] ^ rotl64(bc[(i + 1u) % 5u], 1u);
            for (unsigned int j = 0; j < 25u; j += 5u) {
                st[j + i] ^= t;
            }
        }

        uint64_t t = st[1];
        for (unsigned int i = 0; i < 24u; ++i) {
            unsigned int j = PI[i];
            uint64_t tmp = st[j];
            st[j] = rotl64(t, RHO[i]);
            t = tmp;
        }

        for (unsigned int j = 0; j < 25u; j += 5u) {
            for (unsigned int i = 0; i < 5u; ++i) {
                bc[i] = st[j + i];
            }
            for (unsigned int i = 0; i < 5u; ++i) {
                st[j + i] ^= (~bc[(i + 1u) % 5u]) & bc[(i + 2u) % 5u];
            }
        }

        st[0] ^= KECCAK_RC[round];
    }
}

void mceliece_simd_internal_shake256(
    unsigned char *out, long long outlen,
    const unsigned char *in, long long inlen)
{
    uint64_t st[25];
    uint8_t blk[SHAKE256_RATE];
    size_t rem_in = (inlen > 0) ? (size_t)inlen : 0u;
    size_t rem_out = (outlen > 0) ? (size_t)outlen : 0u;

    memset(st, 0, sizeof(st));

    while (rem_in >= SHAKE256_RATE) {
        for (size_t i = 0; i < SHAKE256_RATE / 8u; ++i) {
            st[i] ^= load64_le(in + i * 8u);
        }
        keccak_f1600(st);
        in += SHAKE256_RATE;
        rem_in -= SHAKE256_RATE;
    }

    memset(blk, 0, sizeof(blk));
    if (rem_in > 0u) {
        memcpy(blk, in, rem_in);
    }
    blk[rem_in] ^= 0x1Fu;
    blk[SHAKE256_RATE - 1u] ^= 0x80u;
    for (size_t i = 0; i < SHAKE256_RATE / 8u; ++i) {
        st[i] ^= load64_le(blk + i * 8u);
    }

    while (rem_out > 0u) {
        keccak_f1600(st);
        size_t take = (rem_out < SHAKE256_RATE) ? rem_out : SHAKE256_RATE;
        for (size_t i = 0; i < SHAKE256_RATE / 8u; ++i) {
            store64_le(blk + i * 8u, st[i]);
        }
        memcpy(out, blk, take);
        out += take;
        rem_out -= take;
    }

    mceliece_simd_zeroize(st, sizeof(st));
    mceliece_simd_zeroize(blk, sizeof(blk));
}
