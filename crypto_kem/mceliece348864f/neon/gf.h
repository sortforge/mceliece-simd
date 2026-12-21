#ifndef GF_H
#define GF_H

#include "params.h"
#include <stdint.h>

#define gf_add    CRYPTO_NAMESPACE(gf_add)
#define gf_frac   CRYPTO_NAMESPACE(gf_frac)
#define gf_inv    CRYPTO_NAMESPACE(gf_inv)
#define gf_iszero CRYPTO_NAMESPACE(gf_iszero)
#define gf_mul    CRYPTO_NAMESPACE(gf_mul)
#define GF_mul    CRYPTO_NAMESPACE(GF_mul)

typedef uint16_t gf;

gf gf_iszero(gf a);
gf gf_add(gf in0, gf in1);
gf gf_mul(gf in0, gf in1);
gf gf_frac(gf den, gf num);
gf gf_inv(gf in);
void GF_mul(gf *out, const gf *in0, const gf *in1);

static inline uint64_t gf_mul2(gf a, gf b0, gf b1)
{
    int i;
    uint64_t tmp = 0;
    uint64_t t0 = a;
    uint64_t t1 = ((uint64_t)b1 << 32) | b0;
    uint64_t t;
    uint64_t mask = 0x0000000100000001ULL;

    for (i = 0; i < GFBITS; i++) {
        tmp ^= t0 * (t1 & mask);
        mask += mask;
    }

    t = tmp & 0x007FC000007FC000ULL;
    tmp ^= (t >> 9) ^ (t >> 12);

    t = tmp & 0x0000300000003000ULL;
    tmp ^= (t >> 9) ^ (t >> 12);

    return tmp & 0x00000FFF00000FFFULL;
}

#endif
