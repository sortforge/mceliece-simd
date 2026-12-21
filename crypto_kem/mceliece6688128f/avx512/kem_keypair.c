#if !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__)
#error "Classic McEliece avx512 requires AVX-512F + VL + DQ + BW"
#endif
#include "operations.h"
#include "mceliece_kem_common.h"

static __attribute__((noinline)) void kp_load_f(uint16_t f[SYS_T], const unsigned char *rp) {
    int i;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (i = 0; i < SYS_T; i++) f[i] = mc512_load_gf_le(rp + i * 2);
}
static __attribute__((noinline)) void kp_store_irr(unsigned char *skp, const uint16_t irr[SYS_T]) {
    int i;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (i = 0; i < SYS_T; i++) mc512_store_gf_le(skp + i * 2, irr[i]);
}
static __attribute__((noinline)) void kp_load_perm(uint32_t perm[1 << GFBITS], const unsigned char *rp) {
    int i;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (i = 0; i < (1 << GFBITS); i++) perm[i] = mc512_load4_le(rp + i * 4);
}

void operation_keypair(unsigned char *pk, unsigned char *sk) {
    unsigned char seed[33];
    unsigned char r[SYS_N / 8 + (1 << GFBITS) * sizeof(uint32_t) + SYS_T * 2 + 32];
    unsigned char *rp, *skp;
    uint64_t pivots = 0;
    uint16_t f[SYS_T];
    uint16_t irr[SYS_T];
    uint32_t perm[1 << GFBITS];
    int16_t pi[1 << GFBITS];

    memset(seed, 0, sizeof(seed));
    seed[0] = 64;
    randombytes(seed + 1, 32);
    while (1) {
        rp = &r[sizeof(r) - 32];
        skp = sk;
        shake(r, sizeof(r), seed, 33);
        memcpy(skp, seed + 1, 32);
        skp += 32 + 8;
        memcpy(seed + 1, &r[sizeof(r) - 32], 32);

        rp -= sizeof(f);
        kp_load_f(f, rp);
        if (genpoly_gen(irr, f)) continue;
        kp_store_irr(skp, irr);
        skp += IRR_BYTES;

        rp -= sizeof(perm);
        kp_load_perm(perm, rp);
        if (pk_gen(pk, skp - IRR_BYTES, perm, pi, &pivots)) continue;

        controlbitsfrompermutation(skp, pi, GFBITS, 1 << GFBITS);
        skp += COND_BYTES;

        rp -= SYS_N / 8;
        memcpy(skp, rp, SYS_N / 8);
        mc512_store8_le(sk + 32, pivots);
        break;
    }
}
