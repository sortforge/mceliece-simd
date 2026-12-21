#ifndef MCELIECE_SIMD_SHIM_SHAKE256_H
#define MCELIECE_SIMD_SHIM_SHAKE256_H
extern void mceliece_simd_internal_shake256(
    unsigned char *out, long long outlen,
    const unsigned char *in, long long inlen);
#define crypto_xof_shake256 mceliece_simd_internal_shake256
#endif
