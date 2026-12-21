#ifndef MCELIECE_SIMD_SHIM_RANDOMBYTES_H
#define MCELIECE_SIMD_SHIM_RANDOMBYTES_H
extern void mceliece_simd_internal_randombytes(unsigned char *out, unsigned long long outlen);
#define randombytes mceliece_simd_internal_randombytes
#endif
