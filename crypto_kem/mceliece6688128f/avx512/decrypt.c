#if !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__)
#error "Classic McEliece avx512 requires AVX-512F + VL + DQ + BW"
#endif
#include "operations.h"
#include "mceliece_decrypt_avx512.h"
int pke_decrypt(unsigned char *e, const unsigned char *sk, const unsigned char *s) {
    return mc512_decrypt(e, sk, s);
}
