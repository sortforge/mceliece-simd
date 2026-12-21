#if !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__)
#error "Classic McEliece avx512 requires AVX-512F + VL + DQ + BW"
#endif
#include "operations.h"
#include "mceliece_encrypt_avx512.h"
void pke_encrypt(unsigned char *s, const unsigned char *pk, unsigned char *e) {
    mc512_pke_encrypt(s, pk, e);
}
