#if !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__)
#error "Classic McEliece avx512 requires AVX-512F + VL + DQ + BW"
#endif
#include "operations.h"
#include "mceliece_pkgen_avx512.h"
int pk_gen(unsigned char *pk, const unsigned char *irr, uint32_t *perm, int16_t *pi, uint64_t *pivots) {
    return mc512_pk_gen(pk, irr, perm, pi, pivots);
}
