#if !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__)
#error "Classic McEliece avx512 requires AVX-512F + VL + DQ + BW"
#endif
#include "operations.h"
#include "mceliece_benes_avx512.h"
void apply_benes(unsigned char *r, const unsigned char *cb, int rev) {
    mc512_apply_benes(r, cb, rev);
}
