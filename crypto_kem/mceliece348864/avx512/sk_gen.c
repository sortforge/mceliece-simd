#if !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__)
#error "Classic McEliece avx512 requires AVX-512F + VL + DQ + BW"
#endif
#include "operations.h"
#include "mceliece_skgen_avx512.h"
int genpoly_gen(uint16_t *out, uint16_t *f) {
    return mc512_genpoly_gen(out, f);
}
