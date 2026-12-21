#if !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__)
#error "Classic McEliece avx512 requires AVX-512F + VL + DQ + BW"
#endif
#include "operations.h"
#include "mceliece_controlbits_avx512.h"
void controlbitsfrompermutation(unsigned char *out, const int16_t *pi, long long w, long long n) {
    mc512_controlbitsfrompermutation(out, pi, w, n);
}
