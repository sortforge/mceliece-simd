#ifndef MCELIECE_SIMD_SHIM_DECLASSIFY_H
#define MCELIECE_SIMD_SHIM_DECLASSIFY_H
#include <stddef.h>
#ifdef MCELIECE_SIMD_VALGRIND
#  include <valgrind/memcheck.h>
static inline void crypto_declassify(const void *x, unsigned long long xlen) {
    VALGRIND_MAKE_MEM_DEFINED(x, (size_t)xlen);
}
#else
static inline void crypto_declassify(const void *x, unsigned long long xlen) {
    (void)x;
    (void)xlen;
}
#endif
#endif
